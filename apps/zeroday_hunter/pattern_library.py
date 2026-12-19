"""Cross-target zero-day pattern library.

When a hunter confirms a vulnerability pattern on Target A, it generalizes
the pattern (strips target-specific details, keeps technology + vuln class).
When hunting Target B with matching technology, the pattern becomes a
hypothesis to test — no LLM reasoning needed, just execute the test procedure.

Storage layers:
  Hot:  Redis hashes  zd:patterns:{hash}  (fast reads during hunting)
  Cold: DB table      zeroday_patterns     (persistence, analytics, cross-restart)
  Index: Redis sets   zd:tech_patterns:{tech}  (lookup by tech stack)
"""
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ZeroDayPattern:
    """A generalized vulnerability pattern discovered across targets."""

    vuln_class: str             # "idor", "auth_bypass", "mass_assignment", "race_condition", etc.
    technology_match: str       # "django_rest_framework", "express+passport", "spring_boot", etc.
    detection_heuristic: str    # How to detect if target might be vulnerable
    test_procedure: str         # Step-by-step test to confirm
    sample_payload: str = ""    # Generalized payload template
    severity: str = "medium"
    discovery_target_id: str = ""
    confirmation_count: int = 1
    false_positive_count: int = 0
    pattern_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    last_confirmed_at: float = 0.0

    def __post_init__(self):
        if not self.pattern_hash:
            self.pattern_hash = self._compute_hash()
        if not self.created_at:
            self.created_at = time.time()
        if not self.last_confirmed_at:
            self.last_confirmed_at = self.created_at

    def _compute_hash(self) -> str:
        """Deterministic hash from vuln_class + technology + detection heuristic."""
        key = f"{self.vuln_class}|{self.technology_match}|{self.detection_heuristic}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, str]:
        """Serialize for Redis hash storage (all values must be strings)."""
        d = asdict(self)
        d["metadata"] = json.dumps(d["metadata"])
        d["created_at"] = str(d["created_at"])
        d["last_confirmed_at"] = str(d["last_confirmed_at"])
        d["confirmation_count"] = str(d["confirmation_count"])
        d["false_positive_count"] = str(d["false_positive_count"])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, str]) -> "ZeroDayPattern":
        """Deserialize from Redis hash."""
        return cls(
            vuln_class=d.get("vuln_class", ""),
            technology_match=d.get("technology_match", ""),
            detection_heuristic=d.get("detection_heuristic", ""),
            test_procedure=d.get("test_procedure", ""),
            sample_payload=d.get("sample_payload", ""),
            severity=d.get("severity", "medium"),
            discovery_target_id=d.get("discovery_target_id", ""),
            confirmation_count=int(d.get("confirmation_count", "1")),
            false_positive_count=int(d.get("false_positive_count", "0")),
            pattern_hash=d.get("pattern_hash", ""),
            metadata=json.loads(d.get("metadata", "{}")),
            created_at=float(d.get("created_at", "0")),
            last_confirmed_at=float(d.get("last_confirmed_at", "0")),
        )


class PatternLibrary:
    """Cross-target vulnerability pattern database backed by Redis + DB."""

    PATTERN_KEY_PREFIX = "zd:patterns:"
    TECH_INDEX_PREFIX = "zd:tech_patterns:"
    PATTERN_TTL_SEC = 180 * 86400  # 6 months

    def __init__(self, redis_client):
        self._redis = redis_client

    # ---- Write path ----

    def publish_pattern(self, pattern: ZeroDayPattern) -> None:
        """Publish a discovered pattern for cross-target reuse."""
        key = f"{self.PATTERN_KEY_PREFIX}{pattern.pattern_hash}"
        pipe = self._redis.pipeline()
        pipe.hset(key, mapping=pattern.to_dict())
        pipe.expire(key, self.PATTERN_TTL_SEC)

        # Index by technology
        for tech in self._extract_technologies(pattern.technology_match):
            tech_key = f"{self.TECH_INDEX_PREFIX}{tech.lower()}"
            pipe.sadd(tech_key, pattern.pattern_hash)
            pipe.expire(tech_key, self.PATTERN_TTL_SEC)

        pipe.execute()
        logger.info(
            "Published ZD pattern: %s on %s (hash=%s)",
            pattern.vuln_class, pattern.technology_match, pattern.pattern_hash,
        )

    def confirm_pattern(self, pattern_hash: str) -> None:
        """Increment confirmation count (pattern confirmed on another target)."""
        key = f"{self.PATTERN_KEY_PREFIX}{pattern_hash}"
        pipe = self._redis.pipeline()
        pipe.hincrby(key, "confirmation_count", 1)
        pipe.hset(key, "last_confirmed_at", str(time.time()))
        pipe.execute()

    def mark_false_positive(self, pattern_hash: str) -> None:
        """Increment false positive count."""
        key = f"{self.PATTERN_KEY_PREFIX}{pattern_hash}"
        self._redis.hincrby(key, "false_positive_count", 1)

    # ---- Read path ----

    def get_patterns_for_target(
        self,
        target_technologies: List[str],
        max_patterns: int = 15,
    ) -> List[ZeroDayPattern]:
        """Retrieve patterns relevant to a target based on its tech stack."""
        pattern_hashes = set()
        for tech in target_technologies:
            tech_key = f"{self.TECH_INDEX_PREFIX}{tech.lower()}"
            hashes = self._redis.smembers(tech_key)
            if hashes:
                pattern_hashes.update(h.decode() if isinstance(h, bytes) else h for h in hashes)

        if not pattern_hashes:
            return []

        patterns = []
        for h in pattern_hashes:
            key = f"{self.PATTERN_KEY_PREFIX}{h}"
            data = self._redis.hgetall(key)
            if data:
                # Decode bytes if needed
                decoded = {
                    (k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
                    for k, v in data.items()
                }
                p = ZeroDayPattern.from_dict(decoded)
                # Filter: skip patterns with high false positive rate
                if p.false_positive_count >= p.confirmation_count * 2 and p.confirmation_count > 0:
                    continue
                patterns.append(p)

        # Sort by confirmation count (proven patterns first)
        patterns.sort(key=lambda p: p.confirmation_count, reverse=True)
        return patterns[:max_patterns]

    def get_all_patterns(self, max_patterns: int = 100) -> List[ZeroDayPattern]:
        """Get all patterns (for DB sync/curation)."""
        cursor = 0
        patterns = []
        while True:
            cursor, keys = self._redis.scan(cursor, match=f"{self.PATTERN_KEY_PREFIX}*", count=50)
            for key in keys:
                data = self._redis.hgetall(key)
                if data:
                    decoded = {
                        (k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
                        for k, v in data.items()
                    }
                    patterns.append(ZeroDayPattern.from_dict(decoded))
            if cursor == 0:
                break
            if len(patterns) >= max_patterns:
                break
        return patterns

    def format_for_prompt(self, patterns: List[ZeroDayPattern]) -> str:
        """Format patterns as context for injection into agent system prompt."""
        if not patterns:
            return "No cross-target patterns available for this tech stack."

        lines = []
        for i, p in enumerate(patterns, 1):
            confidence = p.confirmation_count / max(p.confirmation_count + p.false_positive_count, 1)
            lines.append(
                f"{i}. [{p.severity.upper()}] {p.vuln_class} on {p.technology_match} "
                f"(confirmed {p.confirmation_count}x, {confidence:.0%} confidence)"
            )
            lines.append(f"   Detect: {p.detection_heuristic[:200]}")
            lines.append(f"   Test: {p.test_procedure[:200]}")
            if p.sample_payload:
                lines.append(f"   Payload: {p.sample_payload[:150]}")
            lines.append("")
        return "\n".join(lines)

    # ---- Generalization ----

    @staticmethod
    def generalize(
        vuln_class: str,
        technology: str,
        specific_url: str,
        specific_payload: str,
        detection_heuristic: str,
        test_procedure: str,
        severity: str = "medium",
        target_id: str = "",
    ) -> ZeroDayPattern:
        """Create a generalized pattern from a specific finding.

        Strips target-specific URLs and parameters, keeps the technology
        and vulnerability class so the pattern transfers to other targets.
        """
        # Generalize payload: replace target-specific values with placeholders
        gen_payload = specific_payload
        if specific_url:
            from urllib.parse import urlparse
            parsed = urlparse(specific_url)
            if parsed.hostname:
                gen_payload = gen_payload.replace(parsed.hostname, "{TARGET_HOST}")
            if parsed.path:
                gen_payload = gen_payload.replace(parsed.path, "{ENDPOINT_PATH}")

        return ZeroDayPattern(
            vuln_class=vuln_class,
            technology_match=technology,
            detection_heuristic=detection_heuristic,
            test_procedure=test_procedure,
            sample_payload=gen_payload,
            severity=severity,
            discovery_target_id=target_id,
        )

    # ---- Helpers ----

    @staticmethod
    def _extract_technologies(tech_match: str) -> List[str]:
        """Split technology_match into indexable terms."""
        # "django_rest_framework+postgres" → ["django_rest_framework", "postgres"]
        parts = []
        for sep in ["+", ",", " "]:
            if sep in tech_match:
                parts = [t.strip() for t in tech_match.split(sep) if t.strip()]
                break
        if not parts:
            parts = [tech_match.strip()]
        return parts
