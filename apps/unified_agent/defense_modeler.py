"""
Defense Modeler — Adversarial Game Theory for Security Testing.

Models the engagement as a game between attacker and defender.
Builds a probabilistic model of the target's defenses in real-time,
predicts what will be blocked, and pre-optimizes payloads before sending.

Implements:
- Defense fingerprinting (WAF product identification)
- Response pattern analysis (what gets blocked vs allowed)
- Adversarial strategy planning (multi-move reasoning)
- Decoy traffic generation (distraction while real exploitation happens)
- Rate limit modeling (optimal request timing)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defense model data structures
# ---------------------------------------------------------------------------

@dataclass
class DefenseObservation:
    """A single observed interaction with a defense system."""
    timestamp: float = 0.0
    request_type: str = ""        # "cli_tool", "browser"
    payload_category: str = ""     # "sqli", "xss", "path_traversal"
    payload_fragment: str = ""     # Key part of the payload (anonymized)
    http_status: int = 0
    blocked: bool = False
    block_signature: str = ""      # WAF error page content hash
    response_time_ms: float = 0.0
    endpoint: str = ""


@dataclass
class WAFFingerprint:
    """Identified WAF product and capabilities."""
    product: str = "unknown"              # "cloudflare", "akamai", "aws_waf", "modsecurity"
    confidence: float = 0.0
    detection_method: str = ""             # How we identified it
    version_hint: str = ""
    known_bypass_categories: List[str] = field(default_factory=list)


@dataclass
class RateLimitModel:
    """Model of the target's rate limiting behavior."""
    requests_per_window: int = 0
    window_seconds: float = 60.0
    current_count: int = 0
    window_start: float = 0.0
    last_429_at: float = 0.0
    cooldown_seconds: float = 0.0          # How long after 429 until requests work again
    per_endpoint: bool = False              # Rate limit per endpoint or global?
    per_ip: bool = True
    burst_tolerance: int = 0               # Extra requests allowed in burst


@dataclass
class DefenseModel:
    """Complete model of a target's defense posture."""
    target_domain: str = ""
    waf: WAFFingerprint = field(default_factory=WAFFingerprint)
    rate_limit: RateLimitModel = field(default_factory=RateLimitModel)

    # Pattern analysis
    blocked_patterns: Dict[str, int] = field(default_factory=dict)      # pattern → block count
    allowed_patterns: Dict[str, int] = field(default_factory=dict)      # pattern → allow count
    blocked_status_codes: Counter = field(default_factory=Counter)       # status_code → count
    response_time_baseline_ms: float = 0.0
    response_time_std_ms: float = 0.0

    # Behavioral analysis
    adaptive_blocking: bool = False          # Does WAF adapt to our probes?
    session_aware: bool = False              # Does blocking persist across sessions?
    ip_reputation: bool = False              # Are we being reputation-blocked?
    geo_blocking: bool = False

    # Defense characteristics
    blocks_by_category: Dict[str, float] = field(default_factory=dict)  # vuln_type → block rate
    input_sanitization: Dict[str, str] = field(default_factory=dict)    # param → sanitization type
    csp_policy: str = ""
    cors_policy: str = ""
    security_headers: Dict[str, str] = field(default_factory=dict)

    # Statistics
    total_observations: int = 0
    total_blocks: int = 0
    total_allows: int = 0
    last_updated: float = 0.0


# ---------------------------------------------------------------------------
# WAF fingerprinting signatures
# ---------------------------------------------------------------------------

WAF_SIGNATURES: Dict[str, Dict[str, Any]] = {
    "cloudflare": {
        "headers": ["cf-ray", "cf-cache-status", "__cfduid"],
        "error_patterns": ["Attention Required", "Cloudflare", "Ray ID", "cf-browser-verification"],
        "status_codes": [403, 503],
    },
    "akamai": {
        "headers": ["x-akamai-transformed", "akamai-grn"],
        "error_patterns": ["Access Denied", "Reference&#32;&#35;"],
        "status_codes": [403],
    },
    "aws_waf": {
        "headers": ["x-amzn-requestid"],
        "error_patterns": ["Request blocked", "AWS WAF"],
        "status_codes": [403],
    },
    "modsecurity": {
        "headers": ["modsecurity"],
        "error_patterns": ["ModSecurity", "Not Acceptable", "OWASP"],
        "status_codes": [403, 406],
    },
    "imperva": {
        "headers": ["x-iinfo", "x-cdn"],
        "error_patterns": ["Incapsula incident", "Imperva"],
        "status_codes": [403],
    },
    "f5_big_ip": {
        "headers": ["x-wa-info", "bigipserver"],
        "error_patterns": ["The requested URL was rejected", "F5"],
        "status_codes": [403],
    },
    "sucuri": {
        "headers": ["x-sucuri-id", "x-sucuri-cache"],
        "error_patterns": ["Sucuri WebSite Firewall", "Access Denied - Sucuri"],
        "status_codes": [403],
    },
}

# What each WAF is known to be weak against
WAF_KNOWN_WEAKNESSES: Dict[str, List[str]] = {
    "cloudflare": ["unicode_normalization", "chunked_encoding", "multipart_boundary", "double_encoding"],
    "akamai": ["case_mutation", "comment_injection", "whitespace_substitution"],
    "aws_waf": ["json_body_bypass", "unicode_escape", "request_splitting"],
    "modsecurity": ["paranoia_level_gaps", "body_processor_bypass", "multipart"],
    "imperva": ["header_injection", "encoding_chains", "protocol_level"],
    "f5_big_ip": ["chunk_size_variation", "content_type_mismatch"],
}


# ---------------------------------------------------------------------------
# Defense Modeler
# ---------------------------------------------------------------------------

class DefenseModeler:
    """
    Builds and queries a probabilistic model of the target's defenses.

    Agents feed observations → model learns defense patterns → agents
    query model before crafting payloads → reduced blocked requests.
    """

    def __init__(self, redis_client=None, run_id: str = ""):
        self._redis = redis_client
        self._run_id = run_id
        self._models: Dict[str, DefenseModel] = {}  # domain → model
        self._observations: List[DefenseObservation] = []

    # -----------------------------------------------------------------------
    # Observation ingestion
    # -----------------------------------------------------------------------

    def observe(
        self,
        endpoint: str,
        payload_category: str,
        payload_fragment: str,
        http_status: int,
        blocked: bool,
        response_body_preview: str = "",
        response_headers: Dict[str, str] = None,
        response_time_ms: float = 0.0,
    ) -> None:
        """Record an observation from an agent's action."""
        domain = self._extract_domain(endpoint)
        model = self._get_or_create_model(domain)

        obs = DefenseObservation(
            timestamp=time.time(),
            payload_category=payload_category,
            payload_fragment=self._extract_key_pattern(payload_fragment),
            http_status=http_status,
            blocked=blocked,
            block_signature=hashlib.sha256(response_body_preview[:500].encode()).hexdigest()[:12] if blocked else "",
            response_time_ms=response_time_ms,
            endpoint=endpoint,
        )
        self._observations.append(obs)

        # Update model
        model.total_observations += 1
        model.last_updated = time.time()

        if blocked:
            model.total_blocks += 1
            model.blocked_patterns[obs.payload_fragment] = model.blocked_patterns.get(obs.payload_fragment, 0) + 1
            model.blocked_status_codes[http_status] += 1

            # Update category block rate
            cat_blocks = model.blocks_by_category.get(payload_category, 0.0)
            total_cat = sum(1 for o in self._observations if o.payload_category == payload_category)
            blocked_cat = sum(1 for o in self._observations if o.payload_category == payload_category and o.blocked)
            if total_cat > 0:
                model.blocks_by_category[payload_category] = blocked_cat / total_cat
        else:
            model.total_allows += 1
            model.allowed_patterns[obs.payload_fragment] = model.allowed_patterns.get(obs.payload_fragment, 0) + 1

        # Rate limit detection
        if http_status == 429:
            self._update_rate_limit(model, obs)

        # WAF fingerprinting
        if response_headers and model.waf.product == "unknown":
            self._fingerprint_waf(model, response_headers, response_body_preview, http_status)

        # Response time tracking
        if response_time_ms > 0:
            self._update_response_time(model, response_time_ms)

        # Detect adaptive blocking
        if model.total_blocks > 10:
            recent_block_rate = sum(
                1 for o in self._observations[-20:]
                if o.blocked
            ) / min(20, len(self._observations))
            if recent_block_rate > 0.8 and model.total_blocks / max(model.total_observations, 1) < 0.5:
                model.adaptive_blocking = True

        # Publish to Redis for other agents
        self._publish_observation(domain, obs)

    # -----------------------------------------------------------------------
    # Querying — will this payload get blocked?
    # -----------------------------------------------------------------------

    def predict_block(
        self,
        domain: str,
        payload_category: str,
        payload: str,
    ) -> Dict[str, Any]:
        """
        Predict whether a payload will be blocked.

        Returns probability of block + recommended alternatives.
        """
        model = self._models.get(domain)
        if not model or model.total_observations < 5:
            return {"block_probability": 0.5, "confidence": 0.1, "recommendation": "insufficient data"}

        # Category-level block rate
        cat_block_rate = model.blocks_by_category.get(payload_category, 0.0)

        # Pattern-level analysis
        key_pattern = self._extract_key_pattern(payload)
        pattern_blocks = model.blocked_patterns.get(key_pattern, 0)
        pattern_allows = model.allowed_patterns.get(key_pattern, 0)

        if pattern_blocks + pattern_allows > 0:
            pattern_block_rate = pattern_blocks / (pattern_blocks + pattern_allows)
        else:
            pattern_block_rate = cat_block_rate

        # Combined prediction
        if pattern_blocks + pattern_allows >= 3:
            # Enough pattern-specific data — weight heavily
            block_prob = 0.7 * pattern_block_rate + 0.3 * cat_block_rate
            confidence = 0.8
        else:
            # Fall back to category-level
            block_prob = 0.3 * pattern_block_rate + 0.7 * cat_block_rate
            confidence = 0.5

        # Adaptive blocking adjustment
        if model.adaptive_blocking:
            block_prob = min(block_prob + 0.2, 1.0)

        # WAF-specific adjustments
        recommendation = self._get_bypass_recommendation(model, payload_category, payload)

        return {
            "block_probability": round(block_prob, 3),
            "confidence": round(confidence, 3),
            "waf_product": model.waf.product,
            "category_block_rate": round(cat_block_rate, 3),
            "pattern_block_rate": round(pattern_block_rate, 3),
            "adaptive_blocking": model.adaptive_blocking,
            "recommendation": recommendation,
        }

    def get_optimal_timing(self, domain: str) -> Dict[str, Any]:
        """Get optimal request timing to avoid rate limiting."""
        model = self._models.get(domain)
        if not model:
            return {"delay_ms": 0, "reason": "no model"}

        rl = model.rate_limit
        if rl.requests_per_window == 0:
            return {"delay_ms": 0, "reason": "no rate limit detected"}

        # Calculate safe request interval
        if rl.window_seconds > 0 and rl.requests_per_window > 0:
            safe_interval_ms = (rl.window_seconds / rl.requests_per_window) * 1000 * 1.1  # 10% margin
        else:
            safe_interval_ms = 100

        # If we recently got 429'd, add cooldown
        if rl.last_429_at > 0:
            time_since_429 = time.time() - rl.last_429_at
            if time_since_429 < rl.cooldown_seconds:
                remaining_cooldown = (rl.cooldown_seconds - time_since_429) * 1000
                return {
                    "delay_ms": remaining_cooldown,
                    "reason": f"cooling down — {remaining_cooldown:.0f}ms remaining",
                }

        return {
            "delay_ms": safe_interval_ms,
            "requests_per_window": rl.requests_per_window,
            "window_seconds": rl.window_seconds,
            "reason": "rate limit modeled",
        }

    def suggest_strategy(self, domain: str) -> Dict[str, Any]:
        """
        Suggest overall attack strategy based on defense model.

        This is the adversarial game theory — multi-move reasoning.
        """
        model = self._models.get(domain)
        if not model or model.total_observations < 10:
            return {"strategy": "explore", "reason": "insufficient data, continue probing"}

        overall_block_rate = model.total_blocks / max(model.total_observations, 1)

        # Strategy selection based on defense posture
        if overall_block_rate > 0.8:
            # Heavily defended — need evasion
            weakest_category = min(
                model.blocks_by_category.items(),
                key=lambda x: x[1],
                default=("browser", 0.0),
            )
            return {
                "strategy": "evasion",
                "primary_vector": weakest_category[0],
                "block_rate": overall_block_rate,
                "tactics": [
                    f"Focus on {weakest_category[0]} (lowest block rate: {weakest_category[1]:.0%})",
                    "Use browser-based testing to avoid WAF on API calls",
                    "Try encoding mutations on blocked payload categories",
                    "Send decoy requests to mask real exploitation attempts",
                ],
                "avoid": [
                    cat for cat, rate in model.blocks_by_category.items()
                    if rate > 0.9
                ],
            }

        elif overall_block_rate > 0.4:
            # Moderate defense — mixed approach
            return {
                "strategy": "mixed",
                "block_rate": overall_block_rate,
                "tactics": [
                    "Alternate between blocked and unblocked payload categories",
                    "Use time-based techniques where direct payloads are blocked",
                    "Chain unblocked operations (info disclosure → targeted exploit)",
                ],
                "safe_categories": [
                    cat for cat, rate in model.blocks_by_category.items()
                    if rate < 0.3
                ],
                "blocked_categories": [
                    cat for cat, rate in model.blocks_by_category.items()
                    if rate > 0.7
                ],
            }

        else:
            # Lightly defended — aggressive testing
            return {
                "strategy": "aggressive",
                "block_rate": overall_block_rate,
                "tactics": [
                    "Standard payloads work — no evasion needed",
                    "Run full tool chains without modification",
                    "Prioritize breadth over stealth",
                ],
            }

    def generate_decoy_plan(self, domain: str, real_target: str) -> List[Dict[str, Any]]:
        """
        Generate decoy traffic plan to distract defensive systems.

        Strategy: send benign-looking requests to multiple endpoints
        while real exploitation targets a specific endpoint.
        """
        model = self._models.get(domain)
        if not model or not model.adaptive_blocking:
            return []  # Decoys only useful against adaptive defenses

        # Find endpoints that don't trigger blocks
        safe_endpoints = set()
        for obs in self._observations:
            if not obs.blocked and obs.endpoint:
                safe_endpoints.add(obs.endpoint)

        decoys = []
        for endpoint in list(safe_endpoints)[:5]:
            if endpoint == real_target:
                continue
            decoys.append({
                "type": "decoy",
                "endpoint": endpoint,
                "method": "GET",
                "purpose": "Generate benign traffic to dilute anomaly detection",
                "timing": "before",  # Send decoys BEFORE real payload
            })

        return decoys

    # -----------------------------------------------------------------------
    # Format for agent consumption
    # -----------------------------------------------------------------------

    def format_for_prompt(self, domain: str, max_chars: int = 2000) -> str:
        """Format defense model for injection into agent LLM prompt."""
        model = self._models.get(domain)
        if not model or model.total_observations < 3:
            return ""

        overall_block_rate = model.total_blocks / max(model.total_observations, 1)

        lines = [f"=== DEFENSE MODEL: {domain} (from {model.total_observations} observations) ==="]

        # WAF info
        if model.waf.product != "unknown":
            lines.append(f"WAF: {model.waf.product} (confidence: {model.waf.confidence:.0%})")
            if model.waf.known_bypass_categories:
                lines.append(f"Known weaknesses: {', '.join(model.waf.known_bypass_categories)}")

        # Block rate summary
        lines.append(f"Overall block rate: {overall_block_rate:.0%}")
        if model.adaptive_blocking:
            lines.append("WARNING: Adaptive blocking detected — defenses are learning from our probes")

        # Per-category rates
        if model.blocks_by_category:
            lines.append("Block rates by category:")
            for cat, rate in sorted(model.blocks_by_category.items(), key=lambda x: x[1]):
                indicator = "SAFE" if rate < 0.3 else "RISKY" if rate < 0.7 else "BLOCKED"
                lines.append(f"  {cat}: {rate:.0%} [{indicator}]")

        # Proven patterns
        if model.allowed_patterns:
            top_allowed = sorted(model.allowed_patterns.items(), key=lambda x: x[1], reverse=True)[:5]
            lines.append("Patterns that PASS:")
            for pattern, count in top_allowed:
                lines.append(f"  + {pattern} (passed {count}x)")

        if model.blocked_patterns:
            top_blocked = sorted(model.blocked_patterns.items(), key=lambda x: x[1], reverse=True)[:5]
            lines.append("Patterns BLOCKED:")
            for pattern, count in top_blocked:
                lines.append(f"  x {pattern} (blocked {count}x)")

        # Rate limit
        rl = model.rate_limit
        if rl.requests_per_window > 0:
            lines.append(f"Rate limit: {rl.requests_per_window} req / {rl.window_seconds}s window")

        # Strategy
        strategy = self.suggest_strategy(domain)
        lines.append(f"RECOMMENDED STRATEGY: {strategy['strategy'].upper()}")
        for tactic in strategy.get("tactics", [])[:3]:
            lines.append(f"  → {tactic}")

        result = "\n".join(lines)
        return result[:max_chars]

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _get_or_create_model(self, domain: str) -> DefenseModel:
        if domain not in self._models:
            self._models[domain] = DefenseModel(target_domain=domain)
        return self._models[domain]

    def _extract_domain(self, endpoint: str) -> str:
        endpoint = endpoint.split("://", 1)[-1]
        return endpoint.split("/", 1)[0].split(":")[0].lower()

    def _extract_key_pattern(self, payload: str) -> str:
        """Extract the key pattern from a payload for matching."""
        if not payload:
            return "empty"
        # Reduce to structural pattern
        pattern = payload[:50]
        pattern = re.sub(r'[a-zA-Z0-9]{10,}', 'DATA', pattern)
        pattern = re.sub(r'\d+', 'N', pattern)
        return pattern

    def _fingerprint_waf(
        self,
        model: DefenseModel,
        headers: Dict[str, str],
        body: str,
        status: int,
    ) -> None:
        """Identify WAF product from response characteristics."""
        header_keys = {k.lower() for k in headers.keys()}
        body_lower = body.lower() if body else ""

        best_match = None
        best_score = 0.0

        for product, signatures in WAF_SIGNATURES.items():
            score = 0.0
            checks = 0

            # Header matching
            for header in signatures.get("headers", []):
                checks += 1
                if header.lower() in header_keys:
                    score += 1

            # Error page matching
            for pattern in signatures.get("error_patterns", []):
                checks += 1
                if pattern.lower() in body_lower:
                    score += 1

            # Status code matching
            if status in signatures.get("status_codes", []):
                score += 0.5
                checks += 1

            if checks > 0:
                normalized = score / checks
                if normalized > best_score:
                    best_score = normalized
                    best_match = product

        if best_match and best_score > 0.3:
            model.waf = WAFFingerprint(
                product=best_match,
                confidence=best_score,
                detection_method="header+body+status",
                known_bypass_categories=WAF_KNOWN_WEAKNESSES.get(best_match, []),
            )
            logger.info("DefenseModeler: identified WAF — %s (confidence: %.0f%%)", best_match, best_score * 100)

    def _update_rate_limit(self, model: DefenseModel, obs: DefenseObservation) -> None:
        """Update rate limit model from 429 observation."""
        rl = model.rate_limit
        rl.last_429_at = obs.timestamp

        # Count requests in recent window
        window_obs = [
            o for o in self._observations
            if o.timestamp > obs.timestamp - 60  # Last 60s
        ]
        rl.requests_per_window = len(window_obs)
        rl.window_seconds = 60.0

        # Estimate cooldown from time between 429 and next successful request
        if rl.cooldown_seconds == 0:
            rl.cooldown_seconds = 10.0  # Default 10s cooldown

    def _update_response_time(self, model: DefenseModel, response_time_ms: float) -> None:
        """Update response time baseline."""
        n = model.total_observations
        if n <= 1:
            model.response_time_baseline_ms = response_time_ms
            model.response_time_std_ms = 0.0
        else:
            # Running mean and std
            old_mean = model.response_time_baseline_ms
            model.response_time_baseline_ms += (response_time_ms - old_mean) / n
            model.response_time_std_ms += (response_time_ms - old_mean) * (response_time_ms - model.response_time_baseline_ms)
            if n > 2:
                model.response_time_std_ms = (model.response_time_std_ms / (n - 1)) ** 0.5

    def _get_bypass_recommendation(
        self,
        model: DefenseModel,
        payload_category: str,
        payload: str,
    ) -> str:
        """Get specific bypass recommendation based on defense model."""
        if model.waf.product != "unknown":
            weaknesses = model.waf.known_bypass_categories
            if weaknesses:
                return f"Try {weaknesses[0]} bypass against {model.waf.product}"

        # Generic recommendations based on block patterns
        cat_rate = model.blocks_by_category.get(payload_category, 0)
        if cat_rate > 0.8:
            return f"Category {payload_category} is heavily blocked ({cat_rate:.0%}). Switch to browser-based testing or try encoding mutations."
        elif cat_rate > 0.4:
            return f"Category {payload_category} is partially blocked ({cat_rate:.0%}). Try alternative payload structures."
        else:
            return "Low block rate — standard payloads should work"

    def _publish_observation(self, domain: str, obs: DefenseObservation) -> None:
        """Publish observation to Redis for other agents."""
        if not self._redis:
            return
        try:
            self._redis.xadd(
                f"defense:{self._run_id}:{domain}",
                {"data": json.dumps({
                    "category": obs.payload_category,
                    "pattern": obs.payload_fragment,
                    "blocked": obs.blocked,
                    "status": obs.http_status,
                    "time_ms": obs.response_time_ms,
                })},
                maxlen=5000,
            )
        except Exception:
            pass
