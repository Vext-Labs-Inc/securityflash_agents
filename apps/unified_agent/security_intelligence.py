"""
Security Intelligence Network — The Global Brain.

Aggregates intelligence across ALL runs, ALL targets, ALL customers into a
unified knowledge graph. Every run makes every future run smarter.

This is the data moat. Competitors would need years of production data to replicate.

Intelligence types:
- Tech stack → vulnerability correlations ("Express.js + MongoDB = 73% NoSQLi risk")
- Defense signatures → bypass techniques ("Cloudflare WAF blocks X, try Y")
- Vulnerability patterns → where they manifest ("JWT timing side-channel in bcrypt compare")
- Tool effectiveness → per-target-type success rates
- Novel technique discoveries → auto-cataloged and shared

Privacy-preserving: shares patterns and techniques, never target-specific data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Intelligence data model
# ---------------------------------------------------------------------------

@dataclass
class TechFingerprint:
    """Anonymized technology stack fingerprint."""
    fingerprint_id: str = ""
    frameworks: List[str] = field(default_factory=list)       # ["express", "react", "mongodb"]
    languages: List[str] = field(default_factory=list)        # ["javascript", "python"]
    servers: List[str] = field(default_factory=list)          # ["nginx", "node"]
    waf: Optional[str] = None                                  # "cloudflare", "akamai", etc.
    cloud_provider: Optional[str] = None                       # "aws", "gcp", "azure"
    auth_mechanism: Optional[str] = None                       # "jwt", "session", "oauth"
    api_style: Optional[str] = None                            # "rest", "graphql", "grpc"

    def __post_init__(self):
        if not self.fingerprint_id:
            # Deterministic hash from tech stack — same stack = same fingerprint
            content = json.dumps({
                "f": sorted(self.frameworks),
                "l": sorted(self.languages),
                "s": sorted(self.servers),
                "w": self.waf,
                "c": self.cloud_provider,
                "a": self.auth_mechanism,
                "api": self.api_style,
            }, sort_keys=True)
            self.fingerprint_id = hashlib.sha256(content.encode()).hexdigest()[:16]

    def similarity(self, other: "TechFingerprint") -> float:
        """Jaccard similarity between two fingerprints."""
        a = set(self.frameworks + self.languages + self.servers)
        b = set(other.frameworks + other.languages + other.servers)
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        intersection = a & b
        union = a | b
        score = len(intersection) / len(union)

        # Bonus for matching WAF, cloud, auth
        if self.waf and self.waf == other.waf:
            score = min(score + 0.15, 1.0)
        if self.cloud_provider and self.cloud_provider == other.cloud_provider:
            score = min(score + 0.1, 1.0)
        if self.auth_mechanism and self.auth_mechanism == other.auth_mechanism:
            score = min(score + 0.1, 1.0)
        return score


@dataclass
class VulnCorrelation:
    """Statistical correlation: tech fingerprint → vulnerability probability."""
    fingerprint_id: str = ""
    vuln_type: str = ""
    occurrences: int = 0                    # Times this vuln found on this tech
    total_targets: int = 0                   # Total targets with this tech
    probability: float = 0.0                 # occurrences / total_targets
    common_endpoints: List[str] = field(default_factory=list)  # Anonymized patterns
    common_params: List[str] = field(default_factory=list)
    avg_severity: str = ""
    last_seen: float = 0.0

    @property
    def confidence(self) -> float:
        """Higher sample size = higher confidence."""
        if self.total_targets < 5:
            return 0.2
        elif self.total_targets < 20:
            return 0.5
        elif self.total_targets < 100:
            return 0.8
        return 0.95


@dataclass
class DefenseSignature:
    """Known defense pattern and effective bypasses."""
    signature_id: str = ""
    defense_type: str = ""                   # "waf", "rate_limiter", "input_filter", "csp"
    product: str = ""                        # "cloudflare", "akamai", "custom"
    detection_patterns: List[str] = field(default_factory=list)  # How to identify this defense
    blocks: List[str] = field(default_factory=list)  # What it blocks
    allows: List[str] = field(default_factory=list)  # What it allows through
    effective_bypasses: List[Dict[str, Any]] = field(default_factory=list)  # Proven bypasses
    ineffective_attempts: List[str] = field(default_factory=list)  # Things that DON'T work
    times_encountered: int = 0
    bypass_success_rate: float = 0.0
    last_updated: float = 0.0

    def __post_init__(self):
        if not self.signature_id:
            self.signature_id = f"def-{hashlib.sha256(f'{self.defense_type}:{self.product}'.encode()).hexdigest()[:12]}"


@dataclass
class NovelTechnique:
    """A newly discovered exploitation technique."""
    technique_id: str = ""
    name: str = ""                           # Auto-generated: "WebSocket Frame Header Injection"
    description: str = ""                    # What it does
    vuln_class: str = ""                     # Nearest known class, or "novel"
    discovery_context: str = ""              # How it was discovered
    affected_tech: List[str] = field(default_factory=list)  # Which tech stacks
    payload_template: str = ""               # Generalized payload
    success_rate: float = 0.0
    times_reproduced: int = 0
    first_discovered: float = 0.0
    discoverer_agent_id: str = ""
    advisory_md: str = ""                    # CVE-quality advisory text

    def __post_init__(self):
        if not self.technique_id:
            self.technique_id = f"novel-{uuid.uuid4().hex[:12]}"
        if not self.first_discovered:
            self.first_discovered = time.time()


@dataclass
class ToolEffectiveness:
    """Per-tool success rates by target type."""
    tool_id: str = ""
    fingerprint_id: str = ""
    total_executions: int = 0
    successful_findings: int = 0
    false_positives: int = 0
    avg_execution_time: float = 0.0
    success_rate: float = 0.0
    best_vuln_types: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Global Intelligence Graph
# ---------------------------------------------------------------------------

class SecurityIntelligenceNetwork:
    """
    The global brain — aggregates intelligence across all runs.

    Privacy model:
    - NEVER stores target URLs, customer names, or specific data
    - Only stores anonymized patterns: tech fingerprints, vuln correlations, bypass techniques
    - Fingerprints are computed from tech stack, not from target identity
    """

    def __init__(self, redis_client=None, db_session=None):
        self._redis = redis_client
        self._db = db_session

        # In-memory caches (populated from Redis/DB)
        self._fingerprints: Dict[str, TechFingerprint] = {}
        self._correlations: Dict[str, List[VulnCorrelation]] = {}  # fingerprint_id → correlations
        self._defenses: Dict[str, DefenseSignature] = {}
        self._novel_techniques: Dict[str, NovelTechnique] = {}
        self._tool_effectiveness: Dict[str, Dict[str, ToolEffectiveness]] = {}  # tool_id → fp_id → stats

    # -----------------------------------------------------------------------
    # Ingestion — called at run finalization
    # -----------------------------------------------------------------------

    def ingest_run_intelligence(
        self,
        tech_fingerprint: TechFingerprint,
        findings: List[Dict[str, Any]],
        defense_observations: List[Dict[str, Any]],
        tool_stats: Dict[str, Dict[str, Any]],
        novel_behaviors: List[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Ingest intelligence from a completed run.

        Called by the orchestrator at run finalization.
        All data is anonymized before storage.
        """
        ingested = {"correlations": 0, "defenses": 0, "techniques": 0, "tools": 0}

        # 1. Register/update tech fingerprint
        fp_id = tech_fingerprint.fingerprint_id
        self._fingerprints[fp_id] = tech_fingerprint
        self._redis_set("fp", fp_id, asdict(tech_fingerprint))

        # 2. Update vulnerability correlations
        vuln_counts: Counter = Counter()
        for finding in findings:
            if finding.get("validation_status") == "VALIDATED":
                vuln_type = finding.get("finding_type", "unknown")
                vuln_counts[vuln_type] += 1

        for vuln_type, count in vuln_counts.items():
            self._update_correlation(fp_id, vuln_type, count, findings)
            ingested["correlations"] += 1

        # Also update total_targets for fingerprints WITHOUT certain vulns
        # (important for probability calculation)
        self._increment_target_count(fp_id)

        # 3. Update defense signatures
        for obs in defense_observations:
            self._update_defense(obs)
            ingested["defenses"] += 1

        # 4. Update tool effectiveness
        for tool_id, stats in tool_stats.items():
            self._update_tool_effectiveness(tool_id, fp_id, stats)
            ingested["tools"] += 1

        # 5. Catalog novel techniques
        if novel_behaviors:
            for behavior in novel_behaviors:
                technique = self._catalog_novel_technique(behavior, tech_fingerprint)
                if technique:
                    ingested["techniques"] += 1

        logger.info(
            "SecurityIntelligence: ingested run — %d correlations, %d defenses, %d tools, %d novel",
            ingested["correlations"], ingested["defenses"], ingested["tools"], ingested["techniques"],
        )
        return ingested

    # -----------------------------------------------------------------------
    # Querying — called at run start and during runs
    # -----------------------------------------------------------------------

    def predict_vulnerabilities(
        self,
        tech_fingerprint: TechFingerprint,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Given a target's tech fingerprint, predict most likely vulnerability types.

        This is the "psychic" capability — know where vulns are before scanning.
        """
        predictions = []

        # Find similar fingerprints in the knowledge base
        similar_fps = self._find_similar_fingerprints(tech_fingerprint, min_similarity=0.3)

        # Aggregate correlations from similar fingerprints
        vuln_scores: Dict[str, Dict[str, Any]] = {}

        for fp_id, similarity in similar_fps:
            correlations = self._correlations.get(fp_id, [])
            for corr in correlations:
                key = corr.vuln_type
                if key not in vuln_scores:
                    vuln_scores[key] = {
                        "vuln_type": corr.vuln_type,
                        "weighted_probability": 0.0,
                        "total_weight": 0.0,
                        "sample_size": 0,
                        "common_endpoints": [],
                        "common_params": [],
                        "avg_severity": corr.avg_severity,
                    }

                # Weight by similarity and sample size confidence
                weight = similarity * corr.confidence
                vuln_scores[key]["weighted_probability"] += corr.probability * weight
                vuln_scores[key]["total_weight"] += weight
                vuln_scores[key]["sample_size"] += corr.total_targets
                vuln_scores[key]["common_endpoints"].extend(corr.common_endpoints[:3])
                vuln_scores[key]["common_params"].extend(corr.common_params[:3])

        # Normalize and sort
        for key, data in vuln_scores.items():
            if data["total_weight"] > 0:
                data["probability"] = data["weighted_probability"] / data["total_weight"]
            else:
                data["probability"] = 0.0
            # Deduplicate hints
            data["common_endpoints"] = list(dict.fromkeys(data["common_endpoints"]))[:5]
            data["common_params"] = list(dict.fromkeys(data["common_params"]))[:5]
            predictions.append(data)

        predictions.sort(key=lambda p: p["probability"], reverse=True)
        return predictions[:top_k]

    def get_defense_intel(self, defense_product: str) -> Optional[DefenseSignature]:
        """Get known bypasses for a specific defense product."""
        for sig in self._defenses.values():
            if sig.product.lower() == defense_product.lower():
                return sig
        return None

    def get_waf_bypasses(self, waf_name: str) -> List[Dict[str, Any]]:
        """Get effective bypass techniques for a specific WAF."""
        sig = self.get_defense_intel(waf_name)
        if not sig:
            return []
        return sig.effective_bypasses

    def get_tool_recommendations(
        self,
        tech_fingerprint: TechFingerprint,
        vuln_type: str,
    ) -> List[Dict[str, Any]]:
        """Recommend best tools for this target + vuln type combination."""
        fp_id = tech_fingerprint.fingerprint_id
        similar_fps = self._find_similar_fingerprints(tech_fingerprint, min_similarity=0.4)

        tool_scores: Dict[str, Dict[str, Any]] = {}
        for sim_fp_id, similarity in similar_fps:
            for tool_id, fp_stats in self._tool_effectiveness.items():
                stats = fp_stats.get(sim_fp_id)
                if not stats:
                    continue
                if vuln_type not in stats.best_vuln_types and stats.best_vuln_types:
                    continue

                if tool_id not in tool_scores:
                    tool_scores[tool_id] = {
                        "tool_id": tool_id,
                        "weighted_success_rate": 0.0,
                        "total_weight": 0.0,
                        "avg_time": 0.0,
                    }

                weight = similarity * min(stats.total_executions / 10, 1.0)
                tool_scores[tool_id]["weighted_success_rate"] += stats.success_rate * weight
                tool_scores[tool_id]["total_weight"] += weight
                tool_scores[tool_id]["avg_time"] += stats.avg_execution_time

        recommendations = []
        for tool_id, data in tool_scores.items():
            if data["total_weight"] > 0:
                data["success_rate"] = data["weighted_success_rate"] / data["total_weight"]
                recommendations.append(data)

        recommendations.sort(key=lambda r: r["success_rate"], reverse=True)
        return recommendations[:5]

    def get_novel_techniques(self, tech_stack: List[str] = None) -> List[NovelTechnique]:
        """Get discovered novel techniques, optionally filtered by tech stack."""
        techniques = list(self._novel_techniques.values())
        if tech_stack:
            tech_set = set(t.lower() for t in tech_stack)
            techniques = [
                t for t in techniques
                if set(a.lower() for a in t.affected_tech) & tech_set
            ]
        techniques.sort(key=lambda t: t.times_reproduced, reverse=True)
        return techniques

    # -----------------------------------------------------------------------
    # Format for agent consumption
    # -----------------------------------------------------------------------

    def format_predictions_for_prompt(
        self,
        tech_fingerprint: TechFingerprint,
        max_chars: int = 3000,
    ) -> str:
        """Format vulnerability predictions for injection into agent prompt."""
        predictions = self.predict_vulnerabilities(tech_fingerprint, top_k=10)
        if not predictions:
            return ""

        lines = ["=== PREDICTIVE INTELLIGENCE (based on similar targets) ==="]
        chars = len(lines[0])

        for pred in predictions:
            prob_pct = pred["probability"] * 100
            line = (
                f"\n- {pred['vuln_type']}: {prob_pct:.0f}% probability"
                f" (severity: {pred['avg_severity']}, sample: {pred['sample_size']} targets)"
            )
            if pred["common_endpoints"]:
                line += f"\n  Focus endpoints: {', '.join(pred['common_endpoints'][:3])}"
            if pred["common_params"]:
                line += f"\n  Focus params: {', '.join(pred['common_params'][:3])}"

            if chars + len(line) > max_chars:
                break
            lines.append(line)
            chars += len(line)

        return "\n".join(lines)

    def format_defense_intel_for_prompt(self, waf_name: str, max_chars: int = 1500) -> str:
        """Format defense intelligence for agent prompt."""
        sig = self.get_defense_intel(waf_name)
        if not sig:
            return ""

        lines = [f"=== DEFENSE INTEL: {sig.product.upper()} ({sig.defense_type}) ==="]
        lines.append(f"Encountered {sig.times_encountered} times, bypass rate: {sig.bypass_success_rate:.0%}")

        if sig.blocks:
            lines.append(f"BLOCKS: {', '.join(sig.blocks[:10])}")
        if sig.allows:
            lines.append(f"ALLOWS: {', '.join(sig.allows[:10])}")
        if sig.effective_bypasses:
            lines.append("PROVEN BYPASSES:")
            for bypass in sig.effective_bypasses[:5]:
                lines.append(f"  - {bypass.get('technique', 'unknown')}: {bypass.get('description', '')}")
        if sig.ineffective_attempts:
            lines.append(f"DON'T TRY: {', '.join(sig.ineffective_attempts[:5])}")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Pattern discovery — vulnerability class detection
    # -----------------------------------------------------------------------

    def discover_vulnerability_patterns(self, min_occurrences: int = 5) -> List[Dict[str, Any]]:
        """
        Analyze all correlations to discover new vulnerability patterns.

        This is how VEXT discovers NEW vulnerability classes:
        "Every Express.js app with MongoDB and JWT auth has a timing side-channel"
        """
        patterns = []

        # Group correlations by (vuln_type, tech_combination)
        vuln_tech_groups: Dict[str, List[VulnCorrelation]] = defaultdict(list)

        for fp_id, correlations in self._correlations.items():
            fp = self._fingerprints.get(fp_id)
            if not fp:
                continue

            for corr in correlations:
                if corr.occurrences >= min_occurrences and corr.probability > 0.5:
                    # High-probability correlation — potential pattern
                    tech_key = "+".join(sorted(fp.frameworks + fp.languages))
                    group_key = f"{corr.vuln_type}|{tech_key}"
                    vuln_tech_groups[group_key].append(corr)

        for group_key, group_corrs in vuln_tech_groups.items():
            if len(group_corrs) < 2:
                continue  # Need multiple observations

            vuln_type, tech_key = group_key.split("|", 1)
            total_occ = sum(c.occurrences for c in group_corrs)
            total_targets = sum(c.total_targets for c in group_corrs)
            avg_prob = total_occ / max(total_targets, 1)

            if avg_prob > 0.6:  # High correlation
                patterns.append({
                    "pattern_id": f"pat-{hashlib.sha256(group_key.encode()).hexdigest()[:12]}",
                    "vuln_type": vuln_type,
                    "tech_stack": tech_key.split("+"),
                    "probability": avg_prob,
                    "total_occurrences": total_occ,
                    "total_targets": total_targets,
                    "strength": "STRONG" if avg_prob > 0.8 else "MODERATE",
                    "description": (
                        f"{vuln_type.upper()} found in {avg_prob:.0%} of targets "
                        f"with tech stack: {tech_key.replace('+', ' + ')}"
                    ),
                })

        patterns.sort(key=lambda p: p["probability"], reverse=True)
        return patterns

    # -----------------------------------------------------------------------
    # Cross-run federated intelligence sharing
    # -----------------------------------------------------------------------

    def share_bypass_globally(
        self,
        defense_product: str,
        bypass_technique: str,
        bypass_description: str,
        confidence: float = 0.8,
    ) -> None:
        """
        Share a successful bypass with ALL active runs.

        When Agent on Target-A bypasses Cloudflare with technique X,
        Agent on Target-B (also behind Cloudflare) gets it instantly.
        """
        if not self._redis:
            return

        payload = json.dumps({
            "defense": defense_product,
            "technique": bypass_technique,
            "description": bypass_description,
            "confidence": confidence,
            "timestamp": time.time(),
        })

        # Publish to global bypass stream
        try:
            self._redis.xadd(
                "global:bypass_feed",
                {"data": payload},
                maxlen=10000,
            )
            logger.info("SecurityIntelligence: shared bypass globally — %s → %s", defense_product, bypass_technique)
        except Exception as exc:
            logger.warning("SecurityIntelligence: global share failed: %s", exc)

    def consume_global_bypasses(self, defense_product: str, since_ms: int = 0) -> List[Dict[str, Any]]:
        """
        Consume global bypass feed for a specific defense product.

        Called by agents during runs to get real-time cross-run intelligence.
        """
        if not self._redis:
            return []

        try:
            start = str(since_ms) if since_ms else "0"
            entries = self._redis.xrange("global:bypass_feed", min=start, count=50)
            bypasses = []
            for entry_id, entry_data in entries:
                data = json.loads(entry_data.get(b"data", entry_data.get("data", "{}")))
                if data.get("defense", "").lower() == defense_product.lower():
                    bypasses.append(data)
            return bypasses
        except Exception as exc:
            logger.warning("SecurityIntelligence: consume failed: %s", exc)
            return []

    # -----------------------------------------------------------------------
    # Export for API
    # -----------------------------------------------------------------------

    def get_intelligence_summary(self) -> Dict[str, Any]:
        """Full intelligence summary for API consumption."""
        return {
            "total_fingerprints": len(self._fingerprints),
            "total_correlations": sum(len(v) for v in self._correlations.values()),
            "total_defenses": len(self._defenses),
            "total_novel_techniques": len(self._novel_techniques),
            "top_vuln_patterns": self.discover_vulnerability_patterns()[:10],
            "defense_catalog": [
                {
                    "product": sig.product,
                    "type": sig.defense_type,
                    "encounters": sig.times_encountered,
                    "bypass_rate": sig.bypass_success_rate,
                    "known_bypasses": len(sig.effective_bypasses),
                }
                for sig in self._defenses.values()
            ],
            "novel_techniques": [
                {
                    "name": t.name,
                    "vuln_class": t.vuln_class,
                    "reproduced": t.times_reproduced,
                    "affected_tech": t.affected_tech,
                }
                for t in sorted(
                    self._novel_techniques.values(),
                    key=lambda x: x.times_reproduced,
                    reverse=True,
                )[:10]
            ],
        }

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _update_correlation(
        self,
        fp_id: str,
        vuln_type: str,
        count: int,
        findings: List[Dict[str, Any]],
    ) -> None:
        """Update or create a vulnerability correlation."""
        corrs = self._correlations.setdefault(fp_id, [])

        existing = None
        for c in corrs:
            if c.vuln_type == vuln_type:
                existing = c
                break

        if existing:
            existing.occurrences += count
            existing.last_seen = time.time()
            existing.probability = existing.occurrences / max(existing.total_targets, 1)
        else:
            # Extract anonymized endpoint patterns
            endpoints = []
            params = []
            for f in findings:
                if f.get("finding_type") == vuln_type:
                    target = f.get("affected_target", "")
                    # Anonymize: keep path pattern, remove domain
                    path = target.split("://", 1)[-1].split("/", 1)[-1] if "://" in target else target
                    if path:
                        endpoints.append("/" + path.split("?")[0])
                    # Extract param names
                    if "?" in target:
                        for param in target.split("?")[1].split("&"):
                            param_name = param.split("=")[0]
                            if param_name:
                                params.append(param_name)

            corr = VulnCorrelation(
                fingerprint_id=fp_id,
                vuln_type=vuln_type,
                occurrences=count,
                total_targets=1,
                probability=float(count > 0),
                common_endpoints=list(dict.fromkeys(endpoints))[:10],
                common_params=list(dict.fromkeys(params))[:10],
                avg_severity=self._most_common_severity(findings, vuln_type),
                last_seen=time.time(),
            )
            corrs.append(corr)

        self._redis_set("corr", f"{fp_id}:{vuln_type}", asdict(existing or corr))

    def _increment_target_count(self, fp_id: str) -> None:
        """Increment total_targets for all correlations of this fingerprint."""
        for corr in self._correlations.get(fp_id, []):
            corr.total_targets += 1
            corr.probability = corr.occurrences / max(corr.total_targets, 1)

    def _update_defense(self, observation: Dict[str, Any]) -> None:
        """Update defense signature from observation."""
        product = observation.get("product", "unknown")
        defense_type = observation.get("defense_type", "waf")
        sig_key = f"{defense_type}:{product}"

        if sig_key not in self._defenses:
            self._defenses[sig_key] = DefenseSignature(
                defense_type=defense_type,
                product=product,
            )

        sig = self._defenses[sig_key]
        sig.times_encountered += 1
        sig.last_updated = time.time()

        # Update blocks/allows
        if observation.get("blocked_payload"):
            payload = observation["blocked_payload"]
            if payload not in sig.blocks:
                sig.blocks.append(payload)
                if len(sig.blocks) > 100:
                    sig.blocks = sig.blocks[-100:]

        if observation.get("allowed_payload"):
            payload = observation["allowed_payload"]
            if payload not in sig.allows:
                sig.allows.append(payload)
                if len(sig.allows) > 100:
                    sig.allows = sig.allows[-100:]

        # Update bypasses
        if observation.get("bypass_technique"):
            bypass = {
                "technique": observation["bypass_technique"],
                "description": observation.get("bypass_description", ""),
                "confidence": observation.get("confidence", 0.7),
                "timestamp": time.time(),
            }
            sig.effective_bypasses.append(bypass)
            if len(sig.effective_bypasses) > 50:
                sig.effective_bypasses = sig.effective_bypasses[-50:]

        # Update bypass success rate
        total_attempts = len(sig.blocks) + len(sig.allows)
        if total_attempts > 0:
            sig.bypass_success_rate = len(sig.allows) / total_attempts

        self._redis_set("def", sig_key, asdict(sig))

    def _update_tool_effectiveness(
        self,
        tool_id: str,
        fp_id: str,
        stats: Dict[str, Any],
    ) -> None:
        """Update tool effectiveness stats."""
        tool_stats = self._tool_effectiveness.setdefault(tool_id, {})

        if fp_id not in tool_stats:
            tool_stats[fp_id] = ToolEffectiveness(tool_id=tool_id, fingerprint_id=fp_id)

        te = tool_stats[fp_id]
        te.total_executions += stats.get("executions", 0)
        te.successful_findings += stats.get("findings", 0)
        te.false_positives += stats.get("false_positives", 0)
        if te.total_executions > 0:
            te.success_rate = te.successful_findings / te.total_executions
        te.avg_execution_time = stats.get("avg_time", te.avg_execution_time)
        te.best_vuln_types = stats.get("vuln_types", te.best_vuln_types)

    def _catalog_novel_technique(
        self,
        behavior: Dict[str, Any],
        tech_fp: TechFingerprint,
    ) -> Optional[NovelTechnique]:
        """Catalog a novel exploitation technique."""
        # Only catalog if it's genuinely novel (not a known vuln type)
        known_types = {
            "sqli", "xss", "ssrf", "idor", "rce", "auth_bypass",
            "path_traversal", "csrf", "xxe", "ssti", "command_injection",
        }
        vuln_class = behavior.get("vuln_class", "novel")
        if vuln_class in known_types:
            return None

        technique = NovelTechnique(
            name=behavior.get("name", "Unnamed Technique"),
            description=behavior.get("description", ""),
            vuln_class=vuln_class,
            discovery_context=behavior.get("context", ""),
            affected_tech=tech_fp.frameworks + tech_fp.languages,
            payload_template=behavior.get("payload", ""),
            success_rate=behavior.get("success_rate", 0.0),
            times_reproduced=1,
            discoverer_agent_id=behavior.get("agent_id", ""),
        )

        # Check for duplicate by similarity
        for existing in self._novel_techniques.values():
            if (
                existing.vuln_class == technique.vuln_class
                and set(existing.affected_tech) & set(technique.affected_tech)
                and existing.payload_template == technique.payload_template
            ):
                existing.times_reproduced += 1
                return None  # Duplicate — just increment counter

        self._novel_techniques[technique.technique_id] = technique
        self._redis_set("novel", technique.technique_id, asdict(technique))

        logger.info(
            "SecurityIntelligence: cataloged novel technique — %s (%s)",
            technique.name, technique.vuln_class,
        )
        return technique

    def _find_similar_fingerprints(
        self,
        target_fp: TechFingerprint,
        min_similarity: float = 0.3,
    ) -> List[Tuple[str, float]]:
        """Find fingerprints similar to the target."""
        similar = []
        for fp_id, fp in self._fingerprints.items():
            sim = target_fp.similarity(fp)
            if sim >= min_similarity:
                similar.append((fp_id, sim))
        similar.sort(key=lambda x: x[1], reverse=True)
        return similar[:20]

    def _most_common_severity(self, findings: List[Dict[str, Any]], vuln_type: str) -> str:
        """Get the most common severity for a vuln type in findings."""
        severities = [
            f.get("severity", "MEDIUM")
            for f in findings
            if f.get("finding_type") == vuln_type
        ]
        if not severities:
            return "MEDIUM"
        return Counter(severities).most_common(1)[0][0]

    def _redis_set(self, prefix: str, key: str, data: Dict[str, Any]) -> None:
        """Store data in Redis."""
        if not self._redis:
            return
        try:
            self._redis.set(
                f"intel:{prefix}:{key}",
                json.dumps(data, default=str),
                ex=86400 * 90,  # 90-day TTL
            )
        except Exception as exc:
            logger.warning("SecurityIntelligence: Redis set failed: %s", exc)
