"""
Predictive Targeting Engine — Real statistical models for vulnerability prediction.

Not a dictionary lookup. This is a Bayesian inference engine that learns from
every run VEXT has ever done to predict vulnerability distribution on new targets.

The math:
    P(vuln_type | tech_stack) = P(tech_stack | vuln_type) * P(vuln_type) / P(tech_stack)

We maintain:
- Prior P(vuln_type): base rates from all historical findings
- Likelihood P(tech_stack | vuln_type): conditional probabilities from co-occurrence
- Evidence P(tech_stack): normalization constant
- Posterior: what we actually predict

Additionally:
- Feature interaction model: "express + mongodb" is not just additive — it's multiplicative
  because MongoDB's query syntax creates NoSQLi opportunities that don't exist with SQL
- Temporal decay: older observations count less (defenses improve, frameworks patch)
- Confidence intervals: we don't just predict "73% probability" — we say "73% ± 12%"
- Calibration: we track predicted vs actual to correct systematic biases

This replaces the naive TechFingerprint.similarity() from security_intelligence.py
with a proper probabilistic model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

@dataclass
class TargetFeatures:
    """
    Engineered feature vector for a target.

    Not just raw tech stack — computed features that capture
    security-relevant properties of the technology combination.
    """
    # Raw features
    frameworks: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    servers: List[str] = field(default_factory=list)
    waf: Optional[str] = None
    cloud_provider: Optional[str] = None
    auth_mechanism: Optional[str] = None
    api_style: Optional[str] = None
    has_spa: bool = False
    has_api: bool = False
    has_graphql: bool = False
    endpoint_count: int = 0
    param_count: int = 0
    auth_endpoints_count: int = 0

    # Computed security features
    uses_orm: bool = False              # ORM → less likely SQLi
    uses_template_engine: bool = False  # Template engine → SSTI possible
    uses_xml_parser: bool = False       # XML → XXE possible
    uses_file_upload: bool = False      # File upload → upload vulns
    uses_jwt: bool = False              # JWT → JWT bypass possible
    uses_session_cookies: bool = False  # Session → session fixation
    uses_nosql: bool = False            # NoSQL → NoSQLi possible
    uses_sql: bool = False              # SQL → SQLi possible
    has_cors: bool = False              # CORS → misconfig possible
    has_csp: bool = False               # CSP → XSS harder but not impossible
    server_side_rendering: bool = False # SSR → DOM XSS less likely
    client_side_rendering: bool = False # CSR → DOM XSS more likely

    def compute_derived_features(self) -> None:
        """Compute security-relevant derived features from raw tech stack."""
        all_tech = set(t.lower() for t in self.frameworks + self.languages + self.servers)

        # Database type inference
        sql_dbs = {"postgresql", "postgres", "mysql", "mariadb", "sqlite", "mssql", "oracle"}
        nosql_dbs = {"mongodb", "mongo", "couchdb", "dynamodb", "firebase", "redis", "cassandra"}
        self.uses_sql = bool(all_tech & sql_dbs)
        self.uses_nosql = bool(all_tech & nosql_dbs)

        # ORM inference (reduces SQLi probability)
        orms = {"sequelize", "typeorm", "prisma", "sqlalchemy", "django", "activerecord", "hibernate", "eloquent"}
        self.uses_orm = bool(all_tech & orms)

        # Template engine inference (SSTI vector)
        template_engines = {"jinja2", "jinja", "twig", "freemarker", "velocity", "mako", "pug", "ejs", "handlebars", "nunjucks", "thymeleaf"}
        self.uses_template_engine = bool(all_tech & template_engines)

        # JWT vs session auth
        self.uses_jwt = self.auth_mechanism == "jwt" or "jwt" in all_tech or "jsonwebtoken" in all_tech
        self.uses_session_cookies = self.auth_mechanism == "session" or "express-session" in all_tech

        # SPA detection (affects XSS vector — DOM vs reflected)
        spa_frameworks = {"react", "vue", "angular", "svelte", "next", "nuxt", "gatsby"}
        self.has_spa = bool(all_tech & spa_frameworks)
        self.client_side_rendering = self.has_spa
        self.server_side_rendering = not self.has_spa and bool(all_tech & {"django", "rails", "laravel", "express"})

        # GraphQL
        self.has_graphql = "graphql" in all_tech or self.api_style == "graphql"

        # XML
        xml_libs = {"xml", "lxml", "xmlparser", "saxparser", "dom4j", "xerces"}
        self.uses_xml_parser = bool(all_tech & xml_libs) or self.api_style == "soap"

    def to_feature_vector(self) -> Dict[str, float]:
        """
        Convert to numeric feature vector for model input.

        Returns feature name → value mapping.
        Binary features are 0/1, counts are log-scaled.
        """
        self.compute_derived_features()

        features = {
            # Binary tech features
            "uses_sql": float(self.uses_sql),
            "uses_nosql": float(self.uses_nosql),
            "uses_orm": float(self.uses_orm),
            "uses_template_engine": float(self.uses_template_engine),
            "uses_xml_parser": float(self.uses_xml_parser),
            "uses_jwt": float(self.uses_jwt),
            "uses_session_cookies": float(self.uses_session_cookies),
            "has_spa": float(self.has_spa),
            "has_graphql": float(self.has_graphql),
            "has_cors": float(self.has_cors),
            "has_csp": float(self.has_csp),
            "server_side_rendering": float(self.server_side_rendering),
            "client_side_rendering": float(self.client_side_rendering),
            "has_waf": float(self.waf is not None),
            "has_cloud": float(self.cloud_provider is not None),
            "has_file_upload": float(self.uses_file_upload),

            # Count features (log-scaled)
            "log_endpoint_count": math.log1p(self.endpoint_count),
            "log_param_count": math.log1p(self.param_count),
            "log_auth_endpoint_ratio": (
                self.auth_endpoints_count / max(self.endpoint_count, 1)
            ),

            # Interaction features (these capture the multiplicative effects)
            "nosql_no_orm": float(self.uses_nosql and not self.uses_orm),
            "sql_no_orm": float(self.uses_sql and not self.uses_orm),
            "template_no_csp": float(self.uses_template_engine and not self.has_csp),
            "spa_no_csp": float(self.has_spa and not self.has_csp),
            "jwt_no_waf": float(self.uses_jwt and self.waf is None),
            "cloud_ssrf_surface": float(self.cloud_provider is not None and self.endpoint_count > 10),
            "graphql_no_auth": float(self.has_graphql and self.auth_endpoints_count == 0),
        }

        # Language-specific features
        for lang in ["python", "javascript", "java", "php", "ruby", "go", "csharp"]:
            features[f"lang_{lang}"] = float(lang in [l.lower() for l in self.languages])

        # Framework-specific features
        for fw in ["express", "django", "flask", "rails", "laravel", "spring", "fastapi", "nextjs"]:
            features[f"fw_{fw}"] = float(fw in [f.lower() for f in self.frameworks])

        # WAF-specific features
        for waf in ["cloudflare", "akamai", "aws_waf", "modsecurity"]:
            features[f"waf_{waf}"] = float(self.waf and self.waf.lower() == waf)

        return features


# ---------------------------------------------------------------------------
# Bayesian prediction model
# ---------------------------------------------------------------------------

@dataclass
class VulnPrior:
    """Prior probability for a vulnerability type."""
    vuln_type: str = ""
    base_rate: float = 0.0          # P(vuln_type) across all targets
    total_occurrences: int = 0
    total_targets_tested: int = 0
    severity_distribution: Dict[str, float] = field(default_factory=dict)  # severity → fraction


@dataclass
class ConditionalProbability:
    """P(feature | vuln_type) — how predictive is a feature for a vuln type?"""
    feature_name: str = ""
    vuln_type: str = ""
    p_feature_given_vuln: float = 0.0       # P(feature=1 | vuln_type found)
    p_feature_given_no_vuln: float = 0.0    # P(feature=1 | vuln_type NOT found)
    likelihood_ratio: float = 1.0           # P(f|v) / P(f|¬v) — how diagnostic this feature is
    sample_size: int = 0


@dataclass
class Prediction:
    """A single vulnerability prediction with confidence interval."""
    vuln_type: str = ""
    probability: float = 0.0
    confidence_lower: float = 0.0           # Lower bound of 90% CI
    confidence_upper: float = 0.0           # Upper bound of 90% CI
    severity: str = ""
    evidence_strength: str = ""             # "strong", "moderate", "weak"
    key_features: List[str] = field(default_factory=list)  # Features driving this prediction
    recommended_tools: List[str] = field(default_factory=list)
    recommended_endpoints: List[str] = field(default_factory=list)
    sample_size: int = 0
    calibration_offset: float = 0.0         # Historical prediction vs actual correction


class BayesianVulnPredictor:
    """
    Bayesian vulnerability prediction model.

    Learns from historical run data to predict vulnerability distribution
    on new targets. Uses Naive Bayes with feature interaction corrections.

    Training data format:
        (target_features, {vuln_type: found/not_found})
    """

    def __init__(self):
        self._priors: Dict[str, VulnPrior] = {}
        self._conditionals: Dict[str, Dict[str, ConditionalProbability]] = {}  # vuln_type → feature → P
        self._calibration: Dict[str, List[Tuple[float, bool]]] = {}  # vuln_type → [(predicted, actual)]
        self._total_targets: int = 0
        self._feature_names: Set[str] = set()

        # Laplace smoothing parameter (prevents zero probabilities)
        self._alpha = 1.0

        # Temporal decay half-life in days (older data counts less)
        self._decay_halflife_days = 90.0

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def train_incremental(
        self,
        features: TargetFeatures,
        findings: Dict[str, bool],
        timestamp: float = None,
    ) -> None:
        """
        Incrementally update the model with data from one run.

        Args:
            features: Target's feature vector
            findings: {vuln_type: True/False} — what was found/not found
            timestamp: When this run happened (for temporal decay)
        """
        if timestamp is None:
            timestamp = time.time()

        feature_vec = features.to_feature_vector()
        self._feature_names.update(feature_vec.keys())
        self._total_targets += 1

        # Temporal weight: recent observations count more
        age_days = (time.time() - timestamp) / 86400
        weight = math.pow(0.5, age_days / self._decay_halflife_days)

        for vuln_type, found in findings.items():
            # Update prior
            if vuln_type not in self._priors:
                self._priors[vuln_type] = VulnPrior(vuln_type=vuln_type)

            prior = self._priors[vuln_type]
            prior.total_targets_tested += 1
            if found:
                prior.total_occurrences += 1
            prior.base_rate = prior.total_occurrences / max(prior.total_targets_tested, 1)

            # Update conditionals for each feature
            if vuln_type not in self._conditionals:
                self._conditionals[vuln_type] = {}

            for feat_name, feat_value in feature_vec.items():
                if feat_name not in self._conditionals[vuln_type]:
                    self._conditionals[vuln_type][feat_name] = ConditionalProbability(
                        feature_name=feat_name,
                        vuln_type=vuln_type,
                    )

                cp = self._conditionals[vuln_type][feat_name]
                cp.sample_size += 1

                # Weighted update of conditional probabilities
                feat_present = feat_value > 0.5  # Binary threshold

                if found and feat_present:
                    # P(feature | vuln) — numerator
                    cp.p_feature_given_vuln = (
                        (cp.p_feature_given_vuln * (cp.sample_size - 1) + weight)
                        / cp.sample_size
                    )
                elif not found and feat_present:
                    # P(feature | ¬vuln)
                    cp.p_feature_given_no_vuln = (
                        (cp.p_feature_given_no_vuln * (cp.sample_size - 1) + weight)
                        / cp.sample_size
                    )

                # Update likelihood ratio
                p_f_v = max(cp.p_feature_given_vuln, self._alpha / cp.sample_size)
                p_f_nv = max(cp.p_feature_given_no_vuln, self._alpha / cp.sample_size)
                cp.likelihood_ratio = p_f_v / p_f_nv

    def train_batch(
        self,
        training_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Train on a batch of historical run data.

        Each entry: {
            "features": TargetFeatures dict,
            "findings": {"sqli": True, "xss": False, ...},
            "timestamp": float
        }
        """
        stats = {"targets": 0, "vuln_types": set(), "features": 0}

        for entry in training_data:
            features = TargetFeatures(**entry.get("features", {}))
            findings = entry.get("findings", {})
            timestamp = entry.get("timestamp", time.time())

            self.train_incremental(features, findings, timestamp)
            stats["targets"] += 1
            stats["vuln_types"].update(findings.keys())

        stats["vuln_types"] = len(stats["vuln_types"])
        stats["features"] = len(self._feature_names)
        stats["total_targets"] = self._total_targets

        logger.info(
            "BayesianPredictor: trained on %d targets, %d vuln types, %d features",
            stats["targets"], stats["vuln_types"], stats["features"],
        )
        return stats

    # -----------------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------------

    def predict(
        self,
        features: TargetFeatures,
        top_k: int = 15,
    ) -> List[Prediction]:
        """
        Predict vulnerability probabilities for a target.

        Uses Naive Bayes with:
        - Feature interaction corrections
        - Confidence intervals via Wilson score
        - Calibration correction from historical accuracy
        """
        feature_vec = features.to_feature_vector()
        predictions = []

        for vuln_type, prior in self._priors.items():
            if prior.total_targets_tested < 3:
                continue  # Not enough data

            # Naive Bayes: log P(vuln | features) = log P(vuln) + Σ log P(feature_i | vuln)
            log_posterior_vuln = math.log(max(prior.base_rate, 1e-6))
            log_posterior_no_vuln = math.log(max(1 - prior.base_rate, 1e-6))

            key_features = []
            conditionals = self._conditionals.get(vuln_type, {})

            for feat_name, feat_value in feature_vec.items():
                cp = conditionals.get(feat_name)
                if not cp or cp.sample_size < 5:
                    continue

                feat_present = feat_value > 0.5

                if feat_present:
                    # Laplace-smoothed conditional
                    p_f_v = (cp.p_feature_given_vuln * cp.sample_size + self._alpha) / (cp.sample_size + 2 * self._alpha)
                    p_f_nv = (cp.p_feature_given_no_vuln * cp.sample_size + self._alpha) / (cp.sample_size + 2 * self._alpha)
                else:
                    p_f_v = ((1 - cp.p_feature_given_vuln) * cp.sample_size + self._alpha) / (cp.sample_size + 2 * self._alpha)
                    p_f_nv = ((1 - cp.p_feature_given_no_vuln) * cp.sample_size + self._alpha) / (cp.sample_size + 2 * self._alpha)

                log_posterior_vuln += math.log(max(p_f_v, 1e-10))
                log_posterior_no_vuln += math.log(max(p_f_nv, 1e-10))

                # Track most diagnostic features
                if feat_present and cp.likelihood_ratio > 1.5:
                    key_features.append((feat_name, cp.likelihood_ratio))

            # Convert log-odds to probability
            log_ratio = log_posterior_vuln - log_posterior_no_vuln
            # Clip to prevent overflow
            log_ratio = max(min(log_ratio, 20), -20)
            probability = 1.0 / (1.0 + math.exp(-log_ratio))

            # Confidence interval via Wilson score
            n = prior.total_targets_tested
            z = 1.645  # 90% CI
            lower, upper = self._wilson_interval(probability, n, z)

            # Calibration correction
            cal_offset = self._get_calibration_offset(vuln_type)
            probability = max(0, min(1, probability + cal_offset))
            lower = max(0, lower + cal_offset)
            upper = min(1, upper + cal_offset)

            # Evidence strength
            if n >= 100 and (upper - lower) < 0.2:
                strength = "strong"
            elif n >= 20:
                strength = "moderate"
            else:
                strength = "weak"

            # Sort key features by diagnostic power
            key_features.sort(key=lambda x: x[1], reverse=True)

            predictions.append(Prediction(
                vuln_type=vuln_type,
                probability=probability,
                confidence_lower=lower,
                confidence_upper=upper,
                severity=prior.severity_distribution.get("mode", "MEDIUM"),
                evidence_strength=strength,
                key_features=[f[0] for f in key_features[:5]],
                recommended_tools=self._recommend_tools(vuln_type),
                sample_size=n,
                calibration_offset=cal_offset,
            ))

        predictions.sort(key=lambda p: p.probability, reverse=True)
        return predictions[:top_k]

    def predict_attack_surface(self, features: TargetFeatures) -> Dict[str, Any]:
        """
        High-level attack surface analysis.

        Returns not just individual vuln probabilities but:
        - Overall risk score
        - Attack vector ranking (which attack surface areas are highest risk)
        - Defense effectiveness estimate
        - Recommended agent allocation (how many agents per vuln class)
        """
        predictions = self.predict(features, top_k=20)
        feature_vec = features.to_feature_vector()

        # Overall risk score: weighted sum of vuln probabilities * severity
        severity_weight = {"CRITICAL": 10, "HIGH": 7, "MEDIUM": 4, "LOW": 1}
        risk_score = sum(
            p.probability * severity_weight.get(p.severity, 4)
            for p in predictions
        )
        # Normalize to 0-100
        max_possible = len(predictions) * 10
        risk_score = min(risk_score / max(max_possible, 1) * 100, 100)

        # Attack vector ranking
        vectors = {
            "injection": ["sqli", "nosql_injection", "command_injection", "ssti", "xxe"],
            "authentication": ["auth_bypass", "credential_exposure", "jwt_bypass", "privilege_escalation"],
            "client_side": ["xss_reflected", "xss_stored", "xss_dom", "csrf", "open_redirect"],
            "server_side": ["ssrf", "path_traversal", "file_upload", "deserialization", "rce"],
            "information": ["information_disclosure", "idor"],
        }

        vector_scores = {}
        for vector_name, vuln_types in vectors.items():
            matching = [p for p in predictions if p.vuln_type in vuln_types]
            if matching:
                vector_scores[vector_name] = {
                    "risk": sum(p.probability for p in matching) / len(matching),
                    "top_vuln": max(matching, key=lambda p: p.probability).vuln_type,
                    "confidence": min(p.evidence_strength for p in matching),
                }
            else:
                vector_scores[vector_name] = {"risk": 0, "top_vuln": None, "confidence": "none"}

        # Defense effectiveness estimate
        defense_reduction = 1.0
        if features.waf:
            defense_reduction *= 0.6  # WAF reduces ~40% of attacks
        if features.has_csp:
            defense_reduction *= 0.7  # CSP reduces ~30% of XSS
        if features.uses_orm:
            defense_reduction *= 0.8  # ORM reduces ~20% of injection

        # Agent allocation recommendation
        total_agents = 27  # Default VEXT agent count
        agent_allocation = {}
        total_weight = sum(
            p.probability * severity_weight.get(p.severity, 4)
            for p in predictions[:10]
        )

        for p in predictions[:10]:
            weight = p.probability * severity_weight.get(p.severity, 4)
            agents = max(1, round(weight / max(total_weight, 1) * total_agents))
            agent_allocation[p.vuln_type] = agents

        # Ensure we don't over-allocate
        total_allocated = sum(agent_allocation.values())
        if total_allocated > total_agents:
            scale = total_agents / total_allocated
            agent_allocation = {k: max(1, round(v * scale)) for k, v in agent_allocation.items()}

        return {
            "risk_score": round(risk_score, 1),
            "risk_level": "CRITICAL" if risk_score > 75 else "HIGH" if risk_score > 50 else "MEDIUM" if risk_score > 25 else "LOW",
            "defense_effectiveness": round((1 - defense_reduction) * 100, 1),
            "attack_vectors": vector_scores,
            "agent_allocation": agent_allocation,
            "top_predictions": [
                {
                    "vuln_type": p.vuln_type,
                    "probability": round(p.probability, 3),
                    "ci_90": [round(p.confidence_lower, 3), round(p.confidence_upper, 3)],
                    "severity": p.severity,
                    "evidence": p.evidence_strength,
                    "key_features": p.key_features[:3],
                    "tools": p.recommended_tools,
                }
                for p in predictions[:10]
            ],
        }

    # -----------------------------------------------------------------------
    # Calibration — track prediction accuracy and correct biases
    # -----------------------------------------------------------------------

    def record_actual(self, vuln_type: str, predicted_probability: float, actually_found: bool) -> None:
        """Record an actual outcome for calibration."""
        if vuln_type not in self._calibration:
            self._calibration[vuln_type] = []
        self._calibration[vuln_type].append((predicted_probability, actually_found))

        # Keep last 1000 calibration points
        if len(self._calibration[vuln_type]) > 1000:
            self._calibration[vuln_type] = self._calibration[vuln_type][-1000:]

    def get_calibration_report(self) -> Dict[str, Any]:
        """
        Report on prediction calibration.

        For each vuln type, shows:
        - Brier score (lower = better calibrated)
        - Reliability diagram data (binned predicted vs actual)
        - Systematic bias direction
        """
        report = {}
        for vuln_type, cal_data in self._calibration.items():
            if len(cal_data) < 10:
                continue

            # Brier score
            brier = sum(
                (predicted - float(actual)) ** 2
                for predicted, actual in cal_data
            ) / len(cal_data)

            # Binned reliability
            bins = defaultdict(lambda: {"predicted_sum": 0, "actual_sum": 0, "count": 0})
            for predicted, actual in cal_data:
                bin_idx = min(int(predicted * 10), 9)
                bins[bin_idx]["predicted_sum"] += predicted
                bins[bin_idx]["actual_sum"] += float(actual)
                bins[bin_idx]["count"] += 1

            reliability = {}
            for bin_idx, data in sorted(bins.items()):
                if data["count"] > 0:
                    reliability[f"{bin_idx * 10}-{(bin_idx + 1) * 10}%"] = {
                        "avg_predicted": data["predicted_sum"] / data["count"],
                        "avg_actual": data["actual_sum"] / data["count"],
                        "count": data["count"],
                    }

            # Overall bias
            avg_predicted = sum(p for p, _ in cal_data) / len(cal_data)
            avg_actual = sum(float(a) for _, a in cal_data) / len(cal_data)
            bias = avg_predicted - avg_actual

            report[vuln_type] = {
                "brier_score": round(brier, 4),
                "reliability": reliability,
                "bias": round(bias, 4),
                "bias_direction": "over-predicting" if bias > 0.02 else "under-predicting" if bias < -0.02 else "well-calibrated",
                "sample_size": len(cal_data),
            }

        return report

    def _get_calibration_offset(self, vuln_type: str) -> float:
        """Get calibration correction for a vuln type."""
        cal_data = self._calibration.get(vuln_type, [])
        if len(cal_data) < 20:
            return 0.0

        # Simple bias correction: if we consistently over-predict by X%,
        # subtract X% from future predictions
        avg_predicted = sum(p for p, _ in cal_data[-100:]) / len(cal_data[-100:])
        avg_actual = sum(float(a) for _, a in cal_data[-100:]) / len(cal_data[-100:])
        bias = avg_predicted - avg_actual

        # Only correct if bias is significant
        if abs(bias) > 0.05:
            return -bias * 0.5  # Correct 50% of measured bias (conservative)
        return 0.0

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _wilson_interval(self, p: float, n: int, z: float = 1.645) -> Tuple[float, float]:
        """Wilson score interval for binomial proportion."""
        if n == 0:
            return (0.0, 1.0)

        denominator = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denominator
        spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator

        lower = max(0, centre - spread)
        upper = min(1, centre + spread)
        return (lower, upper)

    def _recommend_tools(self, vuln_type: str) -> List[str]:
        """Recommend tools for a predicted vuln type."""
        tool_map = {
            "sqli": ["sqlmap", "nuclei"],
            "nosql_injection": ["nuclei", "browser"],
            "xss_reflected": ["dalfox", "browser"],
            "xss_stored": ["browser", "dalfox"],
            "xss_dom": ["browser"],
            "ssrf": ["browser", "nuclei"],
            "command_injection": ["commix"],
            "ssti": ["browser", "nuclei"],
            "idor": ["browser"],
            "auth_bypass": ["browser"],
            "path_traversal": ["nuclei", "browser"],
            "file_upload": ["browser"],
            "xxe": ["browser", "nuclei"],
            "csrf": ["browser"],
            "jwt_bypass": ["browser"],
            "credential_exposure": ["trufflehog", "nuclei"],
            "privilege_escalation": ["browser"],
            "information_disclosure": ["nuclei", "httpx"],
            "deserialization": ["nuclei"],
            "rce": ["nuclei", "commix"],
        }
        return tool_map.get(vuln_type, ["nuclei", "browser"])

    def get_model_stats(self) -> Dict[str, Any]:
        """Get model statistics."""
        return {
            "total_targets_trained": self._total_targets,
            "vuln_types_modeled": len(self._priors),
            "features_tracked": len(self._feature_names),
            "priors": {
                vt: {"base_rate": round(p.base_rate, 4), "n": p.total_targets_tested}
                for vt, p in sorted(self._priors.items(), key=lambda x: x[1].base_rate, reverse=True)
            },
            "calibration": self.get_calibration_report(),
            "most_diagnostic_features": self._get_top_diagnostic_features(),
        }

    def _get_top_diagnostic_features(self, top_k: int = 20) -> List[Dict[str, Any]]:
        """Get features with highest diagnostic power across all vuln types."""
        all_features = []
        for vuln_type, conditionals in self._conditionals.items():
            for feat_name, cp in conditionals.items():
                if cp.sample_size >= 10 and cp.likelihood_ratio > 1.5:
                    all_features.append({
                        "feature": feat_name,
                        "vuln_type": vuln_type,
                        "likelihood_ratio": round(cp.likelihood_ratio, 2),
                        "sample_size": cp.sample_size,
                    })

        all_features.sort(key=lambda f: f["likelihood_ratio"], reverse=True)
        return all_features[:top_k]

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def export_model(self) -> Dict[str, Any]:
        """Export model for persistence."""
        return {
            "total_targets": self._total_targets,
            "alpha": self._alpha,
            "decay_halflife_days": self._decay_halflife_days,
            "priors": {
                vt: {
                    "base_rate": p.base_rate,
                    "total_occurrences": p.total_occurrences,
                    "total_targets_tested": p.total_targets_tested,
                    "severity_distribution": p.severity_distribution,
                }
                for vt, p in self._priors.items()
            },
            "conditionals": {
                vt: {
                    feat: {
                        "p_feature_given_vuln": cp.p_feature_given_vuln,
                        "p_feature_given_no_vuln": cp.p_feature_given_no_vuln,
                        "likelihood_ratio": cp.likelihood_ratio,
                        "sample_size": cp.sample_size,
                    }
                    for feat, cp in feats.items()
                }
                for vt, feats in self._conditionals.items()
            },
        }

    # -----------------------------------------------------------------------
    # Zero-shot capabilities
    # -----------------------------------------------------------------------

    def predict_attack_priority_map(
        self,
        target_features: TargetFeatures,
        endpoints: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate a prioritized map of endpoints x vuln types ranked by
        P(vuln | tech_stack, framework, auth_type).

        Returns a list of dicts sorted by descending probability, each
        containing:
            endpoint, vuln_type, probability, confidence_interval,
            evidence_count, severity, recommended_tools, key_features

        If endpoints is None, returns vuln-type-level predictions without
        endpoint granularity (the Bayesian model predicts vuln types, not
        per-endpoint; endpoint ranking is a heuristic overlay).

        Parameters
        ----------
        target_features : TargetFeatures
            Engineered feature vector for the target.
        endpoints : list of str, optional
            Known endpoints to rank. If provided, each vuln prediction
            is cross-multiplied with endpoint-specific heuristics.
        """
        predictions = self.predict(target_features, top_k=20)
        if not predictions:
            return []

        feature_vec = target_features.to_feature_vector()

        # Endpoint heuristics: certain endpoint patterns are more likely
        # to have certain vulns
        _endpoint_vuln_affinity: Dict[str, List[str]] = {
            "login": ["auth_bypass", "credential_exposure", "jwt_bypass"],
            "auth": ["auth_bypass", "jwt_bypass", "privilege_escalation"],
            "upload": ["file_upload", "rce", "path_traversal"],
            "admin": ["auth_bypass", "privilege_escalation", "idor"],
            "api": ["idor", "information_disclosure", "auth_bypass"],
            "graphql": ["information_disclosure", "idor", "auth_bypass"],
            "search": ["sqli", "xss_reflected", "nosql_injection"],
            "profile": ["idor", "xss_stored", "csrf"],
            "export": ["ssrf", "path_traversal", "information_disclosure"],
            "import": ["xxe", "file_upload", "deserialization"],
            "webhook": ["ssrf", "command_injection"],
            "callback": ["ssrf", "open_redirect"],
            "redirect": ["open_redirect", "ssrf"],
            "download": ["path_traversal", "idor"],
            "reset": ["auth_bypass", "idor"],
            "password": ["auth_bypass", "credential_exposure"],
            "token": ["jwt_bypass", "auth_bypass"],
            "pay": ["idor", "privilege_escalation"],
            "checkout": ["idor", "race_condition"],
            "comment": ["xss_stored", "ssti"],
            "template": ["ssti", "xss_stored"],
        }

        priority_map: List[Dict[str, Any]] = []

        if endpoints:
            for endpoint in endpoints:
                ep_lower = endpoint.lower()
                for pred in predictions:
                    # Base probability from Bayesian model
                    base_prob = pred.probability

                    # Endpoint affinity boost: if the endpoint name matches
                    # a pattern associated with this vuln type, boost probability
                    affinity_boost = 0.0
                    for pattern, vuln_types in _endpoint_vuln_affinity.items():
                        if pattern in ep_lower and pred.vuln_type in vuln_types:
                            affinity_boost = 0.15  # 15% boost for pattern match
                            break

                    adjusted_prob = min(1.0, base_prob + affinity_boost)

                    # Only include if meaningful probability
                    if adjusted_prob < 0.05:
                        continue

                    priority_map.append({
                        "endpoint": endpoint,
                        "vuln_type": pred.vuln_type,
                        "probability": round(adjusted_prob, 4),
                        "confidence_interval": [
                            round(pred.confidence_lower, 4),
                            round(min(1.0, pred.confidence_upper + affinity_boost), 4),
                        ],
                        "evidence_count": pred.sample_size,
                        "severity": pred.severity,
                        "evidence_strength": pred.evidence_strength,
                        "recommended_tools": pred.recommended_tools,
                        "key_features": pred.key_features[:3],
                        "affinity_boost": round(affinity_boost, 4),
                    })
        else:
            # No endpoints — return vuln-type-level predictions
            for pred in predictions:
                if pred.probability < 0.05:
                    continue
                priority_map.append({
                    "endpoint": "*",
                    "vuln_type": pred.vuln_type,
                    "probability": round(pred.probability, 4),
                    "confidence_interval": [
                        round(pred.confidence_lower, 4),
                        round(pred.confidence_upper, 4),
                    ],
                    "evidence_count": pred.sample_size,
                    "severity": pred.severity,
                    "evidence_strength": pred.evidence_strength,
                    "recommended_tools": pred.recommended_tools,
                    "key_features": pred.key_features[:3],
                    "affinity_boost": 0.0,
                })

        priority_map.sort(key=lambda x: x["probability"], reverse=True)
        return priority_map

    def cross_customer_intelligence(
        self,
        tech_stack: Dict[str, str],
        vault_kg: Any = None,
    ) -> List[Dict[str, Any]]:
        """
        Query VAULT Knowledge Graph for anonymized cross-customer patterns.

        Answers: "Across all targets we have ever tested that use this tech
        stack, what were the top critical/high findings?"

        Returns list of dicts:
            vuln_type, technique, success_rate, finding_count, severity_mode,
            confidence

        All data is anonymized — no customer names, target URLs, or specific
        finding details are returned. Only statistical aggregates.

        Parameters
        ----------
        tech_stack : dict
            Software -> version mapping (e.g. {"express": "4.18", "mongodb": ""}).
        vault_kg : VaultKnowledgeGraph, optional
            Injected VAULT KG instance. If None, uses the Bayesian model's
            own priors as a fallback (less accurate but always available).
        """
        results: List[Dict[str, Any]] = []

        # --- Primary path: VAULT Knowledge Graph (Neo4j) ---
        if vault_kg is not None:
            try:
                # Get techniques effective against this tech stack
                effective_techniques = vault_kg.query_effective_techniques(
                    tech_stack=tech_stack,
                    waf_type=None,
                )

                # Get similar targets for cross-reference
                similar_targets = vault_kg.query_similar_targets(tech_stack=tech_stack)
                total_similar = len(similar_targets) if similar_targets else 1

                for tech_entry in effective_techniques:
                    technique = tech_entry.get("technique", "unknown")
                    finding_count = tech_entry.get("finding_count", 0)
                    bypass_count = tech_entry.get("bypass_success_count", 0)

                    # Infer vuln_type from technique name
                    vuln_type = self._technique_to_vuln_type(technique)
                    success_rate = finding_count / max(total_similar, 1)

                    # Confidence based on sample size
                    if finding_count >= 10:
                        confidence = "high"
                    elif finding_count >= 3:
                        confidence = "moderate"
                    else:
                        confidence = "low"

                    results.append({
                        "vuln_type": vuln_type,
                        "technique": technique,
                        "success_rate": round(min(success_rate, 1.0), 4),
                        "finding_count": finding_count,
                        "bypass_success_count": bypass_count,
                        "severity_mode": "HIGH",  # VAULT findings tend to be high+
                        "confidence": confidence,
                        "source": "vault_kg",
                    })
            except Exception as exc:
                logger.debug("VAULT cross-customer query failed: %s", exc)

        # --- Fallback: derive from Bayesian model priors ---
        if not results:
            # Build synthetic target features from tech stack
            features = TargetFeatures(
                frameworks=[k for k in tech_stack.keys()],
                languages=[],
                servers=[],
            )
            features.compute_derived_features()

            for vuln_type, prior in sorted(
                self._priors.items(),
                key=lambda x: x[1].base_rate,
                reverse=True,
            ):
                if prior.base_rate < 0.05 or prior.total_targets_tested < 5:
                    continue

                # Check if any conditional features from this tech stack
                # are diagnostic for this vuln type
                feature_vec = features.to_feature_vector()
                relevance_score = 0.0
                conditionals = self._conditionals.get(vuln_type, {})
                for feat_name, feat_val in feature_vec.items():
                    if feat_val > 0.5:
                        cp = conditionals.get(feat_name)
                        if cp and cp.likelihood_ratio > 1.3:
                            relevance_score += cp.likelihood_ratio - 1.0

                if relevance_score < 0.1:
                    continue

                results.append({
                    "vuln_type": vuln_type,
                    "technique": self._recommend_tools(vuln_type)[0] if self._recommend_tools(vuln_type) else "manual",
                    "success_rate": round(prior.base_rate, 4),
                    "finding_count": prior.total_occurrences,
                    "bypass_success_count": 0,
                    "severity_mode": prior.severity_distribution.get("mode", "MEDIUM"),
                    "confidence": "moderate" if prior.total_targets_tested >= 20 else "low",
                    "source": "bayesian_prior",
                })

        results.sort(key=lambda x: x["success_rate"], reverse=True)
        return results[:15]

    def zero_shot_attack_plan(
        self,
        target_features: TargetFeatures,
        endpoints: Optional[List[str]] = None,
        vault_kg: Any = None,
        tech_stack: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a complete attack plan BEFORE any scanning has occurred.

        Combines:
        1. Bayesian posterior from trained model (P(vuln | features))
        2. VAULT playbook from knowledge graph (historical successes)
        3. Cross-customer intelligence (anonymized patterns)
        4. Endpoint-specific heuristics

        The plan is the agent's starting strategy — it tells the AGI loop
        exactly which endpoints to hit first, which tools to use, and
        which vuln types to prioritize.

        Parameters
        ----------
        target_features : TargetFeatures
            Engineered feature vector.
        endpoints : list of str, optional
            Known endpoints from recon.
        vault_kg : VaultKnowledgeGraph, optional
            VAULT knowledge graph for playbook lookup.
        tech_stack : dict, optional
            Raw tech stack for cross-customer queries.

        Returns
        -------
        dict with keys:
            hypothesis_nodes: list of high-priority attack hypotheses
            attack_phases: ordered list of attack phases
            priority_map: ranked endpoint x vuln_type pairs
            cross_intel: anonymized cross-customer patterns
            playbook: VAULT attack playbook (if available)
            confidence_summary: overall plan confidence assessment
        """
        plan: Dict[str, Any] = {
            "hypothesis_nodes": [],
            "attack_phases": [],
            "priority_map": [],
            "cross_intel": [],
            "playbook": {},
            "confidence_summary": {},
        }

        # 1. Bayesian priority map
        priority_map = self.predict_attack_priority_map(target_features, endpoints)
        plan["priority_map"] = priority_map

        # 2. Cross-customer intelligence
        if tech_stack:
            cross_intel = self.cross_customer_intelligence(tech_stack, vault_kg)
            plan["cross_intel"] = cross_intel

        # 3. VAULT playbook (if available)
        if vault_kg and endpoints:
            try:
                # Use the first endpoint's domain as target URL for playbook
                playbook = vault_kg.get_attack_playbook(endpoints[0])
                plan["playbook"] = playbook
            except Exception as exc:
                logger.debug("VAULT playbook lookup failed: %s", exc)

        # 4. Generate hypothesis nodes for the AGI loop
        # Each hypothesis is an actionable starting point
        hypotheses: List[Dict[str, Any]] = []
        seen_vulns: Set[str] = set()

        # Hypotheses from priority map (Bayesian predictions)
        for entry in priority_map[:10]:
            vuln_type = entry["vuln_type"]
            if vuln_type in seen_vulns:
                continue
            seen_vulns.add(vuln_type)

            hypothesis = {
                "id": f"zs-bayes-{vuln_type}",
                "source": "zero_shot_bayesian",
                "vuln_type": vuln_type,
                "endpoint": entry.get("endpoint", "*"),
                "probability": entry["probability"],
                "confidence_interval": entry["confidence_interval"],
                "severity": entry["severity"],
                "recommended_tools": entry["recommended_tools"],
                "priority": entry["probability"] * (
                    10 if entry["severity"] == "CRITICAL"
                    else 7 if entry["severity"] == "HIGH"
                    else 4
                ),
                "reasoning": (
                    f"Bayesian model predicts {vuln_type} with P={entry['probability']:.2f} "
                    f"[{entry['confidence_interval'][0]:.2f}, {entry['confidence_interval'][1]:.2f}] "
                    f"based on {entry['evidence_count']} historical targets. "
                    f"Key features: {', '.join(entry.get('key_features', []))}"
                ),
            }
            hypotheses.append(hypothesis)

        # Hypotheses from cross-customer intel
        for intel_entry in plan.get("cross_intel", [])[:5]:
            vuln_type = intel_entry["vuln_type"]
            hyp_id = f"zs-intel-{vuln_type}"
            if any(h["id"] == hyp_id for h in hypotheses):
                continue

            hypothesis = {
                "id": hyp_id,
                "source": "zero_shot_cross_intel",
                "vuln_type": vuln_type,
                "endpoint": "*",
                "probability": intel_entry["success_rate"],
                "confidence_interval": [0.0, intel_entry["success_rate"]],
                "severity": intel_entry.get("severity_mode", "HIGH"),
                "recommended_tools": [intel_entry["technique"]],
                "priority": intel_entry["success_rate"] * 8,
                "reasoning": (
                    f"Cross-customer intel: {intel_entry['technique']} found "
                    f"{intel_entry['finding_count']} findings on similar tech stacks "
                    f"(success_rate={intel_entry['success_rate']:.2f}). "
                    f"Confidence: {intel_entry['confidence']}."
                ),
            }
            hypotheses.append(hypothesis)

        # Hypotheses from VAULT playbook phases
        playbook = plan.get("playbook", {})
        for phase in playbook.get("phases", []):
            phase_name = phase.get("phase", "unknown")
            techniques = phase.get("techniques", [])
            for tech in techniques[:2]:
                tech_name = tech if isinstance(tech, str) else tech.get("name", "")
                hyp_id = f"zs-playbook-{phase_name}-{tech_name}"
                if any(h["id"] == hyp_id for h in hypotheses):
                    continue
                hypotheses.append({
                    "id": hyp_id,
                    "source": "zero_shot_playbook",
                    "vuln_type": phase_name,
                    "endpoint": "*",
                    "probability": 0.5,  # Playbook is based on prior success
                    "confidence_interval": [0.2, 0.8],
                    "severity": "HIGH",
                    "recommended_tools": [tech_name] if tech_name else [],
                    "priority": 5.0,
                    "reasoning": f"VAULT playbook phase '{phase_name}' recommends {tech_name}.",
                })

        # Sort hypotheses by priority
        hypotheses.sort(key=lambda h: h["priority"], reverse=True)
        plan["hypothesis_nodes"] = hypotheses

        # 5. Generate attack phases (ordered sequence)
        attack_phases = self._generate_attack_phases(hypotheses, target_features)
        plan["attack_phases"] = attack_phases

        # 6. Confidence summary
        if hypotheses:
            avg_prob = sum(h["probability"] for h in hypotheses) / len(hypotheses)
            strong_count = sum(1 for h in hypotheses if h["probability"] > 0.5)
            plan["confidence_summary"] = {
                "total_hypotheses": len(hypotheses),
                "strong_hypotheses": strong_count,
                "average_probability": round(avg_prob, 4),
                "model_trained_on": self._total_targets,
                "assessment": (
                    "high_confidence" if strong_count >= 3 and self._total_targets >= 50
                    else "moderate_confidence" if strong_count >= 1
                    else "low_confidence_explore_first"
                ),
            }

        logger.info(
            "Zero-shot attack plan: %d hypotheses, %d phases, %d priority entries, "
            "confidence=%s",
            len(hypotheses),
            len(attack_phases),
            len(priority_map),
            plan["confidence_summary"].get("assessment", "unknown"),
        )

        return plan

    def _generate_attack_phases(
        self,
        hypotheses: List[Dict[str, Any]],
        target_features: TargetFeatures,
    ) -> List[Dict[str, Any]]:
        """Generate ordered attack phases from hypotheses."""
        phases = []

        # Phase 1: Quick wins — high probability, easy to test
        quick_wins = [h for h in hypotheses if h["probability"] > 0.5]
        if quick_wins:
            phases.append({
                "phase": "quick_wins",
                "order": 1,
                "description": "High-probability vulns — test these first",
                "targets": [
                    {"vuln_type": h["vuln_type"], "endpoint": h["endpoint"], "tools": h["recommended_tools"]}
                    for h in quick_wins[:5]
                ],
            })

        # Phase 2: Auth surface — always test auth
        auth_vulns = [h for h in hypotheses if h["vuln_type"] in (
            "auth_bypass", "jwt_bypass", "privilege_escalation", "credential_exposure"
        )]
        if auth_vulns:
            phases.append({
                "phase": "auth_surface",
                "order": 2,
                "description": "Authentication and authorization testing",
                "targets": [
                    {"vuln_type": h["vuln_type"], "endpoint": h["endpoint"], "tools": h["recommended_tools"]}
                    for h in auth_vulns[:3]
                ],
            })

        # Phase 3: Injection surface
        injection_vulns = [h for h in hypotheses if h["vuln_type"] in (
            "sqli", "nosql_injection", "command_injection", "ssti", "xxe"
        )]
        if injection_vulns:
            phases.append({
                "phase": "injection_surface",
                "order": 3,
                "description": "Injection testing across all input vectors",
                "targets": [
                    {"vuln_type": h["vuln_type"], "endpoint": h["endpoint"], "tools": h["recommended_tools"]}
                    for h in injection_vulns[:5]
                ],
            })

        # Phase 4: Business logic
        logic_vulns = [h for h in hypotheses if h["vuln_type"] in (
            "idor", "csrf", "race_condition", "privilege_escalation"
        )]
        if logic_vulns:
            phases.append({
                "phase": "business_logic",
                "order": 4,
                "description": "Business logic and access control testing",
                "targets": [
                    {"vuln_type": h["vuln_type"], "endpoint": h["endpoint"], "tools": h["recommended_tools"]}
                    for h in logic_vulns[:5]
                ],
            })

        # Phase 5: Deep exploitation — lower probability but high impact
        deep_vulns = [
            h for h in hypotheses
            if h["probability"] <= 0.5 and h["severity"] in ("CRITICAL", "HIGH")
        ]
        if deep_vulns:
            phases.append({
                "phase": "deep_exploitation",
                "order": 5,
                "description": "Lower probability but high-impact vulns",
                "targets": [
                    {"vuln_type": h["vuln_type"], "endpoint": h["endpoint"], "tools": h["recommended_tools"]}
                    for h in deep_vulns[:5]
                ],
            })

        return phases

    def _technique_to_vuln_type(self, technique: str) -> str:
        """Map a VAULT technique name to a vuln type."""
        technique_lower = technique.lower()
        mapping = {
            "sqlmap": "sqli", "sql": "sqli", "sqli": "sqli",
            "nosql": "nosql_injection",
            "xss": "xss_reflected", "dalfox": "xss_reflected", "dom": "xss_dom",
            "ssrf": "ssrf",
            "ssti": "ssti", "template": "ssti",
            "command": "command_injection", "commix": "command_injection", "rce": "rce",
            "idor": "idor",
            "auth": "auth_bypass", "jwt": "jwt_bypass",
            "xxe": "xxe", "xml": "xxe",
            "file_upload": "file_upload", "upload": "file_upload",
            "path": "path_traversal", "traversal": "path_traversal", "lfi": "path_traversal",
            "csrf": "csrf",
            "redirect": "open_redirect",
            "deser": "deserialization",
            "info": "information_disclosure",
            "credential": "credential_exposure",
            "privilege": "privilege_escalation",
        }
        for key, vuln_type in mapping.items():
            if key in technique_lower:
                return vuln_type
        return technique_lower

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def import_model(self, data: Dict[str, Any]) -> None:
        """Import a previously exported model."""
        self._total_targets = data.get("total_targets", 0)
        self._alpha = data.get("alpha", 1.0)
        self._decay_halflife_days = data.get("decay_halflife_days", 90.0)

        for vt, pdata in data.get("priors", {}).items():
            self._priors[vt] = VulnPrior(
                vuln_type=vt,
                base_rate=pdata["base_rate"],
                total_occurrences=pdata["total_occurrences"],
                total_targets_tested=pdata["total_targets_tested"],
                severity_distribution=pdata.get("severity_distribution", {}),
            )

        for vt, feats in data.get("conditionals", {}).items():
            self._conditionals[vt] = {}
            for feat, cpdata in feats.items():
                self._conditionals[vt][feat] = ConditionalProbability(
                    feature_name=feat,
                    vuln_type=vt,
                    p_feature_given_vuln=cpdata["p_feature_given_vuln"],
                    p_feature_given_no_vuln=cpdata["p_feature_given_no_vuln"],
                    likelihood_ratio=cpdata["likelihood_ratio"],
                    sample_size=cpdata["sample_size"],
                )
                self._feature_names.add(feat)


# ---------------------------------------------------------------------------
# VulnerabilityScorecard — pre-test prediction + live Bayesian update
# ---------------------------------------------------------------------------

@dataclass
class VulnerabilityScorecardEntry:
    """A single row in the vulnerability scorecard."""
    vuln_type: str = ""
    probability: float = 0.0
    confidence_interval: tuple = (0.0, 1.0)
    historical_count: int = 0
    similar_target_count: int = 0
    recommended_technique: str = ""
    recommended_tool: str = ""
    estimated_time_to_find: float = 0.0  # seconds


@dataclass
class VulnerabilityScorecard:
    """
    Complete pre-test vulnerability scorecard for a target.

    Generated BEFORE testing begins by combining:
    - Bayesian posterior from BayesianVulnPredictor
    - VAULT KG stats for similar tech stacks
    - Historical finding rates from the knowledge graph

    Updated LIVE as findings come in via Bayesian update.
    """
    target_url: str = ""
    tech_stack: Dict[str, str] = field(default_factory=dict)
    entries: List[VulnerabilityScorecardEntry] = field(default_factory=list)
    overall_risk_score: float = 0.0
    generated_at: float = 0.0
    last_updated_at: float = 0.0
    findings_incorporated: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize for logging and Brain v4 strategy input."""
        return {
            "target_url": self.target_url,
            "overall_risk_score": round(self.overall_risk_score, 2),
            "generated_at": self.generated_at,
            "last_updated_at": self.last_updated_at,
            "findings_incorporated": self.findings_incorporated,
            "entries": [
                {
                    "vuln_type": e.vuln_type,
                    "probability": round(e.probability, 4),
                    "confidence_interval": (
                        round(e.confidence_interval[0], 4),
                        round(e.confidence_interval[1], 4),
                    ),
                    "historical_count": e.historical_count,
                    "similar_target_count": e.similar_target_count,
                    "recommended_technique": e.recommended_technique,
                    "recommended_tool": e.recommended_tool,
                    "estimated_time_to_find": round(e.estimated_time_to_find, 1),
                }
                for e in self.entries
            ],
        }

    def top_predictions(self, n: int = 5) -> List[VulnerabilityScorecardEntry]:
        """Return the top N highest-probability entries."""
        sorted_entries = sorted(self.entries, key=lambda e: e.probability, reverse=True)
        return sorted_entries[:n]

    def for_brain_v4_strategy(self) -> Dict[str, float]:
        """Return vuln_type -> probability map for Brain v4 initial strategy."""
        return {e.vuln_type: e.probability for e in self.entries if e.probability > 0.05}


def generate_scorecard(
    predictor: BayesianVulnPredictor,
    target_features: TargetFeatures,
    target_url: str = "",
    vault_kg: Optional[Any] = None,
) -> VulnerabilityScorecard:
    """
    Generate a complete vulnerability scorecard BEFORE testing.

    Combines:
    1. Bayesian posterior from the predictor (trained on all historical runs)
    2. VAULT KG stats for the target's tech stack (if available)
    3. Estimated time-to-find based on historical data

    Parameters
    ----------
    predictor : BayesianVulnPredictor
        Trained predictor instance.
    target_features : TargetFeatures
        Engineered feature vector for the target.
    target_url : str
        Target URL (for VAULT KG lookup).
    vault_kg : VaultKnowledgeGraph, optional
        Knowledge graph instance for enrichment.

    Returns
    -------
    VulnerabilityScorecard ready for use in strategy planning.
    """
    now = time.time()

    # 1. Get Bayesian predictions
    predictions = predictor.predict(target_features, top_k=20)

    # 2. Query VAULT KG for additional stats (graceful fallback)
    kg_stats: Dict[str, Dict[str, Any]] = {}
    if vault_kg:
        try:
            tech_names = list(target_features.frameworks) + list(target_features.languages)
            raw_stats = vault_kg.query_vuln_stats_by_stack(tech_names)
            for row in raw_stats:
                vt = row.get("vuln_type", "")
                if vt:
                    kg_stats[vt] = row
        except Exception as exc:
            logger.debug("VAULT KG scorecard enrichment failed: %s", exc)

    # 3. Build scorecard entries
    entries: List[VulnerabilityScorecardEntry] = []

    # Average time-to-find estimates (seconds) by vuln category
    _avg_time_to_find: Dict[str, float] = {
        "sqli": 300, "nosql_injection": 400, "xss_reflected": 180,
        "xss_stored": 600, "xss_dom": 450, "ssrf": 350,
        "command_injection": 500, "ssti": 400, "idor": 250,
        "auth_bypass": 500, "path_traversal": 300, "file_upload": 350,
        "xxe": 450, "csrf": 200, "jwt_bypass": 350,
        "credential_exposure": 150, "privilege_escalation": 600,
        "information_disclosure": 120, "deserialization": 700,
        "rce": 800, "open_redirect": 100,
    }

    for pred in predictions:
        kg_row = kg_stats.get(pred.vuln_type, {})

        # Recommended technique: from KG if available, else from prediction
        technique = kg_row.get("most_effective_technique", "")
        if not technique and pred.key_features:
            technique = pred.key_features[0]

        # Recommended tool: first from prediction
        tool = pred.recommended_tools[0] if pred.recommended_tools else "nuclei"

        # Historical count and similar target count from KG
        hist_count = kg_row.get("finding_count", pred.sample_size)
        similar_count = kg_row.get("target_count", 0)

        # Time-to-find estimate: base estimate adjusted by probability
        base_time = _avg_time_to_find.get(pred.vuln_type, 400)
        # Higher probability -> faster expected find (inverse relationship)
        estimated_time = base_time * (1.0 / max(pred.probability, 0.1))
        # Clamp to reasonable range
        estimated_time = max(30, min(estimated_time, 3600))

        entries.append(VulnerabilityScorecardEntry(
            vuln_type=pred.vuln_type,
            probability=pred.probability,
            confidence_interval=(pred.confidence_lower, pred.confidence_upper),
            historical_count=hist_count,
            similar_target_count=similar_count,
            recommended_technique=technique,
            recommended_tool=tool,
            estimated_time_to_find=estimated_time,
        ))

    # Overall risk score: probability-weighted severity sum normalized to 0-100
    severity_weight = {"CRITICAL": 10, "HIGH": 7, "MEDIUM": 4, "LOW": 1}
    risk_num = sum(
        e.probability * severity_weight.get(
            next((p.severity for p in predictions if p.vuln_type == e.vuln_type), "MEDIUM"),
            4,
        )
        for e in entries
    )
    max_possible = max(len(entries) * 10, 1)
    overall_risk = min(risk_num / max_possible * 100, 100)

    scorecard = VulnerabilityScorecard(
        target_url=target_url,
        tech_stack=dict(
            zip(
                target_features.frameworks + target_features.languages,
                [""] * (len(target_features.frameworks) + len(target_features.languages)),
            )
        ),
        entries=entries,
        overall_risk_score=overall_risk,
        generated_at=now,
        last_updated_at=now,
        findings_incorporated=0,
    )

    logger.info(
        "Scorecard generated: %d vuln types, risk=%.1f, top=%s (p=%.3f)",
        len(entries),
        overall_risk,
        entries[0].vuln_type if entries else "none",
        entries[0].probability if entries else 0,
    )

    return scorecard


def update_scorecard_live(
    scorecard: VulnerabilityScorecard,
    new_finding: Dict[str, Any],
) -> VulnerabilityScorecard:
    """
    Update scorecard probabilities in real-time as findings come in.

    Uses Bayesian update: when a finding is confirmed for vuln_type V,
    P(V) increases toward 1.0 and related vuln types get a correlation boost.
    When testing fails to find V after significant effort, P(V) decreases.

    Parameters
    ----------
    scorecard : VulnerabilityScorecard
        Current scorecard (mutated in place and returned).
    new_finding : dict
        Finding dict with at minimum 'category' or 'vuln_type'.

    Returns
    -------
    The same VulnerabilityScorecard, updated.
    """
    vuln_type = new_finding.get("category", new_finding.get("vuln_type", ""))
    if not vuln_type:
        return scorecard

    confirmed = new_finding.get("status", "confirmed") != "false_positive"
    now = time.time()

    # Correlation groups: finding one vuln makes related ones more likely
    _vuln_correlation: Dict[str, List[str]] = {
        "sqli": ["nosql_injection", "command_injection"],
        "nosql_injection": ["sqli", "command_injection"],
        "xss_reflected": ["xss_stored", "xss_dom", "ssti"],
        "xss_stored": ["xss_reflected", "xss_dom"],
        "xss_dom": ["xss_reflected", "xss_stored"],
        "ssrf": ["path_traversal", "rce"],
        "auth_bypass": ["privilege_escalation", "idor", "jwt_bypass"],
        "idor": ["auth_bypass", "privilege_escalation"],
        "ssti": ["rce", "xss_stored"],
        "rce": ["command_injection", "ssrf", "ssti"],
        "path_traversal": ["ssrf", "file_upload"],
        "file_upload": ["rce", "path_traversal"],
        "jwt_bypass": ["auth_bypass"],
        "privilege_escalation": ["auth_bypass", "idor"],
    }

    correlated = set(_vuln_correlation.get(vuln_type, []))

    for entry in scorecard.entries:
        if entry.vuln_type == vuln_type:
            if confirmed:
                # Confirmed finding: P approaches 1.0 using Bayesian update
                # P_new = P_old * sensitivity / (P_old * sensitivity + (1-P_old) * (1-specificity))
                # With sensitivity=0.95, specificity=0.9
                p = entry.probability
                sensitivity = 0.95
                specificity = 0.9
                numerator = p * sensitivity
                denominator = p * sensitivity + (1 - p) * (1 - specificity)
                entry.probability = min(0.99, numerator / max(denominator, 1e-10))
                # Tighten confidence interval
                ci_width = entry.confidence_interval[1] - entry.confidence_interval[0]
                mid = entry.probability
                new_half_width = ci_width * 0.5  # halve CI on confirmation
                entry.confidence_interval = (
                    max(0, mid - new_half_width),
                    min(1, mid + new_half_width),
                )
            else:
                # False positive: reduce probability
                entry.probability = max(0.01, entry.probability * 0.5)

        elif entry.vuln_type in correlated and confirmed:
            # Correlated boost: increase by 10-20% of remaining headroom
            headroom = 1.0 - entry.probability
            boost = headroom * 0.15
            entry.probability = min(0.95, entry.probability + boost)

    scorecard.findings_incorporated += 1
    scorecard.last_updated_at = now

    logger.info(
        "Scorecard updated: finding=%s confirmed=%s total_incorporated=%d",
        vuln_type, confirmed, scorecard.findings_incorporated,
    )

    return scorecard
