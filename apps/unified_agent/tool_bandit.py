"""
VEXT Brain - Thompson Sampling Multi-Armed Bandit for Tool Selection

Selects tools using Thompson Sampling on Beta(alpha, beta) priors.
Each tool arm maintains success/failure counts that are updated after
each execution based on outcomes (findings, endpoints, WAF blocks, etc.).

Supports warm-starting from cross-run client_memory so new runs inherit
historical tool performance for a given customer.

Feature flags:
  TOOL_BANDIT_ENABLED  — enable/disable (default: false)
"""

import json
import logging
import os
import random
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Lazy ML imports ──────────────────────────────────────────────────────────

try:
    from ml.rl.thompson_sampling import ThompsonSampler as _ExternalSampler
except ImportError:
    _ExternalSampler = None

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

# ── Reward constants ─────────────────────────────────────────────────────────

REWARD_FINDING = 1.0
REWARD_NEW_ENDPOINT = 0.3
REWARD_NEUTRAL = 0.0
REWARD_WAF_BLOCK = -0.5
REWARD_TIMEOUT = -0.3

# ── Tool arms (50 tools matching runner registry) ────────────────────────────

TOOL_ARMS: List[str] = [
    # Recon / DNS
    "subfinder", "dnsx", "amass",
    # Port / network
    "naabu", "nmap", "masscan",
    # Web enumeration
    "httpx", "katana", "gobuster", "feroxbuster", "dirsearch",
    "arjun", "kiterunner", "linkfinder",
    # Tech / fingerprint
    "whatweb", "wappalyzer",
    # Vulnerability scanners
    "nuclei", "nikto", "wpscan",
    # Injection
    "sqlmap", "commix", "nosqlmap",
    # XSS
    "dalfox", "xsstrike",
    # CRLF / SSRF / SSTI
    "crlfuzz", "ssrfmap", "tplmap",
    # SSL / crypto
    "sslyze", "testssl",
    # Secrets
    "trufflehog", "secretfinder", "gitleaks",
    # API
    "kiterunner_api", "graphql_introspection",
    # Auth
    "hydra", "patator",
    # Code analysis
    "semgrep", "trivy", "bandit",
    # Fuzzing
    "ffuf", "wfuzz",
    # Browser-assisted
    "browser_navigate", "browser_form_fill", "browser_click",
    # AI red team tools
    "prompt_injection", "jailbreak_fuzzer", "rag_probe",
    "ai_output_analyzer", "llm_dos_tester", "model_exfil_probe",
]

TOOL_TO_IDX = {t: i for i, t in enumerate(TOOL_ARMS)}

# ── Phase-to-tool affinity (boost scores for relevant phase) ─────────────────

PHASE_TOOL_AFFINITY: Dict[str, List[str]] = {
    "PASSIVE_RECON": ["subfinder", "dnsx", "amass", "trufflehog", "gitleaks"],
    "ACTIVE_RECON": ["naabu", "nmap", "httpx", "katana", "whatweb"],
    "ENUMERATION": ["gobuster", "feroxbuster", "arjun", "kiterunner", "linkfinder"],
    "VULNERABILITY_SCANNING": ["nuclei", "nikto", "wpscan", "sslyze", "testssl"],
    "INPUT_VALIDATION": ["sqlmap", "commix", "dalfox", "xsstrike", "crlfuzz", "tplmap"],
    "API_TESTING": ["kiterunner_api", "graphql_introspection", "ffuf", "arjun"],
    "AUTHENTICATION_TESTING": ["hydra", "patator", "browser_form_fill"],
}

_PHASE_BOOST = 1.5  # Multiplicative boost for phase-relevant tools


class ToolBandit:
    """
    Thompson Sampling multi-armed bandit for tool selection.

    Each tool arm has Beta(alpha, beta) priors. On each call to
    ``suggest_tools``, we sample from each arm's Beta distribution
    and return the top-K tools with their sampled scores.

    Usage:
        bandit = ToolBandit(redis_client=r, customer_id="cust-123")
        tools = bandit.suggest_tools(state={"phase": "ENUMERATION"}, k=3)
        # ... run tools ...
        bandit.update("gobuster", reward=REWARD_NEW_ENDPOINT)
    """

    def __init__(
        self,
        redis_client: Optional[Any] = None,
        customer_id: Optional[str] = None,
    ):
        self._enabled = os.getenv(
            "TOOL_BANDIT_ENABLED", "false"
        ).lower() in ("true", "1")
        self._redis = redis_client
        self._customer_id = customer_id

        # Beta(1, 1) uniform priors for every arm
        self._alpha: Dict[str, float] = {t: 1.0 for t in TOOL_ARMS}
        self._beta: Dict[str, float] = {t: 1.0 for t in TOOL_ARMS}

        # External sampler (if available)
        self._external_sampler = None
        if _ExternalSampler is not None:
            try:
                self._external_sampler = _ExternalSampler(len(TOOL_ARMS))
                logger.info("ToolBandit: using external ThompsonSampler")
            except Exception:
                logger.debug("ToolBandit: external ThompsonSampler init failed, using built-in")

        if self._enabled:
            logger.info("ToolBandit enabled with %d arms", len(TOOL_ARMS))
        else:
            logger.debug("ToolBandit disabled — will return uniform scores")

    # ── Core API ─────────────────────────────────────────────────────────────

    def suggest_tools(
        self,
        state: Optional[Dict[str, Any]] = None,
        k: int = 3,
    ) -> List[Tuple[str, float]]:
        """
        Sample from each arm's Beta distribution and return top-K tools.

        Args:
            state: Optional context dict. ``state['phase']`` is used to
                   boost phase-relevant tools.
            k: Number of tools to return.

        Returns:
            List of (tool_id, score) tuples sorted descending by score.
        """
        if not self._enabled:
            # Return k random tools with uniform scores
            selected = random.sample(TOOL_ARMS, min(k, len(TOOL_ARMS)))
            return [(t, 0.5) for t in selected]

        state = state or {}
        phase = state.get("phase", "")
        affinity_tools = set(PHASE_TOOL_AFFINITY.get(phase, []))

        scores: List[Tuple[str, float]] = []
        for tool in TOOL_ARMS:
            a = self._alpha[tool]
            b = self._beta[tool]

            # Thompson sample
            if _HAS_NUMPY:
                sample = float(np.random.beta(a, b))
            else:
                sample = random.betavariate(a, b)

            # Phase affinity boost
            if tool in affinity_tools:
                sample = min(1.0, sample * _PHASE_BOOST)

            scores.append((tool, sample))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def update(self, tool_id: str, reward: float) -> None:
        """
        Update the arm's Beta parameters based on observed reward.

        Positive reward increments alpha (successes).
        Non-positive reward increments beta (failures).
        Magnitude determines update strength.

        Args:
            tool_id: Tool identifier from TOOL_ARMS.
            reward: Reward signal (see module-level constants).
        """
        if tool_id not in self._alpha:
            logger.warning("ToolBandit: unknown tool_id=%s, skipping update", tool_id)
            return

        if reward > 0:
            self._alpha[tool_id] += abs(reward)
        else:
            self._beta[tool_id] += abs(reward) if reward != 0 else 0.1

        logger.debug(
            "ToolBandit update: %s reward=%.2f -> alpha=%.2f beta=%.2f",
            tool_id, reward, self._alpha[tool_id], self._beta[tool_id],
        )

    # ── Persistence ──────────────────────────────────────────────────────────

    def warm_start(self, db: Any, customer_id: Optional[str] = None) -> None:
        """
        Load historical (alpha, beta) from client_memory TOOL_SUCCESS_RATES.

        Args:
            db: Database session (SQLAlchemy or raw connection).
            customer_id: Override customer ID.
        """
        cid = customer_id or self._customer_id
        if not cid:
            logger.debug("ToolBandit: no customer_id, skipping warm_start")
            return

        try:
            from sqlalchemy import text as sa_text
            row = db.execute(
                sa_text(
                    "SELECT value FROM client_memory "
                    "WHERE customer_id = :cid AND key = 'TOOL_SUCCESS_RATES' "
                    "LIMIT 1"
                ),
                {"cid": cid},
            ).fetchone()

            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                loaded = 0
                for tool_id, params in data.items():
                    if tool_id in self._alpha:
                        self._alpha[tool_id] = float(params.get("alpha", 1.0))
                        self._beta[tool_id] = float(params.get("beta", 1.0))
                        loaded += 1
                logger.info("ToolBandit: warm-started %d arms from client_memory", loaded)
        except Exception as exc:
            logger.warning("ToolBandit warm_start failed: %s", exc)

    def persist(self, db: Any, customer_id: Optional[str] = None) -> None:
        """
        Save current (alpha, beta) to client_memory TOOL_SUCCESS_RATES.

        Uses INSERT ... ON CONFLICT ... DO UPDATE for upsert semantics.

        Args:
            db: Database session.
            customer_id: Override customer ID.
        """
        cid = customer_id or self._customer_id
        if not cid:
            logger.debug("ToolBandit: no customer_id, skipping persist")
            return

        try:
            from sqlalchemy import text as sa_text
            data = {
                tool: {"alpha": self._alpha[tool], "beta": self._beta[tool]}
                for tool in TOOL_ARMS
            }
            value_json = json.dumps(data)

            db.execute(
                sa_text(
                    "INSERT INTO client_memory (customer_id, key, value) "
                    "VALUES (:cid, 'TOOL_SUCCESS_RATES', :val) "
                    "ON CONFLICT (customer_id, key) DO UPDATE "
                    "SET value = :val"
                ),
                {"cid": cid, "val": value_json},
            )
            db.commit()
            logger.info("ToolBandit: persisted %d arm params to client_memory", len(TOOL_ARMS))
        except Exception as exc:
            logger.warning("ToolBandit persist failed: %s", exc)
            try:
                db.rollback()
            except Exception:
                pass

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def get_arm_stats(self) -> Dict[str, Dict[str, float]]:
        """Return current alpha/beta/mean for all arms."""
        return {
            tool: {
                "alpha": self._alpha[tool],
                "beta": self._beta[tool],
                "mean": self._alpha[tool] / (self._alpha[tool] + self._beta[tool]),
            }
            for tool in TOOL_ARMS
        }
