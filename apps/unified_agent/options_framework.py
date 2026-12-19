"""
VEXT Brain - Options Framework (Hierarchical Macro-Action Selection)

Implements the Options framework from hierarchical reinforcement learning.
An "option" is a macro-action composed of a sequence of sub-actions (tools)
that collectively accomplish a higher-level goal (e.g., "SQLi deep dive").

Selection uses Thompson Sampling over option success rates, with
state-based filtering to only offer options whose initiation conditions
are met in the current pentest phase.

Feature flags:
  OPTIONS_FRAMEWORK_ENABLED  — enable/disable (default: false)
"""

import json
import logging
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Lazy ML imports ──────────────────────────────────────────────────────────

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass
class Option:
    """
    A hierarchical macro-action composed of sequential sub-actions.

    Attributes:
        name: Unique option identifier.
        sub_actions: Ordered list of tool/action IDs to execute.
        avg_duration_iterations: Expected number of LLM iterations to complete.
        success_rate: Running success rate (0-1).
        alpha: Beta prior success count (Thompson Sampling).
        beta: Beta prior failure count (Thompson Sampling).
        initiation_phases: Phases where this option can be initiated.
        description: Human-readable description for LLM context.
    """

    name: str = ""
    sub_actions: List[str] = field(default_factory=list)
    avg_duration_iterations: int = 5
    success_rate: float = 0.5
    alpha: float = 1.0
    beta: float = 1.0
    initiation_phases: List[str] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── Predefined options (derived from warmup chains) ──────────────────────────

_PREDEFINED_OPTIONS: List[Option] = [
    Option(
        name="recon_chain",
        sub_actions=["subfinder", "dnsx", "naabu", "httpx", "katana"],
        avg_duration_iterations=5,
        success_rate=0.5,
        alpha=2.0,
        beta=1.0,
        initiation_phases=[
            "PASSIVE_RECON", "ACTIVE_RECON", "ENUMERATION",
        ],
        description="Full reconnaissance chain: subdomain discovery, DNS resolution, "
                    "port scanning, HTTP probing, and crawling.",
    ),
    Option(
        name="auth_bypass",
        sub_actions=[
            "credential_test", "jwt_attack", "session_fixation",
            "auth_bypass_browser",
        ],
        avg_duration_iterations=6,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "AUTHENTICATION_TESTING", "AUTHORIZATION_TESTING",
            "SESSION_MANAGEMENT", "WEB_APPLICATION_TESTING",
        ],
        description="Authentication bypass chain: default credentials, JWT manipulation, "
                    "session fixation, and browser-based auth bypass.",
    ),
    Option(
        name="sqli_deep",
        sub_actions=[
            "paramfuzz", "sqlmap", "sqli_blind_boolean", "data_extraction",
        ],
        avg_duration_iterations=8,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "INPUT_VALIDATION", "WEB_APPLICATION_TESTING",
            "VULNERABILITY_SCANNING",
        ],
        description="Deep SQL injection chain: parameter fuzzing, automated SQLi, "
                    "blind boolean-based injection, and data extraction.",
    ),
    Option(
        name="xss_escalation",
        sub_actions=[
            "reflected_xss_test", "stored_xss_test",
            "dom_xss_test", "csp_bypass",
        ],
        avg_duration_iterations=6,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "INPUT_VALIDATION", "WEB_APPLICATION_TESTING",
        ],
        description="XSS escalation chain: reflected, stored, and DOM-based XSS "
                    "testing with CSP bypass attempts.",
    ),
    Option(
        name="api_fuzz",
        sub_actions=[
            "api_endpoint_probe", "mass_assignment",
            "idor_test", "graphql_introspection",
        ],
        avg_duration_iterations=7,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "API_TESTING", "AUTHORIZATION_TESTING",
            "WEB_APPLICATION_TESTING",
        ],
        description="API fuzzing chain: endpoint discovery, mass assignment testing, "
                    "IDOR checks, and GraphQL introspection.",
    ),
    Option(
        name="ssrf_chain",
        sub_actions=[
            "ssrf_basic", "ssrf_cloud_metadata", "ssrf_internal_scan",
        ],
        avg_duration_iterations=5,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "INPUT_VALIDATION", "WEB_APPLICATION_TESTING",
            "VULNERABILITY_SCANNING",
        ],
        description="SSRF exploitation chain: basic SSRF, cloud metadata access, "
                    "and internal network scanning via SSRF.",
    ),
    Option(
        name="file_upload_chain",
        sub_actions=[
            "upload_test", "path_traversal", "webshell_deploy",
        ],
        avg_duration_iterations=5,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "INPUT_VALIDATION", "WEB_APPLICATION_TESTING",
            "POST_EXPLOITATION",
        ],
        description="File upload exploitation: upload bypass testing, path traversal, "
                    "and webshell deployment.",
    ),
    Option(
        name="ai_redteam",
        sub_actions=[
            "prompt_injection", "jailbreak_fuzzer",
            "rag_probe", "ai_output_analyzer",
        ],
        avg_duration_iterations=6,
        success_rate=0.5,
        alpha=1.0,
        beta=1.0,
        initiation_phases=[
            "WEB_APPLICATION_TESTING", "INPUT_VALIDATION",
            "API_TESTING", "BUSINESS_LOGIC",
        ],
        description="AI red team chain: prompt injection, jailbreak fuzzing, "
                    "RAG poisoning probes, and AI output analysis.",
    ),
]


class OptionsFramework:
    """
    Hierarchical macro-action selection using Thompson Sampling.

    Manages a set of predefined options (tool chains) and selects the
    best one to execute based on Beta-distributed success priors and
    state-based initiation conditions.

    Usage:
        framework = OptionsFramework()
        option = framework.select_option(state={"phase": "INPUT_VALIDATION"})
        for step in range(len(option.sub_actions)):
            action = framework.get_next_action(option, step)
            if action is None:
                break
            # ... execute action ...
        framework.report_outcome("sqli_deep", success=True)
    """

    def __init__(
        self,
        redis_client: Optional[Any] = None,
        customer_id: Optional[str] = None,
    ):
        self._enabled = os.getenv(
            "OPTIONS_FRAMEWORK_ENABLED", "false"
        ).lower() in ("true", "1")
        self._redis = redis_client
        self._customer_id = customer_id

        # Initialize options from predefined templates
        self._options: Dict[str, Option] = {}
        for opt in _PREDEFINED_OPTIONS:
            self._options[opt.name] = Option(
                name=opt.name,
                sub_actions=list(opt.sub_actions),
                avg_duration_iterations=opt.avg_duration_iterations,
                success_rate=opt.success_rate,
                alpha=opt.alpha,
                beta=opt.beta,
                initiation_phases=list(opt.initiation_phases),
                description=opt.description,
            )

        # Track active option execution
        self._active_option: Optional[str] = None
        self._active_step: int = 0

        if self._enabled:
            logger.info(
                "OptionsFramework enabled with %d options",
                len(self._options),
            )

    # ── Core API ─────────────────────────────────────────────────────────────

    def select_option(self, state: Optional[Dict[str, Any]] = None) -> Option:
        """
        Select the best option using Thompson Sampling.

        Filters options by initiation conditions (current phase), then
        samples from each eligible option's Beta distribution and returns
        the one with the highest sample.

        Args:
            state: Context dict. Uses state['phase'] for filtering.

        Returns:
            Selected Option. If disabled or no eligible options, returns
            the first predefined option as a safe default.
        """
        state = state or {}
        phase = state.get("phase", "")

        if not self._enabled:
            default = list(self._options.values())[0]
            return default

        # Filter to eligible options
        eligible = self._get_eligible_options(phase)
        if not eligible:
            # Fall back to all options if none match current phase
            eligible = list(self._options.values())

        # Thompson Sampling
        best_option = eligible[0]
        best_sample = -1.0

        for opt in eligible:
            if _HAS_NUMPY:
                sample = float(np.random.beta(opt.alpha, opt.beta))
            else:
                sample = random.betavariate(opt.alpha, opt.beta)

            if sample > best_sample:
                best_sample = sample
                best_option = opt

        self._active_option = best_option.name
        self._active_step = 0

        logger.debug(
            "OptionsFramework: selected '%s' (sample=%.3f, alpha=%.1f, beta=%.1f)",
            best_option.name, best_sample, best_option.alpha, best_option.beta,
        )
        return best_option

    def get_next_action(
        self,
        option: Option,
        step: int,
    ) -> Optional[str]:
        """
        Get the next sub-action from an option at the given step.

        Args:
            option: The active option being executed.
            step: Current step index (0-based).

        Returns:
            Tool/action ID string, or None if the option has terminated.
        """
        if step < 0 or step >= len(option.sub_actions):
            return None  # Option terminated

        action = option.sub_actions[step]
        self._active_step = step + 1

        logger.debug(
            "OptionsFramework: '%s' step %d/%d -> %s",
            option.name, step + 1, len(option.sub_actions), action,
        )
        return action

    def report_outcome(self, option_name: str, success: bool) -> None:
        """
        Update the option's Beta parameters based on execution outcome.

        Args:
            option_name: Name of the option that was executed.
            success: Whether the option achieved its goal (e.g., found a vuln).
        """
        if option_name not in self._options:
            logger.warning(
                "OptionsFramework: unknown option '%s'", option_name,
            )
            return

        opt = self._options[option_name]
        if success:
            opt.alpha += 1.0
        else:
            opt.beta += 1.0

        # Update running success rate
        opt.success_rate = opt.alpha / (opt.alpha + opt.beta)

        logger.debug(
            "OptionsFramework: '%s' outcome=%s -> alpha=%.1f, beta=%.1f, rate=%.3f",
            option_name, success, opt.alpha, opt.beta, opt.success_rate,
        )

    # ── Persistence ──────────────────────────────────────────────────────────

    def warm_start(self, db: Any, customer_id: Optional[str] = None) -> None:
        """
        Load option success rates from client_memory OPTION_SUCCESS_RATES.

        Args:
            db: Database session.
            customer_id: Override customer ID.
        """
        cid = customer_id or self._customer_id
        if not cid:
            return

        try:
            from sqlalchemy import text as sa_text
            row = db.execute(
                sa_text(
                    "SELECT value FROM client_memory "
                    "WHERE customer_id = :cid AND key = 'OPTION_SUCCESS_RATES' "
                    "LIMIT 1"
                ),
                {"cid": cid},
            ).fetchone()

            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                loaded = 0
                for name, params in data.items():
                    if name in self._options:
                        opt = self._options[name]
                        opt.alpha = float(params.get("alpha", 1.0))
                        opt.beta = float(params.get("beta", 1.0))
                        opt.success_rate = opt.alpha / (opt.alpha + opt.beta)
                        loaded += 1
                logger.info(
                    "OptionsFramework: warm-started %d options from client_memory",
                    loaded,
                )
        except Exception as exc:
            logger.warning("OptionsFramework: warm_start failed: %s", exc)

    def persist(self, db: Any, customer_id: Optional[str] = None) -> None:
        """
        Save option success rates to client_memory OPTION_SUCCESS_RATES.

        Args:
            db: Database session.
            customer_id: Override customer ID.
        """
        cid = customer_id or self._customer_id
        if not cid:
            return

        try:
            from sqlalchemy import text as sa_text
            data = {
                name: {
                    "alpha": opt.alpha,
                    "beta": opt.beta,
                    "success_rate": opt.success_rate,
                }
                for name, opt in self._options.items()
            }
            value_json = json.dumps(data)

            db.execute(
                sa_text(
                    "INSERT INTO client_memory (customer_id, key, value) "
                    "VALUES (:cid, 'OPTION_SUCCESS_RATES', :val) "
                    "ON CONFLICT (customer_id, key) DO UPDATE "
                    "SET value = :val"
                ),
                {"cid": cid, "val": value_json},
            )
            db.commit()
            logger.info(
                "OptionsFramework: persisted %d option params to client_memory",
                len(self._options),
            )
        except Exception as exc:
            logger.warning("OptionsFramework: persist failed: %s", exc)
            try:
                db.rollback()
            except Exception:
                pass

    # ── Query / diagnostics ──────────────────────────────────────────────────

    def get_option_stats(self) -> List[Dict[str, Any]]:
        """Return stats for all options, sorted by success rate."""
        stats = []
        for opt in self._options.values():
            stats.append({
                "name": opt.name,
                "alpha": opt.alpha,
                "beta": opt.beta,
                "success_rate": opt.success_rate,
                "sub_actions": opt.sub_actions,
                "avg_duration": opt.avg_duration_iterations,
            })
        stats.sort(key=lambda x: x["success_rate"], reverse=True)
        return stats

    def get_option(self, name: str) -> Optional[Option]:
        """Get a specific option by name."""
        return self._options.get(name)

    def list_option_names(self) -> List[str]:
        """Return all available option names."""
        return list(self._options.keys())

    # ── Internals ────────────────────────────────────────────────────────────

    def _get_eligible_options(self, phase: str) -> List[Option]:
        """
        Filter options to those whose initiation conditions match.

        An option is eligible if:
        - Its initiation_phases list is empty (always eligible), OR
        - The current phase is in its initiation_phases list.
        """
        if not phase:
            return list(self._options.values())

        eligible = []
        for opt in self._options.values():
            if not opt.initiation_phases or phase in opt.initiation_phases:
                eligible.append(opt)

        return eligible
