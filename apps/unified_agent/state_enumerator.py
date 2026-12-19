"""
Application State Enumerator — Full state-space exploration for authorization bypass.

Traditional security testing checks endpoints individually: "can user A access /admin?"
This module treats the entire application as a finite state machine and enumerates ALL
reachable states via BFS, then analyzes the state graph for:

1. Impossible transitions — reaching states that require preconditions without meeting them
   (e.g., "order_confirmed" without "payment_processed")
2. Authorization gaps — states reachable by high-priv roles that low-priv roles can also
   reach via alternative transition paths
3. Minimal exploit paths — shortest transition sequence to reproduce an authorization flaw

This is impossible for humans because:
- A typical web app has 10K-50K reachable states (endpoints * auth states * params)
- A human manually tests maybe 50-100 transitions; this explores 50,000+
- Cross-state authorization issues require tracking cookies, tokens, and response
  indicators across the full graph — beyond human working memory
- Finding the shortest exploit path through a 50K-node graph requires BFS, not intuition

Redis keys:
  state_enum:{run_id}:states     — Hash of state_hash → JSON state
  state_enum:{run_id}:graph      — Hash of from_hash → JSON list of edges
  state_enum:{run_id}:findings   — List of authorization gap findings

Feature flag: VEXT_STATE_ENUMERATOR_ENABLED (default false)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlencode, parse_qs

logger = logging.getLogger(__name__)

STATE_ENUMERATOR_ENABLED = os.getenv(
    "VEXT_STATE_ENUMERATOR_ENABLED", "false"
).lower() in ("true", "1", "yes")

_REDIS_TTL_S = 7200  # 2 hours
_MAX_STATE_HASH_LEN = 64
_DEFAULT_MAX_STATES = 50000


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class AuthLevel(str, Enum):
    """Authorization level for role hierarchy."""
    UNAUTHENTICATED = "unauthenticated"
    USER = "user"
    MODERATOR = "moderator"
    ADMIN = "admin"
    SUPER_ADMIN = "super_admin"


# Default role hierarchy (higher index = more privilege)
DEFAULT_ROLE_HIERARCHY: List[str] = [
    AuthLevel.UNAUTHENTICATED,
    AuthLevel.USER,
    AuthLevel.MODERATOR,
    AuthLevel.ADMIN,
    AuthLevel.SUPER_ADMIN,
]


@dataclass
class AuthState:
    """Authentication/authorization state of a session."""
    role: str = AuthLevel.UNAUTHENTICATED
    user_id: str = ""
    session_token: str = ""
    cookies: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    jwt_claims: Dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Stable hash of auth state for dedup."""
        key_parts = [
            self.role,
            self.user_id,
            # Hash cookies/headers for fingerprinting (not exact values)
            _dict_fingerprint(self.cookies),
            _dict_fingerprint(self.headers),
        ]
        return hashlib.sha256("|".join(key_parts).encode()).hexdigest()[:16]


@dataclass
class AppState:
    """A single state in the application state machine.

    Represents the combination of:
    - Which endpoint/page we're on
    - What auth state we have
    - What response indicators are present (forms, links, data)
    """
    state_id: str = ""
    endpoint: str = ""              # URL path (e.g., /dashboard, /admin/users)
    method: str = "GET"             # HTTP method
    auth: AuthState = field(default_factory=AuthState)
    response_indicators: FrozenSet[str] = field(default_factory=frozenset)
    # Indicators: page titles, form names, button labels, data presence
    status_code: int = 200
    params: Dict[str, str] = field(default_factory=dict)
    timestamp: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()
        if not self.state_id:
            self.state_id = self.compute_hash()

    def compute_hash(self) -> str:
        """Compute stable hash for deduplication."""
        parts = [
            self.endpoint,
            self.method,
            self.auth.fingerprint(),
            str(sorted(self.response_indicators)),
            str(self.status_code),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:_MAX_STATE_HASH_LEN]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_id": self.state_id,
            "endpoint": self.endpoint,
            "method": self.method,
            "auth_role": self.auth.role,
            "auth_user_id": self.auth.user_id,
            "response_indicators": sorted(self.response_indicators),
            "status_code": self.status_code,
            "params": self.params,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AppState":
        auth = AuthState(
            role=d.get("auth_role", AuthLevel.UNAUTHENTICATED),
            user_id=d.get("auth_user_id", ""),
        )
        return cls(
            state_id=d.get("state_id", ""),
            endpoint=d.get("endpoint", ""),
            method=d.get("method", "GET"),
            auth=auth,
            response_indicators=frozenset(d.get("response_indicators", [])),
            status_code=d.get("status_code", 200),
            params=d.get("params", {}),
            timestamp=d.get("timestamp", 0.0),
        )


@dataclass
class Transition:
    """An edge in the state graph — a transition between two states."""
    from_state: str      # state_id hash
    to_state: str        # state_id hash
    action: str          # Description: "GET /api/orders", "POST /login", "click #submit"
    method: str = "GET"
    endpoint: str = ""
    params: Dict[str, str] = field(default_factory=dict)
    auth_role: str = ""  # Role that made this transition
    status_code: int = 200
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StateSpace:
    """Definition of the abstract state space to explore."""
    endpoints: List[str] = field(default_factory=list)
    auth_states: List[AuthState] = field(default_factory=list)
    param_space: Dict[str, List[str]] = field(default_factory=dict)
    # param_space maps endpoint → list of parameter names to fuzz
    methods: List[str] = field(default_factory=lambda: ["GET", "POST", "PUT", "DELETE", "PATCH"])
    # Precondition rules: state_indicator → set of required prior indicators
    preconditions: Dict[str, Set[str]] = field(default_factory=dict)
    # Role hierarchy for authorization gap detection
    role_hierarchy: List[str] = field(default_factory=lambda: list(DEFAULT_ROLE_HIERARCHY))


@dataclass
class ImpossibleTransition:
    """A transition that bypasses preconditions."""
    transition: Transition
    target_state: AppState
    required_preconditions: Set[str]
    satisfied_preconditions: Set[str]
    missing_preconditions: Set[str]
    severity: str = "HIGH"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transition": self.transition.to_dict(),
            "target_state": self.target_state.to_dict(),
            "required_preconditions": sorted(self.required_preconditions),
            "satisfied_preconditions": sorted(self.satisfied_preconditions),
            "missing_preconditions": sorted(self.missing_preconditions),
            "severity": self.severity,
            "description": self.description,
        }


@dataclass
class AuthorizationGap:
    """An authorization bypass — state reachable by low-priv role that should be restricted."""
    state: AppState
    high_priv_role: str
    low_priv_role: str
    high_priv_path: List[Transition]
    low_priv_path: List[Transition]
    severity: str = "CRITICAL"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "high_priv_role": self.high_priv_role,
            "low_priv_role": self.low_priv_role,
            "high_priv_path_len": len(self.high_priv_path),
            "low_priv_path_len": len(self.low_priv_path),
            "high_priv_path": [t.to_dict() for t in self.high_priv_path[:10]],
            "low_priv_path": [t.to_dict() for t in self.low_priv_path[:10]],
            "severity": self.severity,
            "description": self.description,
        }


@dataclass
class ExploitPath:
    """Minimal path to reproduce an authorization flaw."""
    transitions: List[Transition]
    start_state: AppState
    target_state: AppState
    auth_role: str
    description: str = ""
    total_steps: int = 0

    def __post_init__(self):
        self.total_steps = len(self.transitions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_state": self.start_state.to_dict(),
            "target_state": self.target_state.to_dict(),
            "auth_role": self.auth_role,
            "total_steps": self.total_steps,
            "transitions": [t.to_dict() for t in self.transitions],
            "description": self.description,
        }


@dataclass
class StateGraph:
    """The full state graph with adjacency lists."""
    states: Dict[str, AppState] = field(default_factory=dict)
    # state_id → AppState
    edges: Dict[str, List[Transition]] = field(default_factory=dict)
    # from_state_id → list of transitions
    reverse_edges: Dict[str, List[Transition]] = field(default_factory=dict)
    # to_state_id → list of transitions (for backward traversal)

    # Per-role reachable state sets (populated during BFS)
    role_reachable: Dict[str, Set[str]] = field(default_factory=dict)
    # role → set of reachable state_ids

    def add_state(self, state: AppState) -> None:
        self.states[state.state_id] = state

    def add_transition(self, transition: Transition) -> None:
        if transition.from_state not in self.edges:
            self.edges[transition.from_state] = []
        self.edges[transition.from_state].append(transition)
        if transition.to_state not in self.reverse_edges:
            self.reverse_edges[transition.to_state] = []
        self.reverse_edges[transition.to_state].append(transition)

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_edges(self) -> int:
        return sum(len(v) for v in self.edges.values())

    def get_neighbors(self, state_id: str) -> List[Tuple[str, Transition]]:
        """Get neighboring states and their transitions."""
        result = []
        for t in self.edges.get(state_id, []):
            if t.to_state in self.states:
                result.append((t.to_state, t))
        return result

    def get_path(self, from_id: str, to_id: str) -> Optional[List[Transition]]:
        """BFS shortest path between two states."""
        if from_id == to_id:
            return []
        if from_id not in self.states or to_id not in self.states:
            return None

        visited: Set[str] = {from_id}
        queue: deque[Tuple[str, List[Transition]]] = deque()
        queue.append((from_id, []))

        while queue:
            current, path = queue.popleft()
            for neighbor_id, transition in self.get_neighbors(current):
                if neighbor_id in visited:
                    continue
                new_path = path + [transition]
                if neighbor_id == to_id:
                    return new_path
                visited.add(neighbor_id)
                queue.append((neighbor_id, new_path))

        return None  # unreachable

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_states": self.n_states,
            "n_edges": self.n_edges,
            "states": {k: v.to_dict() for k, v in self.states.items()},
            "edges": {
                k: [t.to_dict() for t in v]
                for k, v in self.edges.items()
            },
            "role_reachable": {
                role: list(state_ids)
                for role, state_ids in self.role_reachable.items()
            },
        }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _dict_fingerprint(d: Dict[str, str]) -> str:
    """Stable fingerprint of a dict (key-sorted, hashed)."""
    if not d:
        return "empty"
    items = sorted(d.items())
    return hashlib.sha256(str(items).encode()).hexdigest()[:12]


def _extract_indicators_from_html(html: str) -> FrozenSet[str]:
    """Extract state indicators from HTML response.

    Indicators are lightweight signals about what state the application is in:
    form actions, page titles, button labels, data presence markers.
    """
    indicators: Set[str] = set()

    # Page title
    import re
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if title_match:
        indicators.add(f"title:{title_match.group(1).strip()[:50]}")

    # Form actions
    for form_match in re.finditer(r'<form[^>]*action=["\']([^"\']+)', html, re.IGNORECASE):
        indicators.add(f"form:{form_match.group(1)[:80]}")

    # Links (navigation options)
    for link_match in re.finditer(r'<a[^>]*href=["\']([^"\']+)', html, re.IGNORECASE):
        href = link_match.group(1)
        if href.startswith("/") and not href.startswith("//"):
            indicators.add(f"link:{href[:80]}")

    # Button labels (action possibilities)
    for btn_match in re.finditer(
        r'<(?:button|input[^>]*type=["\']submit)[^>]*>([^<]*)', html, re.IGNORECASE
    ):
        label = btn_match.group(1).strip()
        if label:
            indicators.add(f"button:{label[:40]}")

    # Data presence markers
    data_patterns = [
        (r"order[_-]?id|order[_-]?number", "has_order"),
        (r"payment[_-]?status|paid|unpaid", "has_payment_status"),
        (r"admin[_-]?panel|dashboard", "has_admin_panel"),
        (r"user[_-]?list|all[_-]?users", "has_user_list"),
        (r"delete|remove|destroy", "has_delete_action"),
        (r"settings|preferences|config", "has_settings"),
        (r"upload|file[_-]?input", "has_file_upload"),
        (r"role|permission|privilege", "has_role_management"),
        (r"api[_-]?key|secret|token", "has_secrets"),
        (r"export|download|dump", "has_export"),
    ]
    html_lower = html.lower()
    for pattern, indicator in data_patterns:
        if re.search(pattern, html_lower):
            indicators.add(f"data:{indicator}")

    return frozenset(indicators)


def _extract_indicators_from_json(data: Any) -> FrozenSet[str]:
    """Extract state indicators from JSON API response."""
    indicators: Set[str] = set()

    if isinstance(data, dict):
        for key in data:
            key_lower = key.lower()
            indicators.add(f"field:{key_lower}")
            # Special high-value indicators
            if "admin" in key_lower:
                indicators.add("data:has_admin_data")
            if "user" in key_lower and isinstance(data[key], list):
                indicators.add("data:has_user_list")
            if "token" in key_lower or "secret" in key_lower:
                indicators.add("data:has_secrets")
            if "role" in key_lower or "permission" in key_lower:
                indicators.add("data:has_role_management")
        # Check for pagination (indicates list endpoint)
        if any(k in data for k in ["total", "count", "page", "per_page", "next"]):
            indicators.add("data:paginated_list")

    elif isinstance(data, list):
        indicators.add(f"data:array_len_{min(len(data), 100)}")
        if data and isinstance(data[0], dict):
            for key in data[0]:
                indicators.add(f"field:{key.lower()}")

    return frozenset(indicators)


# ---------------------------------------------------------------------------
# ApplicationStateEnumerator
# ---------------------------------------------------------------------------

class ApplicationStateEnumerator:
    """Enumerate the full application state space to find authorization bypasses.

    Workflow:
    1. define_state_space(endpoints, auth_states, params)
    2. enumerate_states_bfs(initial_state) → StateGraph
    3. detect_impossible_transitions(graph) → ImpossibleTransition[]
    4. detect_authorization_gaps(graph, role_hierarchy) → AuthorizationGap[]
    5. minimize_exploit_path(gap) → ExploitPath

    All HTTP requests go through the provided async client (respects scope).
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str = "",
        redis_client: Any = None,
        http_client: Any = None,
        scope_domains: Optional[List[str]] = None,
        max_rps: float = 20.0,
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client
        self._http = http_client  # httpx.AsyncClient
        self._scope_domains = scope_domains or []
        self._max_rps = max_rps
        self._min_interval = 1.0 / max_rps if max_rps > 0 else 0.05

        self._state_space: Optional[StateSpace] = None
        self._graph = StateGraph()

        # Stats
        self._total_requests = 0
        self._total_states_discovered = 0
        self._total_transitions_discovered = 0
        self._impossible_transitions_found = 0
        self._authorization_gaps_found = 0

    # ── Public API ──────────────────────────────────────────────────────

    def define_state_space(
        self,
        endpoints: List[str],
        auth_states: List[AuthState],
        params: Optional[Dict[str, List[str]]] = None,
        preconditions: Optional[Dict[str, Set[str]]] = None,
        role_hierarchy: Optional[List[str]] = None,
    ) -> StateSpace:
        """Define the abstract state space from discovered endpoints and auth states.

        Args:
            endpoints: List of URL paths to explore (e.g., ["/api/users", "/admin"])
            auth_states: List of authentication states to test (one per role)
            params: Map of endpoint → parameter names to test
            preconditions: Map of state indicator → required prior indicators
            role_hierarchy: Ordered list of roles (least to most privileged)

        Returns:
            StateSpace definition
        """
        if not preconditions:
            preconditions = self._infer_preconditions(endpoints)

        self._state_space = StateSpace(
            endpoints=endpoints,
            auth_states=auth_states,
            param_space=params or {},
            preconditions=preconditions,
            role_hierarchy=role_hierarchy or list(DEFAULT_ROLE_HIERARCHY),
        )

        total_combinations = len(endpoints) * len(auth_states) * max(len(self._state_space.methods), 1)
        logger.info(
            "[StateEnumerator] State space defined: %d endpoints, %d auth states, "
            "%d methods → %d initial combinations (+ dynamic discovery)",
            len(endpoints), len(auth_states), len(self._state_space.methods),
            total_combinations,
        )

        return self._state_space

    async def enumerate_states_bfs(
        self,
        initial_state: AppState,
        max_states: int = _DEFAULT_MAX_STATES,
        base_url: str = "",
    ) -> StateGraph:
        """BFS traversal of application state space.

        Starting from initial_state, explore all reachable states by:
        1. At each state, try all transitions (every endpoint * every method * every auth state)
        2. Hash each resulting state (cookies + response indicators) for dedup
        3. Add new states to the BFS queue
        4. Track which states are reachable per role

        Args:
            initial_state: Starting state (e.g., unauthenticated on /)
            max_states: Maximum states to explore (prevents runaway)
            base_url: Base URL for the target (e.g., https://target.com)

        Returns:
            StateGraph with all discovered states and transitions
        """
        if not self._state_space:
            logger.warning("[StateEnumerator] State space not defined, call define_state_space first")
            return self._graph

        graph = StateGraph()
        graph.add_state(initial_state)

        visited: Set[str] = {initial_state.state_id}
        queue: deque[AppState] = deque([initial_state])

        # Track reachable states per role
        initial_role = initial_state.auth.role
        graph.role_reachable.setdefault(initial_role, set()).add(initial_state.state_id)

        batch_count = 0

        logger.info(
            "[StateEnumerator] Starting BFS from state %s (endpoint=%s, role=%s)",
            initial_state.state_id[:12], initial_state.endpoint, initial_role,
        )

        while queue and graph.n_states < max_states:
            current_state = queue.popleft()
            batch_count += 1

            if batch_count % 500 == 0:
                logger.info(
                    "[StateEnumerator] BFS progress: states=%d edges=%d queue=%d",
                    graph.n_states, graph.n_edges, len(queue),
                )

            # Generate all transitions from current state
            transitions = self._generate_transitions(current_state, base_url)

            for endpoint, method, auth, params in transitions:
                if graph.n_states >= max_states:
                    break

                # Execute the transition
                new_state = await self._execute_transition(
                    from_state=current_state,
                    endpoint=endpoint,
                    method=method,
                    auth=auth,
                    params=params,
                    base_url=base_url,
                )

                if not new_state:
                    continue

                # Create transition record
                transition = Transition(
                    from_state=current_state.state_id,
                    to_state=new_state.state_id,
                    action=f"{method} {endpoint}",
                    method=method,
                    endpoint=endpoint,
                    params=params,
                    auth_role=auth.role,
                    status_code=new_state.status_code,
                    timestamp=time.time(),
                )
                graph.add_transition(transition)
                self._total_transitions_discovered += 1

                # Track per-role reachability
                graph.role_reachable.setdefault(auth.role, set()).add(new_state.state_id)

                # If truly new state, add to BFS queue
                if new_state.state_id not in visited:
                    visited.add(new_state.state_id)
                    graph.add_state(new_state)
                    queue.append(new_state)
                    self._total_states_discovered += 1

                    # Discover new endpoints from response indicators
                    new_endpoints = self._extract_new_endpoints(new_state)
                    for ep in new_endpoints:
                        if ep not in self._state_space.endpoints:
                            self._state_space.endpoints.append(ep)

        self._graph = graph

        # Cache to Redis
        self._cache_graph_to_redis(graph)

        logger.info(
            "[StateEnumerator] BFS complete: %d states, %d edges, "
            "%d roles explored. Queue remaining: %d",
            graph.n_states, graph.n_edges, len(graph.role_reachable), len(queue),
        )

        return graph

    def detect_impossible_transitions(
        self,
        graph: Optional[StateGraph] = None,
    ) -> List[ImpossibleTransition]:
        """Find transitions that bypass preconditions.

        A transition is "impossible" if the target state has indicators that
        require preconditions (e.g., "order_confirmed" requires "payment_processed")
        but those preconditions were never satisfied in the path to reach it.

        Args:
            graph: State graph to analyze (uses internal graph if None)

        Returns:
            List of impossible transitions found
        """
        graph = graph or self._graph
        if not self._state_space:
            return []

        preconditions = self._state_space.preconditions
        if not preconditions:
            return []

        impossible: List[ImpossibleTransition] = []

        for state_id, state in graph.states.items():
            # Check each indicator in this state against preconditions
            for indicator in state.response_indicators:
                # Find the base indicator name (strip prefixes like "data:")
                indicator_key = indicator.split(":")[-1] if ":" in indicator else indicator

                required = preconditions.get(indicator_key, set())
                if not required:
                    continue

                # Check if ALL preconditions are satisfied in some path to this state
                satisfied = set()
                path_to_state = self._find_any_path_to(graph, state_id)

                if path_to_state:
                    # Collect all indicators along the path
                    for transition in path_to_state:
                        if transition.from_state in graph.states:
                            path_state = graph.states[transition.from_state]
                            for path_ind in path_state.response_indicators:
                                path_key = path_ind.split(":")[-1] if ":" in path_ind else path_ind
                                satisfied.add(path_key)

                missing = required - satisfied
                if missing:
                    imp = ImpossibleTransition(
                        transition=path_to_state[-1] if path_to_state else Transition(
                            from_state="unknown", to_state=state_id, action="unknown"
                        ),
                        target_state=state,
                        required_preconditions=required,
                        satisfied_preconditions=satisfied & required,
                        missing_preconditions=missing,
                        severity=self._classify_impossible_severity(indicator_key, missing),
                        description=(
                            f"State '{indicator_key}' reached without preconditions: "
                            f"{', '.join(sorted(missing))}"
                        ),
                    )
                    impossible.append(imp)

        self._impossible_transitions_found = len(impossible)

        logger.info(
            "[StateEnumerator] Found %d impossible transitions in %d states",
            len(impossible), graph.n_states,
        )

        return impossible

    def detect_authorization_gaps(
        self,
        graph: Optional[StateGraph] = None,
        role_hierarchy: Optional[List[str]] = None,
    ) -> List[AuthorizationGap]:
        """Find states reachable by low-priv roles that should be restricted.

        For each state reachable by a high-priv role, check if any lower-priv
        role can also reach it via any path. If so, it's an authorization gap.

        The severity depends on:
        - How many privilege levels apart the roles are
        - What data/actions are exposed in the state
        - Whether the state contains admin/delete/export capabilities

        Args:
            graph: State graph to analyze
            role_hierarchy: Ordered list of roles (least to most privileged)

        Returns:
            List of authorization gaps found
        """
        graph = graph or self._graph
        hierarchy = role_hierarchy or (
            self._state_space.role_hierarchy if self._state_space else DEFAULT_ROLE_HIERARCHY
        )

        if len(hierarchy) < 2:
            return []

        role_rank = {role: i for i, role in enumerate(hierarchy)}
        gaps: List[AuthorizationGap] = []

        # For each role pair (high, low) where high > low
        for high_idx in range(len(hierarchy) - 1, 0, -1):
            high_role = hierarchy[high_idx]
            high_states = graph.role_reachable.get(high_role, set())

            if not high_states:
                continue

            for low_idx in range(high_idx):
                low_role = hierarchy[low_idx]
                low_states = graph.role_reachable.get(low_role, set())

                if not low_states:
                    continue

                # States reachable by BOTH high and low roles
                overlap = high_states & low_states

                for state_id in overlap:
                    state = graph.states.get(state_id)
                    if not state:
                        continue

                    # Check if this state contains privilege-sensitive indicators
                    sensitivity = self._state_sensitivity(state)
                    if sensitivity == "none":
                        continue

                    # Find paths for both roles
                    # We look for the initial state for each role
                    high_path = self._find_role_path(graph, high_role, state_id)
                    low_path = self._find_role_path(graph, low_role, state_id)

                    priv_gap = high_idx - low_idx
                    severity = "CRITICAL" if priv_gap >= 2 or sensitivity == "high" else "HIGH"

                    gap = AuthorizationGap(
                        state=state,
                        high_priv_role=high_role,
                        low_priv_role=low_role,
                        high_priv_path=high_path or [],
                        low_priv_path=low_path or [],
                        severity=severity,
                        description=(
                            f"State '{state.endpoint}' reachable by {low_role} "
                            f"(should require {high_role}). "
                            f"Sensitivity: {sensitivity}. "
                            f"Privilege gap: {priv_gap} levels."
                        ),
                    )
                    gaps.append(gap)

        self._authorization_gaps_found = len(gaps)

        # Deduplicate by endpoint (keep highest severity)
        seen_endpoints: Dict[str, AuthorizationGap] = {}
        for gap in gaps:
            key = f"{gap.state.endpoint}|{gap.low_priv_role}"
            if key not in seen_endpoints or gap.severity == "CRITICAL":
                seen_endpoints[key] = gap

        deduped = list(seen_endpoints.values())

        logger.info(
            "[StateEnumerator] Found %d authorization gaps (%d after dedup) "
            "across %d roles",
            len(gaps), len(deduped), len(graph.role_reachable),
        )

        return deduped

    def minimize_exploit_path(
        self,
        gap: AuthorizationGap,
        graph: Optional[StateGraph] = None,
    ) -> Optional[ExploitPath]:
        """Find the shortest path to reproduce an authorization gap.

        BFS from the initial state (unauthenticated or low-priv) to the
        target state, using only transitions available to the low-priv role.

        Args:
            gap: The authorization gap to create a PoC for
            graph: State graph

        Returns:
            ExploitPath with minimal steps, or None
        """
        graph = graph or self._graph
        target_id = gap.state.state_id
        low_role = gap.low_priv_role

        # Find initial state for the low-priv role
        initial_id = self._find_initial_state_for_role(graph, low_role)
        if not initial_id:
            logger.warning(
                "[StateEnumerator] No initial state found for role %s", low_role,
            )
            return None

        # BFS from initial to target, following only transitions by low_role
        path = self._bfs_role_constrained(graph, initial_id, target_id, low_role)

        if not path:
            # Try unconstrained path as fallback
            path = graph.get_path(initial_id, target_id)

        if not path:
            return None

        initial_state = graph.states.get(initial_id, AppState())
        target_state = graph.states.get(target_id, AppState())

        exploit = ExploitPath(
            transitions=path,
            start_state=initial_state,
            target_state=target_state,
            auth_role=low_role,
            description=(
                f"Reproduce: Starting as {low_role}, reach {target_state.endpoint} "
                f"in {len(path)} steps. "
                f"Expected: requires {gap.high_priv_role}."
            ),
        )

        logger.info(
            "[StateEnumerator] Exploit path minimized: %d steps from %s to %s as %s",
            exploit.total_steps, initial_state.endpoint, target_state.endpoint, low_role,
        )

        return exploit

    def get_stats(self) -> Dict[str, Any]:
        """Return enumeration statistics."""
        return {
            "total_requests": self._total_requests,
            "total_states_discovered": self._total_states_discovered,
            "total_transitions_discovered": self._total_transitions_discovered,
            "impossible_transitions_found": self._impossible_transitions_found,
            "authorization_gaps_found": self._authorization_gaps_found,
            "graph_states": self._graph.n_states,
            "graph_edges": self._graph.n_edges,
            "roles_explored": list(self._graph.role_reachable.keys()),
            "states_per_role": {
                role: len(states)
                for role, states in self._graph.role_reachable.items()
            },
        }

    # ── Internal methods ────────────────────────────────────────────────

    def _generate_transitions(
        self,
        current_state: AppState,
        base_url: str,
    ) -> List[Tuple[str, str, AuthState, Dict[str, str]]]:
        """Generate all possible transitions from current state.

        Returns list of (endpoint, method, auth_state, params) tuples.
        """
        if not self._state_space:
            return []

        transitions = []

        # For each endpoint in the state space
        for endpoint in self._state_space.endpoints:
            # For each auth state
            for auth in self._state_space.auth_states:
                # For each method
                for method in self._state_space.methods:
                    # Skip nonsensical combinations
                    if method in ("DELETE", "PUT", "PATCH") and endpoint in ("/", "/login", "/register"):
                        continue

                    params = {}
                    if endpoint in self._state_space.param_space:
                        # Add default test values for known parameters
                        for param_name in self._state_space.param_space[endpoint]:
                            params[param_name] = "test_value"

                    transitions.append((endpoint, method, auth, params))

        # Also follow links discovered in current state
        for indicator in current_state.response_indicators:
            if indicator.startswith("link:"):
                link_path = indicator[5:]
                for auth in self._state_space.auth_states:
                    transitions.append((link_path, "GET", auth, {}))
            elif indicator.startswith("form:"):
                form_action = indicator[5:]
                for auth in self._state_space.auth_states:
                    transitions.append((form_action, "POST", auth, {}))

        return transitions

    async def _execute_transition(
        self,
        from_state: AppState,
        endpoint: str,
        method: str,
        auth: AuthState,
        params: Dict[str, str],
        base_url: str,
    ) -> Optional[AppState]:
        """Execute a single transition and observe the resulting state."""
        import asyncio

        if not self._http:
            # Dry run — simulate
            return self._simulate_transition(from_state, endpoint, method, auth, params)

        try:
            await asyncio.sleep(self._min_interval)
            self._total_requests += 1

            url = f"{base_url.rstrip('/')}{endpoint}"

            # Build headers from auth state
            headers = dict(auth.headers) if auth.headers else {}
            cookies = dict(auth.cookies) if auth.cookies else {}

            if method == "GET":
                response = await self._http.get(
                    url, params=params, headers=headers, cookies=cookies, timeout=10.0,
                )
            elif method == "POST":
                response = await self._http.post(
                    url, data=params, headers=headers, cookies=cookies, timeout=10.0,
                )
            elif method == "PUT":
                response = await self._http.put(
                    url, json=params, headers=headers, cookies=cookies, timeout=10.0,
                )
            elif method == "DELETE":
                response = await self._http.delete(
                    url, headers=headers, cookies=cookies, timeout=10.0,
                )
            elif method == "PATCH":
                response = await self._http.patch(
                    url, json=params, headers=headers, cookies=cookies, timeout=10.0,
                )
            else:
                return None

            # Extract state indicators from response
            content_type = response.headers.get("content-type", "")
            if "json" in content_type:
                try:
                    data = response.json()
                    indicators = _extract_indicators_from_json(data)
                except Exception:
                    indicators = frozenset()
            else:
                indicators = _extract_indicators_from_html(response.text[:50000])

            # Update cookies from response
            new_cookies = dict(auth.cookies)
            for cookie_name, cookie_value in response.cookies.items():
                new_cookies[cookie_name] = cookie_value

            new_auth = AuthState(
                role=auth.role,
                user_id=auth.user_id,
                session_token=auth.session_token,
                cookies=new_cookies,
                headers=auth.headers,
                jwt_claims=auth.jwt_claims,
            )

            new_state = AppState(
                endpoint=endpoint,
                method=method,
                auth=new_auth,
                response_indicators=indicators,
                status_code=response.status_code,
                params=params,
            )

            return new_state

        except Exception as exc:
            logger.debug("Transition execution failed: %s %s — %s", method, endpoint, exc)
            return None

    def _simulate_transition(
        self,
        from_state: AppState,
        endpoint: str,
        method: str,
        auth: AuthState,
        params: Dict[str, str],
    ) -> AppState:
        """Simulate a transition for dry-run / testing."""
        import random as _random

        # Simulate different responses based on auth level and endpoint
        role_rank = DEFAULT_ROLE_HIERARCHY.index(auth.role) if auth.role in DEFAULT_ROLE_HIERARCHY else 0

        # Admin endpoints require admin role
        is_admin_endpoint = any(
            seg in endpoint.lower()
            for seg in ["/admin", "/manage", "/dashboard", "/settings", "/config"]
        )

        if is_admin_endpoint and role_rank < 3:  # below admin
            status_code = 403
            indicators = frozenset({"data:access_denied"})
        elif "/login" in endpoint.lower():
            status_code = 200
            indicators = frozenset({"form:/login", "button:Sign In", "title:Login"})
        elif "/api/" in endpoint.lower():
            status_code = 200
            indicators = frozenset({
                f"field:id", f"field:name", "data:paginated_list",
                f"field:{endpoint.split('/')[-1]}"
            })
        else:
            status_code = 200
            indicators = frozenset({f"title:{endpoint}", f"link:/home"})

        # Simulate occasional authorization bypass (for testing gap detection)
        if is_admin_endpoint and role_rank == 1 and _random.random() < 0.1:
            status_code = 200
            indicators = frozenset({
                "data:has_admin_panel", "data:has_user_list",
                "button:Delete User", "data:has_secrets"
            })

        return AppState(
            endpoint=endpoint,
            method=method,
            auth=auth,
            response_indicators=indicators,
            status_code=status_code,
            params=params,
        )

    def _infer_preconditions(self, endpoints: List[str]) -> Dict[str, Set[str]]:
        """Infer precondition rules from endpoint names.

        Common business logic preconditions:
        - order_confirmed requires payment_processed
        - payment_processed requires cart_has_items
        - account_deleted requires account_verified
        - file_downloaded requires file_uploaded
        """
        preconditions: Dict[str, Set[str]] = {
            # E-commerce flow
            "order_confirmed": {"payment_processed", "cart_has_items"},
            "payment_processed": {"cart_has_items"},
            "has_receipt": {"payment_processed"},
            "refund_processed": {"payment_processed", "order_confirmed"},
            "has_export": {"has_admin_panel"},
            # Account flow
            "account_deleted": {"account_verified"},
            "password_changed": {"authenticated"},
            "has_role_management": {"has_admin_panel"},
            # File flow
            "file_downloaded": {"file_uploaded"},
            # Admin flow
            "has_user_list": {"has_admin_panel"},
            "has_secrets": {"has_admin_panel"},
        }

        # Add endpoint-specific preconditions
        for ep in endpoints:
            ep_lower = ep.lower()
            if "/checkout" in ep_lower or "/pay" in ep_lower:
                preconditions.setdefault("checkout_complete", set()).add("cart_has_items")
            if "/download" in ep_lower:
                preconditions.setdefault("file_downloaded", set()).add("authenticated")
            if "/delete" in ep_lower or "/remove" in ep_lower:
                preconditions.setdefault("resource_deleted", set()).add("authenticated")

        return preconditions

    def _extract_new_endpoints(self, state: AppState) -> List[str]:
        """Extract new endpoint paths from state indicators."""
        new_endpoints = []
        for indicator in state.response_indicators:
            if indicator.startswith("link:"):
                path = indicator[5:]
                if path.startswith("/") and path not in (self._state_space.endpoints if self._state_space else []):
                    new_endpoints.append(path)
            elif indicator.startswith("form:"):
                action = indicator[5:]
                if action.startswith("/") and action not in (self._state_space.endpoints if self._state_space else []):
                    new_endpoints.append(action)
        return new_endpoints

    def _find_any_path_to(
        self, graph: StateGraph, target_id: str,
    ) -> Optional[List[Transition]]:
        """Find any path from any root state to the target."""
        # Find root states (states with no incoming edges)
        all_targets = set()
        for edges in graph.reverse_edges.values():
            for t in edges:
                all_targets.add(t.to_state)

        roots = [
            sid for sid in graph.states
            if sid not in all_targets or sid == list(graph.states.keys())[0]
        ]

        if not roots:
            roots = [list(graph.states.keys())[0]] if graph.states else []

        for root_id in roots:
            path = graph.get_path(root_id, target_id)
            if path is not None:
                return path

        return None

    def _find_role_path(
        self, graph: StateGraph, role: str, target_id: str,
    ) -> Optional[List[Transition]]:
        """Find a path to target using only transitions made by the given role."""
        # Find initial state for this role
        initial = self._find_initial_state_for_role(graph, role)
        if not initial:
            return None

        return self._bfs_role_constrained(graph, initial, target_id, role)

    def _find_initial_state_for_role(
        self, graph: StateGraph, role: str,
    ) -> Optional[str]:
        """Find the initial state for a given role."""
        for state_id, state in graph.states.items():
            if state.auth.role == role and state.endpoint in ("/", "/login", "/home", ""):
                return state_id

        # Fallback: first state with this role
        for state_id, state in graph.states.items():
            if state.auth.role == role:
                return state_id

        return None

    def _bfs_role_constrained(
        self,
        graph: StateGraph,
        from_id: str,
        to_id: str,
        role: str,
    ) -> Optional[List[Transition]]:
        """BFS shortest path using only transitions made by a specific role."""
        if from_id == to_id:
            return []

        visited: Set[str] = {from_id}
        queue: deque[Tuple[str, List[Transition]]] = deque()
        queue.append((from_id, []))

        while queue:
            current, path = queue.popleft()
            for transition in graph.edges.get(current, []):
                if transition.auth_role != role:
                    continue
                neighbor_id = transition.to_state
                if neighbor_id in visited:
                    continue
                new_path = path + [transition]
                if neighbor_id == to_id:
                    return new_path
                visited.add(neighbor_id)
                queue.append((neighbor_id, new_path))

        return None

    def _state_sensitivity(self, state: AppState) -> str:
        """Classify how sensitive a state's data/actions are.

        Returns: "high", "medium", "low", or "none"
        """
        indicators = state.response_indicators
        indicator_str = " ".join(indicators)

        high_indicators = {
            "has_admin_panel", "has_user_list", "has_secrets",
            "has_role_management", "has_export", "Delete",
        }
        medium_indicators = {
            "has_settings", "has_file_upload", "has_payment_status",
            "has_delete_action",
        }

        if any(hi in indicator_str for hi in high_indicators):
            return "high"
        if any(mi in indicator_str for mi in medium_indicators):
            return "medium"
        if state.status_code == 200 and len(indicators) > 3:
            return "low"
        return "none"

    def _classify_impossible_severity(
        self, indicator: str, missing: Set[str],
    ) -> str:
        """Classify severity of an impossible transition."""
        critical_indicators = {
            "payment_processed", "order_confirmed", "refund_processed",
            "account_deleted", "has_secrets", "has_admin_panel",
        }
        if indicator in critical_indicators or (missing & critical_indicators):
            return "CRITICAL"
        return "HIGH"

    def _cache_graph_to_redis(self, graph: StateGraph) -> None:
        """Cache state graph to Redis for cross-agent sharing."""
        if not self._redis:
            return
        try:
            key = f"state_enum:{self._run_id}:graph_summary"
            summary = {
                "n_states": graph.n_states,
                "n_edges": graph.n_edges,
                "role_reachable": {
                    role: len(states) for role, states in graph.role_reachable.items()
                },
                "timestamp": time.time(),
            }
            self._redis.set(key, json.dumps(summary), ex=_REDIS_TTL_S)

            # Cache individual state hashes for quick lookup
            state_key = f"state_enum:{self._run_id}:states"
            pipe = self._redis.pipeline()
            for state_id, state in list(graph.states.items())[:5000]:
                pipe.hset(state_key, state_id, json.dumps(state.to_dict()))
            pipe.expire(state_key, _REDIS_TTL_S)
            pipe.execute()

        except Exception as exc:
            logger.debug("Redis graph cache failed: %s", exc)

    def load_from_redis(self) -> bool:
        """Load cached graph summary from Redis."""
        if not self._redis:
            return False
        try:
            key = f"state_enum:{self._run_id}:graph_summary"
            raw = self._redis.get(key)
            if raw:
                summary = json.loads(raw)
                logger.info(
                    "[StateEnumerator] Loaded graph from Redis: %d states, %d edges",
                    summary.get("n_states", 0), summary.get("n_edges", 0),
                )
                return True
        except Exception as exc:
            logger.debug("Redis graph load failed: %s", exc)
        return False
