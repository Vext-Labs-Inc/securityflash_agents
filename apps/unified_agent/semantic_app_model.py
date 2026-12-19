"""
Semantic Application Model — Build a live understanding of target business logic.

Current agents see individual endpoints as isolated targets. They don't understand
that POST /transfer, GET /balance, and PUT /limits are part of a "banking" domain
with entities (User, Account, Transaction) and trust boundaries (user-controlled
amount flows into server-side balance deduction).

This module constructs a semantic model of the target application in real time:

1. Entity Extraction — Discover domain objects from API schemas and responses
2. Data Flow Mapping — Track how data moves between endpoints and entities
3. Trust Boundary Identification — Find where user-controlled data crosses into
   trusted context (the exact points where injection/logic flaws live)
4. Business Logic Hypothesis Generation — "What if amount is negative?
   What if from_account belongs to another user? Race condition on balance check?"
5. Impact-Based Prioritisation — Payment race condition > about page XSS

This transforms the agent from "try every payload on every parameter" to
"understand the application's business logic and attack its assumptions."

Redis keys:
  sem_model:{run_id}:entities       — Hash of entity_name → JSON
  sem_model:{run_id}:flows          — List of data flow edges (JSON)
  sem_model:{run_id}:hypotheses     — Sorted set of hypothesis_id → score
  sem_model:{run_id}:endpoints      — Hash of endpoint_key → JSON

Feature flag: VEXT_SEMANTIC_MODEL_ENABLED (default false)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4

logger = logging.getLogger(__name__)

SEMANTIC_MODEL_ENABLED = os.getenv(
    "VEXT_SEMANTIC_MODEL_ENABLED", "false"
).lower() in ("true", "1", "yes")

_REDIS_TTL_S = 7200  # 2 hours — same as IntelligenceStore / TechniqueGraph
_MAX_ENTITIES = 200
_MAX_FLOWS = 500
_MAX_HYPOTHESES = 100


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EntityType(str, Enum):
    USER = "user"
    ACCOUNT = "account"
    TRANSACTION = "transaction"
    FILE = "file"
    SESSION = "session"
    PRODUCT = "product"
    ORDER = "order"
    PAYMENT = "payment"
    ROLE = "role"
    RESOURCE = "resource"
    UNKNOWN = "unknown"


class TrustLevel(str, Enum):
    """How much the system trusts data associated with this entity."""
    USER_CONTROLLED = "user_controlled"    # Directly from user input
    DERIVED = "derived"                    # Computed from user input
    SYSTEM_TRUSTED = "system_trusted"      # Server-side only
    EXTERNAL = "external"                  # From third-party service


class DataSensitivity(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    SECRET = "secret"              # PII, credentials, payment data


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ApplicationEntity:
    """A domain entity discovered from the target application."""
    entity_type: EntityType = EntityType.UNKNOWN
    name: str = ""
    fields: List[str] = field(default_factory=list)
    relationships: Dict[str, str] = field(default_factory=dict)  # entity_name → relationship_type
    trust_level: TrustLevel = TrustLevel.USER_CONTROLLED
    data_sensitivity: DataSensitivity = DataSensitivity.INTERNAL
    discovered_from: str = ""          # endpoint where first seen
    discovered_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["entity_type"] = self.entity_type.value
        d["trust_level"] = self.trust_level.value
        d["data_sensitivity"] = self.data_sensitivity.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ApplicationEntity":
        d = dict(d)
        d["entity_type"] = EntityType(d.get("entity_type", "unknown"))
        d["trust_level"] = TrustLevel(d.get("trust_level", "user_controlled"))
        d["data_sensitivity"] = DataSensitivity(d.get("data_sensitivity", "internal"))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class DataFlowEdge:
    """A data flow between two entities through an endpoint."""
    flow_id: str = ""
    source_entity: str = ""
    dest_entity: str = ""
    through_endpoint: str = ""         # e.g. "POST /api/transfer"
    transformation: str = ""           # e.g. "amount validated, balance deducted"
    trust_boundary_crossed: bool = False
    data_fields: List[str] = field(default_factory=list)  # which fields flow
    auth_required: bool = False
    discovered_at: float = 0.0

    def __post_init__(self):
        if not self.flow_id:
            self.flow_id = f"flow-{uuid4().hex[:12]}"
        if not self.discovered_at:
            self.discovered_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DataFlowEdge":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class TrustBoundary:
    """A point where data crosses from user-controlled to trusted context."""
    boundary_id: str = ""
    source_trust: TrustLevel = TrustLevel.USER_CONTROLLED
    dest_trust: TrustLevel = TrustLevel.SYSTEM_TRUSTED
    endpoint: str = ""
    fields_crossing: List[str] = field(default_factory=list)
    validation_observed: str = ""      # what validation we've seen (if any)
    bypass_potential: str = ""         # initial assessment
    severity_if_bypassed: str = "MEDIUM"

    def __post_init__(self):
        if not self.boundary_id:
            self.boundary_id = f"tb-{uuid4().hex[:12]}"


@dataclass
class LogicFlawHypothesis:
    """A hypothesis about a potential business logic vulnerability."""
    hypothesis_id: str = ""
    title: str = ""
    description: str = ""
    attack_type: str = ""              # "negative_amount", "race_condition", "idor", "state_bypass"
    target_endpoint: str = ""
    target_fields: List[str] = field(default_factory=list)
    trust_boundary_id: str = ""
    business_impact: str = ""          # human-readable impact
    impact_score: float = 0.0          # 0-10 scale
    test_plan: str = ""                # concrete steps to test
    status: str = "untested"           # untested, testing, confirmed, rejected
    created_at: float = 0.0

    def __post_init__(self):
        if not self.hypothesis_id:
            self.hypothesis_id = f"hyp-{uuid4().hex[:12]}"
        if not self.created_at:
            self.created_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EndpointProfile:
    """Accumulated knowledge about a single API endpoint."""
    endpoint_key: str = ""             # "METHOD /path"
    method: str = ""
    path: str = ""
    request_schema: Dict[str, Any] = field(default_factory=dict)
    response_schema: Dict[str, Any] = field(default_factory=dict)
    observed_behaviors: List[str] = field(default_factory=list)
    auth_required: bool = False
    content_types: List[str] = field(default_factory=list)
    interaction_count: int = 0
    last_seen: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Cipher prompt templates
# ---------------------------------------------------------------------------

_BUSINESS_LOGIC_PROMPT = """You are analyzing a web application's API to understand its business logic.

Based on the following discovered endpoints and their request/response schemas, describe:

1. ENTITIES: What domain objects exist (User, Account, Transaction, Product, etc.)? List their fields and relationships.
2. DATA FLOWS: How does data move between entities through these endpoints?
3. TRUST BOUNDARIES: Where does user-controlled data cross into trusted server-side context?
4. STATE TRANSITIONS: What state machines exist (e.g., Order: created→paid→shipped→delivered)?
5. AUTHORIZATION MODEL: How does the app control who can do what?

Respond in JSON with keys: entities, data_flows, trust_boundaries, state_transitions, auth_model.

ENDPOINTS:
{endpoints_json}

OBSERVED BEHAVIORS:
{behaviors_text}
"""

_LOGIC_FLAW_PROMPT = """You are a security researcher analyzing trust boundaries in a web application.

For each trust boundary below, generate specific logic flaw hypotheses. Think like an attacker:
- What if a numeric value is negative, zero, or extremely large?
- What if an ID references another user's resource? (IDOR)
- What if two operations happen simultaneously? (race condition)
- What if a multi-step process is done out of order? (state bypass)
- What if optional fields contain unexpected types?
- What if a discount/coupon is applied multiple times?
- What if the same action is replayed?

For each hypothesis, provide:
- title: short name
- attack_type: one of [negative_value, race_condition, idor, state_bypass, type_confusion, replay, mass_assignment, privilege_escalation, business_logic_bypass]
- target_endpoint: which endpoint to test
- target_fields: which fields to manipulate
- business_impact: what damage if exploited
- impact_score: 1-10 (10 = full account takeover / financial loss)
- test_plan: concrete steps to test this

Respond as a JSON array of hypothesis objects.

TRUST BOUNDARIES:
{boundaries_json}

APPLICATION ENTITIES:
{entities_json}

DATA FLOWS:
{flows_json}
"""

_IMPACT_RANKING_PROMPT = """Rank these vulnerability hypotheses by REAL business impact.

Consider:
- Financial loss potential (payment/transfer bugs > display bugs)
- Data exposure scope (all users > single user)
- Regulatory impact (PII breach, PCI DSS violation)
- Exploitation complexity (lower = higher priority)
- Bounty program typical payouts for this vuln class

Return a JSON array of objects with: hypothesis_id, adjusted_score (1-10), reasoning (one sentence).

HYPOTHESES:
{hypotheses_json}

APPLICATION CONTEXT:
{app_context}
"""


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SemanticApplicationModel:
    """
    Builds and maintains a live semantic model of the target application.

    Used by AGISecurityAgent to understand business logic and generate
    high-impact attack hypotheses instead of blind fuzzing.

    All state is stored in Redis (with local fallback) so multiple agents
    in the same run share the model.
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        redis_client: Any = None,
        cipher_client: Any = None,
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client
        self._cipher = cipher_client

        # Local state (used when Redis unavailable, or as cache)
        self._entities: Dict[str, ApplicationEntity] = {}
        self._flows: List[DataFlowEdge] = []
        self._endpoints: Dict[str, EndpointProfile] = {}
        self._trust_boundaries: List[TrustBoundary] = []
        self._hypotheses: Dict[str, LogicFlawHypothesis] = {}

        self._model_built = False
        self._last_build_iteration = 0

    # ── Redis key helpers ────────────────────────────────────────

    def _key(self, suffix: str) -> str:
        return f"sem_model:{self._run_id}:{suffix}"

    # ── Endpoint ingestion (called after each API interaction) ───

    def ingest_endpoint(
        self,
        endpoint: str,
        method: str,
        request_schema: Optional[Dict[str, Any]] = None,
        response_schema: Optional[Dict[str, Any]] = None,
        behavior: str = "",
    ) -> None:
        """
        Update the model with information from a single API interaction.

        Called from _perceive() after every browser/CLI action that touches
        an HTTP endpoint. Accumulates schemas and behaviors for later
        business logic analysis.
        """
        if not SEMANTIC_MODEL_ENABLED:
            return

        endpoint_key = f"{method.upper()} {endpoint}"
        profile = self._endpoints.get(endpoint_key)

        if profile is None:
            profile = EndpointProfile(
                endpoint_key=endpoint_key,
                method=method.upper(),
                path=endpoint,
            )
            self._endpoints[endpoint_key] = profile

        # Merge schemas (accumulate fields seen across interactions)
        if request_schema:
            profile.request_schema = _merge_schemas(
                profile.request_schema, request_schema,
            )
        if response_schema:
            profile.response_schema = _merge_schemas(
                profile.response_schema, response_schema,
            )

        if behavior and behavior not in profile.observed_behaviors:
            profile.observed_behaviors.append(behavior)
            # Cap observed behaviors to prevent unbounded growth
            if len(profile.observed_behaviors) > 20:
                profile.observed_behaviors = profile.observed_behaviors[-20:]

        profile.interaction_count += 1
        profile.last_seen = time.time()

        # Quick entity extraction from schemas (heuristic, fast)
        self._extract_entities_from_schema(endpoint_key, request_schema or {})
        self._extract_entities_from_schema(endpoint_key, response_schema or {})

        # Persist to Redis
        self._persist_endpoint(endpoint_key, profile)

    # ── Business Logic Model (Cipher-powered) ────────────────────

    async def build_business_logic_model(self) -> Dict[str, Any]:
        """
        Call Cipher to analyze all discovered endpoints and build a
        comprehensive business logic model.

        Should be called periodically (e.g., every 20 AGI loop iterations)
        once enough endpoints have been observed.
        """
        if not self._cipher:
            logger.warning("SemanticApplicationModel: no cipher client, skipping build")
            return {}

        if len(self._endpoints) < 2:
            logger.debug("SemanticApplicationModel: too few endpoints for model build")
            return {}

        # Prepare endpoint summaries for Cipher
        endpoints_json = json.dumps(
            {k: v.to_dict() for k, v in self._endpoints.items()},
            indent=2,
            default=str,
        )

        behaviors_text = ""
        for key, profile in self._endpoints.items():
            if profile.observed_behaviors:
                behaviors_text += f"\n{key}:\n"
                for b in profile.observed_behaviors[:5]:
                    behaviors_text += f"  - {b}\n"

        prompt = _BUSINESS_LOGIC_PROMPT.format(
            endpoints_json=endpoints_json[:8000],  # cap for context window
            behaviors_text=behaviors_text[:3000],
        )

        try:
            raw = await self._cipher.generate(
                prompt,
                temperature=0.2,
                max_tokens=4096,
                system="You are a security analyst building an application model. Respond only in valid JSON.",
            )
            model = _parse_json_response(raw)
            if not model:
                logger.warning("SemanticApplicationModel: Cipher returned non-JSON")
                return {}

            # Parse entities from Cipher output
            for ent_data in model.get("entities", []):
                entity = _parse_entity(ent_data)
                if entity and entity.name:
                    self._entities[entity.name] = entity
                    self._persist_entity(entity)

            # Parse data flows
            for flow_data in model.get("data_flows", []):
                flow = _parse_flow(flow_data)
                if flow:
                    self._flows.append(flow)

            # Parse trust boundaries
            for tb_data in model.get("trust_boundaries", []):
                tb = _parse_trust_boundary(tb_data)
                if tb:
                    self._trust_boundaries.append(tb)

            self._model_built = True
            logger.info(
                "SemanticApplicationModel built: %d entities, %d flows, %d trust boundaries",
                len(self._entities), len(self._flows), len(self._trust_boundaries),
            )
            return model

        except Exception as exc:
            logger.error("SemanticApplicationModel build failed: %s", exc, exc_info=True)
            return {}

    # ── Trust Boundary Identification ────────────────────────────

    def identify_trust_boundaries(self) -> List[TrustBoundary]:
        """
        Return all points where data crosses from user-controlled to
        trusted context.

        Uses both heuristic analysis (from ingested schemas) and
        Cipher-identified boundaries.
        """
        boundaries: List[TrustBoundary] = list(self._trust_boundaries)

        # Heuristic: any endpoint that accepts user input and stores/processes it
        for key, profile in self._endpoints.items():
            if profile.method in ("POST", "PUT", "PATCH"):
                req_fields = _extract_field_names(profile.request_schema)
                if req_fields:
                    # Check if any response field mirrors a request field
                    resp_fields = _extract_field_names(profile.response_schema)
                    stored_fields = [f for f in req_fields if f in resp_fields]

                    if stored_fields:
                        tb = TrustBoundary(
                            source_trust=TrustLevel.USER_CONTROLLED,
                            dest_trust=TrustLevel.SYSTEM_TRUSTED,
                            endpoint=key,
                            fields_crossing=stored_fields,
                            validation_observed="unknown",
                        )
                        # Avoid duplicates
                        existing_eps = {b.endpoint for b in boundaries}
                        if key not in existing_eps:
                            boundaries.append(tb)

        return boundaries

    # ── Logic Flaw Hypothesis Generation (Cipher-powered) ────────

    async def generate_logic_flaw_hypotheses(self) -> List[LogicFlawHypothesis]:
        """
        For each trust boundary, ask Cipher to generate specific
        business logic attack hypotheses.

        Returns hypotheses sorted by impact score (descending).
        """
        if not self._cipher:
            logger.warning("SemanticApplicationModel: no cipher client for hypothesis gen")
            return []

        boundaries = self.identify_trust_boundaries()
        if not boundaries:
            logger.debug("SemanticApplicationModel: no trust boundaries found")
            return []

        boundaries_json = json.dumps(
            [asdict(b) for b in boundaries[:20]],
            indent=2,
            default=str,
        )
        entities_json = json.dumps(
            {k: v.to_dict() for k, v in list(self._entities.items())[:30]},
            indent=2,
            default=str,
        )
        flows_json = json.dumps(
            [f.to_dict() for f in self._flows[:30]],
            indent=2,
            default=str,
        )

        prompt = _LOGIC_FLAW_PROMPT.format(
            boundaries_json=boundaries_json[:4000],
            entities_json=entities_json[:3000],
            flows_json=flows_json[:3000],
        )

        try:
            raw = await self._cipher.generate(
                prompt,
                temperature=0.4,
                max_tokens=4096,
                system="You are an expert bug bounty hunter. Generate creative but realistic attack hypotheses. Respond only in valid JSON array.",
            )
            hypotheses_data = _parse_json_response(raw)
            if not isinstance(hypotheses_data, list):
                hypotheses_data = hypotheses_data.get("hypotheses", []) if isinstance(hypotheses_data, dict) else []

            new_hypotheses: List[LogicFlawHypothesis] = []
            for h_data in hypotheses_data:
                hyp = _parse_hypothesis(h_data)
                if hyp:
                    self._hypotheses[hyp.hypothesis_id] = hyp
                    new_hypotheses.append(hyp)

            # Persist to Redis sorted set
            self._persist_hypotheses(new_hypotheses)

            logger.info(
                "SemanticApplicationModel: generated %d logic flaw hypotheses",
                len(new_hypotheses),
            )
            return sorted(new_hypotheses, key=lambda h: h.impact_score, reverse=True)

        except Exception as exc:
            logger.error("Hypothesis generation failed: %s", exc, exc_info=True)
            return []

    # ── Impact-Based Prioritisation (Cipher-powered) ─────────────

    async def prioritize_by_business_impact(
        self,
        app_context: str = "",
    ) -> List[LogicFlawHypothesis]:
        """
        Re-rank all hypotheses by real business impact using Cipher.

        Payment race conditions rank higher than about-page XSS.
        Returns hypotheses sorted by adjusted impact score.
        """
        if not self._cipher or not self._hypotheses:
            return sorted(
                self._hypotheses.values(),
                key=lambda h: h.impact_score,
                reverse=True,
            )

        untested = [
            h for h in self._hypotheses.values()
            if h.status == "untested"
        ]
        if not untested:
            return []

        hypotheses_json = json.dumps(
            [h.to_dict() for h in untested[:30]],
            indent=2,
            default=str,
        )

        context = app_context or self._build_app_context_summary()

        prompt = _IMPACT_RANKING_PROMPT.format(
            hypotheses_json=hypotheses_json[:6000],
            app_context=context[:2000],
        )

        try:
            raw = await self._cipher.generate(
                prompt,
                temperature=0.1,
                max_tokens=2048,
                system="You are a bug bounty triage expert. Rank by real-world business impact. Respond only in valid JSON array.",
            )
            rankings = _parse_json_response(raw)
            if not isinstance(rankings, list):
                rankings = rankings.get("rankings", []) if isinstance(rankings, dict) else []

            for r in rankings:
                hid = r.get("hypothesis_id", "")
                score = r.get("adjusted_score", 0)
                if hid in self._hypotheses and isinstance(score, (int, float)):
                    self._hypotheses[hid].impact_score = float(score)

            result = sorted(
                self._hypotheses.values(),
                key=lambda h: h.impact_score,
                reverse=True,
            )
            logger.info(
                "SemanticApplicationModel: prioritised %d hypotheses by business impact",
                len(result),
            )
            return list(result)

        except Exception as exc:
            logger.error("Impact prioritisation failed: %s", exc, exc_info=True)
            return sorted(
                self._hypotheses.values(),
                key=lambda h: h.impact_score,
                reverse=True,
            )

    # ── Query methods (for AGI loop integration) ─────────────────

    def get_top_hypotheses(self, n: int = 5) -> List[LogicFlawHypothesis]:
        """Return top N untested hypotheses by impact score."""
        untested = [
            h for h in self._hypotheses.values()
            if h.status == "untested"
        ]
        return sorted(untested, key=lambda h: h.impact_score, reverse=True)[:n]

    def mark_hypothesis_status(self, hypothesis_id: str, status: str) -> None:
        """Update hypothesis status: testing, confirmed, rejected."""
        if hypothesis_id in self._hypotheses:
            self._hypotheses[hypothesis_id].status = status

    def get_entities(self) -> Dict[str, ApplicationEntity]:
        """Return all discovered entities."""
        return dict(self._entities)

    def get_trust_boundaries(self) -> List[TrustBoundary]:
        """Return identified trust boundaries."""
        return self.identify_trust_boundaries()

    def get_model_summary(self) -> str:
        """Return a compact text summary for injection into agent prompts."""
        parts = []
        if self._entities:
            parts.append(f"Entities ({len(self._entities)}): " + ", ".join(self._entities.keys()))
        if self._flows:
            parts.append(f"Data flows ({len(self._flows)}): " + "; ".join(
                f"{f.source_entity}->{f.dest_entity} via {f.through_endpoint}"
                for f in self._flows[:10]
            ))
        boundaries = self.identify_trust_boundaries()
        if boundaries:
            parts.append(f"Trust boundaries ({len(boundaries)}): " + "; ".join(
                f"{b.endpoint} [{','.join(b.fields_crossing[:3])}]"
                for b in boundaries[:10]
            ))
        top_hyps = self.get_top_hypotheses(5)
        if top_hyps:
            parts.append("Top hypotheses: " + "; ".join(
                f"{h.title} (impact={h.impact_score:.1f})"
                for h in top_hyps
            ))
        return "\n".join(parts) if parts else "No semantic model built yet."

    # ── Persistence helpers ──────────────────────────────────────

    def _persist_endpoint(self, key: str, profile: EndpointProfile) -> None:
        if not self._redis:
            return
        try:
            self._redis.hset(
                self._key("endpoints"),
                key,
                json.dumps(profile.to_dict(), default=str),
            )
            self._redis.expire(self._key("endpoints"), _REDIS_TTL_S)
        except Exception as exc:
            logger.debug("Redis endpoint persist failed: %s", exc)

    def _persist_entity(self, entity: ApplicationEntity) -> None:
        if not self._redis:
            return
        try:
            self._redis.hset(
                self._key("entities"),
                entity.name,
                json.dumps(entity.to_dict(), default=str),
            )
            self._redis.expire(self._key("entities"), _REDIS_TTL_S)
        except Exception as exc:
            logger.debug("Redis entity persist failed: %s", exc)

    def _persist_hypotheses(self, hypotheses: List[LogicFlawHypothesis]) -> None:
        if not self._redis or not hypotheses:
            return
        try:
            members = {
                json.dumps(h.to_dict(), default=str): h.impact_score
                for h in hypotheses
            }
            self._redis.zadd(self._key("hypotheses"), members)
            self._redis.expire(self._key("hypotheses"), _REDIS_TTL_S)
        except Exception as exc:
            logger.debug("Redis hypotheses persist failed: %s", exc)

    def load_from_redis(self) -> None:
        """Load existing model state from Redis (e.g., on agent restart)."""
        if not self._redis:
            return
        try:
            # Load entities
            raw_entities = self._redis.hgetall(self._key("entities"))
            for name, raw in raw_entities.items():
                try:
                    self._entities[name] = ApplicationEntity.from_dict(json.loads(raw))
                except Exception:
                    pass

            # Load endpoints
            raw_endpoints = self._redis.hgetall(self._key("endpoints"))
            for key, raw in raw_endpoints.items():
                try:
                    d = json.loads(raw)
                    self._endpoints[key] = EndpointProfile(**{
                        k: v for k, v in d.items()
                        if k in EndpointProfile.__dataclass_fields__
                    })
                except Exception:
                    pass

            if self._entities:
                self._model_built = True
                logger.info(
                    "SemanticApplicationModel loaded from Redis: %d entities, %d endpoints",
                    len(self._entities), len(self._endpoints),
                )
        except Exception as exc:
            logger.debug("Redis model load failed: %s", exc)

    # ── Private helpers ──────────────────────────────────────────

    def _extract_entities_from_schema(
        self,
        endpoint_key: str,
        schema: Dict[str, Any],
    ) -> None:
        """
        Heuristic entity extraction from JSON schemas.

        Looks for common patterns:
        - Fields named "user_id", "account_id" → entity references
        - Nested objects → potential entities
        - Arrays of objects → collection relationships
        """
        if not schema:
            return

        for field_name, field_info in schema.items():
            # Detect entity references from *_id fields
            if field_name.endswith("_id") and len(field_name) > 3:
                entity_name = field_name[:-3]  # "user_id" → "user"
                normalized = entity_name.lower().replace("-", "_")

                # Map to EntityType
                entity_type = _guess_entity_type(normalized)
                if normalized not in self._entities and len(self._entities) < _MAX_ENTITIES:
                    self._entities[normalized] = ApplicationEntity(
                        entity_type=entity_type,
                        name=normalized,
                        fields=[field_name],
                        discovered_from=endpoint_key,
                        discovered_at=time.time(),
                    )

            # Detect nested objects as potential entities
            if isinstance(field_info, dict) and field_info:
                entity_name = field_name.lower().replace("-", "_")
                entity_type = _guess_entity_type(entity_name)
                if entity_name not in self._entities and len(self._entities) < _MAX_ENTITIES:
                    nested_fields = list(field_info.keys())[:20]
                    self._entities[entity_name] = ApplicationEntity(
                        entity_type=entity_type,
                        name=entity_name,
                        fields=nested_fields,
                        discovered_from=endpoint_key,
                        discovered_at=time.time(),
                    )
                elif entity_name in self._entities:
                    # Merge new fields
                    existing = self._entities[entity_name]
                    new_fields = [
                        f for f in field_info.keys()
                        if f not in existing.fields
                    ]
                    existing.fields.extend(new_fields[:20])

    def _build_app_context_summary(self) -> str:
        """Build a compact application context string for Cipher prompts."""
        parts = [f"Endpoints discovered: {len(self._endpoints)}"]
        if self._entities:
            parts.append(f"Entities: {', '.join(list(self._entities.keys())[:15])}")
        write_endpoints = [
            k for k, v in self._endpoints.items()
            if v.method in ("POST", "PUT", "PATCH", "DELETE")
        ]
        if write_endpoints:
            parts.append(f"Write endpoints: {', '.join(write_endpoints[:10])}")
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _merge_schemas(
    existing: Dict[str, Any],
    new: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge two JSON-like schema dicts, accumulating field info."""
    merged = dict(existing)
    for k, v in new.items():
        if k not in merged:
            merged[k] = v
        elif isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _merge_schemas(merged[k], v)
    return merged


def _extract_field_names(schema: Dict[str, Any], prefix: str = "") -> List[str]:
    """Recursively extract field names from a schema dict."""
    fields = []
    for k, v in schema.items():
        full = f"{prefix}.{k}" if prefix else k
        fields.append(full)
        if isinstance(v, dict):
            fields.extend(_extract_field_names(v, full))
    return fields


def _guess_entity_type(name: str) -> EntityType:
    """Map a field/entity name to an EntityType via keyword matching."""
    name_lower = name.lower()
    type_map = {
        "user": EntityType.USER,
        "account": EntityType.ACCOUNT,
        "transaction": EntityType.TRANSACTION,
        "transfer": EntityType.TRANSACTION,
        "payment": EntityType.PAYMENT,
        "file": EntityType.FILE,
        "upload": EntityType.FILE,
        "document": EntityType.FILE,
        "session": EntityType.SESSION,
        "product": EntityType.PRODUCT,
        "item": EntityType.PRODUCT,
        "order": EntityType.ORDER,
        "role": EntityType.ROLE,
        "permission": EntityType.ROLE,
    }
    for keyword, etype in type_map.items():
        if keyword in name_lower:
            return etype
    return EntityType.RESOURCE


def _parse_json_response(raw: str) -> Any:
    """Extract JSON from a Cipher response, handling markdown fences."""
    text = raw.strip()
    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json) and last line (```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON array or object in the text
        for start_char, end_char in [("[", "]"), ("{", "}")]:
            start_idx = text.find(start_char)
            end_idx = text.rfind(end_char)
            if start_idx != -1 and end_idx > start_idx:
                try:
                    return json.loads(text[start_idx:end_idx + 1])
                except json.JSONDecodeError:
                    continue
    return {}


def _parse_entity(data: Dict[str, Any]) -> Optional[ApplicationEntity]:
    """Parse an entity from Cipher JSON output."""
    try:
        name = data.get("name", data.get("entity_name", ""))
        if not name:
            return None
        etype = _guess_entity_type(name)
        fields = data.get("fields", data.get("attributes", []))
        if isinstance(fields, dict):
            fields = list(fields.keys())
        rels = data.get("relationships", {})
        if isinstance(rels, list):
            rels = {r.get("target", f"rel_{i}"): r.get("type", "related") for i, r in enumerate(rels) if isinstance(r, dict)}
        return ApplicationEntity(
            entity_type=etype,
            name=name.lower().replace(" ", "_"),
            fields=fields[:30] if isinstance(fields, list) else [],
            relationships=rels if isinstance(rels, dict) else {},
            discovered_at=time.time(),
        )
    except Exception:
        return None


def _parse_flow(data: Dict[str, Any]) -> Optional[DataFlowEdge]:
    """Parse a data flow edge from Cipher JSON output."""
    try:
        source = data.get("source", data.get("source_entity", ""))
        dest = data.get("destination", data.get("dest_entity", data.get("target", "")))
        if not source or not dest:
            return None
        return DataFlowEdge(
            source_entity=source,
            dest_entity=dest,
            through_endpoint=data.get("endpoint", data.get("through_endpoint", "")),
            transformation=data.get("transformation", ""),
            trust_boundary_crossed=data.get("trust_boundary_crossed", False),
            data_fields=data.get("fields", data.get("data_fields", [])),
        )
    except Exception:
        return None


def _parse_trust_boundary(data: Dict[str, Any]) -> Optional[TrustBoundary]:
    """Parse a trust boundary from Cipher JSON output."""
    try:
        endpoint = data.get("endpoint", "")
        fields = data.get("fields", data.get("fields_crossing", []))
        if not endpoint:
            return None
        return TrustBoundary(
            endpoint=endpoint,
            fields_crossing=fields if isinstance(fields, list) else [],
            validation_observed=data.get("validation", data.get("validation_observed", "")),
            severity_if_bypassed=data.get("severity", "MEDIUM"),
        )
    except Exception:
        return None


def _parse_hypothesis(data: Dict[str, Any]) -> Optional[LogicFlawHypothesis]:
    """Parse a hypothesis from Cipher JSON output."""
    try:
        title = data.get("title", "")
        if not title:
            return None
        return LogicFlawHypothesis(
            title=title,
            description=data.get("description", ""),
            attack_type=data.get("attack_type", "business_logic_bypass"),
            target_endpoint=data.get("target_endpoint", ""),
            target_fields=data.get("target_fields", []),
            business_impact=data.get("business_impact", ""),
            impact_score=float(data.get("impact_score", 5.0)),
            test_plan=data.get("test_plan", ""),
        )
    except Exception:
        return None
