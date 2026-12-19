"""
AgentReplay v100 — Record, replay, and analyze entire agent sessions.

Every agent action, decision, tool call, browser step, and finding is
recorded to a JSONL stream. Replays allow:

  - Debugging: reproduce exactly what an agent did and why
  - Training:  convert good/bad decisions into CIPHER/CORTEX training examples
  - Analysis:  compare two runs on the same target to see which found more
  - Dashboard: timeline view and decision tree for the analyst UI

Architecture:
  AgentRecorder     — captures actions during a live run (fire-and-forget)
  AgentReplayer     — loads a past recording and replays it step by step
  ReplayDashboardData — formats recordings for the frontend timeline view

Storage:
  - Recording index: `agent_recordings` table via API (small metadata)
  - Full JSONL payloads: S3 at recordings/{run_id}/{agent_id}/recording.jsonl
  - Redis cache: recent recording metadata keyed by run_id for fast lookup
    Key: agent_recording:{run_id}:{agent_id}   TTL: 48 hours

JSONL format (one JSON object per line):
  {"ts": 1700000000.0, "step": 0, "type": "action"|"state"|"finding",
   "data": {...}}
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import httpx

logger = logging.getLogger(__name__)

_API_URL    = os.getenv("CONTROL_PLANE_INTERNAL_URL", "http://vext-api.vext.svc.cluster.local:8000").rstrip("/")
_INT_TOKEN  = os.getenv("INTERNAL_SERVICE_TOKEN", "")
_S3_BUCKET  = os.getenv("S3_BUCKET", "vext-evidence-prod-123456789012")
_REDIS_TTL  = 172800   # 48 hours


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RecordedAction:
    """A single timestep captured during an agent run."""
    step: int
    ts: float
    action_type: str          # "cli_tool", "browser", "finding", "llm_decision", "state"
    tool: str = ""
    target: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    response: str = ""        # truncated at 4KB
    response_code: Optional[int] = None
    decision_reasoning: str = ""   # LLM chain-of-thought
    brain_score: float = 0.0       # CORTEX policy network score
    cipher_response: str = ""      # CIPHER sidecar output if used
    finding: Optional[Dict[str, Any]] = None  # non-null when type=finding
    success: Optional[bool] = None
    duration_s: float = 0.0
    tags: List[str] = field(default_factory=list)

    def to_jsonl_line(self) -> str:
        d = asdict(self)
        return json.dumps(d, default=str)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RecordedAction":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class RecordingMeta:
    recording_id: str
    run_id: str
    agent_id: str
    target: str = ""
    tech_stack: str = ""
    findings_count: int = 0
    step_count: int = 0
    duration_s: float = 0.0
    agent_mode: str = ""      # "autonomous", "browser", "operator", etc.
    success: bool = False
    s3_key: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# AgentRecorder
# ---------------------------------------------------------------------------

class AgentRecorder:
    """
    Captures all agent actions during a live run.

    Usage:
        recorder = AgentRecorder(run_id="abc123", agent_id="agent-00")
        await recorder.start_recording()
        await recorder.record_action(action_dict)
        ...
        await recorder.stop_recording()
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        api_url: str = "",
        internal_token: str = "",
        s3_bucket: str = "",
        redis_url: str = "",
        target: str = "",
        agent_mode: str = "",
    ):
        self.run_id       = run_id
        self.agent_id     = agent_id
        self._api_url     = (api_url or _API_URL).rstrip("/")
        self._token       = internal_token or _INT_TOKEN
        self._s3_bucket   = s3_bucket or _S3_BUCKET
        self._redis_url   = redis_url or os.getenv("REDIS_URL", "")
        self._target      = target
        self._agent_mode  = agent_mode

        self._steps: List[RecordedAction] = []
        self._step_counter = 0
        self._started_at: float = 0.0
        self._recording_id = f"{run_id[:8]}-{agent_id}-{int(time.time())}"
        self._meta: Optional[RecordingMeta] = None
        self._client = httpx.AsyncClient(timeout=15.0)
        self._redis = None
        self._s3_client = None
        self._is_recording = False

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    async def start_recording(self, run_id: str = "", agent_id: str = "") -> str:
        """
        Begin recording. Returns the recording_id.
        run_id/agent_id params override constructor values if provided.
        """
        if run_id:
            self.run_id = run_id
        if agent_id:
            self.agent_id = agent_id

        self._started_at = time.time()
        self._is_recording = True
        self._recording_id = f"{self.run_id[:8]}-{self.agent_id}-{int(self._started_at)}"

        self._meta = RecordingMeta(
            recording_id=self._recording_id,
            run_id=self.run_id,
            agent_id=self.agent_id,
            target=self._target,
            agent_mode=self._agent_mode,
            started_at=self._started_at,
        )

        logger.info("[replay] recording started: %s", self._recording_id)
        return self._recording_id

    async def record_action(self, action: Dict[str, Any]) -> int:
        """
        Record a single agent action.

        action dict fields (all optional, use whatever is available):
          action_type, tool, target, params, response, response_code,
          decision_reasoning, brain_score, cipher_response, finding,
          success, duration_s, tags
        """
        if not self._is_recording:
            return -1

        step = RecordedAction(
            step=self._step_counter,
            ts=time.time(),
            action_type=action.get("action_type") or action.get("type") or "unknown",
            tool=action.get("tool") or action.get("command_id") or "",
            target=action.get("target") or action.get("url") or "",
            params=action.get("params") or action.get("input_params") or {},
            response=(action.get("response") or action.get("output") or "")[:4096],
            response_code=action.get("response_code") or action.get("status_code"),
            decision_reasoning=action.get("decision_reasoning") or action.get("reasoning") or "",
            brain_score=float(action.get("brain_score") or 0.0),
            cipher_response=(action.get("cipher_response") or "")[:2048],
            finding=action.get("finding"),
            success=action.get("success"),
            duration_s=float(action.get("duration_s") or 0.0),
            tags=action.get("tags") or [],
        )

        self._steps.append(step)
        idx = self._step_counter
        self._step_counter += 1

        # Count findings
        if step.finding and self._meta:
            self._meta.findings_count += 1

        # Persist asynchronously without blocking the agent loop
        asyncio.create_task(self._flush_step(step))

        return idx

    async def record_state(self, state: Dict[str, Any]) -> None:
        """Record a full agent state snapshot (world model, current phase, etc.)."""
        if not self._is_recording:
            return
        await self.record_action({
            "action_type": "state",
            "tool":        "state_snapshot",
            "params":      state,
            "decision_reasoning": state.get("reasoning") or "",
            "tags":        ["state_snapshot"],
        })

    async def stop_recording(self) -> Optional[RecordingMeta]:
        """
        Finalize the recording. Uploads full JSONL to S3 and persists metadata to API.
        Returns the completed RecordingMeta.
        """
        if not self._is_recording or self._meta is None:
            return None

        self._is_recording = False
        finished_at = time.time()
        self._meta.finished_at = finished_at
        self._meta.duration_s  = round(finished_at - self._started_at, 2)
        self._meta.step_count  = self._step_counter
        self._meta.success     = self._meta.findings_count > 0

        # Upload full JSONL to S3
        s3_key = await self._upload_jsonl()
        if s3_key:
            self._meta.s3_key = s3_key

        # Persist metadata to API
        await self._persist_meta(self._meta)

        # Cache in Redis for fast lookup
        await self._cache_meta(self._meta)

        logger.info(
            "[replay] recording stopped: %s — %d steps, %d findings, %.1fs",
            self._recording_id, self._step_counter,
            self._meta.findings_count, self._meta.duration_s,
        )
        return self._meta

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _flush_step(self, step: RecordedAction) -> None:
        """Async fire-and-forget step persistence (appended to in-memory buffer only)."""
        # In-memory buffer is flushed wholesale on stop_recording via _upload_jsonl
        pass

    async def _upload_jsonl(self) -> Optional[str]:
        """Serialize all steps to JSONL and upload to S3."""
        try:
            import boto3
            if self._s3_client is None:
                self._s3_client = boto3.client("s3")

            lines = [s.to_jsonl_line() for s in self._steps]
            content = "\n".join(lines).encode("utf-8")
            s3_key = f"recordings/{self.run_id}/{self.agent_id}/recording.jsonl"

            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._s3_client.put_object(
                    Bucket=self._s3_bucket,
                    Key=s3_key,
                    Body=content,
                    ContentType="application/x-ndjson",
                ),
            )
            return s3_key
        except ImportError:
            logger.debug("[replay] boto3 unavailable — skipping S3 upload")
        except Exception as exc:
            logger.warning("[replay] S3 upload error: %s", exc)
        return None

    async def _persist_meta(self, meta: RecordingMeta) -> None:
        """Persist recording metadata to the API."""
        headers = {"X-Internal-Token": self._token}
        payload = {
            "recording_id":  meta.recording_id,
            "run_id":        meta.run_id,
            "agent_id":      meta.agent_id,
            "target":        meta.target,
            "tech_stack":    meta.tech_stack,
            "findings_count": meta.findings_count,
            "step_count":    meta.step_count,
            "duration_s":    meta.duration_s,
            "agent_mode":    meta.agent_mode,
            "success":       meta.success,
            "s3_key":        meta.s3_key,
            "started_at":    meta.started_at,
            "finished_at":   meta.finished_at,
            "tags":          meta.tags,
        }
        try:
            resp = await self._client.post(
                f"{self._api_url}/api/v1/internal/agent-recordings",
                json=payload,
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code >= 400:
                logger.debug("[replay] meta persist failed (%d): %s",
                             resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.debug("[replay] meta persist error: %s", exc)

    async def _cache_meta(self, meta: RecordingMeta) -> None:
        r = self._get_redis()
        if r is None:
            return
        try:
            key = f"agent_recording:{meta.run_id}:{meta.agent_id}"
            r.setex(key, _REDIS_TTL, json.dumps(asdict(meta), default=str))
        except Exception as exc:
            logger.debug("[replay] redis cache error: %s", exc)

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        if not self._redis_url:
            return None
        try:
            from redis import Redis
            self._redis = Redis.from_url(self._redis_url, decode_responses=True)
        except Exception as exc:
            logger.debug("[replay] Redis unavailable: %s", exc)
        return self._redis

    async def close(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# AgentReplayer
# ---------------------------------------------------------------------------

class AgentReplayer:
    """
    Load and replay a past agent recording for debugging, training, or analysis.

    Usage:
        replayer = AgentReplayer(api_url=..., internal_token=...)
        steps = await replayer.load_recording("recording-id-abc")
        for step in replayer.replay(speed=2.0):
            print(step)
    """

    def __init__(
        self,
        api_url: str = "",
        internal_token: str = "",
        s3_bucket: str = "",
        redis_url: str = "",
    ):
        self._api_url   = (api_url or _API_URL).rstrip("/")
        self._token     = internal_token or _INT_TOKEN
        self._s3_bucket = s3_bucket or _S3_BUCKET
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._steps: List[RecordedAction] = []
        self._meta: Optional[RecordingMeta] = None
        self._client    = httpx.AsyncClient(timeout=15.0)
        self._redis     = None
        self._s3_client = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    async def load_recording(self, recording_id: str) -> List[RecordedAction]:
        """
        Load a past agent session by recording_id.
        Fetches metadata from API, then JSONL from S3.
        Returns list of RecordedAction steps.
        """
        # Fetch metadata
        meta = await self._fetch_meta(recording_id)
        if meta is None:
            logger.warning("[replay] recording %s not found", recording_id)
            return []
        self._meta = meta

        # Load JSONL from S3
        if meta.s3_key:
            steps = await self._load_from_s3(meta.s3_key)
            if steps:
                self._steps = steps
                return steps

        logger.warning("[replay] no JSONL payload found for recording %s", recording_id)
        return []

    async def find_recordings(
        self,
        target: Optional[str] = None,
        finding_type: Optional[str] = None,
        success: Optional[bool] = None,
        limit: int = 50,
    ) -> List[RecordingMeta]:
        """Search past recordings by target, finding type, or success status."""
        headers = {"X-Internal-Token": self._token}
        params: Dict[str, Any] = {"limit": limit}
        if target:
            params["target"] = target
        if finding_type:
            params["finding_type"] = finding_type
        if success is not None:
            params["success"] = str(success).lower()

        try:
            resp = await self._client.get(
                f"{self._api_url}/api/v1/internal/agent-recordings",
                params=params,
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code == 200:
                items = resp.json()
                if isinstance(items, list):
                    return [self._dict_to_meta(i) for i in items]
        except Exception as exc:
            logger.warning("[replay] find_recordings error: %s", exc)
        return []

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------

    def replay(self, speed: float = 1.0) -> Iterator[Dict[str, Any]]:
        """
        Replay the loaded session step by step.
        Yields a display dict at each step.
        speed=1.0 replays at recorded time (respects original delays).
        speed=0.0 yields all steps immediately without sleeping.
        Use speed > 1.0 for faster replay (speed=2.0 = 2x faster).
        """
        if not self._steps:
            return

        prev_ts = self._steps[0].ts
        for step in self._steps:
            if speed > 0 and step.ts > prev_ts:
                delay = (step.ts - prev_ts) / speed
                time.sleep(min(delay, 2.0))  # cap sleep at 2s per step
            prev_ts = step.ts
            yield self._format_step(step)

    def replay_to_step(self, step_n: int) -> Optional[Dict[str, Any]]:
        """Return the formatted display dict for step_n."""
        if 0 <= step_n < len(self._steps):
            return self._format_step(self._steps[step_n])
        return None

    def get_decision_at(self, step_n: int) -> Optional[Dict[str, Any]]:
        """
        Return the full decision context at a given step:
        what state the agent was in, what score CORTEX assigned,
        what CIPHER reasoned, what action was taken, and what happened.
        """
        if not (0 <= step_n < len(self._steps)):
            return None
        s = self._steps[step_n]
        return {
            "step":               s.step,
            "ts":                 s.ts,
            "action_type":        s.action_type,
            "tool":               s.tool,
            "target":             s.target,
            "params":             s.params,
            "brain_score":        s.brain_score,
            "cipher_reasoning":   s.cipher_response,
            "decision_reasoning": s.decision_reasoning,
            "action_taken": {
                "tool":   s.tool,
                "params": s.params,
            },
            "result": {
                "response_code": s.response_code,
                "response":      s.response,
                "success":       s.success,
                "duration_s":    s.duration_s,
            },
            "finding": s.finding,
        }

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    async def compare_recordings(
        self,
        recording_a: str,
        recording_b: str,
    ) -> Dict[str, Any]:
        """
        Diff two recordings on the same target.
        Shows: divergence point, unique tools used, finding overlap, which found more.
        """
        # Load both recordings
        replayer_a = AgentReplayer(
            api_url=self._api_url,
            internal_token=self._token,
            s3_bucket=self._s3_bucket,
            redis_url=self._redis_url,
        )
        replayer_b = AgentReplayer(
            api_url=self._api_url,
            internal_token=self._token,
            s3_bucket=self._s3_bucket,
            redis_url=self._redis_url,
        )

        steps_a = await replayer_a.load_recording(recording_a)
        steps_b = await replayer_b.load_recording(recording_b)

        tools_a = {s.tool for s in steps_a if s.tool}
        tools_b = {s.tool for s in steps_b if s.tool}
        findings_a = [s.finding for s in steps_a if s.finding]
        findings_b = [s.finding for s in steps_b if s.finding]

        # Find divergence point (first step where the two paths differ)
        divergence_step = None
        for i, (sa, sb) in enumerate(zip(steps_a, steps_b)):
            if sa.tool != sb.tool or sa.target != sb.target:
                divergence_step = i
                break

        return {
            "recording_a":        recording_a,
            "recording_b":        recording_b,
            "divergence_at_step": divergence_step,
            "steps_a":            len(steps_a),
            "steps_b":            len(steps_b),
            "tools_only_in_a":    sorted(tools_a - tools_b),
            "tools_only_in_b":    sorted(tools_b - tools_a),
            "shared_tools":       sorted(tools_a & tools_b),
            "findings_a":         len(findings_a),
            "findings_b":         len(findings_b),
            "winner":             recording_a if len(findings_a) >= len(findings_b) else recording_b,
            "finding_types_a":    list({f.get("vuln_type", "") for f in findings_a if f}),
            "finding_types_b":    list({f.get("vuln_type", "") for f in findings_b if f}),
        }

    # ------------------------------------------------------------------
    # Training data extraction
    # ------------------------------------------------------------------

    def extract_training_data(self, recording_id: str = "") -> Dict[str, Any]:
        """
        Convert a loaded recording into training examples for CIPHER/CORTEX.

        Decision quality scoring:
          - A step that leads to a finding within 3 subsequent steps → positive signal
          - A step that leads to repeated failures with no progress → negative signal
          - Neutral otherwise

        Returns:
          {
            "positive_examples": [...],  # SFT: good decisions
            "negative_examples": [...],  # DPO: bad decisions with alternatives
            "jsonl_positive": "...",     # JSONL string for direct consumption
            "jsonl_negative": "...",
          }
        """
        positive = []
        negative = []

        steps = self._steps
        if not steps:
            return {"positive_examples": [], "negative_examples": [],
                    "jsonl_positive": "", "jsonl_negative": ""}

        # Build a success map: does a finding appear within 3 steps of this one?
        finding_steps = {s.step for s in steps if s.finding}

        for i, step in enumerate(steps):
            context = {
                "step":        step.step,
                "action_type": step.action_type,
                "tool":        step.tool,
                "target":      step.target,
                "reasoning":   step.decision_reasoning,
                "brain_score": step.brain_score,
            }
            outcome = {
                "response_code": step.response_code,
                "success":       step.success,
                "finding":       step.finding,
            }

            near_finding = any(j in finding_steps for j in range(i, min(i + 4, len(steps))))

            if near_finding or step.success is True or step.finding:
                positive.append({"context": context, "outcome": outcome, "signal": 1.0})
            elif step.success is False and not near_finding:
                # Check if similar failure happened in the previous 3 steps
                repeated = sum(
                    1 for j in range(max(0, i - 3), i)
                    if steps[j].tool == step.tool and steps[j].success is False
                )
                if repeated >= 2:
                    negative.append({"context": context, "outcome": outcome, "signal": -1.0})

        # Format as JSONL
        def to_sft_line(ex: Dict[str, Any]) -> str:
            return json.dumps({
                "messages": [
                    {"role": "user",      "content": json.dumps(ex["context"])},
                    {"role": "assistant", "content": json.dumps(ex["outcome"])},
                ],
                "reward": ex["signal"],
            })

        return {
            "recording_id":      recording_id or (self._meta.recording_id if self._meta else ""),
            "positive_examples": positive,
            "negative_examples": negative,
            "jsonl_positive":    "\n".join(to_sft_line(e) for e in positive),
            "jsonl_negative":    "\n".join(to_sft_line(e) for e in negative),
            "total_steps":       len(steps),
            "positive_count":    len(positive),
            "negative_count":    len(negative),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_step(self, step: RecordedAction) -> Dict[str, Any]:
        """Human-friendly display dict for one step."""
        ts_str = datetime.fromtimestamp(step.ts, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        return {
            "step":          step.step,
            "time":          ts_str,
            "type":          step.action_type,
            "tool":          step.tool,
            "target":        step.target[:120],
            "payload_hint":  str(step.params)[:80] if step.params else "",
            "reasoning":     step.decision_reasoning[:200],
            "brain_score":   round(step.brain_score, 3),
            "result_code":   step.response_code,
            "success":       step.success,
            "finding":       bool(step.finding),
            "duration_s":    round(step.duration_s, 2),
        }

    async def _fetch_meta(self, recording_id: str) -> Optional[RecordingMeta]:
        """Fetch recording metadata from API by recording_id."""
        headers = {"X-Internal-Token": self._token}
        try:
            resp = await self._client.get(
                f"{self._api_url}/api/v1/internal/agent-recordings/{recording_id}",
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code == 200:
                return self._dict_to_meta(resp.json())
        except Exception as exc:
            logger.warning("[replay] fetch meta error: %s", exc)
        return None

    async def _load_from_s3(self, s3_key: str) -> List[RecordedAction]:
        """Download and parse JSONL recording from S3."""
        try:
            import boto3
            if self._s3_client is None:
                self._s3_client = boto3.client("s3")

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._s3_client.get_object(Bucket=self._s3_bucket, Key=s3_key),
            )
            body = response["Body"].read().decode("utf-8")
            steps = []
            for line in body.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    steps.append(RecordedAction.from_dict(d))
                except Exception:
                    pass
            return steps
        except ImportError:
            logger.debug("[replay] boto3 unavailable")
        except Exception as exc:
            logger.warning("[replay] S3 load error for %s: %s", s3_key, exc)
        return []

    @staticmethod
    def _dict_to_meta(d: Dict[str, Any]) -> RecordingMeta:
        return RecordingMeta(
            recording_id=d.get("recording_id", ""),
            run_id=d.get("run_id", ""),
            agent_id=d.get("agent_id", ""),
            target=d.get("target", ""),
            tech_stack=d.get("tech_stack", ""),
            findings_count=int(d.get("findings_count", 0)),
            step_count=int(d.get("step_count", 0)),
            duration_s=float(d.get("duration_s", 0.0)),
            agent_mode=d.get("agent_mode", ""),
            success=bool(d.get("success", False)),
            s3_key=d.get("s3_key", ""),
            started_at=float(d.get("started_at", 0.0)),
            finished_at=float(d.get("finished_at", 0.0)),
            tags=d.get("tags", []),
        )

    async def close(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# ReplayDashboardData
# ---------------------------------------------------------------------------

class ReplayDashboardData:
    """
    Formats agent recordings as structured data for the frontend dashboard.

    All methods return plain dicts/lists — no DB dependency, no async required
    when steps are already loaded.
    """

    def __init__(
        self,
        api_url: str = "",
        internal_token: str = "",
        s3_bucket: str = "",
        redis_url: str = "",
    ):
        self._api_url   = (api_url or _API_URL).rstrip("/")
        self._token     = internal_token or _INT_TOKEN
        self._s3_bucket = s3_bucket or _S3_BUCKET
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._client    = httpx.AsyncClient(timeout=15.0)

    async def get_run_timeline(self, run_id: str) -> List[Dict[str, Any]]:
        """
        Return all agent actions for a run as flat timeline events.
        Merges all agents into a single chronological stream.
        """
        # Fetch all recording metas for this run
        headers = {"X-Internal-Token": self._token}
        try:
            resp = await self._client.get(
                f"{self._api_url}/api/v1/internal/agent-recordings",
                params={"run_id": run_id, "limit": 100},
                headers=headers,
                timeout=10.0,
            )
            metas = resp.json() if resp.status_code == 200 else []
        except Exception:
            metas = []

        # Load each recording and build timeline events
        events: List[Dict[str, Any]] = []
        for meta in metas:
            replayer = AgentReplayer(
                api_url=self._api_url,
                internal_token=self._token,
                s3_bucket=self._s3_bucket,
                redis_url=self._redis_url,
            )
            steps = await replayer.load_recording(meta.get("recording_id", ""))
            for step in steps:
                events.append({
                    "ts":         step.ts,
                    "agent_id":   meta.get("agent_id", ""),
                    "step":       step.step,
                    "type":       step.action_type,
                    "tool":       step.tool,
                    "target":     step.target[:100],
                    "success":    step.success,
                    "has_finding": bool(step.finding),
                    "severity":   (step.finding or {}).get("severity"),
                })

        # Sort by timestamp
        events.sort(key=lambda e: e["ts"])
        return events

    async def get_agent_trace(self, run_id: str, agent_id: str) -> List[Dict[str, Any]]:
        """
        Return the full action trace for a single agent.
        Each item includes: step, time, tool, target, reasoning, result, finding.
        """
        # Find the recording for this agent
        headers = {"X-Internal-Token": self._token}
        try:
            resp = await self._client.get(
                f"{self._api_url}/api/v1/internal/agent-recordings",
                params={"run_id": run_id, "agent_id": agent_id, "limit": 1},
                headers=headers,
                timeout=10.0,
            )
            metas = resp.json() if resp.status_code == 200 else []
        except Exception:
            metas = []

        if not metas:
            return []

        replayer = AgentReplayer(
            api_url=self._api_url,
            internal_token=self._token,
            s3_bucket=self._s3_bucket,
            redis_url=self._redis_url,
        )
        steps = await replayer.load_recording(metas[0].get("recording_id", ""))

        trace = []
        for step in steps:
            ts_str = datetime.fromtimestamp(step.ts, tz=timezone.utc).isoformat()
            trace.append({
                "step":          step.step,
                "timestamp":     ts_str,
                "action_type":   step.action_type,
                "tool":          step.tool,
                "target":        step.target,
                "params":        step.params,
                "reasoning":     step.decision_reasoning[:500],
                "brain_score":   round(step.brain_score, 3),
                "cipher_hint":   step.cipher_response[:200],
                "result": {
                    "code":     step.response_code,
                    "success":  step.success,
                    "response": step.response[:500],
                    "duration": round(step.duration_s, 2),
                },
                "finding":       step.finding,
                "tags":          step.tags,
            })
        return trace

    async def get_decision_tree(self, run_id: str) -> Dict[str, Any]:
        """
        Build a visualizable decision tree showing all branches taken across agents.

        Returns a nested dict that can be rendered as a tree:
        {
            "run_id": "...",
            "nodes": [{"id", "label", "parent_id", "agent_id", "success", "has_finding"}],
            "edges": [{"from", "to", "label"}],
        }
        """
        timeline = await self.get_run_timeline(run_id)

        nodes = []
        edges = []
        node_id = 0

        # Group by agent_id, create a chain of nodes per agent
        by_agent: Dict[str, List[Dict[str, Any]]] = {}
        for event in timeline:
            aid = event["agent_id"]
            by_agent.setdefault(aid, []).append(event)

        root_id = node_id
        nodes.append({
            "id":         root_id,
            "label":      f"Run {run_id[:8]}",
            "parent_id":  None,
            "agent_id":   "",
            "success":    None,
            "has_finding": any(e["has_finding"] for e in timeline),
        })
        node_id += 1

        for agent_id, agent_events in by_agent.items():
            prev_nid = root_id
            for event in agent_events[:50]:  # cap for display
                nid = node_id
                nodes.append({
                    "id":          nid,
                    "label":       f"{event['tool'] or event['type']}:{event['target'][:40]}",
                    "parent_id":   prev_nid,
                    "agent_id":    agent_id,
                    "success":     event["success"],
                    "has_finding": event["has_finding"],
                    "severity":    event.get("severity"),
                })
                edges.append({
                    "from":  prev_nid,
                    "to":    nid,
                    "label": event["type"],
                })
                prev_nid = nid
                node_id += 1

        return {
            "run_id":      run_id,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "nodes":       nodes,
            "edges":       edges,
        }

    async def close(self) -> None:
        await self._client.aclose()
