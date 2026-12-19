"""
VEXT Brain - Retrieval-Augmented Policy (Layer 15)

Augments the Operator policy with full-resolution recall from 297K+ runs.
Given the current agent state, retrieves the top-K most similar historical
attack subsequences from a FAISS index and blends their action votes with
the policy network's logits.

This gives the policy "memory" at full resolution — not compressed into
15M parameters but retrieved on demand from 500K indexed subsequences.

Architecture:
  1. Encode current context → 128-dim query vector
  2. FAISS IVF search → top-K=5 nearest historical subsequences
  3. Each retrieved subsequence votes on next action (weighted by similarity)
  4. Blend: final_logits = (1-lambda) * policy_logits + lambda * retrieval_logits
  5. lambda = 0.3 by default (configurable via VEXT_RAP_BLEND_LAMBDA)

Latency: <1ms per step (FAISS IVF nprobe=32 on 500K entries).
Memory: ~350MB (250MB index + 100MB metadata).

Usage:
    rap = RetrievalAugmentedPolicy(
        index_path="models/vext-brain-v1/rap_index.faiss",
        encoder_path="models/vext-brain-v1/sequence_encoder.onnx",
    )
    retrieval_logits = rap.get_retrieval_logits(current_state)
    blended = rap.blend(policy_logits, retrieval_logits)
    action = np.argmax(blended)
"""

import logging
import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from ml.rl.state_encoder import (
    ACTION_VOCAB, ACTION_TO_IDX, NUM_ACTIONS,
    PHASE_TO_IDX, SPECIALTY_TO_IDX, TECH_TO_IDX, WAF_TO_IDX,
    NUM_PHASES, NUM_SPECIALTIES, NUM_TECH_STACKS, NUM_WAF_VENDORS,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

RAP_CONTEXT_DIM = 128   # query vector dimension
DEFAULT_BLEND_LAMBDA = 0.3
DEFAULT_K = 5
DEFAULT_NPROBE = 32


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class RetrievedSequence:
    """A historical attack subsequence retrieved from the RAP index."""
    actions: List[str]          # action command_ids in order
    vuln_class: str             # what vulnerability was found
    severity: str               # finding severity
    tech_stack: List[str]       # target's tech stack
    waf_vendor: str             # target's WAF
    similarity: float           # cosine similarity to query
    run_id: str = ""
    finding_id: str = ""


# ── Context Encoder ──────────────────────────────────────────────────────────

def encode_rap_context(
    tech_stack: List[str] = None,
    waf_vendor: str = "none",
    waf_detected: bool = False,
    current_phase: str = "PASSIVE_RECON",
    specialty: str = "GENERALIST",
    current_endpoint: str = "",
    recent_failures: List[str] = None,
    total_findings: int = 0,
    validated_findings: int = 0,
    false_positives: int = 0,
    finding_rate: float = 0.0,
) -> np.ndarray:
    """
    Encode current agent context into a 128-dim query vector for FAISS.

    This is the "what am I looking at right now?" encoding that gets
    compared against historical subsequence contexts.

    Args:
        tech_stack: Detected technologies (e.g., ["php", "mysql", "nginx"])
        waf_vendor: WAF vendor string
        waf_detected: Whether WAF was detected
        current_phase: Current pentesting phase
        specialty: Agent specialty
        current_endpoint: Current target endpoint URL
        recent_failures: Recent failure_class values
        total_findings: Total findings so far
        validated_findings: Validated findings so far
        false_positives: False positives so far
        finding_rate: Findings per action

    Returns:
        np.ndarray of shape (128,)
    """
    parts = []

    # Tech stack encoding (30-dim bag-of-words)
    tech_vec = np.zeros(NUM_TECH_STACKS, dtype=np.float32)
    for tech in (tech_stack or []):
        t = tech.lower()
        if t in TECH_TO_IDX:
            tech_vec[TECH_TO_IDX[t]] = 1.0
    parts.append(tech_vec)

    # WAF encoding (6-dim one-hot + 1 detected flag + 1 padding = 8-dim)
    waf_vec = np.zeros(NUM_WAF_VENDORS, dtype=np.float32)
    waf_key = waf_vendor.lower() if waf_vendor else "none"
    if waf_key in WAF_TO_IDX:
        waf_vec[WAF_TO_IDX[waf_key]] = 1.0
    else:
        waf_vec[WAF_TO_IDX.get("none", 0)] = 1.0
    parts.append(waf_vec)
    parts.append(np.array([
        1.0 if waf_detected else 0.0,
        0.0,  # padding
    ], dtype=np.float32))

    # Phase encoding (15-dim one-hot)
    phase_vec = np.zeros(NUM_PHASES, dtype=np.float32)
    phase_key = current_phase.upper()
    if phase_key in PHASE_TO_IDX:
        phase_vec[PHASE_TO_IDX[phase_key]] = 1.0
    parts.append(phase_vec)

    # Endpoint type features (8-dim)
    ep = current_endpoint.lower() if current_endpoint else ""
    ep_vec = np.array([
        1.0 if "/api/" in ep else 0.0,
        1.0 if "/admin" in ep else 0.0,
        1.0 if "login" in ep or "auth" in ep else 0.0,
        1.0 if "?" in ep or "=" in ep else 0.0,  # has params
        1.0 if "/graphql" in ep else 0.0,
        1.0 if "/upload" in ep else 0.0,
        1.0 if ".php" in ep or ".asp" in ep or ".jsp" in ep else 0.0,
        min(ep.count("/") / 10.0, 1.0),  # path depth
    ], dtype=np.float32)
    parts.append(ep_vec)

    # Recent failure pattern (16-dim: 9 failure class counts + 7 padding)
    fail_vec = np.zeros(16, dtype=np.float32)
    failure_classes = [
        "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
        "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
    ]
    fail_counts: Dict[str, int] = {}
    for f in (recent_failures or []):
        fail_counts[f.upper()] = fail_counts.get(f.upper(), 0) + 1
    total = max(sum(fail_counts.values()), 1)
    for i, fc in enumerate(failure_classes):
        fail_vec[i] = fail_counts.get(fc, 0) / total
    parts.append(fail_vec)

    # Specialty encoding (30-dim one-hot)
    spec_vec = np.zeros(NUM_SPECIALTIES, dtype=np.float32)
    spec_key = specialty.upper()
    if spec_key in SPECIALTY_TO_IDX:
        spec_vec[SPECIALTY_TO_IDX[spec_key]] = 1.0
    parts.append(spec_vec)

    # Finding progress (4-dim)
    progress_vec = np.array([
        min(total_findings / 20.0, 1.0),
        min(validated_findings / 10.0, 1.0),
        min(false_positives / 10.0, 1.0),
        min(finding_rate, 1.0),
    ], dtype=np.float32)
    parts.append(progress_vec)

    # Concatenate all parts
    context = np.concatenate(parts)

    # Pad or truncate to exactly 128
    if len(context) < RAP_CONTEXT_DIM:
        context = np.pad(context, (0, RAP_CONTEXT_DIM - len(context)))
    elif len(context) > RAP_CONTEXT_DIM:
        context = context[:RAP_CONTEXT_DIM]

    return context.astype(np.float32)


# ── RAP Index + Retrieval ─────────────────────────────────────────────────────

class RetrievalAugmentedPolicy:
    """
    FAISS-backed retrieval-augmented policy for tool selection.

    Retrieves top-K historical attack subsequences similar to the
    current state and blends their action votes with policy logits.

    Inference: <1ms per step.
    Memory: ~350MB (FAISS index + metadata).
    """

    def __init__(
        self,
        index_path: str,
        encoder_path: Optional[str] = None,
        blend_lambda: Optional[float] = None,
        k: int = DEFAULT_K,
    ):
        """
        Args:
            index_path: Path to RAP FAISS index (.faiss file)
            encoder_path: Path to sequence encoder ONNX (optional — if None,
                          uses raw context vectors without learned encoding)
            blend_lambda: Blend weight (0 = policy only, 1 = retrieval only).
                          Default from VEXT_RAP_BLEND_LAMBDA env var or 0.3.
            k: Number of neighbors to retrieve
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu required: pip install faiss-cpu")

        self._index = faiss.read_index(index_path)

        # Load metadata
        meta_path = index_path + ".meta"
        with open(meta_path, "r") as f:
            self._metadata = json.load(f)

        # Optional learned encoder
        self._encoder = None
        if encoder_path:
            try:
                import onnxruntime as ort
                self._encoder = ort.InferenceSession(
                    encoder_path,
                    providers=["CPUExecutionProvider"],
                )
            except ImportError:
                logger.warning("onnxruntime not available, using raw context vectors")

        self.blend_lambda = blend_lambda or float(
            os.environ.get("VEXT_RAP_BLEND_LAMBDA", str(DEFAULT_BLEND_LAMBDA))
        )
        self.k = k

        logger.info(
            f"RAP initialized: {self._index.ntotal} subsequences, "
            f"lambda={self.blend_lambda}, k={self.k}"
        )

    def _encode_context(self, context: np.ndarray) -> np.ndarray:
        """
        Encode context through learned encoder (if available).

        Args:
            context: 128-dim raw context vector

        Returns:
            128-dim encoded context vector
        """
        if self._encoder is not None:
            result = self._encoder.run(
                None,
                {"context": context.reshape(1, -1).astype(np.float32)},
            )[0]
            return result.squeeze(0)
        return context

    def retrieve(self, context: np.ndarray) -> List[RetrievedSequence]:
        """
        Retrieve top-K most similar historical subsequences.

        Args:
            context: 128-dim context vector (from encode_rap_context)

        Returns:
            List of K RetrievedSequence objects sorted by similarity
        """
        query = self._encode_context(context).reshape(1, -1).astype(np.float32)

        # L2 normalization for cosine similarity via L2 distance
        norm = np.linalg.norm(query, keepdims=True)
        if norm > 0:
            query = query / norm

        distances, indices = self._index.search(query, self.k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            meta = self._metadata[idx] if idx < len(self._metadata) else {}
            similarity = max(0.0, 1.0 - dist / 2.0)

            results.append(RetrievedSequence(
                actions=meta.get("actions", []),
                vuln_class=meta.get("vuln_class", "NONE"),
                severity=meta.get("severity", ""),
                tech_stack=meta.get("tech_stack", []),
                waf_vendor=meta.get("waf_vendor", "none"),
                similarity=similarity,
                run_id=meta.get("run_id", ""),
                finding_id=meta.get("finding_id", ""),
            ))

        return results

    def compute_retrieval_logits(
        self,
        retrieved: List[RetrievedSequence],
    ) -> np.ndarray:
        """
        Convert retrieved subsequences into action logit vector via weighted voting.

        Each retrieved sequence votes for its first action (the "what to do next"
        recommendation) weighted by similarity. Subsequent actions get decaying weight.

        Args:
            retrieved: List of RetrievedSequence from retrieve()

        Returns:
            np.ndarray of shape (NUM_ACTIONS,) — normalized to sum to 1.0
        """
        logits = np.zeros(NUM_ACTIONS, dtype=np.float32)

        for seq in retrieved:
            weight = seq.similarity
            if not seq.actions:
                continue

            # First action = strongest recommendation
            first_action = seq.actions[0]
            if first_action in ACTION_TO_IDX:
                logits[ACTION_TO_IDX[first_action]] += weight

            # Subsequent actions with decaying weight
            for step, action in enumerate(seq.actions[1:5]):
                if action in ACTION_TO_IDX:
                    decay = 0.5 ** (step + 1)
                    logits[ACTION_TO_IDX[action]] += weight * decay

        # Normalize to probability distribution
        total = logits.sum()
        if total > 0:
            logits = logits / total

        return logits

    def get_retrieval_logits(
        self,
        tech_stack: List[str] = None,
        waf_vendor: str = "none",
        waf_detected: bool = False,
        current_phase: str = "PASSIVE_RECON",
        specialty: str = "GENERALIST",
        current_endpoint: str = "",
        recent_failures: List[str] = None,
        total_findings: int = 0,
        validated_findings: int = 0,
        false_positives: int = 0,
        finding_rate: float = 0.0,
    ) -> np.ndarray:
        """
        End-to-end: encode context → retrieve → compute logits.

        Returns:
            np.ndarray of shape (NUM_ACTIONS,) — retrieval action distribution
        """
        context = encode_rap_context(
            tech_stack=tech_stack,
            waf_vendor=waf_vendor,
            waf_detected=waf_detected,
            current_phase=current_phase,
            specialty=specialty,
            current_endpoint=current_endpoint,
            recent_failures=recent_failures,
            total_findings=total_findings,
            validated_findings=validated_findings,
            false_positives=false_positives,
            finding_rate=finding_rate,
        )

        retrieved = self.retrieve(context)
        return self.compute_retrieval_logits(retrieved)

    def blend(
        self,
        policy_logits: np.ndarray,
        retrieval_logits: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Blend policy logits with retrieval logits.

        Args:
            policy_logits: Raw logits from Operator policy (NUM_ACTIONS,)
            retrieval_logits: Retrieval action distribution (NUM_ACTIONS,)
            mask: Optional action validity mask from symbolic engine (NUM_ACTIONS,)

        Returns:
            Blended probability distribution (NUM_ACTIONS,)
        """
        # Softmax policy logits to get proper distribution
        policy_probs = _softmax(policy_logits)

        # Blend
        blended = (1.0 - self.blend_lambda) * policy_probs + self.blend_lambda * retrieval_logits

        # Apply mask if provided
        if mask is not None:
            blended = blended * mask
            total = blended.sum()
            if total > 0:
                blended = blended / total

        return blended

    def get_retrieval_info(
        self,
        retrieved: List[RetrievedSequence],
    ) -> Dict[str, Any]:
        """
        Get human-readable retrieval info for logging/dashboard.

        Returns:
            Dict with retrieval summary for shadow mode logging.
        """
        if not retrieved:
            return {"n_retrieved": 0, "top_action": None}

        return {
            "n_retrieved": len(retrieved),
            "top_similarity": retrieved[0].similarity if retrieved else 0.0,
            "top_action": retrieved[0].actions[0] if retrieved and retrieved[0].actions else None,
            "top_vuln_class": retrieved[0].vuln_class if retrieved else None,
            "top_run_id": retrieved[0].run_id if retrieved else None,
            "vuln_classes": list(set(s.vuln_class for s in retrieved if s.vuln_class != "NONE")),
        }


# ── Utilities ─────────────────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
