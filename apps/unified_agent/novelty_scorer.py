"""
Novelty Scorer — Prevents semantically duplicate adaptation proposals.

Uses Jaccard similarity on tokenized action parameters and payload content
instead of embedding-based cosine similarity (too expensive for A10G GPUs).
Achieves ~80% of the value at zero compute cost.

Proposals with similarity >threshold to any prior attempt are rejected.
"""
import json
import logging
import re
from typing import Any, Dict, List, Set

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> Set[str]:
    """Tokenize a string into a set of lowercased word tokens."""
    if not text:
        return set()
    # Split on non-alphanumeric characters, lowercase, filter short tokens
    tokens = re.split(r'[^a-zA-Z0-9_.-]+', text.lower())
    return {t for t in tokens if len(t) > 1}


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Set[str]:
    """Flatten a dict into a set of 'key=value' tokens."""
    tokens = set()
    for k, v in d.items():
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            tokens.update(_flatten_dict(v, full_key))
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    tokens.update(_flatten_dict(item, f"{full_key}[{i}]"))
                else:
                    tokens.add(f"{full_key}={str(item).lower()}")
        else:
            tokens.add(f"{full_key}={str(v).lower()}")
    return tokens


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0  # Both empty = identical
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union) if union else 0.0


class NoveltyScorer:
    """Score adaptation proposals for novelty against prior attempts.

    Uses Jaccard similarity on tokenized representations of:
    - action_type
    - target URL/endpoint
    - command_id
    - flattened parameters dict
    - payload/goal content

    Proposals scoring above the rejection threshold (default 0.7) against
    ANY prior attempt are rejected as too similar.
    """

    def __init__(self, rejection_threshold: float = 0.7):
        self.rejection_threshold = rejection_threshold

    def score(
        self,
        proposal,
        prior_attempts: List = None,
    ) -> float:
        """Score a proposal's novelty (0=duplicate, 1=completely novel).

        Args:
            proposal: AdaptationProposal with .alternative_action dict
            prior_attempts: List of ETR objects or dicts with action data

        Returns:
            float 0-1 where 1 is maximally novel
        """
        if not prior_attempts:
            return 1.0

        # Tokenize the proposal
        proposal_tokens = self._tokenize_proposal(proposal)
        if not proposal_tokens:
            return 0.5  # Can't score, assume moderate novelty

        # Compare against each prior attempt
        max_similarity = 0.0
        for prior in prior_attempts:
            prior_tokens = self._tokenize_prior(prior)
            similarity = jaccard_similarity(proposal_tokens, prior_tokens)
            max_similarity = max(max_similarity, similarity)

        # Novelty = 1 - max_similarity
        return 1.0 - max_similarity

    def is_novel(
        self,
        proposal,
        prior_attempts: List = None,
    ) -> bool:
        """Check if proposal is sufficiently different from all prior attempts.

        Returns True if the proposal should be kept (novelty above threshold).
        """
        if not prior_attempts:
            return True

        novelty = self.score(proposal, prior_attempts)
        is_ok = novelty >= (1.0 - self.rejection_threshold)

        if not is_ok:
            logger.debug(
                "Novelty check FAILED: %.2f novelty (threshold requires >= %.2f)",
                novelty, 1.0 - self.rejection_threshold,
            )

        return is_ok

    def _tokenize_proposal(self, proposal) -> Set[str]:
        """Tokenize an AdaptationProposal."""
        tokens = set()
        action = getattr(proposal, "alternative_action", {})
        if isinstance(action, dict):
            tokens.add(f"type={action.get('action_type', '')}")
            tokens.update(_tokenize(action.get("target", "")))
            tokens.update(_tokenize(action.get("action_type", "")))
            params = action.get("params", {})
            if isinstance(params, dict):
                tokens.update(_flatten_dict(params))
                # Extra weight on goal text
                tokens.update(_tokenize(params.get("goal", "")))
        # Add reasoning tokens (helps differentiate conceptually different approaches)
        tokens.update(_tokenize(getattr(proposal, "reasoning", "")))
        return tokens

    def _tokenize_prior(self, prior) -> Set[str]:
        """Tokenize a prior ETR (object or dict)."""
        tokens = set()
        if hasattr(prior, "to_dict"):
            d = prior.to_dict()
        elif isinstance(prior, dict):
            d = prior
        else:
            return tokens

        tokens.add(f"type={d.get('action_type', '')}")
        tokens.update(_tokenize(d.get("target_url", "")))
        tokens.update(_tokenize(d.get("command_id", "")))
        tokens.update(_tokenize(d.get("action_type", "")))

        params = d.get("parameters", {})
        if isinstance(params, dict):
            tokens.update(_flatten_dict(params))
            tokens.update(_tokenize(params.get("goal", "")))

        return tokens
