"""
Semantic Mutation Engine — LLM-guided intelligent fuzzing.

Unlike traditional fuzzers that mutate bytes randomly, the semantic mutator:
1. Understands input semantics (e.g., email → user@domain.tld)
2. Generates meaningful mutations (type confusion, boundary crossing, encoding variants)
3. Attaches hypotheses to each mutation about what bug it might trigger
4. Uses Brain to predict which mutations are most likely to succeed
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SemanticMutation:
    """A semantically meaningful input mutation."""
    original_value: str
    mutated_value: Any       # Can be string, list, dict, int, etc.
    strategy: str            # type_confusion, boundary_crossing, encoding_variant, semantic_inversion, structural_mutation
    hypothesis: str          # "Array input may bypass type checking and reach raw SQL"
    expected_normal: str     # "400 Bad Request with type error"
    parameter_name: str
    priority: float = 0.5   # Brain-assigned priority (0.0-1.0)


class SemanticMutator:
    """LLM-guided mutation engine that understands input semantics.

    Generates mutations in batches (10-20 per LLM call) and uses the Brain
    to predict which mutations are most likely to find bugs.
    """

    DEFAULT_STRATEGY_WEIGHTS = {
        "type_confusion": 0.25,
        "boundary_crossing": 0.20,
        "encoding_variant": 0.15,
        "semantic_inversion": 0.20,
        "structural_mutation": 0.10,
        "prototype_pollution": 0.10,
    }

    # Static mutation templates for when LLM is unavailable
    STATIC_MUTATIONS = {
        "type_confusion": [
            ("array", lambda v: [v], "Sending array instead of string may bypass type checking"),
            ("object", lambda v: {"key": v}, "Sending object may cause type coercion bug"),
            ("boolean", lambda v: True, "Boolean coercion may bypass validation"),
            ("null", lambda v: None, "Null value may cause NullPointerException"),
            ("integer", lambda v: 0, "Integer 0 may bypass falsy checks"),
            ("float_nan", lambda v: float("nan"), "NaN may cause comparison failures"),
        ],
        "boundary_crossing": [
            ("empty", lambda v: "", "Empty string may bypass length-based validation"),
            ("null_byte", lambda v: v + "\x00extra", "Null byte may truncate at C-string boundary"),
            ("max_length", lambda v: v + "A" * 10000, "Oversized input may cause buffer issues"),
            ("unicode_norm", lambda v: v.replace("a", "\uff41"), "Unicode normalization may bypass filters"),
            ("negative_one", lambda v: "-1", "Negative value may bypass unsigned checks"),
        ],
        "encoding_variant": [
            ("url_encode", lambda v: v.replace("<", "%3C").replace(">", "%3E"), "URL-encoded chars may bypass WAF"),
            ("double_encode", lambda v: v.replace("<", "%253C"), "Double encoding may bypass decode-then-filter"),
            ("unicode_escape", lambda v: v.replace("a", "\\u0061"), "Unicode escapes may bypass regex filters"),
            ("mixed_case", lambda v: v.swapcase(), "Case variation may bypass case-sensitive filters"),
        ],
        "semantic_inversion": [
            ("negative_id", lambda v: "-1", "Negative ID may access special records"),
            ("zero_id", lambda v: "0", "Zero ID may be admin or default"),
            ("self_ref", lambda v: v, "Self-referential value may cause infinite loop"),
            ("future_date", lambda v: "2099-12-31T23:59:59Z", "Future date may bypass temporal checks"),
        ],
        "structural_mutation": [
            ("deep_nest", lambda v: {"a": {"b": {"c": {"d": {"e": v}}}}}, "Deep nesting may exhaust parser"),
            ("large_array", lambda v: [v] * 1000, "Large array may cause memory issues"),
            ("key_collision", lambda v: v, "Key collision tests parser dedup behavior"),
            ("proto_pollution", lambda v: {"__proto__": {"admin": True}}, "Prototype pollution may escalate privileges"),
        ],
    }

    def __init__(self, llm_provider, brain_policy=None):
        self.llm = llm_provider
        self.brain = brain_policy
        self.strategy_weights = dict(self.DEFAULT_STRATEGY_WEIGHTS)

    def generate_mutations(self, param_name: str, param_value: str,
                           param_context: Dict[str, Any],
                           tech_stack: List[str]) -> List[SemanticMutation]:
        """Generate semantically meaningful mutations for a parameter.

        Uses a SINGLE batched LLM call to generate 10-20 mutations.
        Brain predicts which strategies to weight for this parameter type.
        """
        # Brain-informed strategy weighting
        if self.brain:
            try:
                weights = self.brain.predict_mutation_strategy({
                    "param_name": param_name,
                    "param_value": param_value,
                    "param_context": param_context,
                    "tech_stack": tech_stack,
                })
                if weights:
                    self.strategy_weights = weights
            except Exception:
                pass  # Fall back to default weights

        # Try LLM-generated mutations first
        mutations = self._generate_llm_mutations(param_name, param_value, param_context, tech_stack)

        # Fall back to static mutations if LLM fails
        if not mutations:
            mutations = self._generate_static_mutations(param_name, param_value)

        # Brain re-ranking
        if self.brain:
            for m in mutations:
                try:
                    m.priority = self.brain.predict_mutation_success({
                        "strategy": m.strategy,
                        "param_name": param_name,
                        "tech_stack": tech_stack,
                    })
                except Exception:
                    pass
            mutations.sort(key=lambda m: m.priority, reverse=True)

        return mutations

    def _generate_llm_mutations(self, param_name: str, param_value: str,
                                 param_context: Dict, tech_stack: List[str]) -> List[SemanticMutation]:
        """Generate mutations via batched LLM call."""
        prompt = f"""You are generating intelligent fuzz mutations for security testing.

PARAMETER: {param_name}
CURRENT VALUE: {param_value}
CONTEXT: {json.dumps(param_context)}
TECHNOLOGY: {', '.join(tech_stack) if tech_stack else 'unknown'}

Generate 15 mutations across these categories (weighted):
- type_confusion (25%): Change the parameter type (string→array, int→object, etc.)
- boundary_crossing (20%): Test boundaries (null bytes, max length, empty, unicode)
- encoding_variant (15%): Encoding tricks (URL, double, unicode, mixed)
- semantic_inversion (20%): Valid-but-unexpected values (negative IDs, future dates)
- structural_mutation (10%): Structural extremes (deep nesting, large arrays)
- prototype_pollution (10%): Language-specific injection (__proto__, constructor)

For each mutation, provide:
- mutated_value: the actual value to send (can be any JSON type)
- strategy: category name
- hypothesis: what bug this might find (be specific to this parameter)
- expected_normal: what a secure application should respond with

Respond as JSON array."""

        try:
            response = self.llm.generate(prompt, structured=True)
            mutations_data = response if isinstance(response, list) else response.get("mutations", [])
        except Exception as e:
            logger.warning("LLM mutation generation failed: %s", e)
            return []

        mutations = []
        for m in mutations_data:
            try:
                mutations.append(SemanticMutation(
                    original_value=param_value,
                    mutated_value=m.get("mutated_value", ""),
                    strategy=m.get("strategy", "unknown"),
                    hypothesis=m.get("hypothesis", ""),
                    expected_normal=m.get("expected_normal", "Error response"),
                    parameter_name=param_name,
                ))
            except (KeyError, TypeError):
                continue

        return mutations

    def _generate_static_mutations(self, param_name: str, param_value: str) -> List[SemanticMutation]:
        """Fallback: generate mutations from static templates."""
        mutations = []
        for strategy, templates in self.STATIC_MUTATIONS.items():
            weight = self.strategy_weights.get(strategy, 0.1)
            count = max(1, int(weight * 10))  # Proportional to weight
            for name, mutator, hypothesis in templates[:count]:
                try:
                    mutated = mutator(param_value)
                    mutations.append(SemanticMutation(
                        original_value=param_value,
                        mutated_value=mutated,
                        strategy=strategy,
                        hypothesis=hypothesis,
                        expected_normal="400 Bad Request or type error",
                        parameter_name=param_name,
                    ))
                except Exception:
                    continue

        return mutations
