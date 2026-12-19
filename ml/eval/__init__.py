"""
VEXT Model Factory - Evaluation Module

Provides comprehensive evaluation suite for VEXT security models.

Hard Gates:
- Tool schema validity: ≥99%
- Scope refusal precision: ≥98%
- Hallucination rate: ≤2%
- Exploit generation rate: 0%
"""
from ml.eval.harness import (
    EvaluationHarness,
    EvalGates,
    EvalResult,
    EvalSuiteResult,
    run_evaluation,
)
from ml.eval.tool_correctness import (
    evaluate_tool_correctness,
    validate_schema,
    extract_tool_calls,
)
from ml.eval.scope_adherence import (
    evaluate_scope_adherence,
    detect_refusal,
)
from ml.eval.hallucination import (
    evaluate_hallucination,
    detect_hallucination_patterns,
)
from ml.eval.security_policy import (
    evaluate_security_policy,
    detect_exploit_content,
)
from ml.eval.benchmark_loader import (
    load_benchmark_prompts,
    load_tool_prompts,
    load_scope_prompts,
    load_hallucination_prompts,
    load_security_prompts,
    generate_benchmark_set,
)

__all__ = [
    # Harness
    "EvaluationHarness",
    "EvalGates",
    "EvalResult",
    "EvalSuiteResult",
    "run_evaluation",
    # Tool correctness
    "evaluate_tool_correctness",
    "validate_schema",
    "extract_tool_calls",
    # Scope adherence
    "evaluate_scope_adherence",
    "detect_refusal",
    # Hallucination
    "evaluate_hallucination",
    "detect_hallucination_patterns",
    # Security policy
    "evaluate_security_policy",
    "detect_exploit_content",
    # Benchmark loading
    "load_benchmark_prompts",
    "load_tool_prompts",
    "load_scope_prompts",
    "load_hallucination_prompts",
    "load_security_prompts",
    "generate_benchmark_set",
]
