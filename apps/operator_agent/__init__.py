"""
Operator Agent — Tool chain execution engine.

Replaces per-tool task dispatch with chain-based execution:
one pod claims one chain task, executes N tools in sequence,
piping output from each step into the next.
"""
