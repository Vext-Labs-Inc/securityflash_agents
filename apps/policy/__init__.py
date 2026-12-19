"""
VEXT Brain - Policy Network Integration Layer

In-process inference for the hierarchical policy network (GNN + Strategist + Operator).
Runs alongside the LLM in the autonomous agent, replacing ~80% of LLM calls
with <5ms policy decisions.

Components:
- policy_inference: ONNX/PyTorch model loading and inference
- hybrid_decider: Routes between policy network and LLM fallback
- runtime_graph: Real-time technique graph for GNN during live runs
- state_encoder: Live state encoding from AgentMemory + ETR buffer
"""
