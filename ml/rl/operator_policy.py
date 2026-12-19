"""
VEXT Brain - Operator Policy (Layer 3)

Low-level Decision Transformer that runs every step (<5ms).

Receives strategic directive from Strategist and picks concrete actions:
  - Tool selection from ~50 ACTION_VOCAB
  - Target endpoint (via dot product with GNN endpoint embeddings)

Input:
  - Strategic directive (methodology embedding + endpoint cluster + approach)
  - Endpoint embedding from GNN (for current target)
  - Step-level state (action history, per-tool success, endpoint context, discovery state)

Output:
  - action_type index (6 choices)
  - tool index (50 choices, masked by action type)
  - target scores (128-dim, dot product with GNN endpoint embeddings)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

from ml.rl.strategist_policy import CausalSelfAttention, TransformerBlock
from ml.rl.technique_graph_gnn import GNN_OUTPUT_DIM
from ml.rl.state_encoder import (
    NUM_ACTIONS, NUM_ACTION_TYPES,
    ACTION_VOCAB, ACTION_TYPE_VOCAB,
    DIM_ACTION_HISTORY, DIM_ENDPOINT_CONTEXT, DIM_DISCOVERY_STATE,
)


# ── Constants ────────────────────────────────────────────────────────────────

# Strategic directive dimensions
DIM_METHODOLOGY_EMB = 32   # Methodology index → learned embedding
DIM_ENDPOINT_CLUSTER = GNN_OUTPUT_DIM  # 128, from GNN
DIM_APPROACH = 4           # approach one-hot

# Step-level state
DIM_STEP_STATE = (
    DIM_ACTION_HISTORY +    # last 10 actions + per-tool success rates
    DIM_ENDPOINT_CONTEXT +  # current endpoint features + failure classes
    DIM_DISCOVERY_STATE     # findings, rate, queue
)

# Total operator input
OPERATOR_INPUT_DIM = DIM_METHODOLOGY_EMB + DIM_ENDPOINT_CLUSTER + DIM_APPROACH + DIM_ENDPOINT_CLUSTER + DIM_STEP_STATE

# Architecture
OPERATOR_HIDDEN_DIM = 256
OPERATOR_NUM_LAYERS = 6
OPERATOR_NUM_HEADS = 4
OPERATOR_CONTEXT_LENGTH = 20  # 20 operator timesteps
OPERATOR_DROPOUT = 0.1

# Action masking: which tools are valid for each action type
# Maps action_type_idx → set of valid tool indices in ACTION_VOCAB
ACTION_TYPE_MASKS = {
    0: set(range(0, 34)),      # cli_tool → first 34 tools
    1: set(range(34, 42)),     # browser → 8 browser subtypes
    2: set(range(42, 47)),     # shell → 5 shell categories
    3: {47},                    # wait
    4: {48},                    # analyze
    5: {49},                    # research
}


# ── Operator Decision Transformer ────────────────────────────────────────────

class OperatorPolicy(nn.Module):
    """
    Operator Decision Transformer.

    Sequence: (RTG_1, state_1, action_1, ..., RTG_T, state_T, ?)
    Context: 20 timesteps × 3 tokens = 60 tokens.

    Conditioned on Strategist's directive at each step.
    """

    def __init__(
        self,
        state_dim: int = OPERATOR_INPUT_DIM,
        hidden_dim: int = OPERATOR_HIDDEN_DIM,
        num_layers: int = OPERATOR_NUM_LAYERS,
        num_heads: int = OPERATOR_NUM_HEADS,
        max_timesteps: int = OPERATOR_CONTEXT_LENGTH,
        num_methodologies: int = 55,
        dropout: float = OPERATOR_DROPOUT,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.max_timesteps = max_timesteps
        max_seq_len = max_timesteps * 3

        self.state_dim = state_dim

        # Methodology embedding (learned, replaces one-hot)
        self.methodology_embedding = nn.Embedding(num_methodologies, DIM_METHODOLOGY_EMB)

        # Projection for raw state input (RAW_STATE_DIM → state_dim)
        # Used during training when only raw states are available
        # (no strategic context from Strategist)
        from ml.rl.state_encoder import RAW_STATE_DIM
        self.raw_state_projection = nn.Linear(RAW_STATE_DIM, state_dim)

        # Input encoders
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.rtg_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(NUM_ACTION_TYPES + NUM_ACTIONS, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Positional + token type embeddings
        self.pos_embedding = nn.Embedding(max_timesteps, hidden_dim)
        self.token_type_embedding = nn.Embedding(3, hidden_dim)

        # Transformer
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, max_seq_len, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(hidden_dim)

        # Output heads
        self.action_type_head = nn.Linear(hidden_dim, NUM_ACTION_TYPES)
        self.tool_head = nn.Linear(hidden_dim, NUM_ACTIONS)
        self.target_proj = nn.Linear(hidden_dim, GNN_OUTPUT_DIM)  # project to endpoint embedding space

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode_operator_state(
        self,
        methodology_idx: int,
        endpoint_cluster_emb: torch.Tensor,  # (128,) from Strategist
        approach_onehot: torch.Tensor,        # (4,)
        current_endpoint_emb: torch.Tensor,   # (128,) from GNN
        step_state: torch.Tensor,             # (DIM_STEP_STATE,)
    ) -> torch.Tensor:
        """
        Build the full operator state vector.

        Returns:
            (OPERATOR_INPUT_DIM,) tensor
        """
        meth_emb = self.methodology_embedding(
            torch.tensor(methodology_idx, device=step_state.device)
        )  # (32,)

        return torch.cat([
            meth_emb,
            endpoint_cluster_emb,
            approach_onehot,
            current_endpoint_emb,
            step_state,
        ], dim=-1)

    def forward(
        self,
        states: torch.Tensor,      # (B, T, state_dim)
        actions: torch.Tensor,     # (B, T, NUM_ACTION_TYPES + NUM_ACTIONS)
        rtgs: torch.Tensor,        # (B, T, 1)
        timesteps: torch.Tensor,   # (B, T)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            (action_type_logits, tool_logits, target_scores) at each timestep.
        """
        B, T, input_dim = states.size()

        # Auto-project raw states if needed (training without strategic context)
        if input_dim != self.state_dim:
            states = self.raw_state_projection(states)

        # Encode tokens
        state_emb = self.state_encoder(states)
        action_emb = self.action_encoder(actions)
        rtg_emb = self.rtg_encoder(rtgs)

        # Positional + token type
        pos_emb = self.pos_embedding(timesteps.clamp(max=self.max_timesteps - 1))

        rtg_type = self.token_type_embedding(torch.zeros(B, T, dtype=torch.long, device=states.device))
        state_type = self.token_type_embedding(torch.ones(B, T, dtype=torch.long, device=states.device))
        action_type = self.token_type_embedding(torch.full((B, T), 2, dtype=torch.long, device=states.device))

        rtg_emb = rtg_emb + pos_emb + rtg_type
        state_emb = state_emb + pos_emb + state_type
        action_emb = action_emb + pos_emb + action_type

        # Interleave
        tokens = torch.stack([rtg_emb, state_emb, action_emb], dim=2).reshape(B, T * 3, self.hidden_dim)

        # Transformer
        x = tokens
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        # Extract state positions
        state_positions = torch.arange(1, T * 3, 3, device=states.device)
        state_outputs = x[:, state_positions, :]

        # Output heads
        action_type_logits = self.action_type_head(state_outputs)   # (B, T, 6)
        tool_logits = self.tool_head(state_outputs)                 # (B, T, 50)
        target_scores = self.target_proj(state_outputs)             # (B, T, 128)

        return action_type_logits, tool_logits, target_scores

    @torch.no_grad()
    def predict(
        self,
        state: torch.Tensor,        # (state_dim,)
        rtg: float,
        past_states: Optional[torch.Tensor] = None,
        past_actions: Optional[torch.Tensor] = None,
        past_rtgs: Optional[torch.Tensor] = None,
        past_timesteps: Optional[torch.Tensor] = None,
        endpoint_embeddings: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[int, int, str]:
        """
        Predict next operator action.

        Returns:
            (action_type_idx, tool_idx, target_endpoint)
        """
        self.eval()

        # Build sequence
        if past_states is not None and past_states.size(0) > 0:
            all_states = torch.cat([past_states, state.unsqueeze(0)], dim=0)
            action_dim = NUM_ACTION_TYPES + NUM_ACTIONS
            zero_action = torch.zeros(1, action_dim, device=state.device)
            all_actions = torch.cat([past_actions, zero_action], dim=0)
            all_rtgs = torch.cat([past_rtgs, torch.tensor([[rtg]], device=state.device)], dim=0)
            T = all_states.size(0)
            all_timesteps = torch.arange(T, device=state.device)
        else:
            all_states = state.unsqueeze(0)
            action_dim = NUM_ACTION_TYPES + NUM_ACTIONS
            all_actions = torch.zeros(1, action_dim, device=state.device)
            all_rtgs = torch.tensor([[rtg]], device=state.device)
            all_timesteps = torch.zeros(1, dtype=torch.long, device=state.device)

        # Truncate to context
        T = min(all_states.size(0), self.max_timesteps)
        all_states = all_states[-T:].unsqueeze(0)
        all_actions = all_actions[-T:].unsqueeze(0)
        all_rtgs = all_rtgs[-T:].unsqueeze(0)
        all_timesteps = all_timesteps[-T:].unsqueeze(0)

        # Forward
        at_logits, tool_logits, target_scores = self.forward(
            all_states, all_actions, all_rtgs, all_timesteps,
        )

        # Decode last timestep
        action_type_idx = at_logits[0, -1].argmax().item()

        # Mask tool logits by action type
        valid_tools = ACTION_TYPE_MASKS.get(action_type_idx, set())
        mask = torch.full((NUM_ACTIONS,), float("-inf"), device=state.device)
        for idx in valid_tools:
            if idx < NUM_ACTIONS:
                mask[idx] = 0.0
        masked_tool_logits = tool_logits[0, -1] + mask
        tool_idx = masked_tool_logits.argmax().item()

        # Target endpoint via dot product with GNN embeddings
        target_endpoint = ""
        if endpoint_embeddings:
            target_vec = target_scores[0, -1]  # (128,)
            best_score = float("-inf")
            for ep, ep_emb in endpoint_embeddings.items():
                score = torch.dot(target_vec, ep_emb).item()
                if score > best_score:
                    best_score = score
                    target_endpoint = ep

        return action_type_idx, tool_idx, target_endpoint

    def get_action_name(self, action_type_idx: int, tool_idx: int) -> Tuple[str, str]:
        """Convert indices back to string names."""
        action_type = ACTION_TYPE_VOCAB[min(action_type_idx, NUM_ACTION_TYPES - 1)]
        tool_name = ACTION_VOCAB[min(tool_idx, NUM_ACTIONS - 1)]
        return action_type, tool_name


@dataclass
class OperatorAction:
    """Output of the Operator — a concrete action to execute."""
    action_type: str      # cli_tool, browser, shell, wait, analyze, research
    action_type_idx: int
    tool_name: str        # e.g., "vuln.sqli", "navigate", "file_read"
    tool_idx: int
    target_endpoint: str  # e.g., "/api/users?id=1"
    confidence: float = 0.0
