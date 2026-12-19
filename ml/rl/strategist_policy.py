"""
VEXT Brain - Strategist Policy (Layer 2)

High-level Decision Transformer that runs every ~10 operator steps.

Decides:
  - Which attack methodology to pursue (from 55 ATTACK_METHODOLOGIES)
  - Which endpoint cluster to focus on
  - Approach: aggressive / cautious / pivot / deepen
  - Phase transition: stay / advance

Input:
  - Graph embedding from GNN (128-dim)
  - Run-level state (phase, specialty, findings, coverage)
  - Cross-run learnings (past bypasses, hardened patterns)
  - Previous strategic outcome

Output:
  - Methodology index (55 choices)
  - Endpoint cluster scores (128-dim, dot product with GNN endpoint embeddings)
  - Approach index (4 choices)
  - Phase decision (2 choices: stay / advance)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional, Tuple

from ml.rl.technique_graph_gnn import GNN_OUTPUT_DIM


# ── Constants ────────────────────────────────────────────────────────────────

NUM_METHODOLOGIES = 55
NUM_APPROACHES = 4  # aggressive, cautious, pivot, deepen
APPROACH_VOCAB = ["aggressive", "cautious", "pivot", "deepen"]
NUM_PHASE_DECISIONS = 2  # stay, advance

# Strategist state dimensions
DIM_GRAPH_EMBEDDING = GNN_OUTPUT_DIM  # 128
DIM_RUN_STATE = 15 + 30 + 10  # phase one-hot + specialty one-hot + run progress
DIM_CROSS_RUN = 20  # past bypasses, hardened patterns, etc.
DIM_PREV_OUTCOME = 5  # was previous strategy productive
STRATEGIST_INPUT_DIM = DIM_GRAPH_EMBEDDING + DIM_RUN_STATE + DIM_CROSS_RUN + DIM_PREV_OUTCOME  # 208

# Architecture
STRATEGIST_HIDDEN_DIM = 256
STRATEGIST_NUM_LAYERS = 4
STRATEGIST_NUM_HEADS = 4
STRATEGIST_CONTEXT_LENGTH = 10  # 10 strategic timesteps
STRATEGIST_DROPOUT = 0.1


# ── Decision Transformer Core ────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention for autoregressive sequence modeling."""

    def __init__(self, hidden_dim: int, num_heads: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        # Causal mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """Transformer block with causal attention + FFN."""

    def __init__(self, hidden_dim: int, num_heads: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.attn = CausalSelfAttention(hidden_dim, num_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ── Strategist Decision Transformer ─────────────────────────────────────────

class StrategistPolicy(nn.Module):
    """
    Strategist Decision Transformer.

    Sequence format: (RTG_1, state_1, action_1, RTG_2, state_2, action_2, ...)
    Context: 10 strategic timesteps × 3 tokens = 30 tokens max.

    At inference: given RTG + state → predict action (methodology + approach + phase).
    """

    def __init__(
        self,
        state_dim: int = STRATEGIST_INPUT_DIM,
        hidden_dim: int = STRATEGIST_HIDDEN_DIM,
        num_layers: int = STRATEGIST_NUM_LAYERS,
        num_heads: int = STRATEGIST_NUM_HEADS,
        max_timesteps: int = STRATEGIST_CONTEXT_LENGTH,
        dropout: float = STRATEGIST_DROPOUT,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.max_timesteps = max_timesteps
        max_seq_len = max_timesteps * 3  # RTG + state + action per timestep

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
            nn.Linear(NUM_METHODOLOGIES + NUM_APPROACHES + NUM_PHASE_DECISIONS, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Positional embeddings (learned, per-timestep)
        self.pos_embedding = nn.Embedding(max_timesteps, hidden_dim)
        # Token type embedding (RTG=0, state=1, action=2)
        self.token_type_embedding = nn.Embedding(3, hidden_dim)

        # Transformer
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, max_seq_len, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(hidden_dim)

        # Output heads (predict from state token position)
        self.methodology_head = nn.Linear(hidden_dim, NUM_METHODOLOGIES)
        self.endpoint_proj = nn.Linear(hidden_dim, GNN_OUTPUT_DIM)  # project to endpoint embedding space
        self.approach_head = nn.Linear(hidden_dim, NUM_APPROACHES)
        self.phase_head = nn.Linear(hidden_dim, NUM_PHASE_DECISIONS)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        states: torch.Tensor,      # (B, T, state_dim)
        actions: torch.Tensor,     # (B, T, action_dim) — one-hot encoded
        rtgs: torch.Tensor,        # (B, T, 1)
        timesteps: torch.Tensor,   # (B, T) — integer timestep indices
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            states: Strategic states (B, T, state_dim)
            actions: Previous strategic actions one-hot (B, T, action_dim)
            rtgs: Return-to-go values (B, T, 1)
            timesteps: Timestep indices (B, T)

        Returns:
            (methodology_logits, endpoint_scores, approach_logits, phase_logits)
            All at each timestep position.
        """
        B, T, _ = states.size()

        # Encode each token type
        state_emb = self.state_encoder(states)    # (B, T, H)
        action_emb = self.action_encoder(actions)  # (B, T, H)
        rtg_emb = self.rtg_encoder(rtgs)           # (B, T, H)

        # Add positional embeddings
        pos_emb = self.pos_embedding(timesteps.clamp(max=self.max_timesteps - 1))  # (B, T, H)

        # Add token type embeddings
        rtg_type = self.token_type_embedding(torch.zeros(B, T, dtype=torch.long, device=states.device))
        state_type = self.token_type_embedding(torch.ones(B, T, dtype=torch.long, device=states.device))
        action_type = self.token_type_embedding(torch.full((B, T), 2, dtype=torch.long, device=states.device))

        rtg_emb = rtg_emb + pos_emb + rtg_type
        state_emb = state_emb + pos_emb + state_type
        action_emb = action_emb + pos_emb + action_type

        # Interleave: (RTG_1, state_1, action_1, RTG_2, state_2, action_2, ...)
        # Shape: (B, T*3, H)
        tokens = torch.stack([rtg_emb, state_emb, action_emb], dim=2).reshape(B, T * 3, self.hidden_dim)

        # Transformer
        x = tokens
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        # Extract state token positions (indices 1, 4, 7, ...)
        state_positions = torch.arange(1, T * 3, 3, device=states.device)
        state_outputs = x[:, state_positions, :]  # (B, T, H)

        # Output heads
        methodology_logits = self.methodology_head(state_outputs)      # (B, T, 55)
        endpoint_scores = self.endpoint_proj(state_outputs)            # (B, T, 128)
        approach_logits = self.approach_head(state_outputs)            # (B, T, 4)
        phase_logits = self.phase_head(state_outputs)                  # (B, T, 2)

        return methodology_logits, endpoint_scores, approach_logits, phase_logits

    @torch.no_grad()
    def predict(
        self,
        state: torch.Tensor,       # (state_dim,)
        rtg: float,
        past_states: Optional[torch.Tensor] = None,   # (T-1, state_dim)
        past_actions: Optional[torch.Tensor] = None,   # (T-1, action_dim)
        past_rtgs: Optional[torch.Tensor] = None,      # (T-1, 1)
        past_timesteps: Optional[torch.Tensor] = None,  # (T-1,)
    ) -> Tuple[int, torch.Tensor, int, int]:
        """
        Predict next strategic action given current state and history.

        Returns:
            (methodology_idx, endpoint_scores, approach_idx, phase_decision)
        """
        self.eval()

        # Build sequence with history
        if past_states is not None and past_states.size(0) > 0:
            all_states = torch.cat([past_states, state.unsqueeze(0)], dim=0)
            # Pad actions with zeros for current timestep
            zero_action = torch.zeros(1, past_actions.size(-1), device=state.device)
            all_actions = torch.cat([past_actions, zero_action], dim=0)
            all_rtgs = torch.cat([past_rtgs, torch.tensor([[rtg]], device=state.device)], dim=0)
            T = all_states.size(0)
            all_timesteps = torch.arange(T, device=state.device)
        else:
            all_states = state.unsqueeze(0)
            action_dim = NUM_METHODOLOGIES + NUM_APPROACHES + NUM_PHASE_DECISIONS
            all_actions = torch.zeros(1, action_dim, device=state.device)
            all_rtgs = torch.tensor([[rtg]], device=state.device)
            all_timesteps = torch.zeros(1, dtype=torch.long, device=state.device)

        # Truncate to max context
        T = min(all_states.size(0), self.max_timesteps)
        all_states = all_states[-T:].unsqueeze(0)
        all_actions = all_actions[-T:].unsqueeze(0)
        all_rtgs = all_rtgs[-T:].unsqueeze(0)
        all_timesteps = all_timesteps[-T:].unsqueeze(0)

        # Forward
        meth_logits, ep_scores, app_logits, phase_logits = self.forward(
            all_states, all_actions, all_rtgs, all_timesteps,
        )

        # Take last timestep predictions
        methodology_idx = meth_logits[0, -1].argmax().item()
        endpoint_scores = ep_scores[0, -1]  # (128,) — dot product with endpoint embeddings
        approach_idx = app_logits[0, -1].argmax().item()
        phase_decision = phase_logits[0, -1].argmax().item()

        return methodology_idx, endpoint_scores, approach_idx, phase_decision


@dataclass
class StrategicDirective:
    """Output of the Strategist, consumed by the Operator."""
    methodology_idx: int
    methodology_name: str
    endpoint_scores: torch.Tensor  # (128,) — dot with GNN endpoint embeddings for ranking
    approach: str  # aggressive, cautious, pivot, deepen
    phase_decision: str  # stay, advance
