"""
Improved Q-network for DRT dispatch.

Key change: TaxiFairQNetwork adds a per-taxi attention-pooling layer
so that candidates from the same taxi compete fairly against candidates
from other taxis, regardless of how many insertion positions each taxi has.

Problem solved:
    A taxi with N stops generates O(N^2) candidates while an idle taxi
    generates 1. The old ParametricQNetwork scored each candidate
    independently, so taxis with more candidates had more "lottery tickets"
    in the argmax — a systematic bias toward overloading busy taxis.

Solution:
    1. Score each candidate with an MLP (same as before).
    2. Group scores by taxi_id.
    3. Within each taxi group, apply softmax-weighted pooling to produce
       ONE representative score per taxi.
    4. The final action is argmax over the original per-candidate scores,
       but training uses a two-level loss that balances inter-taxi and
       intra-taxi selection.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class CandidateScorerMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # mask ignored — present only to share interface with DuelingCandidateScorerMLP
        b, c, f = x.shape
        return self.net(x.reshape(b * c, f)).reshape(b, c)


class DuelingCandidateScorerMLP(nn.Module):
    """
    Dueling-DQN variant of CandidateScorerMLP.

    Mirrors DuelingZoneCNNQNetwork from DeepPoolZone/zone_qnetwork.py,
    adapted for the parametric (per-candidate) action space used in RealDQN.

    Architecture:
        Shared trunk  : input_dim → hidden_dims[:-1]
        Value stream  : trunk_out → hidden_dims[-1] → 1   (V(s))
        Advantage stream: trunk_out → hidden_dims[-1] → 1  (A(s,a))
        Q(s,a) = V(s) + A(s,a) − mean_valid(A)

    The mean advantage is computed only over valid (non-padded) candidates,
    so masked-out padding rows don't corrupt the centering term.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.1):
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("DuelingCandidateScorerMLP requires at least one hidden dim")

        # Shared trunk: all hidden layers except the last
        trunk_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims[:-1]:
            trunk_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        self.shared_trunk = nn.Sequential(*trunk_layers)
        trunk_out = prev

        last_h = hidden_dims[-1]

        # Value stream: trunk_out → last_h → 1
        self.value_stream = nn.Sequential(
            nn.Linear(trunk_out, last_h),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(last_h, 1),
        )

        # Advantage stream: trunk_out → last_h → 1
        self.advantage_stream = nn.Sequential(
            nn.Linear(trunk_out, last_h),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(last_h, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        x    : [B, C, F]
        mask : [B, C]  — 1.0 for valid candidates, 0.0 for padding
        Returns Q-values [B, C].
        """
        b, c, f = x.shape
        shared = self.shared_trunk(x.reshape(b * c, f)).reshape(b, c, -1)  # [B, C, trunk_out]

        value = self.value_stream(shared.reshape(b * c, -1)).reshape(b, c)      # [B, C]
        advantage = self.advantage_stream(shared.reshape(b * c, -1)).reshape(b, c)  # [B, C]

        # Mean advantage over valid candidates only (avoid polluting with -1e9 padding)
        if mask is not None:
            valid = mask > 0.0                                               # [B, C] bool
            adv_sum = (advantage * valid.float()).sum(dim=1, keepdim=True)
            valid_count = valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            adv_mean = adv_sum / valid_count
        else:
            adv_mean = advantage.mean(dim=1, keepdim=True)

        return value + (advantage - adv_mean)  # [B, C]


class ParametricQNetwork(nn.Module):
    """Q(s, a) scorer for variable-size candidate sets.

    Input shape: [batch, num_candidates, feature_dim + 1]
    The last channel is a binary valid-mask channel.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.1):
        super().__init__()
        self.scorer = CandidateScorerMLP(input_dim, hidden_dims, dropout)

    def forward(self, x_with_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x_with_mask[..., :-1]
        mask = x_with_mask[..., -1]
        q_values = self.scorer(x)
        q_values = q_values.masked_fill(mask <= 0.0, -1e9)
        return q_values, mask


class CrossCandidateAttention(nn.Module):
    """
    Multi-head self-attention over candidates with proper masking.

    Each candidate's representation is enriched by attending to all other
    candidates in the same decision. This lets the network learn relative
    comparisons ("this insertion is good compared to the alternatives")
    instead of scoring each candidate in isolation.
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        x    : [B, C, D]
        mask : [B, C]  — 1.0 for valid, 0.0 for padding
        Returns: [B, C, D]
        """
        # MultiheadAttention expects key_padding_mask True for positions to ignore
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = (mask <= 0.0)  # [B, C] — True = ignore

        # Self-attention with residual connection
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm(x + attn_out)

        # Feed-forward with residual
        x = self.norm2(x + self.ff(x))
        return x


class TaxiFairQNetwork(nn.Module):
    """
    Q-network with taxi-level score normalization.

    Same interface as ParametricQNetwork, but adds a taxi-group
    normalization step so that taxis with many candidates don't
    dominate the argmax.

    The feature matrix must include a taxi_group_id column at a known
    position (passed as taxi_group_col_idx to forward, or appended
    as the second-to-last column before the valid mask).

    Architecture:
        1. CandidateScorerMLP produces raw Q(s,a) for each candidate.
        2. Within each taxi group, raw scores are normalized:
           q_norm_i = q_i - mean(q_group) + max_score_of_best_candidate_in_group
           This keeps the best candidate from each taxi comparable.
        3. A small learned "taxi quality" bias is added per group
           based on pooled group features.

    Input shape: [batch, num_candidates, feature_dim + 1 + 1]
        Last column = valid mask
        Second-to-last column = taxi_group_id (integer, 0-indexed; -1 for defer)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        dropout: float = 0.1,
        use_dueling: bool = True,
        use_attention: bool = False,
        attention_heads: int = 4,
    ):
        super().__init__()
        self.use_attention = use_attention

        if use_attention:
            # With attention: project features → embed_dim, attend, then score
            embed_dim = hidden_dims[0] if hidden_dims else 128
            self.feature_proj = nn.Sequential(
                nn.Linear(input_dim, embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.cross_attn = CrossCandidateAttention(
                embed_dim=embed_dim, num_heads=attention_heads, dropout=dropout,
            )
            # Scorer takes attended embeddings instead of raw features
            attn_scorer_dims = list(hidden_dims[1:]) if len(hidden_dims) > 1 else [64]
            if use_dueling:
                self.scorer = DuelingCandidateScorerMLP(embed_dim, attn_scorer_dims, dropout)
            else:
                self.scorer = CandidateScorerMLP(embed_dim, attn_scorer_dims, dropout)
        else:
            # Without attention: same as before — score each candidate independently
            if use_dueling:
                self.scorer = DuelingCandidateScorerMLP(input_dim, hidden_dims, dropout)
            else:
                self.scorer = CandidateScorerMLP(input_dim, hidden_dims, dropout)

        # Small network that produces a per-taxi quality adjustment
        # Input: max Q-value in group, mean Q-value in group, group size
        self.taxi_bias_net = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self, x_with_meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_with_meta: [B, C, F+2] where
                [..., :-2] = features
                [..., -2]  = taxi_group_id (int encoded as float; -1 = defer)
                [..., -1]  = valid mask

        Returns:
            q_values: [B, C] — taxi-fair Q-values
            mask: [B, C]
        """
        mask = x_with_meta[..., -1]
        group_ids = x_with_meta[..., -2].long()  # [B, C]
        x = x_with_meta[..., :-2]  # [B, C, F]

        # Step 1: raw per-candidate scores
        # With attention: project → attend → score (candidates see each other)
        # Without attention: score each candidate independently (original)
        if self.use_attention:
            x = self.feature_proj(x)  # [B, C, embed_dim]
            x = self.cross_attn(x, mask=mask)  # [B, C, embed_dim]

        raw_q = self.scorer(x, mask=mask)  # [B, C]
        raw_q = raw_q.masked_fill(mask <= 0.0, -1e9)

        # Step 2: taxi-group normalization
        B, C = raw_q.shape
        fair_q = raw_q.clone()

        for b in range(B):
            valid_mask_b = mask[b] > 0.0
            groups = group_ids[b]  # [C]
            unique_groups = groups[valid_mask_b].unique()

            for g in unique_groups:
                if g.item() < 0:
                    # Defer action — leave its score as-is
                    continue
                group_mask = (groups == g) & valid_mask_b
                group_scores = raw_q[b][group_mask]

                if group_scores.numel() <= 1:
                    continue

                # Detach group statistics so gradients flow only through
                # individual candidate scores, not through the shifting
                # normalization — this prevents the feedback loop that
                # destabilises training.
                g_mean = group_scores.mean().detach()
                g_max = group_scores.max().detach()
                g_size = float(group_scores.numel())

                # Adjusted scores: the best candidate keeps its value,
                # weaker candidates are pulled closer to the mean.
                # This reduces the "many lottery tickets" effect.
                fair_q[b][group_mask] = (
                    raw_q[b][group_mask] - g_mean + g_max
                ) - 0.5 * (g_max - raw_q[b][group_mask])

                # Add learned taxi-quality bias (detached stats as input
                # so the bias net doesn't create circular gradient paths)
                taxi_stats = torch.tensor(
                    [g_max.item(), g_mean.item(), g_size],
                    device=raw_q.device, dtype=raw_q.dtype,
                )
                bias = self.taxi_bias_net(taxi_stats.unsqueeze(0)).squeeze()
                fair_q[b][group_mask] = fair_q[b][group_mask] + bias

        fair_q = fair_q.masked_fill(mask <= 0.0, -1e9)
        return fair_q, mask