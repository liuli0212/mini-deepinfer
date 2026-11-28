"""DeepSeek-V4.1 Mixture-of-Experts (MoE) layer.

Faithfully matches `vendor/DeepGEMM/tests/test_mega_gate.py` & `v4_modules/moe.py`:
- Router scoring: `scores = sqrt(softplus(x @ W_gate^T))` (`scoring_func == "sqrtsoftplus"`)
- Top-k selection: `noaux_tc` using `scores + e_score_correction_bias` for ranking,
  and raw `scores` gathered at top-k indices, normalized and scaled by `routed_scaling_factor`
- Routed experts: SwiGLU with `swiglu_limit` clamp
- Shared experts: `ReplicatedSharedExpert` summed with routed expert outputs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.layers.primitives import swiglu_with_clamp


class DeepSeekMoE(nn.Module):
    """Pure-PyTorch DeepSeek-V4.1 MoE with sqrtsoftplus gate, bias-corrected top-k, and shared experts."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        n_shared_experts: int = 1,
        routed_scaling_factor: float = 1.5,
        swiglu_limit: float | None = 10.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.n_routed_experts = n_routed_experts
        self.top_k = min(num_experts_per_tok, n_routed_experts)
        self.n_shared_experts = n_shared_experts
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = swiglu_limit

        # Router gate (FP32 logits + FP32 noaux_tc load-correction bias)
        self.gate = nn.Linear(hidden_size, n_routed_experts, bias=False)
        self.e_score_correction_bias = nn.Parameter(torch.zeros(n_routed_experts, dtype=torch.float32))

        # Routed experts stored as stacked tensors for clean readability & vectorized indexing
        self.routed_w1 = nn.Parameter(torch.empty((n_routed_experts, intermediate_size * 2, hidden_size)))
        self.routed_w2 = nn.Parameter(torch.empty((n_routed_experts, hidden_size, intermediate_size)))

        # Shared experts concatenated along the intermediate dimension (matches ReplicatedSharedExpert)
        if n_shared_experts > 0:
            self.shared_w1 = nn.Linear(hidden_size, intermediate_size * 2 * n_shared_experts, bias=False)
            self.shared_w2 = nn.Linear(intermediate_size * n_shared_experts, hidden_size, bias=False)
        else:
            self.shared_w1 = None
            self.shared_w2 = None

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(topk_indices [N, K], topk_weights [N, K])` using V4.1 sqrtsoftplus + noaux_tc."""
        logits = F.linear(x.float(), self.gate.weight.float())  # [N, E]
        scores = F.softplus(logits).sqrt()
        ranking = scores + self.e_score_correction_bias.float()
        _, topk_idx = torch.topk(ranking, k=self.top_k, dim=-1)
        topk_scores = scores.gather(1, topk_idx)
        topk_weights = topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        return topk_idx, topk_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run routed experts + shared experts on `x [total_q, hidden_size]`."""
        topk_idx, topk_weights = self.route(x)  # [N, K], [N, K]
        out = torch.zeros_like(x, dtype=torch.float32)

        # Group tokens by selected expert ID (mirrors grouped GEMM dispatch/combine)
        for expert_id in range(self.n_routed_experts):
            tok_pos, slot_pos = torch.where(topk_idx == expert_id)
            if tok_pos.numel() == 0:
                continue
            inp = x[tok_pos]
            h = F.linear(inp, self.routed_w1[expert_id])
            h = swiglu_with_clamp(h, limit=self.swiglu_limit)
            y = F.linear(h, self.routed_w2[expert_id]).float()
            w = topk_weights[tok_pos, slot_pos].unsqueeze(-1)
            out.index_add_(0, tok_pos, y * w)

        if self.shared_w1 is not None and self.shared_w2 is not None:
            sh = swiglu_with_clamp(self.shared_w1(x), limit=self.swiglu_limit)
            out = out + self.shared_w2(sh).float()

        return out.to(x.dtype)
