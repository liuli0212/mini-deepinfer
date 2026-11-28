"""Manifold-Constrained Hyper-Connections (mHC) matching DeepSeek-V4.1 exact math.

Reference formulas verified against `vendor/DeepGEMM/tests/test_mega_mhc.py` and
`deepinfer/model_executor/models/v4_modules/hc.py`:
- Residual trunk shape: `[num_tokens, hc_mult, hidden_size]`
- Dynamic mixing coefficients projected from RMS-normalized flattened trunk
- Sinkhorn-Knopp normalization projects `comb_res_mix` onto the Birkhoff polytope
  (doubly stochastic matrices) for stable multi-stream residual propagation
- Supports both `hc_shifted=True` (V4.1 default) and `hc_shifted=False` (with `HCHead`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from mini_deepinfer.config import V41Config
from mini_deepinfer.layers.primitives import RMSNorm


def sinkhorn_normalize(x: torch.Tensor, iters: int = 10, eps: float = 1e-6) -> torch.Tensor:
    """Sinkhorn-Knopp normalization matching DeepGEMM's `_sinkhorn_reference`."""
    value = x.float().softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def expand_to_mhc(hidden: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Expand single-stream `[N, H]` embeddings into `[N, hc_mult, H]` trunk."""
    return hidden.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()


def make_identity_pre_mix(num_tokens: int, hc_mult: int, device: torch.device) -> torch.Tensor:
    """Initial one-hot mix `[N, hc_mult, 1]` used by the first shifted mHC sub-layer."""
    mix = torch.zeros((num_tokens, hc_mult, 1), dtype=torch.float32, device=device)
    mix[:, 0, 0] = 1.0
    return mix


def mhc_pre_apply_mix(residual: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Mix `hc_mult` streams `[N, M, H]` into single-stream `[N, H]`."""
    return (residual.float() * pre_mix.float()).sum(dim=1).to(residual.dtype)


def mhc_post(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """Merge single-stream `sublayer_out [N, H]` back into `[N, M, H]` trunk."""
    out = sublayer_out.float().unsqueeze(1) * post_mix.float()
    out = out + torch.einsum("tij,tih->tjh", comb_res_mix.float(), residual.float())
    return out.to(residual.dtype)


@dataclass
class HCLazyPostData:
    """Carries pending post-mix state from one sub-layer to the next (lazy fusion pattern)."""

    residual: torch.Tensor  # [N, hc_mult, H]
    post_mix: torch.Tensor  # [N, hc_mult, 1]
    comb_res_mix: torch.Tensor  # [N, hc_mult, hc_mult]
    pre_mix: torch.Tensor | None = None  # [N, hc_mult, 1], populated when hc_shifted=True


class MHCSubLayer(nn.Module):
    """mHC parameters and pre-mixing step for one sub-layer (attention or FFN)."""

    def __init__(self, cfg: V41Config, layer_id: int) -> None:
        super().__init__()
        self.hc_mult = cfg.hc_mult
        self.hidden_size = cfg.hidden_size
        self.hc_shifted = cfg.hc_shifted
        self.hc_post_mult_value = cfg.hc_post_mult_value
        self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
        self.hc_pre_eps = cfg.hc_eps
        self.hc_sinkhorn_eps = cfg.hc_eps
        self.hc_norm_eps = cfg.rms_norm_eps

        m = cfg.hc_mult
        channels = m * (m + 2)
        base = torch.cat(
            [
                torch.full((m,), -cfg.hc_pre_init_value, dtype=torch.float32),
                torch.full((m,), cfg.hc_post_init_value, dtype=torch.float32),
                (torch.eye(m, dtype=torch.float32) * cfg.hc_res_init_value * 2.0 - cfg.hc_res_init_value).flatten(),
            ]
        )
        base[layer_id % m] = cfg.hc_pre_init_value

        self.base = nn.Parameter(base)
        self.fn = nn.Parameter(torch.zeros((channels, m * cfg.hidden_size), dtype=torch.float32))
        self.scale = nn.Parameter(torch.full((3,), cfg.hc_dynamic_scale, dtype=torch.float32))
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def compute_mixes(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(pre_mix, post_mix, comb_res_mix)` from trunk `[N, M, H]`."""
        m = self.hc_mult
        res_f = residual.float()
        flat = res_f.flatten(1)  # [N, M*H]
        mixes = flat @ self.fn.float().T  # [N, M*(M+2)]
        inv_rms = torch.rsqrt(res_f.pow(2).sum(dim=(1, 2)) / (m * self.hidden_size) + self.hc_norm_eps).unsqueeze(1)
        mixes = mixes * inv_rms

        scales = torch.cat(
            (
                self.scale[0].expand(m),
                self.scale[1].expand(m),
                self.scale[2].expand(m * m),
            )
        ).float()
        mixes = mixes * scales + self.base.float()

        pre_mix = mixes[:, :m].sigmoid().unsqueeze(-1) + self.hc_pre_eps  # [N, M, 1]
        post_mix = (mixes[:, m : 2 * m].sigmoid() * self.hc_post_mult_value).unsqueeze(-1)  # [N, M, 1]
        comb_res_mix = sinkhorn_normalize(
            mixes[:, 2 * m :].view(-1, m, m),
            iters=self.hc_sinkhorn_iters,
            eps=self.hc_sinkhorn_eps,
        )  # [N, M, M]
        return pre_mix, post_mix, comb_res_mix

    def pre_norm_forward(
        self,
        residual: torch.Tensor,
        prev_pre_mix: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, HCLazyPostData]:
        """Apply mHC pre-mix + sub-layer RMSNorm, returning `(normed_input, lazy_post_data)`."""
        pre_mix, post_mix, comb_res_mix = self.compute_mixes(residual)
        if self.hc_shifted:
            assert prev_pre_mix is not None, "hc_shifted=True requires prev_pre_mix"
            layer_input = mhc_pre_apply_mix(residual, prev_pre_mix)
            next_pre_mix = pre_mix
        else:
            layer_input = mhc_pre_apply_mix(residual, pre_mix)
            next_pre_mix = None
        normed = self.norm(layer_input)
        return normed, HCLazyPostData(
            residual=residual,
            post_mix=post_mix,
            comb_res_mix=comb_res_mix,
            pre_mix=next_pre_mix,
        )


class HCHead(nn.Module):
    """Non-shifted mHC final fold-back head (`[N, hc_mult, H] -> [N, H]`)."""

    def __init__(self, cfg: V41Config) -> None:
        super().__init__()
        m = cfg.hc_mult
        self.hc_mult = m
        self.hidden_size = cfg.hidden_size
        self.hc_pre_eps = cfg.hc_eps
        self.hc_norm_eps = cfg.rms_norm_eps

        base = torch.full((m,), -cfg.hc_pre_init_value, dtype=torch.float32)
        base[0] = cfg.hc_pre_init_value
        self.base = nn.Parameter(base)
        self.fn = nn.Parameter(torch.zeros((m, m * cfg.hidden_size), dtype=torch.float32))
        self.scale = nn.Parameter(torch.full((1,), cfg.hc_dynamic_scale, dtype=torch.float32))

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        res_f = residual.float()
        mixes = res_f.flatten(1) @ self.fn.float().T
        inv_rms = torch.rsqrt(res_f.pow(2).sum(dim=(1, 2)) / (self.hc_mult * self.hidden_size) + self.hc_norm_eps).unsqueeze(1)
        mix = (mixes * inv_rms * self.scale.float() + self.base.float()).sigmoid().unsqueeze(-1) + self.hc_pre_eps
        return mhc_pre_apply_mix(residual, mix)
