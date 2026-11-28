"""Core mathematical primitives: RMSNorm, YaRN RoPE (+conjugate), and SwiGLU with clamp."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.config import RoPEScalingConfig


class RMSNorm(nn.Module):
    """FP32-accumulated RMSNorm matching DeepInfer's numerical semantics."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        out_scale: float = 1.0,
        use_weight: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.out_scale = float(out_scale)
        self.use_weight = use_weight
        if use_weight:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x_f * inv_rms
        if self.weight is not None:
            y = y * (self.weight.float() * self.out_scale)
        elif self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


def swiglu_with_clamp(x: torch.Tensor, limit: float | None = None) -> torch.Tensor:
    """SwiGLU activation `silu(gate) * up` with optional V4.1 clamp."""
    gate, up = x.chunk(2, dim=-1)
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _yarn_find_correction_dim(num_rotations: float, dim: int, base: float, max_pos: int) -> float:
    return (dim * math.log(max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))


def _yarn_find_correction_range(low_rot: float, high_rot: float, dim: int, base: float, max_pos: int) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_pos))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_pos))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low: float, high: float, dim: int) -> torch.Tensor:
    if low == high:
        high += 0.001
    ramp = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
    return ramp.clamp(0.0, 1.0)


class RotaryEmbedding(nn.Module):
    """Interleaved / NeoX RoPE with YaRN scaling and conjugate rotation support.

    DeepSeek-V4.1 uses `interleaved=True` (adjacent even/odd pairs) and applies
    `conjugate=True` on the trailing `qk_rope_head_dim` dimensions of attention
    context vectors before `Wv` projection.
    """

    def __init__(
        self,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float = 10000.0,
        *,
        interleaved: bool = True,
        yarn: RoPEScalingConfig | None = None,
    ) -> None:
        super().__init__()
        if rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim ({rotary_dim}) must be even")
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = float(base)
        self.interleaved = interleaved
        self.yarn = yarn

        inv_freq = self._compute_inv_freq()
        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cache", freqs.cos(), persistent=False)
        self.register_buffer("sin_cache", freqs.sin(), persistent=False)

    def _compute_inv_freq(self) -> torch.Tensor:
        half = self.rotary_dim // 2
        pos_freqs = self.base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        inv_freq_extrap = 1.0 / pos_freqs
        if self.yarn is None or self.yarn.factor <= 1.0:
            return inv_freq_extrap

        inv_freq_interp = 1.0 / (self.yarn.factor * pos_freqs)
        low, high = _yarn_find_correction_range(
            self.yarn.beta_fast,
            self.yarn.beta_slow,
            self.rotary_dim,
            self.base,
            self.yarn.original_max_position_embeddings,
        )
        mask = 1.0 - _yarn_linear_ramp_mask(low, high, half)
        return inv_freq_interp * (1.0 - mask) + inv_freq_extrap * mask

    def apply(self, x: torch.Tensor, positions: torch.Tensor, *, conjugate: bool = False) -> torch.Tensor:
        """Apply RoPE (or conjugate RoPE) to `x` of shape `[N, ..., rotary_dim]`."""
        pos = positions.to(dtype=torch.long, device=self.cos_cache.device).clamp(0, self.max_position_embeddings - 1)
        cos = self.cos_cache[pos]  # [N, rotary_dim // 2]
        sin = self.sin_cache[pos]
        if conjugate:
            sin = -sin

        # Broadcast cos/sin across any middle head dimensions.
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

        xf = x.float()
        if self.interleaved:
            x0 = xf[..., 0::2]
            x1 = xf[..., 1::2]
            out0 = x0 * cos - x1 * sin
            out1 = x0 * sin + x1 * cos
            out = torch.stack((out0, out1), dim=-1).flatten(-2)
        else:
            x0, x1 = xf.chunk(2, dim=-1)
            out = torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
        return out.to(x.dtype)

    def apply_tail(self, x: torch.Tensor, positions: torch.Tensor, *, conjugate: bool = False) -> torch.Tensor:
        """Apply RoPE only to the trailing `rotary_dim` channels of `x` (V4.1 layout)."""
        if x.shape[-1] == self.rotary_dim:
            return self.apply(x, positions, conjugate=conjugate)
        prefix = x[..., : -self.rotary_dim]
        rope_part = self.apply(x[..., -self.rotary_dim :], positions, conjugate=conjugate)
        return torch.cat((prefix, rope_part), dim=-1)
