"""基础数学原语：RMSNorm、YaRN 旋转位置编码（含共轭逆旋转）、带限幅的 SwiGLU。

【教学导读】
本模块提供 DeepSeek-V4.1 各子层共用的三个底层算子：
1. `RMSNorm`：全程使用 FP32 累加求均方根，防止 FP16/BF16 下平方和溢出。
2. `swiglu_with_clamp`：MoE 专家激活函数 `silu(gate) * up`，并对 `gate` 和 `up`
   施加 `[-limit, +limit]` 截断以防止深层专家激活值爆炸。
3. `RotaryEmbedding`：
   - **尾部局部旋转 (`apply_tail`)**：MLA 架构下，每个注意力头 `head_dim` 由前部的内容隐向量
     (`kv_lora_rank`) 与尾部的旋转位置向量 (`qk_rope_head_dim`) 拼接而成，RoPE 仅作用于尾部维度。
   - **交错配对 (`interleaved=True`)**：将相邻奇偶维度 `(2i, 2i+1)` 作为复数实部与虚部旋转。
   - **共轭逆旋转 (`conjugate=True`)**：在 MLA 注意力加权求和之后、乘以 `Wv` 之前，
     将尾部维度按当前 Query 位置做 `-theta` 逆旋转（`sin -> -sin`），把绝对位置编码转化为相对位置感知。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.config import RoPEScalingConfig


class RMSNorm(nn.Module):
    """FP32 精度累加的均方根层归一化 (Root Mean Square Layer Normalization)。"""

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
        # 强制转换为 FP32 计算 rsqrt(mean(x^2) + eps)，计算完成后再转回输入 dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x_f * inv_rms
        if self.weight is not None:
            y = y * (self.weight.float() * self.out_scale)
        elif self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


def swiglu_with_clamp(x: torch.Tensor, limit: float | None = None) -> torch.Tensor:
    """带限幅截断的 SwiGLU 激活函数：`silu(clamp(gate, max=limit)) * clamp(up, -limit, limit)`。"""
    gate, up = x.chunk(2, dim=-1)
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _yarn_find_correction_dim(num_rotations: float, dim: int, base: float, max_pos: int) -> float:
    """根据给定旋转周期数 `num_rotations` 反解对应的 RoPE 维度下标。"""
    return (dim * math.log(max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))


def _yarn_find_correction_range(low_rot: float, high_rot: float, dim: int, base: float, max_pos: int) -> tuple[int, int]:
    """计算 YaRN 高低频分界维度区间 `[low, high]`。"""
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_pos))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_pos))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low: float, high: float, dim: int) -> torch.Tensor:
    """生成 `[0, 1]` 线性过渡斜坡掩码，用于平滑混合外推频率与插值频率。"""
    if low == high:
        high += 0.001
    ramp = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
    return ramp.clamp(0.0, 1.0)


class RotaryEmbedding(nn.Module):
    """支持 Interleaved 奇偶交错布局、YaRN 频率缩放与共轭逆旋转的 RoPE 实现。"""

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
        """计算逆频率向量：若启用 YaRN，则高频保持外推、低频按 factor 线性插值、中频平滑过渡。"""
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
        """对最后一维长度为 `rotary_dim` 的张量 `x` 施加正旋转或共轭逆旋转 (`conjugate=True`)。"""
        pos = positions.to(dtype=torch.long, device=self.cos_cache.device).clamp(0, self.max_position_embeddings - 1)
        cos = self.cos_cache[pos]  # [N, rotary_dim // 2]
        sin = self.sin_cache[pos]
        if conjugate:
            # 共轭复数乘法等价于旋转角取反：cos(-theta) = cos(theta), sin(-theta) = -sin(theta)
            sin = -sin

        # 扩展中间的 head 维度以匹配 x 的形状 (例如 [N, H, D] 或 [N, D])
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

        xf = x.float()
        if self.interleaved:
            # Interleaved 模式：(0,1), (2,3), ... 相邻成对旋转
            x0 = xf[..., 0::2]
            x1 = xf[..., 1::2]
            out0 = x0 * cos - x1 * sin
            out1 = x0 * sin + x1 * cos
            out = torch.stack((out0, out1), dim=-1).flatten(-2)
        else:
            # NeoX 模式：前半段与后半段配对旋转
            x0, x1 = xf.chunk(2, dim=-1)
            out = torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
        return out.to(x.dtype)

    def apply_tail(self, x: torch.Tensor, positions: torch.Tensor, *, conjugate: bool = False) -> torch.Tensor:
        """仅对 `x` 最后一维的尾部 `rotary_dim` 个通道施加 RoPE，前部 `kv_lora_rank` 通道保持原样。"""
        if x.shape[-1] == self.rotary_dim:
            return self.apply(x, positions, conjugate=conjugate)
        prefix = x[..., : -self.rotary_dim]
        rope_part = self.apply(x[..., -self.rotary_dim :], positions, conjugate=conjugate)
        return torch.cat((prefix, rope_part), dim=-1)
