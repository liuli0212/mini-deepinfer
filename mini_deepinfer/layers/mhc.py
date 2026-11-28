"""流形约束超连接 (Manifold-Constrained Hyper-Connections, mHC)。

【教学导读】
传统 Transformer 只有 1 条残差流 `[N, H]`，而 mHC 将残差拓宽为 `M = hc_mult` 条并行流 `[N, M, H]`。
在每个子层（Attention 或 MoE）前后，mHC 通过动态计算的三组系数完成“多流聚合 -> 子层计算 -> 多流混洗写回”：
1. **`pre_mix` `[N, M, 1]`**：将 `M` 条流加权坍缩为单路 `[N, H]`，经 RMSNorm 后送入子层。
2. **`post_mix` `[N, M, 1]`**：将子层的单路输出 `[N, H]` 广播放大写回 `M` 条流。
3. **`comb_res_mix` `[N, M, M]`**：使用 **Sinkhorn-Knopp 迭代归一化** 投影到 Birkhoff 多胞形
   （即每行之和为 1、每列之和为 1 的双随机矩阵流形），保证多路残差在几十层传播中能量守恒、不发散。

【两个关键工程技巧】
- **延迟写回 (`HCLazyPostData`)**：子层 `pre_norm_forward` 算出的 `post_mix` 和 `comb_res_mix` 暂存在
  `HCLazyPostData` 中，等到下一个子层开头才调用 `mhc_post` 把上一子层输出并入干道（便于底层算子融合）。
- **移位模式 (`hc_shifted=True`)**：第 0 个子层使用固定 One-hot 选择第 0 流；当前子层算出的 `pre_mix`
  留给**下一个子层**使用；最后一个子层产出的 `pre_mix` 直接在模型末尾完成多流到单流的最终折叠。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from mini_deepinfer.config import V41Config
from mini_deepinfer.layers.primitives import RMSNorm


def sinkhorn_normalize(x: torch.Tensor, iters: int = 10, eps: float = 1e-6) -> torch.Tensor:
    """Sinkhorn-Knopp 双随机矩阵归一化（严格对齐 DeepGEMM `_sinkhorn_reference`）。

    步骤：先对最后一维做 `softmax + eps` 得到正矩阵，随后交替做列归一化 (`dim=-2`)
    与行归一化 (`dim=-1`) 共 `iters` 轮，收敛至双随机矩阵。
    """
    value = x.float().softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def expand_to_mhc(hidden: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """将词嵌入单路输入 `[N, H]` 复制扩展为 `M = hc_mult` 路残差干道 `[N, M, H]`。"""
    return hidden.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()


def make_identity_pre_mix(num_tokens: int, hc_mult: int, device: torch.device) -> torch.Tensor:
    """生成初始 One-hot 混合权重 `[N, M, 1]`（仅第 0 路为 1），供 `hc_shifted=True` 的首个子层使用。"""
    mix = torch.zeros((num_tokens, hc_mult, 1), dtype=torch.float32, device=device)
    mix[:, 0, 0] = 1.0
    return mix


def mhc_pre_apply_mix(residual: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """mHC Pre-Mix：按权重 `pre_mix [N, M, 1]` 将多路干道 `[N, M, H]` 线性加权聚合为单路 `[N, H]`。"""
    return (residual.float() * pre_mix.float()).sum(dim=1).to(residual.dtype)


def mhc_post(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """mHC Post-Mix：将子层输出 `sublayer_out [N, H]` 与经双随机矩阵混洗后的旧干道 `residual [N, M, H]` 相加。

    公式：`trunk_next[t, j, h] = sublayer_out[t, h] * post_mix[t, j, 0] + sum_i comb_res_mix[t, i, j] * residual[t, i, h]`
    """
    out = sublayer_out.float().unsqueeze(1) * post_mix.float()
    out = out + torch.einsum("tij,tih->tjh", comb_res_mix.float(), residual.float())
    return out.to(residual.dtype)


@dataclass
class HCLazyPostData:
    """跨子层传递的延迟 Post-Mix 状态包（Lazy Fusion 模式）。"""

    residual: torch.Tensor  # 当前子层前的多路残差干道 [N, hc_mult, H]
    post_mix: torch.Tensor  # 当前子层输出的写回权重 [N, hc_mult, 1]
    comb_res_mix: torch.Tensor  # 当前子层的 Sinkhorn 双随机混洗矩阵 [N, hc_mult, hc_mult]
    pre_mix: torch.Tensor | None = None  # 当 hc_shifted=True 时，传给下一子层使用的 pre_mix [N, hc_mult, 1]


class MHCSubLayer(nn.Module):
    """单个子层（Attention 或 MoE）专属的 mHC 动态路由控制器与前置 RMSNorm。"""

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
        # 构造静态偏置 base（共 M + M + M*M 个通道）：
        # - 前 M 个 (pre_mix)：仅第 (layer_id % M) 路初始化为 +3.0，其余为 -3.0（轮流主读不同流）
        # - 中间 M 个 (post_mix)：初始化为 0.0（sigmoid(0) * 2.0 = 1.0 等权写回）
        # - 后 M*M 个 (comb_res_mix)：对角线为 +3.0，非对角线为 -3.0（Sinkhorn 后初始近似单位矩阵 I）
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
        """根据当前多路残差干道 `[N, M, H]` 动态预测 `(pre_mix, post_mix, comb_res_mix)`。"""
        m = self.hc_mult
        res_f = residual.float()
        flat = res_f.flatten(1)  # [N, M*H]
        mixes = flat @ self.fn.float().T  # [N, M*(M+2)]
        # 对整个展平干道做全局 RMS 缩放，保证动态项幅度稳定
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
        """执行子层前置聚合与 RMSNorm，返回 `(子层归一化输入, 延迟写回数据包)`。"""
        pre_mix, post_mix, comb_res_mix = self.compute_mixes(residual)
        if self.hc_shifted:
            # 移位模式：使用上一子层传来的 prev_pre_mix 聚合当前输入，把新算出的 pre_mix 传给下一子层
            assert prev_pre_mix is not None, "hc_shifted=True requires prev_pre_mix"
            layer_input = mhc_pre_apply_mix(residual, prev_pre_mix)
            next_pre_mix = pre_mix
        else:
            # 非移位模式：直接使用当前算出的 pre_mix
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
    """非移位模式 (`hc_shifted=False`) 下，在模型末尾将 `[N, M, H]` 折叠回 `[N, H]` 的专用投影头。"""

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
