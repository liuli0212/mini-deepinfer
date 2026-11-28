r"""Engram：基于 N-gram 滚动哈希的稀疏记忆表与 mHC 多路门控融合。

【教学导读】
Engram 是一种将局部 N-gram 词组模式通过 O(1) 哈希查表直接注入浅层残差干道的稀疏参数机制：
1. **全局互素分桶 (`build_engram_layers`)**：
   对于每个 Engram 层、每个 N-gram 阶数 ($n = 2 \dots \text{max\_ngram\_size}$) 和每个注意力头，
   使用 `sympy.nextprime` 分配全局互不相同的素数桶大小 $P_{l,n,h}$，从而消除不同头之间的哈希冲突相关性。
2. **滚动乘法异或哈希 (`compute_hashes`)**：
   对每个 Token 回溯窗口 `[tok(t), tok(t-1), ..., tok(t-n+1)]` 做确定性滚动 XOR 哈希并对素数取模。
3. **mHC 干道门控注入 (`forward`)**：
   查表拼接后的特征通过 `fused_kv_projection` 投影为 $M$ 路 Key (`k_e`) 和 1 路共享 Value (`v_e`)，
   每路残差干道分别与对应的 Key 做 RMS 归一化点积 + Sigmoid 门控，按需吸入 Value。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sympy import nextprime
from torch import nn

from mini_deepinfer.config import V41Config


def build_ngram_token_ids(
    token_ids: list[int],
    history_prefix: list[int],
    max_ngram_size: int,
    pad_token_id: int,
) -> list[list[int]]:
    """为当前步的每个 Token 构建回溯 N-gram 矩阵 `[seqlen_q, max_ngram_size]`。

    其中第 `q` 行、第 `r` 列对应绝对位置 `pos_q - r` 处的 Token ID（不足处用 `pad_token_id` 填充）。
    通过传入 `history_prefix`（紧邻当前 Chunk 之前的 `max_ngram_size - 1` 个历史 Token），
    保证 Chunked Prefill 与增量 Decode 时的 N-gram 上下文与全量 Prefill 100% 一致。
    """
    prefix_needed = max_ngram_size - 1
    if len(history_prefix) >= prefix_needed:
        prefix = history_prefix[-prefix_needed:]
    else:
        prefix = [pad_token_id] * (prefix_needed - len(history_prefix)) + list(history_prefix)
    stream = prefix + list(token_ids)
    rows: list[list[int]] = []
    for i in range(len(token_ids)):
        center = prefix_needed + i
        rows.append([stream[center - r] for r in range(max_ngram_size)])
    return rows


class EngramLayer(nn.Module):
    """单层 Engram 稀疏哈希查表与 mHC 干道门控注入模块。"""

    def __init__(
        self,
        cfg: V41Config,
        layer_id: int,
        head_primes: list[list[int]],
        multipliers: np.ndarray,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hc_mult = cfg.hc_mult
        self.hidden_size = cfg.hidden_size
        self.max_ngram_size = cfg.engram_max_ngram_size
        self.n_heads = cfg.engram_n_heads
        self.head_dim = cfg.engram_head_dim
        self.eps = cfg.rms_norm_eps

        flat_primes = [p for order_primes in head_primes for p in order_primes]
        offsets: list[int] = []
        acc = 0
        for p in flat_primes:
            offsets.append(acc)
            acc += p
        self.total_entries = acc
        self.num_entries_per_token = len(flat_primes)
        self.embed_concat_dim = self.num_entries_per_token * self.head_dim

        self.register_buffer("multipliers", torch.tensor(multipliers, dtype=torch.int64), persistent=False)
        self.register_buffer("head_primes", torch.tensor(flat_primes, dtype=torch.int64), persistent=False)
        self.register_buffer("head_offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False)

        # 将本层所有 (ngram_order, head) 的素数分桶拼接在一张扁平大表 `table` 中，通过 `head_offsets` 寻址
        self.table = nn.Parameter(torch.empty((self.total_entries, self.head_dim)))

        # Fused KV 投影：将查表拼接向量映射为 M 路 Key + 1 路共享 Value
        self.fused_kv_projection = nn.Linear(self.embed_concat_dim, self.hidden_size * (self.hc_mult + 1), bias=False)
        self.weight_hidden = nn.Parameter(torch.ones((self.hc_mult, self.hidden_size)))
        self.weight_embed = nn.Parameter(torch.ones((self.hc_mult, self.hidden_size)))

    def compute_hashes(self, ngram_token_ids: torch.Tensor) -> torch.Tensor:
        """将 `[total_q, max_ngram_size]` 通过滚动乘法异或哈希映射为扁平表下标 `[total_q, slots]`。"""
        tokens = ngram_token_ids.to(dtype=torch.int64, device=self.multipliers.device)
        m = self.multipliers  # [max_ngram_size] 奇数随机乘子
        # 递推计算 2-gram, 3-gram, ..., max_ngram_size 的前缀哈希值
        running = tokens[:, 0] * m[0]
        order_hashes: list[torch.Tensor] = []
        for order_idx in range(1, self.max_ngram_size):
            running = torch.bitwise_xor(running, tokens[:, order_idx] * m[order_idx])
            order_hashes.append(running.abs())

        # 每个阶数的哈希值复制 n_heads 份，分别对各自头的素数取模并加上偏移量
        per_slot_hashes = torch.stack(order_hashes, dim=1).repeat_interleave(self.n_heads, dim=1)  # [N, slots]
        return torch.remainder(per_slot_hashes, self.head_primes.unsqueeze(0)) + self.head_offsets.unsqueeze(0)

    def forward(self, trunk: torch.Tensor, ngram_token_ids: torch.Tensor) -> torch.Tensor:
        """对 mHC 残差干道 `trunk [total_q, hc_mult, hidden_size]` 执行门控记忆融合。"""
        hashes = self.compute_hashes(ngram_token_ids)  # [N, slots]
        fetched = self.table[hashes].flatten(1)  # [N, slots * head_dim]
        kv = self.fused_kv_projection(fetched).view(trunk.shape[0], self.hc_mult + 1, self.hidden_size)
        k_e = kv[:, : self.hc_mult, :]  # [N, M, H] 每条残差流专属的检索 Key
        v_e = kv[:, self.hc_mult, :].unsqueeze(1)  # [N, 1, H] 所有残差流共享的记忆 Value

        # 对每条残差流和对应 Key 分别做 RMSNorm 后求缩放点积，经 Sigmoid 得到每条流的门控开关 gate
        t_f = trunk.float()
        k_f = k_e.float()
        t_norm = t_f * torch.rsqrt(t_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight_hidden.float().unsqueeze(0)
        k_norm = k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight_embed.float().unsqueeze(0)

        gate_logits = (t_norm * k_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(gate_logits)  # [N, M, 1]
        return (t_f + gate * v_e.float()).to(trunk.dtype)


def build_engram_layers(cfg: V41Config, seed: int = 0) -> nn.ModuleDict:
    """Create per-layer `EngramLayer` modules with globally unique prime sizes (matching `EngramLayout`)."""
    layers = nn.ModuleDict()
    if not cfg.engram_layer_ids:
        return layers

    seen: set[int] = set()
    n_orders = cfg.engram_max_ngram_size - 1
    bound = max(1, (np.iinfo(np.int64).max // max(cfg.vocab_size, 1)) // 2)

    for layer_id in cfg.engram_layer_ids:
        per_order: list[list[int]] = []
        for _ in range(n_orders):
            start = cfg.engram_vocab_size - 1
            order_primes: list[int] = []
            for _ in range(cfg.engram_n_heads):
                p = int(nextprime(start))
                while p in seen:
                    p = int(nextprime(p))
                seen.add(p)
                order_primes.append(p)
                start = p
            per_order.append(order_primes)
        rng = np.random.default_rng(int(seed + 10007 * int(layer_id)))
        multipliers = rng.integers(0, bound, size=(cfg.engram_max_ngram_size,), dtype=np.int64) * 2 + 1
        layers[str(layer_id)] = EngramLayer(cfg, layer_id, per_order, multipliers)
    return layers
