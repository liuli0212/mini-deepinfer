"""Engram: N-gram hash sparse memory + gated fusion into the mHC residual trunk.

Design:
- Uses unique prime table sizes per `(layer, ngram_order, head)` via `sympy.nextprime`
- Deterministic multiplicative rolling hash over `ngram_token_ids [total_q, max_ngram_size]`
- Concatenates retrieved embeddings across all `(ngram_order, head)` slots, projects via
  `fused_kv_projection` into `hc_mult` key streams + 1 shared value stream, and applies
  per-stream RMS-normalized dot-product gating directly into the `hc_mult`-way residual trunk.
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
    """Build `[seqlen_q, max_ngram_size]` lookback matrix where row `q`, col `r` is token at `pos_q - r`."""
    # Combine history_prefix (tokens immediately before this chunk) and current chunk token_ids.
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
    """Single-layer Engram sparse table lookup + gated projection into `[N, hc_mult, H]` trunk."""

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

        # Sparse embedding table (in DeepInfer full model, kept on CPU; tiny here so lives with model device)
        self.table = nn.Parameter(torch.empty((self.total_entries, self.head_dim)))

        # Fused KV projection: concat_dim -> (hc_mult + 1) * hidden_size
        self.fused_kv_projection = nn.Linear(self.embed_concat_dim, self.hidden_size * (self.hc_mult + 1), bias=False)
        self.weight_hidden = nn.Parameter(torch.ones((self.hc_mult, self.hidden_size)))
        self.weight_embed = nn.Parameter(torch.ones((self.hc_mult, self.hidden_size)))

    def compute_hashes(self, ngram_token_ids: torch.Tensor) -> torch.Tensor:
        """Hash `[total_q, max_ngram_size]` into flat table indices `[total_q, num_entries_per_token]`."""
        # Rolling XOR/multiplicative hash for ngram orders n = 2 .. max_ngram_size
        tokens = ngram_token_ids.to(dtype=torch.int64, device=self.multipliers.device)
        m = self.multipliers  # [max_ngram_size]
        # Compute prefix hashes for order 2..max_ngram_size
        running = tokens[:, 0] * m[0]
        order_hashes: list[torch.Tensor] = []
        for order_idx in range(1, self.max_ngram_size):
            running = torch.bitwise_xor(running, tokens[:, order_idx] * m[order_idx])
            order_hashes.append(running.abs())

        # Expand each order across `n_heads` primes and add per-head table offsets.
        per_slot_hashes = torch.stack(order_hashes, dim=1).repeat_interleave(self.n_heads, dim=1)  # [N, slots]
        return torch.remainder(per_slot_hashes, self.head_primes.unsqueeze(0)) + self.head_offsets.unsqueeze(0)

    def forward(self, trunk: torch.Tensor, ngram_token_ids: torch.Tensor) -> torch.Tensor:
        """Apply Engram gated intervention to mHC trunk `[total_q, hc_mult, hidden_size]`."""
        hashes = self.compute_hashes(ngram_token_ids)  # [N, slots]
        fetched = self.table[hashes].flatten(1)  # [N, slots * head_dim]
        kv = self.fused_kv_projection(fetched).view(trunk.shape[0], self.hc_mult + 1, self.hidden_size)
        k_e = kv[:, : self.hc_mult, :]  # [N, M, H]
        v_e = kv[:, self.hc_mult, :].unsqueeze(1)  # [N, 1, H]

        # RMS-normalized dot-product gate per mHC stream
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
