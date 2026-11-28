"""C1/C2 gated softmax KV compressor with stateful incremental updates.

Design:
- `compress_ratio == 1` (C1): identity compression (every token becomes a compressed key),
  followed by RMSNorm + RoPE (at position `c_idx * 1`).
- `compress_ratio == 2` (C2): `Gate` projects FP32 scores and `A` projects FP32 latents;
  every pair `(2*k, 2*k + 1)` is fused via `sum(latent * softmax(score, dim=0), dim=0)`
  using a per-sequence `state_cache` ring buffer so long prefill, chunked prefill, and
  incremental decode (including speculative rollback) are 100% mathematically equivalent!
"""

from __future__ import annotations

import torch
from torch import nn

from mini_deepinfer.engine.cache import LayerKVCache
from mini_deepinfer.engine.metadata import InputMetadata
from mini_deepinfer.layers.primitives import RMSNorm, RotaryEmbedding


class KProject(nn.Module):
    """Projects post-norm, pre-RoPE compressed KV latent into sparse indexer keys."""

    def __init__(self, in_dim: int, index_head_dim: int, eps: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, index_head_dim, bias=False)
        self.norm = RMSNorm(index_head_dim, eps=eps)

    def forward(self, pre_rope_kv: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(pre_rope_kv))


class KVCompressor(nn.Module):
    """V4.1 C1/C2 KV compressor + RoPE + paged CA cache writer."""

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        compress_ratio: int,
        eps: float,
        rotary_emb: RotaryEmbedding,
    ) -> None:
        super().__init__()
        if compress_ratio not in (1, 2):
            raise ValueError(f"Only C1/C2 compression supported, got {compress_ratio}")
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.rotary_emb = rotary_emb

        self.proj_a = nn.Linear(hidden_size, head_dim, bias=False)
        self.proj_gate = nn.Linear(hidden_size, head_dim, bias=False) if compress_ratio == 2 else None
        self.norm = RMSNorm(head_dim, eps=eps)

    def forward_and_store(
        self,
        hidden_states: torch.Tensor,
        kv_cache: LayerKVCache,
        input_metadata: InputMetadata,
    ) -> list[torch.Tensor]:
        """Compress `hidden_states [total_q, hidden_size]`, store post-RoPE KV into `kv_cache.ca_cache`,
        and return per-sequence post-norm pre-RoPE compressed KV tensors for the sparse indexer.
        """
        r = self.compress_ratio
        latent_all = self.proj_a(hidden_states)  # [total_q, head_dim]
        score_all = self.proj_gate(hidden_states).float() if self.proj_gate is not None else None

        pre_rope_per_seq: list[torch.Tensor] = []
        for seq_idx, seq in enumerate(input_metadata.seqs):
            qs = input_metadata.cu_seqlens_q[seq_idx]
            qe = input_metadata.cu_seqlens_q[seq_idx + 1]
            q_start = seq.past_len
            q_end = seq.seqlen_k

            c_start = q_start // r
            c_end = q_end // r
            n_new_c = c_end - c_start

            if r == 1:
                raw_c = latent_all[qs:qe]  # [seqlen_q, head_dim]
            else:
                assert score_all is not None and kv_cache.ca_state is not None
                state_buf = kv_cache.ca_state
                ring_size = state_buf.shape[1]
                s_slot = seq.state_slot
                seq_score = score_all[qs:qe]  # [seqlen_q, head_dim], fp32
                seq_latent = latent_all[qs:qe].float()  # [seqlen_q, head_dim], fp32

                if n_new_c > 0:
                    # Assemble [n_new_c, r, head_dim] pairs: read pos < q_start from state_buf,
                    # and pos >= q_start directly from the incoming chunk (safe for arbitrary seqlen_q > ring_size).
                    pair_scores = torch.empty((n_new_c, r, self.head_dim), dtype=torch.float32, device=hidden_states.device)
                    pair_latents = torch.empty_like(pair_scores)
                    for b_off, blk_id in enumerate(range(c_start, c_end)):
                        base_pos = blk_id * r
                        for j in range(r):
                            pos = base_pos + j
                            if pos < q_start:
                                r_idx = pos % ring_size
                                pair_scores[b_off, j] = state_buf[s_slot, r_idx, 0]
                                pair_latents[b_off, j] = state_buf[s_slot, r_idx, 1]
                            else:
                                local_idx = pos - q_start
                                pair_scores[b_off, j] = seq_score[local_idx]
                                pair_latents[b_off, j] = seq_latent[local_idx]
                    weights = pair_scores.softmax(dim=1)
                    raw_c = (pair_latents * weights).sum(dim=1).to(hidden_states.dtype)
                else:
                    raw_c = hidden_states.new_empty((0, self.head_dim))

                # Persist only the trailing min(seqlen_q, ring_size) tokens into the ring state cache.
                store_start = max(q_start, q_end - ring_size)
                local_start = store_start - q_start
                pos_arr = torch.arange(store_start, q_end, dtype=torch.long, device=hidden_states.device)
                ring_slots = pos_arr % ring_size
                state_buf[s_slot, ring_slots, 0] = seq_score[local_start:]
                state_buf[s_slot, ring_slots, 1] = seq_latent[local_start:]

            if n_new_c > 0:
                pre_rope = self.norm(raw_c)  # [n_new_c, head_dim]
                c_positions = torch.arange(c_start, c_end, dtype=torch.long, device=hidden_states.device) * r
                post_rope = self.rotary_emb.apply_tail(pre_rope, c_positions)
                kv_cache.store_ca(seq.block_table, c_start, post_rope)
            else:
                pre_rope = hidden_states.new_empty((0, self.head_dim))

            pre_rope_per_seq.append(pre_rope)

        return pre_rope_per_seq
