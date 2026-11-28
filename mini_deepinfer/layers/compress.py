"""C1/C2 门控 Softmax KV 压缩器（支持跨步状态环形缓存与投机回滚）。

【教学导读】
在 DeepSeek-V4.1 的混合注意力中，远距离上下文通过压缩注意力 (Compressed Attention, CA) 分支处理：
1. **C1 模式 (`compress_ratio == 1`)**：
   每个 Token 经过 `proj_a -> RMSNorm -> RoPE(pos)` 生成 1 个压缩 KV 向量写入分页缓存 `ca_cache`。
2. **C2 模式 (`compress_ratio == 2`)**：
   每相邻 2 个 Token `(2*k, 2*k+1)` 被压缩合成为 1 个 KV 向量（序列长度减半）：
   - 先分别通过 `proj_gate` 算出逐通道门控打分 `score [2, head_dim]`，通过 `proj_a` 算出隐向量 `latent [2, head_dim]`。
   - 在配对维度 (`dim=0`) 上做 Softmax 加权求和：`raw_c = sum(latent * softmax(score, dim=0), dim=0)`。
   - 经 `RMSNorm` 后，在位置 `c_idx * 2` 处施加尾部 RoPE 并写入 `ca_cache`。
3. **为什么需要 `ca_state` 状态环缓存？**
   在 Chunked Prefill 或逐 Token Decode 时，偶数位置 `2*k` 与奇数位置 `2*k+1` 可能落在不同的前向 Step 中！
   因此我们将最近的 `(score, latent)` 写入 `ca_state` 环形缓冲区；当奇数位置 `2*k+1` 到达时，
   即可从 `ca_state` 取出配对的 `2*k` 状态完成压缩，从而保证**全量 Prefill、任意分块 Prefill 与逐 Token Decode 100% 数值等价**。
"""

from __future__ import annotations

import torch
from torch import nn

from mini_deepinfer.engine.cache import LayerKVCache
from mini_deepinfer.engine.metadata import InputMetadata
from mini_deepinfer.layers.primitives import RMSNorm, RotaryEmbedding


class KProject(nn.Module):
    """将压缩后（RMSNorm 后、RoPE 前）的 KV 隐向量投影为稀疏索引器的 Key (`index_k`)。"""

    def __init__(self, in_dim: int, index_head_dim: int, eps: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, index_head_dim, bias=False)
        self.norm = RMSNorm(index_head_dim, eps=eps)

    def forward(self, pre_rope_kv: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(pre_rope_kv))


class KVCompressor(nn.Module):
    """V4.1 C1/C2 压缩 KV 生成器：负责投影、配对门控融合、RoPE 旋转与写入分页 `ca_cache`。"""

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
        """压缩 `hidden_states [total_q, hidden_size]`，将 RoPE 后的压缩 KV 存入 `kv_cache.ca_cache`，
        并返回每个序列新增的【RMSNorm 后、RoPE 前】压缩 KV 列表供稀疏索引器 (`MQAIndexer`) 使用。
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

            # 计算本步完成后，完整凑齐的压缩块起止下标 [c_start, c_end)
            # 例如 r=2 时：若 q_start=1, q_end=2，则 c_start=0, c_end=1，刚好在本步凑齐第 0 个压缩块 (pos 0 和 pos 1)
            c_start = q_start // r
            c_end = q_end // r
            n_new_c = c_end - c_start

            if r == 1:
                raw_c = latent_all[qs:qe]  # C1 直接 1:1 映射
            else:
                assert score_all is not None and kv_cache.ca_state is not None
                state_buf = kv_cache.ca_state
                ring_size = state_buf.shape[1]
                s_slot = seq.state_slot
                seq_score = score_all[qs:qe]  # [seqlen_q, head_dim], fp32
                seq_latent = latent_all[qs:qe].float()  # [seqlen_q, head_dim], fp32

                if n_new_c > 0:
                    # 组装 [n_new_c, r, head_dim] 配对张量：
                    # - 若某个成员位置 pos < q_start（在之前的 Step 已算过），从环形缓存 state_buf 读取；
                    # - 若 pos >= q_start（在当前 Step 的输入 Chunk 中），直接从 seq_score / seq_latent 读取。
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
                    # 在配对维度 (dim=1，长度为 2) 上执行门控 Softmax 加权融合
                    weights = pair_scores.softmax(dim=1)
                    raw_c = (pair_latents * weights).sum(dim=1).to(hidden_states.dtype)
                else:
                    raw_c = hidden_states.new_empty((0, self.head_dim))

                # 将当前步尾部的 min(seqlen_q, ring_size) 个 Token 状态持久化到环形缓存，供后续 Step 配对或投机回滚使用
                store_start = max(q_start, q_end - ring_size)
                local_start = store_start - q_start
                pos_arr = torch.arange(store_start, q_end, dtype=torch.long, device=hidden_states.device)
                ring_slots = pos_arr % ring_size
                state_buf[s_slot, ring_slots, 0] = seq_score[local_start:]
                state_buf[s_slot, ring_slots, 1] = seq_latent[local_start:]

            if n_new_c > 0:
                pre_rope = self.norm(raw_c)  # [n_new_c, head_dim]
                # 注意：第 c 个压缩块对应的 RoPE 位置是 c * r（即配对起始 Token 的绝对位置）
                c_positions = torch.arange(c_start, c_end, dtype=torch.long, device=hidden_states.device) * r
                post_rope = self.rotary_emb.apply_tail(pre_rope, c_positions)
                kv_cache.store_ca(seq.block_table, c_start, post_rope)
            else:
                pre_rope = hidden_states.new_empty((0, self.head_dim))

            pre_rope_per_seq.append(pre_rope)

        return pre_rope_per_seq
