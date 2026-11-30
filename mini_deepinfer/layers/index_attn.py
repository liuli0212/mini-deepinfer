r"""稀疏 MQA 索引器 (Sparse MQA Indexer)：支持 Candidate Blocks 粗筛与跨层共享。

【教学导读】
当上下文很长时，让每个 Query 对所有压缩 KV 做注意力计算仍然代价高昂。
DeepSeek-V4.1 引入了轻量的 `MQAIndexer`，从全部历史压缩 Key 中为每个 Query 动态挑选最重要的 Top-K 个：
1. **轻量级 MQA 打分公式**：
   - Query 端：复用注意力层的低秩 `q_a_normed`，经 `q_b` 投影出 `index_n_heads` 个小头 `[total_q, H_idx, D_idx]`，并施加尾部 RoPE。
   - Key 端：所有头共享同一个 `k_idx [num_compressed, D_idx]`（即 MQA 形式），存储在 `ica_cache` 中。
   - 非负激活加权求和：
     $$\text{score}(t, j) = \sum_{h=1}^{H_{\text{idx}}} w_{t, h} \cdot \text{ReLU}(q_{t, h} \cdot k_j)$$
     其中 $w_{t, h}$ 是由当前 Token 隐状态动态预测的头权重。
2. **两级层次化检索（Candidate Blocks 粗筛 -> Top-K 精筛）**：
   - **粗筛源层 (`is_candidate_source=True`)**：将全量打分按块大小 `candidate_block_size` 做 Max-Pooling，
     选出得分最高的 `candidate_topk_blocks` 个候选块写入 `cross_layer_runtime.candidate_blocks`。
   - **下游层 (`uses_candidate_blocks=True`)**：仅在候选块覆盖的压缩 Key 子集内挑选 `index_topk`，省去全量扫描。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.config import V41Config
from mini_deepinfer.engine.cache import LayerKVCache
from mini_deepinfer.engine.metadata import CrossLayerRuntime, InputMetadata
from mini_deepinfer.layers.compress import KProject
from mini_deepinfer.layers.primitives import RotaryEmbedding


class MQAIndexer(nn.Module):
    """DeepSeek-V4.1 稀疏注意力索引器。"""

    def __init__(
        self,
        cfg: V41Config,
        layer_id: int,
        compress_ratio: int,
        rotary_emb: RotaryEmbedding,
        *,
        is_index_k_source: bool,
        is_candidate_source: bool,
        uses_candidate_blocks: bool,
        candidate_source_layer_id: int | None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.n_head = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.topk_tokens = cfg.index_topk
        self.rotary_emb = rotary_emb
        self.is_index_k_source = is_index_k_source
        self.is_candidate_source = is_candidate_source
        self.uses_candidate_blocks = uses_candidate_blocks
        self.candidate_source_layer_id = candidate_source_layer_id
        self.candidate_topk_blocks = cfg.candidate_topk_blocks
        self.candidate_block_size = cfg.candidate_block_size

        self.q_b = nn.Linear(cfg.q_lora_rank, self.n_head * self.head_dim, bias=False)
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_head, bias=False)
        self.k_project = KProject(cfg.head_dim, self.head_dim, eps=cfg.rms_norm_eps) if is_index_k_source else None

    def store_index_k(
        self,
        pre_rope_per_seq: list[torch.Tensor],
        kv_cache: LayerKVCache,
        input_metadata: InputMetadata,
    ) -> None:
        """Project and store new compressed index keys into `kv_cache.ica_cache`."""
        if not self.is_index_k_source:
            return
        assert self.k_project is not None
        r = self.compress_ratio
        for seq, pre_rope in zip(input_metadata.seqs, pre_rope_per_seq, strict=True):
            c_start = seq.past_len // r
            n_new_c = pre_rope.shape[0]
            if n_new_c == 0:
                continue
            k_norm = self.k_project(pre_rope)
            c_positions = torch.arange(c_start, c_start + n_new_c, dtype=torch.long, device=pre_rope.device) * r
            k_rope = self.rotary_emb.apply_tail(k_norm, c_positions)
            kv_cache.store_ica(seq.block_table, c_start, k_rope)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [total_q, hidden_size]
        q_a_normed: torch.Tensor,  # [total_q, q_lora_rank]
        kv_cache: LayerKVCache,
        input_metadata: InputMetadata,
        cross_layer_runtime: CrossLayerRuntime,
    ) -> torch.Tensor:
        """Compute top-k compressed key indices `[total_q, topk_tokens]` (int64, -1 = invalid)."""
        device = hidden_states.device
        total_q = hidden_states.shape[0]
        r = self.compress_ratio

        q_idx = self.q_b(q_a_normed).view(total_q, self.n_head, self.head_dim)
        q_idx = self.rotary_emb.apply_tail(q_idx, input_metadata.positions)
        weights = self.weights_proj(hidden_states).float()  # [total_q, n_head]

        topk_out = torch.full((total_q, self.topk_tokens), -1, dtype=torch.long, device=device)
        cand_blocks_out = (
            torch.full((total_q, self.candidate_topk_blocks), -1, dtype=torch.long, device=device)
            if self.is_candidate_source
            else None
        )
        upstream_cand = (
            cross_layer_runtime.candidate_blocks[self.candidate_source_layer_id]
            if self.uses_candidate_blocks and self.candidate_source_layer_id is not None
            else None
        )

        for seq_idx, seq in enumerate(input_metadata.seqs):
            qs = input_metadata.cu_seqlens_q[seq_idx]
            qe = input_metadata.cu_seqlens_q[seq_idx + 1]
            max_c = seq.seqlen_k // r
            if max_c == 0:
                continue

            # Load compressed index keys [0..max_c) for this sequence.
            k_seq = kv_cache.load_ica(seq.block_table, max_c).float()  # [max_c, head_dim]
            q_seq = q_idx[qs:qe].float()  # [seqlen_q, n_head, head_dim]
            w_seq = weights[qs:qe]  # [seqlen_q, n_head]
            valid_lens = (input_metadata.positions[qs:qe] + 1) // r  # [seqlen_q]

            if upstream_cand is not None:
                # Downstream candidate consumer: gather & score ONLY keys inside upstream candidate blocks.
                self._select_topk_from_candidates(
                    q_seq,
                    w_seq,
                    k_seq,
                    valid_lens,
                    upstream_cand[qs:qe],
                    topk_out[qs:qe],
                )
            else:
                self._select_topk_full(
                    q_seq,
                    w_seq,
                    k_seq,
                    valid_lens,
                    max_c,
                    topk_out[qs:qe],
                    cand_blocks_out[qs:qe] if cand_blocks_out is not None else None,
                )

        if cand_blocks_out is not None:
            cross_layer_runtime.candidate_blocks[self.layer_id] = cand_blocks_out

        return topk_out

    def _select_topk_from_candidates(
        self,
        q_seq: torch.Tensor,  # [seqlen_q, n_head, head_dim]
        w_seq: torch.Tensor,  # [seqlen_q, n_head]
        k_seq: torch.Tensor,  # [max_c, head_dim]
        valid_lens: torch.Tensor,  # [seqlen_q]
        seq_cand: torch.Tensor,  # [seqlen_q, candidate_topk_blocks]
        out_topk: torch.Tensor,  # [seqlen_q, topk_tokens]
    ) -> None:
        """Score and select top-k keys exclusively within upstream candidate blocks (avoids full-sequence MQA)."""
        bs = self.candidate_block_size
        offsets = torch.arange(bs, device=q_seq.device)

        for q_local in range(q_seq.shape[0]):
            valid_len = int(valid_lens[q_local].item())
            if valid_len == 0:
                continue
            blks = seq_cand[q_local]
            valid_blks = blks[blks >= 0]
            if valid_blks.numel() == 0:
                continue

            # Expand candidate block IDs to causal key indices and sort ascending for deterministic tie-breaking.
            cand_pos = (valid_blks[:, None] * bs + offsets[None, :]).reshape(-1)
            cand_pos = cand_pos[cand_pos < valid_len]
            if cand_pos.numel() == 0:
                continue
            cand_pos, _ = torch.sort(cand_pos)

            k_cand = k_seq[cand_pos]  # [num_cand, head_dim]
            dots = torch.einsum("hd,kd->hk", q_seq[q_local], k_cand)  # [n_head, num_cand]
            scores = (F.relu(dots) * w_seq[q_local].unsqueeze(-1)).sum(dim=0)  # [num_cand]

            k_sel = min(self.topk_tokens, int(cand_pos.numel()))
            _, sorted_idx = torch.sort(scores, dim=-1, descending=True, stable=True)
            out_topk[q_local, :k_sel] = cand_pos[sorted_idx[:k_sel]]

    def _select_topk_full(
        self,
        q_seq: torch.Tensor,  # [seqlen_q, n_head, head_dim]
        w_seq: torch.Tensor,  # [seqlen_q, n_head]
        k_seq: torch.Tensor,  # [max_c, head_dim]
        valid_lens: torch.Tensor,  # [seqlen_q]
        max_c: int,
        out_topk: torch.Tensor,  # [seqlen_q, topk_tokens]
        out_cand_blocks: torch.Tensor | None,  # [seqlen_q, candidate_topk_blocks]
    ) -> None:
        """Score all compressed keys `[0..max_c)` and optionally produce coarse candidate blocks."""
        dots = torch.einsum("qhd,kd->qhk", q_seq, k_seq)
        scores = (F.relu(dots) * w_seq.unsqueeze(-1)).sum(dim=1)  # [seqlen_q, max_c]

        key_ids = torch.arange(max_c, device=q_seq.device)
        causal_mask = key_ids.unsqueeze(0) < valid_lens.unsqueeze(1)  # [seqlen_q, max_c]
        masked_scores = scores.masked_fill(~causal_mask, float("-inf"))

        if out_cand_blocks is not None:
            bs = self.candidate_block_size
            num_blocks = (max_c + bs - 1) // bs
            pad_len = num_blocks * bs - max_c
            padded = F.pad(masked_scores, (0, pad_len), value=float("-inf"))
            block_scores = padded.view(q_seq.shape[0], num_blocks, bs).max(dim=-1).values
            k_blk = min(self.candidate_topk_blocks, num_blocks)
            sorted_blk_vals, sorted_blk_idx = torch.sort(block_scores, dim=-1, descending=True, stable=True)
            blk_vals, blk_idx = sorted_blk_vals[:, :k_blk], sorted_blk_idx[:, :k_blk]
            out_cand_blocks[:, :k_blk] = torch.where(torch.isfinite(blk_vals), blk_idx, torch.full_like(blk_idx, -1))

        k_sel = min(self.topk_tokens, max_c)
        sorted_vals, sorted_idx = torch.sort(masked_scores, dim=-1, descending=True, stable=True)
        vals, idx = sorted_vals[:, :k_sel], sorted_idx[:, :k_sel]
        out_topk[:, :k_sel] = torch.where(torch.isfinite(vals), idx, torch.full_like(idx, -1))
