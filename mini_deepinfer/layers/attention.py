"""DeepSeek-V4.1 MLA + SWA/CA Hybrid Compressed Attention and DFlash Draft Attention.

Faithfully implements:
- Query LoRA (`Wq.A -> RMSNorm -> Wq.B -> RoPE(tail)`)
- SWA branch (`Wkv_swa -> RMSNorm -> RoPE(tail) -> SWARingCache`)
- CA branch (`KVCompressor` C1/C2 -> Paged `ca_cache`, shared across layers via `SharedLayerTopology`)
- Sparse Indexer (`MQAIndexer`, shared across layers + Candidate Blocks)
- Unified softmax over `[SWA keys | CA keys | learnable attention sink]`
- Conjugate RoPE on the trailing `qk_rope_head_dim` dims of attention context
- Grouped `Wv` einsum (`o_groups` groups) + `out_proj`
- YoCo consumer `shared_hidden` & prefill SWA suffix truncation
- `DFlashAttention`: main-token key cache update + fixed-stride draft attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.config import LayerAttnSpec, V41Config
from mini_deepinfer.engine.cache import LayerKVCache
from mini_deepinfer.engine.metadata import CrossLayerRuntime, InputMetadata
from mini_deepinfer.layers.compress import KVCompressor
from mini_deepinfer.layers.index_attn import MQAIndexer
from mini_deepinfer.layers.primitives import RMSNorm, RotaryEmbedding


def _mla_attend_single_query(
    q: torch.Tensor,  # [num_heads, head_dim]
    keys: torch.Tensor,  # [num_keys, head_dim]
    softmax_scale: float,
    attn_sink: torch.Tensor | None,  # [num_heads]
) -> torch.Tensor:
    """MLA attention where K and V share the exact same compressed vector `[latent | rope]`.

    Returns context `[num_heads, head_dim]` in `q.dtype`.
    """
    num_heads, head_dim = q.shape
    if keys.shape[0] == 0:
        return torch.zeros((num_heads, head_dim), dtype=q.dtype, device=q.device)

    logits = (q.float() @ keys.float().T) * softmax_scale  # [H, K]
    if attn_sink is not None:
        # Learnable attention sink absorbs excess probability mass without contributing a value vector.
        sink_col = attn_sink.float().unsqueeze(-1)  # [H, 1]
        probs = torch.cat((logits, sink_col), dim=-1).softmax(dim=-1)[..., :-1]  # [H, K]
    else:
        probs = logits.softmax(dim=-1)
    return (probs @ keys.float()).to(q.dtype)


class V4AttentionBase(nn.Module):
    """Shared MLA Q/Wv/O projection, RoPE, and attention sink plumbing."""

    def __init__(self, cfg: V41Config, layer_id: int, rope_theta: float, use_yarn: bool) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.q_lora_rank = cfg.q_lora_rank
        self.o_groups = cfg.o_groups
        self.o_head_dim = cfg.o_lora_rank
        self.heads_per_group = self.num_heads // self.o_groups
        self.wv_group_dim = self.heads_per_group * self.head_dim
        self.softmax_scale = 1.0 / math.sqrt(self.head_dim)

        self.rotary_emb = RotaryEmbedding(
            rotary_dim=cfg.qk_rope_head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            base=rope_theta,
            interleaved=True,
            yarn=cfg.rope_scaling if use_yarn else None,
        )

        # Query low-rank projection: hidden -> q_lora_rank -> RMSNorm -> num_heads * head_dim
        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(cfg.q_lora_rank, eps=cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, self.num_heads * self.head_dim, bias=False)

        # Grouped Wv projection + output projection (mirrors V4AttentionBase._wv_and_o_proj)
        self.wv_weight = nn.Parameter(torch.empty((self.o_groups, self.o_head_dim, self.wv_group_dim)))
        self.out_proj = nn.Linear(self.o_groups * self.o_head_dim, cfg.hidden_size, bias=False)

        # Per-head learnable attention sink (initialized to 0, matching attn_sink_init_value=0)
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))

    def _wv_and_o_proj(self, context: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply conjugate RoPE to context tail, grouped Wv einsum, and out_proj."""
        # Rotate trailing qk_rope_head_dim back by -theta(pos_q) before Wv projection.
        context = self.rotary_emb.apply_tail(context, positions, conjugate=True)
        total_q = context.shape[0]
        grouped = context.reshape(total_q, self.o_groups, self.wv_group_dim)
        wv = torch.einsum("bhr,hdr->bhd", grouped.float(), self.wv_weight.float()).to(context.dtype)
        return self.out_proj(wv.reshape(total_q, self.o_groups * self.o_head_dim))


class V4Attention(V4AttentionBase):
    """Main-model DeepSeek-V4.1 attention layer."""

    def __init__(self, cfg: V41Config, spec: LayerAttnSpec) -> None:
        super().__init__(cfg, spec.layer_id, rope_theta=spec.rope_theta, use_yarn=spec.use_yarn)
        self.spec = spec
        self.window_size = cfg.sliding_window
        self.compress_ratio = spec.compress_ratio
        self.has_packed_kv = spec.has_packed_kv
        self.is_sparse = spec.is_sparse

        topo = cfg.shared_topology
        self.kv_source_id = topo.kv_source_of(spec.layer_id)
        self.index_source_id = topo.index_source_of(spec.layer_id)
        self.is_kv_source = topo.is_kv_source(spec.layer_id)
        self.is_index_source = topo.is_index_source(spec.layer_id)
        self.is_index_k_source = topo.is_index_k_source(spec.layer_id)
        self.is_yoco_consumer = cfg.yoco_enabled and spec.layer_id >= cfg.n_prefill_layer

        # SWA KV projection (every layer has its own SWA branch)
        self.wkv_swa = nn.Linear(cfg.hidden_size, cfg.head_dim, bias=False)
        self.kv_swa_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

        # Compressed CA branch (only KV source layers own the compressor)
        self.compressor: KVCompressor | None = (
            KVCompressor(
                hidden_size=cfg.hidden_size,
                head_dim=cfg.head_dim,
                compress_ratio=spec.compress_ratio,
                eps=cfg.rms_norm_eps,
                rotary_emb=self.rotary_emb,
            )
            if self.has_packed_kv and self.is_kv_source
            else None
        )

        # Sparse MQA Indexer (only index source layers own the indexer)
        self.indexer: MQAIndexer | None = (
            MQAIndexer(
                cfg=cfg,
                layer_id=spec.layer_id,
                compress_ratio=spec.compress_ratio,
                rotary_emb=self.rotary_emb,
                is_index_k_source=self.is_index_k_source,
                is_candidate_source=topo.is_candidate_source(spec.layer_id),
                uses_candidate_blocks=topo.uses_candidate_blocks(spec.layer_id),
                candidate_source_layer_id=topo.candidate_source_layer_id,
            )
            if self.is_sparse and self.is_index_source
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # [total_q, hidden_size]
        kv_cache: LayerKVCache,
        input_metadata: InputMetadata,
        cross_layer_runtime: CrossLayerRuntime,
    ) -> torch.Tensor:
        total_q = hidden_states.shape[0]
        positions = input_metadata.positions

        # 1. Project Q
        q_a = self.q_a_norm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_a).view(total_q, self.num_heads, self.head_dim)
        q = self.rotary_emb.apply_tail(q, positions)

        # 2. Project SWA KV (load cached history BEFORE storing to prevent ring-wrap overwrite!)
        kv_swa = self.kv_swa_norm(self.wkv_swa(hidden_states))
        kv_swa = self.rotary_emb.apply_tail(kv_swa, positions)

        # 3. Compressed CA KV (source layer compresses & stores; consumers reuse source cache)
        topk_indices: torch.Tensor | None = None
        if self.has_packed_kv:
            kv_input = cross_layer_runtime.shared_hidden if (self.is_yoco_consumer and cross_layer_runtime.shared_hidden is not None) else hidden_states
            if self.is_kv_source:
                assert self.compressor is not None
                pre_rope_per_seq = self.compressor.forward_and_store(kv_input, kv_cache, input_metadata)
                cross_layer_runtime.pre_rope_kv[self.layer_id] = pre_rope_per_seq

            if self.is_sparse:
                if self.is_index_source:
                    assert self.indexer is not None
                    if self.is_index_k_source:
                        pre_rope_per_seq = cross_layer_runtime.pre_rope_kv[self.kv_source_id]
                        self.indexer.store_index_k(pre_rope_per_seq, kv_cache, input_metadata)
                    topk_indices = self.indexer(hidden_states, q_a, kv_cache, input_metadata, cross_layer_runtime)
                    cross_layer_runtime.topk_indices[self.layer_id] = topk_indices
                else:
                    topk_indices = cross_layer_runtime.topk_indices[self.index_source_id]

        # 4. Core MLA attention over [SWA keys | CA keys] + learnable sink
        context = torch.empty((total_q, self.num_heads, self.head_dim), dtype=hidden_states.dtype, device=hidden_states.device)
        for seq_idx, seq in enumerate(input_metadata.seqs):
            qs = input_metadata.cu_seqlens_q[seq_idx]
            qe = input_metadata.cu_seqlens_q[seq_idx + 1]
            # Assemble [cached history SWA keys | incoming chunk SWA keys] BEFORE updating ring cache.
            min_swa_pos = max(0, seq.past_len - self.window_size + 1)
            cached_swa = kv_cache.load_swa_range(seq.state_slot, min_swa_pos, seq.past_len)
            swa_seq_keys = torch.cat((cached_swa, kv_swa[qs:qe]), dim=0)  # covers [min_swa_pos, seq.seqlen_k)
            kv_cache.store_swa(seq.state_slot, positions[qs:qe], kv_swa[qs:qe])

            ca_seq_keys: torch.Tensor | None = None
            if self.has_packed_kv:
                max_c = seq.seqlen_k // self.compress_ratio
                ca_seq_keys = kv_cache.load_ca(seq.block_table, max_c)

            # YoCo prefill SWA truncation floor (when enabled in consumer layers during prefill).
            yoco_floor = 0
            if input_metadata.is_prompt and self.is_yoco_consumer and input_metadata.yoco_keep_tokens is not None:
                yoco_floor = max(0, seq.seqlen_k - input_metadata.yoco_keep_tokens)

            for local_i in range(qe - qs):
                t = qs + local_i
                pos = int(positions[t].item())

                # SWA visible keys: [max(yoco_floor, pos - window_size + 1) .. pos]
                swa_lo = max(yoco_floor, pos - self.window_size + 1)
                if swa_lo <= pos:
                    keys_swa = swa_seq_keys[swa_lo - min_swa_pos : pos - min_swa_pos + 1]
                else:
                    keys_swa = swa_seq_keys[:0]

                # CA visible keys (sparse top-k or dense causal)
                if self.has_packed_kv and ca_seq_keys is not None and ca_seq_keys.shape[0] > 0:
                    if topk_indices is not None:
                        sel = topk_indices[t]
                        valid_sel = sel[sel >= 0]
                        keys_ca = ca_seq_keys[valid_sel] if valid_sel.numel() > 0 else ca_seq_keys[:0]
                    else:
                        n_vis_c = (pos + 1) // self.compress_ratio
                        keys_ca = ca_seq_keys[:n_vis_c]
                    keys = torch.cat((keys_swa, keys_ca), dim=0)
                else:
                    keys = keys_swa

                context[t] = _mla_attend_single_query(q[t], keys, self.softmax_scale, self.attn_sink)

        # 5. Conjugate RoPE + grouped Wv + out_proj
        return self._wv_and_o_proj(context, positions)


class DFlashAttention(V4AttentionBase):
    """DFlash/DSpark draft attention operating over main-token SWA keys + current-step draft keys."""

    def __init__(self, cfg: V41Config, layer_id: int) -> None:
        super().__init__(cfg, layer_id, rope_theta=cfg.rope_theta, use_yarn=False)
        self.window_size = cfg.sliding_window
        self.kv_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.wkv_draft = nn.Linear(cfg.hidden_size, cfg.head_dim, bias=False)

    def update_main_cache(
        self,
        main_k: torch.Tensor,  # [total_q, head_dim]
        kv_cache: LayerKVCache,
        input_metadata: InputMetadata,
    ) -> None:
        """Normalize, RoPE, and store main-model target features into DFlash's SWA ring cache."""
        k = self.rotary_emb.apply_tail(self.kv_norm(main_k), input_metadata.positions)
        for seq_idx, seq in enumerate(input_metadata.seqs):
            qs = input_metadata.cu_seqlens_q[seq_idx]
            qe = input_metadata.cu_seqlens_q[seq_idx + 1]
            kv_cache.store_swa(seq.state_slot, input_metadata.positions[qs:qe], k[qs:qe])

    def forward_drafts(
        self,
        draft_hiddens: torch.Tensor,  # [num_seqs * block_size, hidden_size]
        kv_cache: LayerKVCache,
        state_slots: list[int],
        base_positions: list[int],  # Accepted prefix length (position of golden token) per seq
        block_size: int,
    ) -> torch.Tensor:
        """Bidirectional/block-parallel draft attention over `[history main SWA keys | block draft keys]`."""
        num_seqs = len(state_slots)
        total_d = num_seqs * block_size
        device = draft_hiddens.device

        # Positions for each sequence's draft block: [base_pos, base_pos + 1, ..., base_pos + block_size - 1]
        offsets = torch.arange(block_size, dtype=torch.long, device=device)
        base_t = torch.tensor(base_positions, dtype=torch.long, device=device)
        draft_positions = (base_t[:, None] + offsets[None, :]).reshape(-1)  # [total_d]

        q_a = self.q_a_norm(self.q_a_proj(draft_hiddens))
        q = self.q_b_proj(q_a).view(total_d, self.num_heads, self.head_dim)
        q = self.rotary_emb.apply_tail(q, draft_positions)

        kv_draft = self.rotary_emb.apply_tail(self.kv_norm(self.wkv_draft(draft_hiddens)), draft_positions)

        context = torch.empty((total_d, self.num_heads, self.head_dim), dtype=draft_hiddens.dtype, device=device)
        for s_idx, (slot, base_pos) in enumerate(zip(state_slots, base_positions, strict=True)):
            ds = s_idx * block_size
            de = ds + block_size
            # Write draft keys to temporary slots starting at base_pos (overwritten on next verified step).
            kv_cache.store_swa(slot, draft_positions[ds:de], kv_draft[ds:de])

            # Attend to up to `window_size` main history keys before `base_pos` + all `block_size` draft keys.
            hist_lo = max(0, base_pos - self.window_size)
            keys = kv_cache.load_swa_range(slot, hist_lo, base_pos + block_size)
            for b in range(block_size):
                context[ds + b] = _mla_attend_single_query(q[ds + b], keys, self.softmax_scale, self.attn_sink)

        return self._wv_and_o_proj(context, draft_positions)
