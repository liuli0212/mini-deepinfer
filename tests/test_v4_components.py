"""Unit tests for V41Config, SharedLayerTopology, KVCachePool aliasing, MoE, Engram, and MQAIndexer."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mini_deepinfer.config import V41Config, load_v41_config
from mini_deepinfer.engine.cache import KVCachePool
from mini_deepinfer.engine.metadata import CrossLayerRuntime, InputMetadata, SeqStepSpec
from mini_deepinfer.layers.engram import build_engram_layers, build_ngram_token_ids
from mini_deepinfer.layers.index_attn import MQAIndexer
from mini_deepinfer.layers.moe import DeepSeekMoE
from mini_deepinfer.layers.primitives import RotaryEmbedding


def test_load_mini_and_official_v41_configs() -> None:
    mini_cfg = load_v41_config(Path(__file__).resolve().parents[1] / "configs" / "mini_v41.json")
    assert mini_cfg.num_hidden_layers == 6
    assert mini_cfg.n_prefill_layer == 3
    assert mini_cfg.shared_topology.layer_kv_map == (0, 1, 1, 3, 3, 3)
    assert mini_cfg.shared_topology.layer_index_module_map == (0, 1, 1, 3, 4, 4)

    # Optionally verify compatibility with a full DeepSeek-V4.1 config if provided via env var.
    official_env = os.environ.get("MINI_DEEPINFER_OFFICIAL_CONFIG")
    if official_env:
        official = Path(official_env)
        if official.is_file():
            full_cfg = load_v41_config(official)
            assert full_cfg.num_hidden_layers == 40
            assert full_cfg.n_prefill_layer == 20
            assert full_cfg.n_routed_experts == 384
            assert full_cfg.kv_lora_rank == 448


def test_topology_validation_rejects_invalid_sharing() -> None:
    # Share-KV crossing YoCo boundary (layer 3 is first ratio==1 layer, must be its own kv source)
    with pytest.raises(ValueError, match="YoCo"):
        V41Config(kv_source_layer_ids=[1], index_source_layer_ids=[1, 3])

    # Engram in consumer half (>= n_prefill_layer=3)
    with pytest.raises(ValueError, match="Engram"):
        V41Config(engram_layer_ids=[1, 4])


def test_kv_cache_pool_aliases_shared_layers() -> None:
    cfg = V41Config()
    pool = KVCachePool(cfg, num_blocks=32, max_num_seqs=4, block_size=16)

    # Layer 2 shares KV and index-K with Layer 1
    assert pool.main_caches[2].ca_cache.data_ptr() == pool.main_caches[1].ca_cache.data_ptr()
    assert pool.main_caches[2].ca_state.data_ptr() == pool.main_caches[1].ca_state.data_ptr()
    assert pool.main_caches[2].ica_cache.data_ptr() == pool.main_caches[1].ica_cache.data_ptr()

    # Layers 4 and 5 share KV and index-K with Layer 3
    assert pool.main_caches[4].ca_cache.data_ptr() == pool.main_caches[3].ca_cache.data_ptr()
    assert pool.main_caches[5].ca_cache.data_ptr() == pool.main_caches[3].ca_cache.data_ptr()
    assert pool.main_caches[4].ica_cache.data_ptr() == pool.main_caches[3].ica_cache.data_ptr()

    # SWA caches remain distinct per layer
    assert pool.main_caches[2].swa_cache.data_ptr() != pool.main_caches[1].swa_cache.data_ptr()
    assert pool.memory_bytes() > 0


def test_moe_sqrtsoftplus_and_noaux_tc_routing() -> None:
    torch.manual_seed(0)
    moe = DeepSeekMoE(
        hidden_size=32,
        intermediate_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
    )
    with torch.no_grad():
        moe.routed_w1.normal_(0, 0.05)
        moe.routed_w2.normal_(0, 0.05)
        moe.e_score_correction_bias.copy_(torch.tensor([5.0, 0, 0, 0, 0, 0, 0, 0]))

    x = torch.randn(6, 32)
    idx, weights = moe.route(x)
    # Bias on expert 0 forces it into top-k
    assert (idx == 0).any(dim=-1).all()
    # Normalized weights sum to routed_scaling_factor
    assert torch.allclose(weights.sum(dim=-1), torch.full((6,), 1.5), atol=1e-5)

    # Check exact sqrtsoftplus scores
    logits = F.linear(x, moe.gate.weight)
    scores = F.softplus(logits).sqrt()
    gathered = scores.gather(1, idx)
    expected_w = gathered / (gathered.sum(dim=-1, keepdim=True) + 1e-20) * 1.5
    assert torch.allclose(weights, expected_w, atol=1e-5)

    y = moe(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_engram_unique_primes_and_chunk_consistency() -> None:
    cfg = V41Config()
    layers = build_engram_layers(cfg, seed=0)
    all_primes: list[int] = []
    for lid in cfg.engram_layer_ids:
        all_primes.extend(layers[str(lid)].head_primes.tolist())
    assert len(all_primes) == len(set(all_primes)), "Engram head primes must be globally unique"

    tokens = [10, 20, 30, 40, 50, 60, 70]
    full = build_ngram_token_ids(tokens, [], cfg.engram_max_ngram_size, cfg.engram_pad_token_id)
    part1 = build_ngram_token_ids(tokens[:3], [], cfg.engram_max_ngram_size, cfg.engram_pad_token_id)
    part2 = build_ngram_token_ids(tokens[3:], tokens[:3], cfg.engram_max_ngram_size, cfg.engram_pad_token_id)
    assert full == part1 + part2


def test_indexer_candidate_block_restriction() -> None:
    torch.manual_seed(1)
    cfg = V41Config(index_topk=4, candidate_topk_blocks=2, candidate_block_size=4)
    rope = RotaryEmbedding(cfg.qk_rope_head_dim, cfg.max_position_embeddings, base=cfg.compress_rope_theta)
    src_indexer = MQAIndexer(
        cfg,
        layer_id=3,
        compress_ratio=1,
        rotary_emb=rope,
        is_index_k_source=True,
        is_candidate_source=True,
        uses_candidate_blocks=False,
        candidate_source_layer_id=3,
    )
    cons_indexer = MQAIndexer(
        cfg,
        layer_id=4,
        compress_ratio=1,
        rotary_emb=rope,
        is_index_k_source=False,
        is_candidate_source=False,
        uses_candidate_blocks=True,
        candidate_source_layer_id=3,
    )

    pool = KVCachePool(cfg, num_blocks=16, max_num_seqs=2, block_size=16)
    cache = pool.main_caches[3]
    slot = pool.state_allocator.allocate()
    bt: list[int] = []
    seq_len = 24
    pool.ensure_blocks(bt, seq_len)

    spec = SeqStepSpec(seq_id=0, state_slot=slot, block_table=bt, token_ids=[0] * seq_len, past_len=0)
    meta = InputMetadata(
        is_prompt=True,
        seqs=[spec],
        input_ids=torch.zeros(seq_len, dtype=torch.long),
        positions=torch.arange(seq_len, dtype=torch.long),
        cu_seqlens_q=[0, seq_len],
    )
    rt = CrossLayerRuntime()
    pre_rope = [torch.randn(seq_len, cfg.head_dim)]
    src_indexer.store_index_k(pre_rope, cache, meta)

    h = torch.randn(seq_len, cfg.hidden_size)
    q_a = torch.randn(seq_len, cfg.q_lora_rank)
    src_topk = src_indexer(h, q_a, cache, meta, rt)
    cons_topk = cons_indexer(h, q_a, cache, meta, rt)

    assert 3 in rt.candidate_blocks
    cand_blocks = rt.candidate_blocks[3]  # [24, 2]
    # Every selected key at consumer layer 4 must belong to one of layer 3's candidate blocks,
    # and match a full-sequence scan masked to those candidate blocks!
    k_seq = cache.load_ica(bt, seq_len).float()
    q_idx = cons_indexer.rotary_emb.apply_tail(
        cons_indexer.q_b(q_a).view(seq_len, cfg.index_n_heads, cfg.index_head_dim), meta.positions
    ).float()
    w_seq = cons_indexer.weights_proj(h).float()
    full_scores = (torch.relu(torch.einsum("qhd,kd->qhk", q_idx, k_seq)) * w_seq.unsqueeze(-1)).sum(dim=1)

    for t in range(seq_len):
        allowed_blks = set(b for b in cand_blocks[t].tolist() if b >= 0)
        for k_id in cons_topk[t].tolist():
            if k_id >= 0:
                assert (k_id // cfg.candidate_block_size) in allowed_blks
        assert src_topk[t].shape == (cfg.index_topk,)

        allowed_mask = torch.tensor(
            [(k <= t) and ((k // cfg.candidate_block_size) in allowed_blks) for k in range(seq_len)],
            dtype=torch.bool,
        )
        masked_ref = full_scores[t].masked_fill(~allowed_mask, float("-inf"))
        ref_vals, ref_idx = torch.sort(masked_ref, descending=True, stable=True)
        expected = torch.where(torch.isfinite(ref_vals[: cfg.index_topk]), ref_idx[: cfg.index_topk], -1)
        assert torch.equal(cons_topk[t], expected)
