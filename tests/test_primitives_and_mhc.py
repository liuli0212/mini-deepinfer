"""Unit tests for RMSNorm, YaRN RoPE (+conjugate), SwiGLU, mHC Sinkhorn, and C1/C2 KVCompressor."""

from __future__ import annotations

import torch

from mini_deepinfer.config import RoPEScalingConfig, V41Config
from mini_deepinfer.engine.cache import KVCachePool
from mini_deepinfer.engine.metadata import InputMetadata, SeqStepSpec
from mini_deepinfer.layers.compress import KVCompressor
from mini_deepinfer.layers.mhc import (
    HCHead,
    MHCSubLayer,
    expand_to_mhc,
    make_identity_pre_mix,
    mhc_post,
    sinkhorn_normalize,
)
from mini_deepinfer.layers.primitives import RMSNorm, RotaryEmbedding, swiglu_with_clamp


def test_rmsnorm_and_swiglu_clamp() -> None:
    norm = RMSNorm(32, eps=1e-6, out_scale=1.25)
    x = torch.randn(8, 32)
    y = norm(x)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * 1.25
    assert torch.allclose(y, ref, atol=1e-5)

    big = torch.full((4, 16), 50.0)
    out = swiglu_with_clamp(big, limit=10.0)
    assert torch.isfinite(out).all()
    assert out.max().item() <= 100.01


def test_rope_conjugate_is_exact_inverse() -> None:
    for interleaved in (True, False):
        rope = RotaryEmbedding(
            rotary_dim=16,
            max_position_embeddings=512,
            base=160000.0,
            interleaved=interleaved,
            yarn=RoPEScalingConfig(factor=4.0, beta_fast=32.0, beta_slow=1.0, original_max_position_embeddings=128),
        )
        x = torch.randn(10, 4, 64)
        pos = torch.arange(10, dtype=torch.long)
        rotated = rope.apply_tail(x, pos, conjugate=False)
        restored = rope.apply_tail(rotated, pos, conjugate=True)
        assert torch.allclose(x, restored, atol=1e-5), f"Conjugate RoPE failed for interleaved={interleaved}"
        # Prefix dims untouched
        assert torch.equal(x[..., :-16], rotated[..., :-16])


def test_mhc_sinkhorn_doubly_stochastic_and_sublayer() -> None:
    mat = torch.randn(12, 4, 4)
    ds = sinkhorn_normalize(mat, iters=20, eps=1e-6)
    assert torch.allclose(ds.sum(dim=-1), torch.ones(12, 4), atol=1e-3)
    assert torch.allclose(ds.sum(dim=-2), torch.ones(12, 4), atol=1e-3)
    assert (ds >= 0).all()

    for shifted in (True, False):
        cfg = V41Config(hc_shifted=shifted)
        sub = MHCSubLayer(cfg, layer_id=0)
        x = torch.randn(6, cfg.hidden_size)
        trunk = expand_to_mhc(x, cfg.hc_mult)
        prev = make_identity_pre_mix(6, cfg.hc_mult, x.device) if shifted else None
        normed, lazy = sub.pre_norm_forward(trunk, prev)
        assert normed.shape == (6, cfg.hidden_size)
        merged = mhc_post(normed, lazy.residual, lazy.post_mix, lazy.comb_res_mix)
        assert merged.shape == (6, cfg.hc_mult, cfg.hidden_size)
        if not shifted:
            head = HCHead(cfg)
            folded = head(merged)
            assert folded.shape == (6, cfg.hidden_size)


def test_c2_compressor_long_prefill_vs_chunked_vs_decode() -> None:
    """Verify C2 gated softmax compressor matches exactly across full prefill, odd chunks, and 1-by-1 decode."""
    torch.manual_seed(7)
    cfg = V41Config()
    rope = RotaryEmbedding(cfg.qk_rope_head_dim, cfg.max_position_embeddings, base=cfg.compress_rope_theta)
    comp = KVCompressor(cfg.hidden_size, cfg.head_dim, compress_ratio=2, eps=cfg.rms_norm_eps, rotary_emb=rope)

    seq_len = 37  # Longer than state_ring_size (10) AND odd!
    h_full = torch.randn(seq_len, cfg.hidden_size)

    def run_chunks(chunk_sizes: list[int]) -> torch.Tensor:
        pool = KVCachePool(cfg, num_blocks=32, max_num_seqs=2, block_size=8, max_backtracking_tokens=4)
        cache = pool.main_caches[1]  # Layer 1 has compress_ratio=2
        slot = pool.state_allocator.allocate()
        bt: list[int] = []
        pos = 0
        for clen in chunk_sizes:
            pool.ensure_blocks(bt, pos + clen)
            spec = SeqStepSpec(seq_id=0, state_slot=slot, block_table=bt, token_ids=[0] * clen, past_len=pos)
            meta = InputMetadata(
                is_prompt=clen > 1,
                seqs=[spec],
                input_ids=torch.zeros(clen, dtype=torch.long),
                positions=torch.arange(pos, pos + clen, dtype=torch.long),
                cu_seqlens_q=[0, clen],
            )
            comp.forward_and_store(h_full[pos : pos + clen], cache, meta)
            pos += clen
        return cache.load_ca(bt, seq_len // 2)

    ca_full = run_chunks([seq_len])
    ca_chunked = run_chunks([5, 8, 11, 6, 7])
    ca_step = run_chunks([1] * seq_len)

    assert ca_full.shape == (seq_len // 2, cfg.head_dim)
    assert torch.allclose(ca_full, ca_chunked, atol=1e-5)
    assert torch.allclose(ca_full, ca_step, atol=1e-5)
