"""Strict mathematical equivalence tests: Full Prefill == Chunked Prefill == Incremental Decode.

Exercises ALL DeepSeek-V4.1 components simultaneously:
- mHC (both shifted & non-shifted + HCHead)
- Pure SWA layer (ratio=0), C2 compressed + shared layer (ratio=2), C1 YoCo + candidate blocks + shared KV/Index
- Engram n-gram hash intervention across chunk & decode boundaries
- MoE with sqrtsoftplus + noaux_tc + shared experts
- Paged CA/ICA caches + SWA ring caches + C2 state ring caches
"""

from __future__ import annotations

import pytest
import torch

from mini_deepinfer.config import V41Config
from mini_deepinfer.engine.cache import KVCachePool
from mini_deepinfer.engine.metadata import InputMetadata, SeqStepSpec
from mini_deepinfer.layers.engram import build_ngram_token_ids
from mini_deepinfer.model.v4_model import DeepseekV41ForCausalLM


def _run_sequence_in_chunks(
    model: DeepseekV41ForCausalLM,
    token_ids: list[int],
    chunk_sizes: list[int],
) -> torch.Tensor:
    cfg = model.cfg
    pool = KVCachePool(cfg, num_blocks=64, max_num_seqs=2, block_size=16, max_backtracking_tokens=6)
    slot = pool.state_allocator.allocate()
    bt: list[int] = []

    outputs: list[torch.Tensor] = []
    pos = 0
    for clen in chunk_sizes:
        pool.ensure_blocks(bt, pos + clen)
        toks = token_ids[pos : pos + clen]
        hist = token_ids[max(0, pos - (cfg.engram_max_ngram_size - 1)) : pos]
        spec = SeqStepSpec(seq_id=0, state_slot=slot, block_table=bt, token_ids=toks, past_len=pos, history_prefix=hist)
        ngrams = (
            torch.tensor(
                build_ngram_token_ids(toks, hist, cfg.engram_max_ngram_size, cfg.engram_pad_token_id),
                dtype=torch.long,
            )
            if cfg.engram_layer_ids
            else None
        )
        meta = InputMetadata(
            is_prompt=clen > 1,
            seqs=[spec],
            input_ids=torch.tensor(toks, dtype=torch.long),
            positions=torch.arange(pos, pos + clen, dtype=torch.long),
            cu_seqlens_q=[0, clen],
            ngram_token_ids=ngrams,
        )
        h = model.forward(meta, pool, use_dflash=True)
        outputs.append(model.compute_logits(h))
        pos += clen

    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize("hc_enabled,hc_shifted", [(True, True), (True, False), (False, False)])
def test_full_prefill_equals_chunked_and_incremental_decode(hc_enabled: bool, hc_shifted: bool) -> None:
    cfg = V41Config(hc_enabled=hc_enabled, hc_shifted=hc_shifted)
    model = DeepseekV41ForCausalLM(cfg, seed=123)
    model.eval()

    # 45 tokens: exceeds sliding_window=16, block_size=16, state_ring_size=8, index_topk=16, and is odd!
    token_ids = [16 + (i * 13 + 5) % 200 for i in range(45)]

    logits_full = _run_sequence_in_chunks(model, token_ids, [45])
    logits_chunked = _run_sequence_in_chunks(model, token_ids, [7, 11, 13, 14])
    logits_decode = _run_sequence_in_chunks(model, token_ids, [19] + [1] * 26)

    max_diff_chunk = (logits_full - logits_chunked).abs().max().item()
    max_diff_decode = (logits_full - logits_decode).abs().max().item()

    assert max_diff_chunk < 1e-4, f"Chunked prefill mismatch: {max_diff_chunk}"
    assert max_diff_decode < 1e-4, f"Incremental decode mismatch: {max_diff_decode}"
