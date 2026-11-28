"""End-to-end tests for MiniLLMEngine: Continuous Batching, Chunked Prefill, DFlash equivalence, and MPS."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mini_deepinfer import LLM, SamplingParams
from mini_deepinfer.config import V41Config
from mini_deepinfer.engine.sampler import verify_speculative_tokens


def test_continuous_batching_and_dflash_greedy_exact_equivalence() -> None:
    """With temperature=0, DFlash speculative decoding MUST match non-speculative greedy token-for-token."""
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "mini_v41.json"
    prompts = [
        "DeepSeek-V4.1 inference engine test prompt number one with enough length to span multiple blocks.",
        "Second request with different length for continuous batching!",
        "Third queued request waiting for a free slot.",
        "Fourth request!",
    ]
    params = SamplingParams(max_tokens=18, temperature=0.0, ignore_eos=True, seed=7)

    llm_base = LLM(
        cfg_path,
        device="cpu",
        seed=11,
        max_num_seqs=2,
        max_num_batched_tokens=19,  # Forces multi-chunk prefill on odd boundaries
        use_speculative=False,
    )
    out_base = llm_base.generate(prompts, params)

    llm_spec = LLM(
        cfg_path,
        device="cpu",
        seed=11,
        max_num_seqs=2,
        max_num_batched_tokens=19,
        use_speculative=True,
    )
    out_spec = llm_spec.generate(prompts, params)

    assert len(out_base) == len(out_spec) == len(prompts)
    for ob, os_ in zip(out_base, out_spec, strict=True):
        assert ob.output_token_ids == os_.output_token_ids, f"Mismatch on {ob.request_id}"
        assert len(os_.output_token_ids) == 18
        assert os_.total_draft_tokens > 0
        assert os_.decode_ppl > 0

    # Verify zero KV block or state slot leaks after completion.
    for llm in (llm_base, llm_spec):
        pool = llm.engine.cache_pool
        assert pool.block_allocator.num_free == pool.block_allocator.capacity
        assert pool.state_allocator.num_free == pool.state_allocator.capacity


def test_speculative_verification_all_accept_and_partial_accept() -> None:
    vocab = 32
    logits = torch.full((4, vocab), -10.0)
    logits[0, 5] = 10.0
    logits[1, 12] = 10.0
    logits[2, 7] = 10.0
    logits[3, 19] = 10.0

    # All 3 drafts match -> 3 accepted + bonus token 19
    emitted, _, acc = verify_speculative_tokens(logits, [5, 12, 7], None, SamplingParams(temperature=0.0))
    assert acc == 3 and emitted == [5, 12, 7, 19]

    # Draft 1 mismatches -> 1 accepted + corrected token 12
    emitted, _, acc = verify_speculative_tokens(logits, [5, 9, 7], None, SamplingParams(temperature=0.0))
    assert acc == 1 and emitted == [5, 12]


def test_engine_speculative_partial_and_full_acceptance_matches_base() -> None:
    """Force real partial (1, 2) and full (3) draft acceptances inside MiniLLMEngine across C2/SWA/Engram boundaries."""
    from mini_deepinfer.engine.metadata import DFlashPredictOutput

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "mini_v41.json"
    prompt = "Verifying multi-token acceptance and KV/C2-state rollback inside MiniLLMEngine!"
    params = SamplingParams(max_tokens=20, temperature=0.0, ignore_eos=True, seed=7)

    out_base = LLM(cfg_path, device="cpu", seed=17, use_speculative=False).generate([prompt], params)[0]
    golden_seq = out_base.output_token_ids

    llm_spec = LLM(cfg_path, device="cpu", seed=17, use_speculative=True)
    # Wrap DFlash.propose to inject known patterns: 1-accept, 2-accept, all-3-accept, 0-accept!
    patterns = [1, 2, 3, 0, 2, 3, 1]
    call_idx = 0
    orig_propose = llm_spec.engine.model.dflash.propose

    def scripted_propose(golden_tokens, state_slots, base_positions, dflash_caches, **kwargs):
        nonlocal call_idx
        pred = orig_propose(golden_tokens, state_slots, base_positions, dflash_caches, **kwargs)
        n_match = patterns[call_idx % len(patterns)]
        call_idx += 1
        req = llm_spec.engine.scheduler.running[0]
        emitted_so_far = len(req.output_token_ids)
        drafts = pred.draft_token_ids.clone()
        num_d = drafts.shape[1]
        for k in range(num_d):
            target_idx = emitted_so_far + k
            if target_idx < len(golden_seq):
                if k < n_match:
                    drafts[0, k] = golden_seq[target_idx]
                else:
                    # Force a guaranteed mismatch at index k == n_match
                    drafts[0, k] = (golden_seq[target_idx] + 1) % llm_spec.engine.cfg.vocab_size
        return DFlashPredictOutput(draft_token_ids=drafts, confidence_rates=pred.confidence_rates, draft_probs=pred.draft_probs)

    llm_spec.engine.model.dflash.propose = scripted_propose  # type: ignore[method-assign]
    out_spec = llm_spec.generate([prompt], params)[0]

    assert out_spec.output_token_ids == golden_seq
    assert out_spec.accepted_draft_tokens > 0
    assert llm_spec.engine.decode_steps < len(golden_seq) - 1  # Real step reduction from accepted drafts!
    pool = llm_spec.engine.cache_pool
    assert pool.block_allocator.num_free == pool.block_allocator.capacity
    assert pool.state_allocator.num_free == pool.state_allocator.capacity


def test_stochastic_sampling_and_yoco_prefill_truncation() -> None:
    cfg = V41Config()
    params = SamplingParams(max_tokens=10, temperature=0.8, top_k=16, top_p=0.9, ignore_eos=True, seed=99)

    llm1 = LLM(cfg, device="cpu", seed=5, use_speculative=True, yoco_keep_tokens=20)
    llm2 = LLM(cfg, device="cpu", seed=5, use_speculative=True, yoco_keep_tokens=20)

    prompt = "Testing stochastic speculative rejection sampling with YoCo prefill SWA suffix truncation."
    out1 = llm1.generate([prompt], params)[0]
    out2 = llm2.generate([prompt], params)[0]

    # Deterministic given same model seed and sampling seed
    assert out1.output_token_ids == out2.output_token_ids
    assert len(out1.output_token_ids) == 10


@pytest.mark.skipif(not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()), reason="Apple Silicon MPS unavailable")
def test_apple_silicon_mps_matches_cpu() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "mini_v41.json"
    prompt = "Running DeepSeek-V4.1 Mini-DeepInfer on Apple Silicon MPS!"
    params = SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True)

    out_cpu = LLM(cfg_path, device="cpu", seed=3, use_speculative=True).generate([prompt], params)[0]
    out_mps = LLM(cfg_path, device="mps", seed=3, use_speculative=True).generate([prompt], params)[0]

    assert out_mps.output_token_ids == out_cpu.output_token_ids
    assert len(out_mps.output_token_ids) == 12
