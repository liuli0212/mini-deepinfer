"""Offline inference demo comparing autoregressive vs. DFlash speculative decoding on Mac/Linux."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from mini_deepinfer import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-DeepInfer V4.1 offline inference demo")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "mini_v41.json"),
        help="Path to V4.1 config.json",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max_tokens", type=int, default=24)
    parser.add_argument("--chunk_size", type=int, default=32, help="Chunked prefill max_num_batched_tokens")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prompts = [
        "DeepSeek V4.1 combines MLA, C2 KV compression, sparse MQA indexer, mHC, Engram, and DFlash.",
        "Continuous batching with paged KV cache on Mac Studio.",
        "Hello, Mini-DeepInfer!",
    ]
    params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, ignore_eos=True, seed=args.seed)

    print("=== 1) Autoregressive (No Speculative Decoding) ===")
    llm_base = LLM(
        args.config,
        device=args.device,
        dtype=torch.float32,
        seed=args.seed,
        max_num_seqs=2,  # Intentionally smaller than len(prompts) to exercise Continuous Batching!
        max_num_batched_tokens=args.chunk_size,
        use_speculative=False,
    )
    t0 = time.perf_counter()
    outs_base = llm_base.generate(prompts, params)
    dt_base = time.perf_counter() - t0
    print(
        f"device={llm_base.engine.device}, params={llm_base.engine.model.num_parameters():,}, "
        f"kv_cache={llm_base.engine.cache_pool.memory_bytes() / 1024**2:.2f} MiB, "
        f"steps={llm_base.engine.total_steps} (prefill={llm_base.engine.prefill_steps}, decode={llm_base.engine.decode_steps}), "
        f"elapsed={dt_base * 1000:.1f} ms"
    )
    for o in outs_base:
        print(f"  [{o.request_id}] prompt_len={len(o.prompt_token_ids)} -> out_len={len(o.output_token_ids)}, ppl={o.decode_ppl:.2f}, ids[:8]={o.output_token_ids[:8]}")

    print("\n=== 2) With DFlash / DSpark Speculative Decoding ===")
    llm_spec = LLM(
        args.config,
        device=args.device,
        dtype=torch.float32,
        seed=args.seed,
        max_num_seqs=2,
        max_num_batched_tokens=args.chunk_size,
        use_speculative=True,
    )
    t0 = time.perf_counter()
    outs_spec = llm_spec.generate(prompts, params)
    dt_spec = time.perf_counter() - t0
    print(
        f"device={llm_spec.engine.device}, steps={llm_spec.engine.total_steps} "
        f"(prefill={llm_spec.engine.prefill_steps}, decode={llm_spec.engine.decode_steps}), "
        f"elapsed={dt_spec * 1000:.1f} ms"
    )
    for ob, os_ in zip(outs_base, outs_spec, strict=True):
        rate = f"{os_.accept_rate * 100:.1f}%" if os_.accept_rate is not None else "N/A"
        exact = ob.output_token_ids == os_.output_token_ids
        print(
            f"  [{os_.request_id}] out_len={len(os_.output_token_ids)}, drafts={os_.total_draft_tokens}, "
            f"accepted={os_.accepted_draft_tokens} ({rate}), exact_match_with_base={exact}"
        )
        if args.temperature == 0.0:
            assert exact, f"Greedy speculative mismatch on {os_.request_id}!"


if __name__ == "__main__":
    main()
