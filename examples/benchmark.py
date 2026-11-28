"""Latency and throughput micro-benchmark for Mini-DeepInfer on Mac (CPU / MPS) or Linux."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from mini_deepinfer import LLM, SamplingParams


def run_bench(device: str, config_path: str, batch_size: int, prompt_len: int, decode_len: int, speculative: bool) -> None:
    llm = LLM(
        config_path,
        device=device,
        dtype=torch.float32,
        seed=0,
        max_num_seqs=batch_size,
        max_num_batched_tokens=max(64, batch_size * prompt_len),
        num_kv_blocks=max(256, batch_size * ((prompt_len + decode_len) // 16 + 4)),
        use_speculative=speculative,
    )
    token_ids = [[(16 + (i * 7 + j) % 90) for j in range(prompt_len)] for i in range(batch_size)]
    params = SamplingParams(max_tokens=decode_len, temperature=0.0, ignore_eos=True)

    # Warmup
    llm.generate(prompt_token_ids=[token_ids[0][:16]], sampling_params=SamplingParams(max_tokens=2, ignore_eos=True))

    t0 = time.perf_counter()
    outputs = llm.generate(prompt_token_ids=token_ids, sampling_params=params)
    if llm.engine.device.type == "mps":
        torch.mps.synchronize()
    elif llm.engine.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    total_prompt = sum(len(o.prompt_token_ids) for o in outputs)
    total_gen = sum(len(o.output_token_ids) for o in outputs)
    tok_s = (total_prompt + total_gen) / max(elapsed, 1e-9)
    print(
        f"device={llm.engine.device} | spec={speculative} | batch={batch_size} | "
        f"prompt={prompt_len} | decode={decode_len} | elapsed={elapsed * 1000:.1f} ms | "
        f"throughput={tok_s:.1f} tok/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-DeepInfer benchmark")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "mini_v41.json"),
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--prompt_len", type=int, default=48)
    parser.add_argument("--decode_len", type=int, default=16)
    args = parser.parse_args()

    for spec in (False, True):
        run_bench(args.device, args.config, args.batch_size, args.prompt_len, args.decode_len, spec)


if __name__ == "__main__":
    main()
