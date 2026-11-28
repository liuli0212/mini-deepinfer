"""Mini-DeepInfer 核心推理引擎：串联 V4.1 模型、混合分页缓存池、调度器、采样器与 DFlash 投机解码。

【教学导读】
`MiniLLMEngine` 是整个推理系统的总控室，其最核心的方法是单步驱动函数 `step()`：
1. 调用 `scheduler.schedule()` 取出本步要执行的 Prefill 分块批次或 Decode 验证批次。
2. 调用 `_build_metadata()` 将批次内各序列拼装为扁平的 `InputMetadata`（含位置编码与 Engram N-gram 回溯窗口）。
3. 调用 `model.forward()` 完成主模型前向传播（若开启投机解码，顺带更新 DFlash 的主模型特征缓存）。
4. **若为 Prefill 批次**：推进各请求的 `prefilled_len`；仅对刚刚走完最后一个 Prompt Chunk 的请求计算 Logits 并采样出首个生成 Token。
5. **若为 Decode 批次**：一次性算出每个序列 `[pending_token] + pending_draft_tokens` 的全部 Logits，
   调用 `verify_speculative_tokens` 验证草稿：
   - 更新新的有效缓存长度 `new_past_len = past_len + 1 + n_accepted`；
   - 调用 `cache_pool.trim_blocks()` 回收被拒绝草稿占用的多余物理分页块（而 SWA 环缓存和 C2 状态环缓存会在下一步自动从新的 `past_len` 处覆盖写入，实现**零拷贝状态回滚**！）；
   - 将最后发射的 1 个 Token 设为下一轮的 `pending_token`（即下一轮的 Golden Token）。
6. 调用 `_propose_dflash()`：对所有处于 `DECODING` 状态的活跃序列运行 `dflash.propose()`，并行生成下一轮的候选草稿 `pending_draft_tokens`。
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from mini_deepinfer.config import V41Config, load_v41_config
from mini_deepinfer.engine.cache import KVCachePool
from mini_deepinfer.engine.metadata import GenerationOutput, InputMetadata, SamplingParams, SeqStepSpec
from mini_deepinfer.engine.sampler import sample_token, verify_speculative_tokens
from mini_deepinfer.engine.scheduler import Scheduler, SeqStatus, SequenceRequest
from mini_deepinfer.layers.engram import build_ngram_token_ids
from mini_deepinfer.model.v4_model import DeepseekV41ForCausalLM
from mini_deepinfer.tokenizer import ByteTokenizer, load_tokenizer


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MiniLLMEngine:
    """Step-driven V4.1 inference engine with Continuous Batching, Chunked Prefill, and DFlash MTP."""

    def __init__(
        self,
        cfg: V41Config,
        *,
        device: str = "auto",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 256,
        num_kv_blocks: int = 512,
        block_size: int = 16,
        use_speculative: bool = True,
        num_draft_tokens: int | None = None,
        yoco_keep_tokens: int | None = None,
        tokenizer: ByteTokenizer | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = resolve_device(device)
        self.dtype = dtype
        self.yoco_keep_tokens = yoco_keep_tokens

        self.tokenizer = tokenizer or load_tokenizer(
            vocab_size=cfg.vocab_size,
            bos_token_id=cfg.bos_token_id,
            eos_token_id=cfg.eos_token_id,
            pad_token_id=cfg.pad_token_id,
        )

        self.model = DeepseekV41ForCausalLM(cfg, seed=seed).to(device=self.device, dtype=dtype)
        self.model.eval()

        self.use_speculative = bool(use_speculative and self.model.dflash is not None)
        if self.use_speculative:
            default_drafts = max(1, cfg.dspark_block_size - 1)
            self.num_draft_tokens = default_drafts if num_draft_tokens is None else min(num_draft_tokens, cfg.dspark_block_size)
        else:
            self.num_draft_tokens = 0

        self.cache_pool = KVCachePool(
            cfg,
            num_blocks=num_kv_blocks,
            max_num_seqs=max_num_seqs,
            block_size=block_size,
            max_backtracking_tokens=max(4, self.num_draft_tokens + 2),
            dtype=dtype,
            device=self.device,
        )
        self.scheduler = Scheduler(
            self.cache_pool,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        self._next_seq_id = 0
        self.total_steps = 0
        self.prefill_steps = 0
        self.decode_steps = 0

    def add_request(
        self,
        request_id: str,
        prompt: str | None = None,
        *,
        prompt_token_ids: list[int] | None = None,
        sampling_params: SamplingParams | None = None,
    ) -> SequenceRequest:
        if prompt_token_ids is None:
            if prompt is None:
                raise ValueError("Either prompt or prompt_token_ids must be provided")
            prompt_token_ids = self.tokenizer.encode(prompt, add_bos=True)
        if not prompt_token_ids:
            prompt_token_ids = [self.cfg.bos_token_id]
        prompt_str = prompt if prompt is not None else self.tokenizer.decode(prompt_token_ids)
        params = sampling_params or SamplingParams()
        req = SequenceRequest(
            request_id=request_id,
            seq_id=self._next_seq_id,
            prompt=prompt_str,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=params,
        )
        self._next_seq_id += 1
        self.scheduler.add_request(req)
        return req

    def _build_metadata(self, is_prompt: bool, reqs: list[SequenceRequest], chunk_lens: list[int]) -> InputMetadata:
        seq_specs: list[SeqStepSpec] = []
        flat_ids: list[int] = []
        flat_pos: list[int] = []
        flat_ngrams: list[list[int]] = []
        cu_q = [0]

        has_engram = bool(self.cfg.engram_layer_ids)
        max_ng = self.cfg.engram_max_ngram_size

        for req, q_len in zip(reqs, chunk_lens, strict=True):
            if is_prompt:
                past = req.prefilled_len
                toks = req.prompt_token_ids[past : past + q_len]
                hist_prefix = req.prompt_token_ids[max(0, past - (max_ng - 1)) : past]
            else:
                past = req.past_len
                assert req.pending_token is not None
                toks = [req.pending_token] + list(req.pending_draft_tokens)
                assert len(toks) == q_len
                cached = req.all_cached_tokens()
                hist_prefix = cached[max(0, past - (max_ng - 1)) : past]

            seq_specs.append(
                SeqStepSpec(
                    seq_id=req.seq_id,
                    state_slot=req.state_slot,
                    block_table=req.block_table,
                    token_ids=toks,
                    past_len=past,
                    history_prefix=hist_prefix,
                )
            )
            flat_ids.extend(toks)
            flat_pos.extend(range(past, past + q_len))
            if has_engram:
                flat_ngrams.extend(build_ngram_token_ids(toks, hist_prefix, max_ng, self.cfg.engram_pad_token_id))
            cu_q.append(cu_q[-1] + q_len)

        input_ids = torch.tensor(flat_ids, dtype=torch.long, device=self.device)
        positions = torch.tensor(flat_pos, dtype=torch.long, device=self.device)
        ngram_ids = torch.tensor(flat_ngrams, dtype=torch.long, device=self.device) if has_engram else None
        return InputMetadata(
            is_prompt=is_prompt,
            seqs=seq_specs,
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_q=cu_q,
            ngram_token_ids=ngram_ids,
            yoco_keep_tokens=self.yoco_keep_tokens if is_prompt else None,
        )

    def _should_stop(self, req: SequenceRequest, token_id: int) -> bool:
        if len(req.output_token_ids) >= req.sampling_params.max_tokens:
            return True
        return not req.sampling_params.ignore_eos and token_id == self.cfg.eos_token_id

    def _propose_dflash(self, active_reqs: list[SequenceRequest]) -> None:
        if not self.use_speculative or self.model.dflash is None or not active_reqs:
            return
        eligible = [
            r
            for r in active_reqs
            if r.status == SeqStatus.DECODING
            and r.pending_token is not None
            and (r.sampling_params.max_tokens - len(r.output_token_ids)) > 0
        ]
        if not eligible:
            return

        golden = torch.tensor([r.pending_token for r in eligible], dtype=torch.long, device=self.device)
        slots = [r.state_slot for r in eligible]
        base_pos = [r.past_len for r in eligible]
        temps = [r.sampling_params.temperature for r in eligible]
        need_probs = any(t > 0.0 for t in temps)

        pred = self.model.dflash.propose(
            golden_tokens=golden,
            state_slots=slots,
            base_positions=base_pos,
            dflash_caches=self.cache_pool.dflash_caches,
            num_drafts=self.num_draft_tokens,
            temperatures=temps,
            generators=[r.rng for r in eligible],
            return_probs=need_probs,
        )

        for idx, req in enumerate(eligible):
            rem = req.sampling_params.max_tokens - len(req.output_token_ids)
            n_use = min(self.num_draft_tokens, rem)
            req.pending_draft_tokens = pred.draft_token_ids[idx, :n_use].tolist()
            req.pending_draft_probs = pred.draft_probs[idx, :n_use].detach() if pred.draft_probs is not None else None

    @torch.inference_mode()
    def step(self) -> list[GenerationOutput]:
        """Execute one engine iteration and return any newly completed requests."""
        batch = self.scheduler.schedule()
        if batch is None:
            return []

        self.total_steps += 1
        if batch.is_prompt:
            self.prefill_steps += 1
        else:
            self.decode_steps += 1

        meta = self._build_metadata(batch.is_prompt, batch.requests, batch.chunk_lens)
        hidden_states = self.model.forward(meta, self.cache_pool, use_dflash=self.use_speculative)

        completed: list[GenerationOutput] = []
        to_propose: list[SequenceRequest] = []

        if batch.is_prompt:
            # Advance prefilled_len; sample first output token only for requests finishing their last prompt chunk.
            finishing_indices: list[int] = []
            finishing_reqs: list[SequenceRequest] = []
            for idx, (req, q_len) in enumerate(zip(batch.requests, batch.chunk_lens, strict=True)):
                req.prefilled_len += q_len
                req.past_len = req.prefilled_len
                if req.is_prefill_done:
                    finishing_indices.append(meta.cu_seqlens_q[idx + 1] - 1)
                    finishing_reqs.append(req)

            if finishing_reqs:
                sel_hidden = hidden_states[finishing_indices]
                logits = self.model.compute_logits(sel_hidden)
                for i, req in enumerate(finishing_reqs):
                    tok, lp = sample_token(logits[i], req.sampling_params, req.rng)
                    req.output_token_ids.append(tok)
                    req.output_logprobs.append(lp)
                    if self._should_stop(req, tok):
                        completed.append(self._finalize(req))
                    else:
                        req.pending_token = tok
                        req.status = SeqStatus.DECODING
                        to_propose.append(req)
        else:
            # Decode / Speculative Verification batch: compute logits for all query tokens in batch.
            logits = self.model.compute_logits(hidden_states)
            for idx, req in enumerate(batch.requests):
                qs = meta.cu_seqlens_q[idx]
                qe = meta.cu_seqlens_q[idx + 1]
                seq_logits = logits[qs:qe]
                drafts = req.pending_draft_tokens
                n_drafts = len(drafts)

                if n_drafts > 0:
                    emitted, lps, n_accepted = verify_speculative_tokens(
                        seq_logits, drafts, req.pending_draft_probs, req.sampling_params, req.rng
                    )
                    req.total_draft_tokens += n_drafts
                    req.accepted_draft_tokens += n_accepted
                    # Accepted prefix cached positions = past_len + 1 (golden) + n_accepted (accepted drafts).
                    new_past_len = req.past_len + 1 + n_accepted
                else:
                    tok, lp = sample_token(seq_logits[0], req.sampling_params, req.rng)
                    emitted, lps = [tok], [lp]
                    new_past_len = req.past_len + 1

                # Commit emitted tokens one by one, stopping immediately at max_tokens or EOS.
                req.pending_draft_tokens = []
                req.pending_draft_probs = None
                finished = False
                for tok, lp in zip(emitted, lps, strict=True):
                    req.output_token_ids.append(tok)
                    req.output_logprobs.append(lp)
                    if self._should_stop(req, tok):
                        finished = True
                        break

                if finished:
                    completed.append(self._finalize(req))
                else:
                    req.past_len = new_past_len
                    # Trim any excess physical blocks allocated for rejected speculative drafts.
                    self.cache_pool.trim_blocks(req.block_table, req.past_len)
                    req.pending_token = emitted[-1]
                    to_propose.append(req)

        self._propose_dflash(to_propose)
        return completed

    def _finalize(self, req: SequenceRequest) -> GenerationOutput:
        avg_nll = -sum(req.output_logprobs) / max(len(req.output_logprobs), 1)
        ppl = math.exp(min(avg_nll, 80.0))
        out = GenerationOutput(
            request_id=req.request_id,
            prompt=req.prompt,
            prompt_token_ids=list(req.prompt_token_ids),
            output_token_ids=list(req.output_token_ids),
            output_text=self.tokenizer.decode(req.output_token_ids),
            decode_ppl=ppl,
            total_draft_tokens=req.total_draft_tokens,
            accepted_draft_tokens=req.accepted_draft_tokens,
        )
        self.scheduler.finish_request(req)
        return out


class LLM:
    """High-level vLLM/DeepInfer-style offline inference interface."""

    def __init__(
        self,
        config: str | Path | V41Config | None = None,
        *,
        device: str = "auto",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 256,
        num_kv_blocks: int = 512,
        block_size: int = 16,
        use_speculative: bool = True,
        num_draft_tokens: int | None = None,
        yoco_keep_tokens: int | None = None,
    ) -> None:
        if config is None:
            cfg = V41Config()
        elif isinstance(config, V41Config):
            cfg = config
        else:
            cfg = load_v41_config(config)

        self.engine = MiniLLMEngine(
            cfg,
            device=device,
            dtype=dtype,
            seed=seed,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            num_kv_blocks=num_kv_blocks,
            block_size=block_size,
            use_speculative=use_speculative,
            num_draft_tokens=num_draft_tokens,
            yoco_keep_tokens=yoco_keep_tokens,
        )

    def generate(
        self,
        prompts: list[str] | None = None,
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        *,
        prompt_token_ids: list[list[int]] | None = None,
    ) -> list[GenerationOutput]:
        if prompts is None and prompt_token_ids is None:
            raise ValueError("Provide prompts or prompt_token_ids")
        n = len(prompts) if prompts is not None else len(prompt_token_ids)  # type: ignore[arg-type]
        if sampling_params is None:
            params_list = [SamplingParams() for _ in range(n)]
        elif isinstance(sampling_params, SamplingParams):
            params_list = [sampling_params for _ in range(n)]
        else:
            params_list = list(sampling_params)

        order: list[str] = []
        for i in range(n):
            rid = f"req-{i}"
            order.append(rid)
            self.engine.add_request(
                rid,
                prompt=prompts[i] if prompts is not None else None,
                prompt_token_ids=prompt_token_ids[i] if prompt_token_ids is not None else None,
                sampling_params=params_list[i],
            )

        results: dict[str, GenerationOutput] = {}
        while self.engine.scheduler.has_unfinished():
            for out in self.engine.step():
                results[out.request_id] = out

        return [results[rid] for rid in order]
