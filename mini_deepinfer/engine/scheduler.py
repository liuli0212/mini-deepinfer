"""支持 Continuous Batching（连续批处理）与 Chunked Prefill（分块预填充）的请求调度器。

【教学导读】
`Scheduler` 维护三条队列：`waiting`（等待准入）、`running`（正在执行）、`finished`（已完成）。
在每个引擎步 `schedule()` 中遵循两级优先级策略：
1. **准入控制 (`_admit_waiting`)**：只要 `running` 序列数未达 `max_num_seqs` 且还有空闲的 `state_slot`，
   就从 `waiting` 队首移入 `running`，分配专属的环形缓存槽位 `state_slot`。
2. **第一优先级：Chunked Prefill**：
   若 `running` 中存在尚未完成 Prompt 预填充的请求 (`SeqStatus.PREFILLING`)，则在总 Token 预算
   `max_num_batched_tokens` 内为它们切分本步要处理的 Prompt 分块长度 `chunk`，并提前按需分配物理 KV 块。
3. **第二优先级：Batch Decode / 投机验证**：
   当所有运行中序列都已完成 Prefill 进入 `SeqStatus.DECODING` 后，将它们打包进同一个 Decode 批次；
   每个序列本步送入主模型的 Token 数为 `1 (已确认的 golden token) + len(pending_draft_tokens) (候选草稿)`。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import torch

from mini_deepinfer.engine.cache import KVCachePool
from mini_deepinfer.engine.metadata import SamplingParams


class SeqStatus(Enum):
    WAITING = "waiting"  # 排队等待分配 state_slot
    PREFILLING = "prefilling"  # 正在分块执行 Prompt 预填充
    DECODING = "decoding"  # 已完成 Prefill，正在自回归或投机解码
    FINISHED = "finished"  # 生成结束，已释放所有物理块与槽位


@dataclass
class SequenceRequest:
    """Mutable engine state for one active or queued generation request."""

    request_id: str
    seq_id: int
    prompt: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    status: SeqStatus = SeqStatus.WAITING
    state_slot: int = -1
    block_table: list[int] = field(default_factory=list)
    prefilled_len: int = 0
    past_len: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    output_logprobs: list[float] = field(default_factory=list)
    pending_token: int | None = None
    pending_draft_tokens: list[int] = field(default_factory=list)
    pending_draft_probs: torch.Tensor | None = None
    total_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    rng: torch.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = torch.Generator(device="cpu").manual_seed(self.sampling_params.seed + self.seq_id * 131)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def is_prefill_done(self) -> bool:
        return self.prefilled_len >= len(self.prompt_token_ids)

    def all_cached_tokens(self) -> list[int]:
        """Return the exact accepted token sequence of length `past_len` currently cached."""
        full = self.prompt_token_ids + self.output_token_ids
        return full[: self.past_len]


@dataclass
class ScheduledBatch:
    """Output of one `Scheduler.schedule()` call."""

    is_prompt: bool
    requests: list[SequenceRequest]
    chunk_lens: list[int]  # Tokens to feed per request in this step


class Scheduler:
    """Manages waiting/running/finished queues with Continuous Batching and Chunked Prefill."""

    def __init__(
        self,
        cache_pool: KVCachePool,
        *,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 256,
    ) -> None:
        self.cache_pool = cache_pool
        self.max_num_seqs = min(max_num_seqs, cache_pool.max_num_seqs)
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[SequenceRequest] = deque()
        self.running: list[SequenceRequest] = []
        self.finished: list[SequenceRequest] = []

    def add_request(self, req: SequenceRequest) -> None:
        self.waiting.append(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _admit_waiting(self) -> None:
        while self.waiting and len(self.running) < self.max_num_seqs and self.cache_pool.state_allocator.num_free > 0:
            req = self.waiting.popleft()
            req.state_slot = self.cache_pool.state_allocator.allocate()
            req.status = SeqStatus.PREFILLING
            self.running.append(req)

    def schedule(self) -> ScheduledBatch | None:
        """Select the next prefill-chunk batch or decode batch."""
        self._admit_waiting()
        if not self.running:
            return None

        # Priority 1: Prefill any sequences that haven't finished prompt processing (Chunked Prefill).
        prefill_reqs = [r for r in self.running if r.status == SeqStatus.PREFILLING]
        if prefill_reqs:
            chosen: list[SequenceRequest] = []
            chunks: list[int] = []
            budget = self.max_num_batched_tokens
            for req in prefill_reqs:
                if budget <= 0:
                    break
                remaining = req.prompt_len - req.prefilled_len
                chunk = min(remaining, budget)
                self.cache_pool.ensure_blocks(req.block_table, req.prefilled_len + chunk)
                chosen.append(req)
                chunks.append(chunk)
                budget -= chunk
            return ScheduledBatch(is_prompt=True, requests=chosen, chunk_lens=chunks)

        # Priority 2: Decode all running decoding sequences together in one batch.
        decode_reqs = [r for r in self.running if r.status == SeqStatus.DECODING]
        if not decode_reqs:
            return None

        chunks = []
        for req in decode_reqs:
            step_len = 1 + len(req.pending_draft_tokens)
            self.cache_pool.ensure_blocks(req.block_table, req.past_len + step_len)
            chunks.append(step_len)
        return ScheduledBatch(is_prompt=False, requests=decode_reqs, chunk_lens=chunks)

    def finish_request(self, req: SequenceRequest) -> None:
        """Mark request finished and release all KV blocks + state slot immediately."""
        req.status = SeqStatus.FINISHED
        req.pending_draft_tokens.clear()
        req.pending_draft_probs = None
        if req.block_table:
            self.cache_pool.block_allocator.free_many(req.block_table)
            req.block_table.clear()
        if req.state_slot >= 0:
            self.cache_pool.state_allocator.free(req.state_slot)
            req.state_slot = -1
        if req in self.running:
            self.running.remove(req)
        self.finished.append(req)
