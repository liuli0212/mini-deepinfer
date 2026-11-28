"""Runtime metadata, sequence state, sampling parameters, and cross-layer state."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    """Per-request sampling configuration."""

    max_tokens: int = 32
    temperature: float = 0.0  # 0.0 -> deterministic greedy decoding
    top_k: int = -1  # -1 disables top-k filtering
    top_p: float = 1.0
    ignore_eos: bool = False
    seed: int = 0


@dataclass
class GenerationOutput:
    """Final output returned to the user for one completed request."""

    request_id: str
    prompt: str
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    output_text: str
    decode_ppl: float
    total_draft_tokens: int = 0
    accepted_draft_tokens: int = 0

    @property
    def accept_rate(self) -> float | None:
        if self.total_draft_tokens == 0:
            return None
        return self.accepted_draft_tokens / self.total_draft_tokens


@dataclass
class SeqStepSpec:
    """Descriptor for one sequence participating in the current forward batch."""

    seq_id: int
    state_slot: int  # Index into per-sequence SWA ring cache and C2 state cache
    block_table: list[int]  # Physical page IDs in Paged CA/ICA caches
    token_ids: list[int]  # Query tokens fed in this step (length = seqlen_q)
    past_len: int  # Number of already-cached tokens before this step
    history_prefix: list[int] = field(default_factory=list)  # Up to (max_ngram_size - 1) tokens before `past_len`

    @property
    def seqlen_q(self) -> int:
        return len(self.token_ids)

    @property
    def seqlen_k(self) -> int:
        return self.past_len + len(self.token_ids)


@dataclass
class InputMetadata:
    """Packed varlen batch metadata consumed by all V4.1 layers in one forward step.

    Unifies prefill, chunked prefill, single-token decode, and multi-token
    speculative verification under one clean varlen representation.
    """

    is_prompt: bool
    seqs: list[SeqStepSpec]
    input_ids: torch.Tensor  # [total_q], int64
    positions: torch.Tensor  # [total_q], int64 (0-indexed absolute token positions)
    cu_seqlens_q: list[int]  # [num_seqs + 1]
    ngram_token_ids: torch.Tensor | None = None  # [total_q, max_ngram_size], int64
    yoco_keep_tokens: int | None = None  # If set during prefill, restricts consumer SWA visibility to suffix

    @property
    def num_seqs(self) -> int:
        return len(self.seqs)

    @property
    def total_q(self) -> int:
        return int(self.input_ids.shape[0])


@dataclass
class CrossLayerRuntime:
    """Per-forward transient cross-layer values (mirrors DeepInfer's `CrossLayerRuntime`).

    Source layers write into this object; downstream consumer layers read from it
    within the same forward pass:
    - `pre_rope_kv`: post-norm, pre-RoPE compressed KV per sequence produced by the KV source
    - `topk_indices`: sparse selected compressed-key indices `[total_q, topk]` produced by index source
    - `candidate_blocks`: block-level candidate set `[total_q, candidate_topk_blocks]` produced by candidate source
    - `shared_hidden`: first YoCo consumer's attn-norm hidden state `[total_q, hidden_size]`
    """

    pre_rope_kv: dict[int, list[torch.Tensor]] = field(default_factory=dict)  # kv_src_layer -> per-seq [n_new_c, head_dim]
    topk_indices: dict[int, torch.Tensor] = field(default_factory=dict)  # idx_src_layer -> [total_q, K] (-1 = invalid)
    candidate_blocks: dict[int, torch.Tensor] = field(default_factory=dict)  # cand_src_layer -> [total_q, B] (-1 = invalid)
    shared_hidden: torch.Tensor | None = None


@dataclass
class DFlashPredictOutput:
    """Draft tokens and confidence estimates produced by DFlash for one decode batch."""

    draft_token_ids: torch.Tensor  # [num_seqs, num_drafts], int64
    confidence_rates: torch.Tensor  # [num_seqs, num_drafts], float32 in (0, 1)
    draft_probs: torch.Tensor | None = None  # [num_seqs, num_drafts, vocab_size], float32 (when temperature > 0)
