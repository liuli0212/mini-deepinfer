"""推理引擎运行时元数据：采样参数、序列步进描述、Varlen 批次打包与跨层瞬态容器。

【教学导读】
现代推理引擎（如 vLLM / DeepInfer）不会将不同长度的序列 Pad 成矩形 `[batch, max_len]`，
而是将同一批次内所有序列的输入 Token 紧密拼接成一维扁平向量 `[total_q]`（即 **Varlen / Ragged Batch**），
配合累积长度数组 `cu_seqlens_q` 标记每个序列的起止边界。
这样做的好处是：**全量 Prefill、Chunked Prefill、单 Token Decode 与多 Token 投机验证可以共用完全相同的模型前向接口**。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    """单个生成请求的采样超参数配置。"""

    max_tokens: int = 32  # 最大生成的新 Token 数量
    temperature: float = 0.0  # 采样温度：<= 0.0 表示确定性贪婪解码 (Greedy Decoding)
    top_k: int = -1  # Top-K 采样阈值（-1 表示不启用）
    top_p: float = 1.0  # Top-P (Nucleus) 核采样阈值
    ignore_eos: bool = False  # 是否忽略 EOS 结束符强制生成满 max_tokens
    seed: int = 0  # 请求级确定性随机数种子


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
