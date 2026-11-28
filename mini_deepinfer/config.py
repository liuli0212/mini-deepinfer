"""DeepSeek-V4.1 模型配置解析与跨层共享拓扑 (SharedLayerTopology) 校验。

【教学导读】
本模块负责将 HuggingFace 格式的 `config.json` 解析为强类型的 `V41Config`，
并在初始化阶段完成两项最核心的架构推导与编译期检查：
1. **逐层注意力规格推导 (`LayerAttnSpec`)**：
   根据每层的 `compress_ratios[l]`（0 = 纯 SWA 局部滑动窗口；1 = C1 无损压缩/全量；
   2 = C2 门控 Softmax 2合1 压缩）推导该层是否持有压缩 KV、是否启用稀疏索引、以及 RoPE 基频。
2. **跨层共享拓扑构建与校验 (`SharedLayerTopology`)**：
   DeepSeek-V4.1 为了大幅降低 KV Cache 显存和长上下文检索开销，允许多个相邻层共享：
   - 压缩 KV 缓存 (`ca_cache`)
   - 稀疏索引器 Key 缓存 (`ica_cache`)
   - 稀疏索引器选出的 Top-K 索引 (`topk_indices`)
   并且必须满足严格的**分段细化包含关系 (Segmented Refinement)**：
       `index-topk 共享段 ⊆ index-K 共享段 ⊆ KV 共享段`
   同时任何 KV 共享不得跨越 YoCo (You Only Cache Once) 边界层 `n_prefill_layer`。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RoPEScalingConfig:
    """YaRN (Yet another RoPE extensioN) 上下文窗口扩展配置。"""

    rope_type: str = "yarn"
    factor: float = 4.0  # 扩展倍数 s = L_ext / L_orig
    beta_fast: float = 32.0  # 高频边界旋转周期数（高于此频率不插值，直接外推）
    beta_slow: float = 1.0  # 低频边界旋转周期数（低于此频率做线性位置插值）
    original_max_position_embeddings: int = 1024  # 预训练原始最大上下文长度


@dataclass(frozen=True)
class LayerAttnSpec:
    """单层注意力机制的派生规格（由 `compress_ratios[layer_id]` 自动推导）。"""

    layer_id: int
    compress_ratio: int  # 0 = 纯 SWA 滑动窗口层, 1 = C1 压缩层(1:1), 2 = C2 门控压缩层(2:1)
    use_swa: bool  # V4.1 所有主模型层均包含 SWA 局部滑动窗口分支
    has_packed_kv: bool  # 是否拥有远距压缩 KV 分支 (compress_ratio > 0)
    is_sparse: bool  # 是否启用 MQA 稀疏索引器选择 Top-K 压缩 KV
    index_topk: int  # 稀疏注意力每个 Query 选取的压缩 Key 数量
    rope_theta: float  # SWA 层使用标准 rope_theta，压缩层使用更大的 compress_rope_theta
    use_yarn: bool  # 压缩层启用 YaRN 长上下文频率混合


@dataclass(frozen=True)
class SharedLayerTopology:
    """静态跨层共享拓扑（编译期确定，运行时零拷贝复用）。

    【核心概念：源层 (Source Layer) 与消费层 (Consumer Layer)】
    - 若 `map[l] == l`，说明第 `l` 层是**源层 (Producer/Source)**，负责实际计算并写入缓存。
    - 若 `map[l] == s (s < l)`，说明第 `l` 层是**消费层 (Consumer)**，不拥有对应投影权重，
      而是直接零拷贝复用源层 `s` 的缓存或计算结果。

    四类映射关系：
    - `layer_kv_map[l]` -> 第 `l` 层复用的最近前置 KV 源层 `s <= l`
    - `layer_index_k_map[l]` -> 第 `l` 层复用的最近前置 index-K 源层 `s <= l`
    - `layer_index_module_map[l]` -> 第 `l` 层复用的最近前置 index-topk 源层 `s <= l`
    - `candidate_source_map[l]` -> 为第 `l` 层提供粗筛候选块 (Candidate Blocks) 的源层 ID
    """

    layer_kv_map: tuple[int, ...]
    layer_index_k_map: tuple[int, ...]
    layer_index_module_map: tuple[int, ...]
    candidate_source_map: dict[int, int]
    candidate_source_layer_id: int | None
    candidate_topk_blocks: int
    candidate_block_size: int

    def is_kv_source(self, layer_id: int) -> bool:
        return self.layer_kv_map[layer_id] == layer_id

    def is_index_k_source(self, layer_id: int) -> bool:
        return self.layer_index_k_map[layer_id] == layer_id

    def is_index_source(self, layer_id: int) -> bool:
        return self.layer_index_module_map[layer_id] == layer_id

    def kv_source_of(self, layer_id: int) -> int:
        return self.layer_kv_map[layer_id]

    def index_k_source_of(self, layer_id: int) -> int:
        return self.layer_index_k_map[layer_id]

    def index_source_of(self, layer_id: int) -> int:
        return self.layer_index_module_map[layer_id]

    def is_candidate_source(self, layer_id: int) -> bool:
        return self.candidate_source_layer_id is not None and layer_id == self.candidate_source_layer_id

    def uses_candidate_blocks(self, layer_id: int) -> bool:
        return layer_id in self.candidate_source_map and not self.is_candidate_source(layer_id)


def _build_source_map(source_ids: list[int], n_layer: int, ratios: list[int]) -> tuple[int, ...]:
    """将每个压缩层 (`ratios[l] > 0`) 映射到离它最近的前置源层 `s <= l`。
    纯 SWA 层 (`ratios[l] == 0`) 不参与压缩 KV 共享，映射回自身 `l`。
    """
    if not source_ids:
        return tuple(range(n_layer))
    ids = sorted(source_ids)
    out: list[int] = []
    for l in range(n_layer):
        if ratios[l] == 0:
            out.append(l)
        else:
            preceding = [s for s in ids if s <= l]
            if not preceding:
                raise ValueError(f"Compressed layer {l} has no source layer <= {l} in {ids}")
            out.append(preceding[-1])
    return tuple(out)


def _validate_segmented(name: str, layer_map: tuple[int, ...]) -> None:
    """校验共享映射是否构成连续分段（即不能出现跳跃回指更早源层的情况）。"""
    last_src = None
    for l, src in enumerate(layer_map):
        if src == l:
            last_src = l
        elif src != last_src:
            raise ValueError(f"{name} map must be contiguous segments: layer {l} -> {src}, nearest source is {last_src}")


def _validate_refines(fine_name: str, fine: tuple[int, ...], coarse_name: str, coarse: tuple[int, ...]) -> None:
    """校验细粒度映射 `fine` 是否严格细化粗粒度映射 `coarse`。
    例如：若两层共享 `index-topk`，则它们必须处于同一个 `index-K` 共享段内；
    若两层共享 `index-K`，则它们必须处于同一个 `KV` 共享段内。
    """
    for l, f_src in enumerate(fine):
        if coarse[f_src] != coarse[l]:
            raise ValueError(
                f"{fine_name} must refine {coarse_name}: layer {l} -> {f_src}, "
                f"but {coarse_name}[{l}]={coarse[l]} != {coarse_name}[{f_src}]={coarse[f_src]}"
            )


@dataclass
class V41Config:
    """Unified DeepSeek-V4.1 model configuration."""

    # Special tokens
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2

    # Core dimensions
    vocab_size: int = 512
    hidden_size: int = 128
    moe_intermediate_size: int = 64
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    num_key_value_heads: int = 1
    head_dim: int = 64
    qk_rope_head_dim: int = 16
    q_lora_rank: int = 64
    o_lora_rank: int = 32
    o_groups: int = 2
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 4096

    # RoPE
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_scaling: RoPEScalingConfig | None = field(default_factory=RoPEScalingConfig)

    # MoE
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    num_experts_per_tok: int = 2
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5

    # SWA / CA Compression / Sparse Indexer / Cross-layer Sharing
    sliding_window: int = 16
    compress_ratios: list[int] = field(default_factory=lambda: [0, 2, 2, 1, 1, 1, 0, 0])
    kv_source_layer_ids: list[int] = field(default_factory=lambda: [1, 3])
    index_source_layer_ids: list[int] = field(default_factory=lambda: [1, 3, 4])
    index_k_source_layer_ids: list[int] | None = None
    index_n_heads: int = 4
    index_head_dim: int = 32
    index_topk: int = 16
    candidate_source_layer_id: int | None = 3
    candidate_topk_blocks: int = 8
    candidate_block_size: int = 4

    # mHC (Manifold-Constrained Hyper-Connections)
    hc_enabled: bool = True
    hc_mult: int = 4
    hc_shifted: bool = True
    hc_sinkhorn_iters: int = 10
    hc_eps: float = 1e-6
    hc_pre_init_value: float = 3.0
    hc_post_init_value: float = 0.0
    hc_post_mult_value: float = 2.0
    hc_res_init_value: float = 3.0
    hc_dynamic_scale: float = 0.01

    # Engram (N-gram hash sparse memory)
    engram_layer_ids: list[int] = field(default_factory=lambda: [1, 2])
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 256
    engram_n_heads: int = 4
    engram_head_dim: int = 16
    engram_pad_token_id: int = 2

    # DFlash / DSpark speculative decoding (MTP)
    num_nextn_predict_layers: int = 2
    dspark_block_size: int = 4
    dspark_noise_token_id: int = 3
    dspark_target_layer_ids: list[int] = field(default_factory=lambda: [3, 4, 5])
    dspark_markov_rank: int = 32
    dspark_n_routed_experts: int = 4
    dspark_num_experts_per_tok: int = 2
    confidence_head_temperature: float = 1.0

    # Derived fields populated in __post_init__
    kv_lora_rank: int = field(init=False)
    n_prefill_layer: int = field(init=False)
    layer_specs: tuple[LayerAttnSpec, ...] = field(init=False)
    shared_topology: SharedLayerTopology = field(init=False)

    def __post_init__(self) -> None:
        if self.head_dim <= self.qk_rope_head_dim:
            raise ValueError(f"head_dim ({self.head_dim}) must exceed qk_rope_head_dim ({self.qk_rope_head_dim})")
        if self.num_attention_heads % self.o_groups != 0:
            raise ValueError(f"num_attention_heads ({self.num_attention_heads}) must be divisible by o_groups ({self.o_groups})")
        expected_ratios = self.num_hidden_layers + self.num_nextn_predict_layers
        if len(self.compress_ratios) != expected_ratios:
            raise ValueError(f"compress_ratios length ({len(self.compress_ratios)}) != num_hidden_layers + num_nextn ({expected_ratios})")
        if self.index_head_dim < self.qk_rope_head_dim:
            raise ValueError(f"index_head_dim ({self.index_head_dim}) must be >= qk_rope_head_dim ({self.qk_rope_head_dim})")

        self.kv_lora_rank = self.head_dim - self.qk_rope_head_dim
        main_ratios = self.compress_ratios[: self.num_hidden_layers]
        # YoCo (You Only Cache Once) 边界层：第一个 compress_ratio == 1 的主模型层。
        # 在此边界之前的层称为 Producer Half，在此边界及之后的层称为 Consumer Half（共享同源 hidden_states 投影 KV）。
        self.n_prefill_layer = next((i for i, r in enumerate(main_ratios) if r == 1), self.num_hidden_layers)

        for lid in self.engram_layer_ids:
            if lid >= self.n_prefill_layer:
                raise ValueError(f"Engram layer {lid} must be in producer half (< n_prefill_layer={self.n_prefill_layer})")

        specs: list[LayerAttnSpec] = []
        for l, ratio in enumerate(main_ratios):
            if ratio not in (0, 1, 2):
                raise ValueError(f"Unsupported compress_ratio {ratio} at layer {l}; expected 0, 1, or 2")
            has_packed = ratio > 0
            specs.append(
                LayerAttnSpec(
                    layer_id=l,
                    compress_ratio=ratio,
                    use_swa=True,
                    has_packed_kv=has_packed,
                    is_sparse=has_packed and self.index_topk > 0,
                    index_topk=self.index_topk if has_packed else 0,
                    rope_theta=self.compress_rope_theta if has_packed else self.rope_theta,
                    use_yarn=has_packed and self.rope_scaling is not None,
                )
            )
        self.layer_specs = tuple(specs)
        self.shared_topology = self._build_and_validate_topology(main_ratios)

    def _build_and_validate_topology(self, main_ratios: list[int]) -> SharedLayerTopology:
        """构建并校验 `index-topk ⊆ index-K ⊆ KV` 跨层共享拓扑及 Candidate Blocks 关系。"""
        n = self.num_hidden_layers
        kv_map = _build_source_map(self.kv_source_layer_ids, n, main_ratios)
        idx_k_sources = self.index_k_source_layer_ids if self.index_k_source_layer_ids is not None else self.kv_source_layer_ids
        idx_k_map = _build_source_map(idx_k_sources, n, main_ratios)
        idx_map = _build_source_map(self.index_source_layer_ids, n, main_ratios)

        # 1. 校验三组映射各自构成连续不交错的分段
        _validate_segmented("kv", kv_map)
        _validate_segmented("index-k", idx_k_map)
        _validate_segmented("index-topk", idx_map)
        # 2. 校验分段细化链：index-topk 细化 index-k，index-k 细化 kv
        _validate_refines("index-topk", idx_map, "index-k", idx_k_map)
        _validate_refines("index-k", idx_k_map, "kv", kv_map)

        # 3. 跨层 KV 共享不得跨越 YoCo 边界层（Producer 与 Consumer 半区隔离）
        if self.n_prefill_layer < n and kv_map[self.n_prefill_layer] != self.n_prefill_layer:
            raise ValueError(f"share-kv crosses YoCo boundary at layer {self.n_prefill_layer}")

        # 4. 同一 KV 共享段内的源层与消费层必须具有相同的压缩率 (C1 或 C2)
        for l in range(n):
            if kv_map[l] != l and main_ratios[l] != main_ratios[kv_map[l]]:
                raise ValueError(f"Layer {l} and its KV source {kv_map[l]} must have identical compress_ratio")

        # 5. 构建 Candidate Blocks 粗筛映射（由指定的 candidate_source_layer_id 产出候选块供后续同压缩率层复用）
        candidate_map: dict[int, int] = {}
        c_src = self.candidate_source_layer_id
        if c_src is not None:
            if not (0 <= c_src < n) or idx_map[c_src] != c_src or main_ratios[c_src] == 0:
                raise ValueError(f"candidate_source_layer_id={c_src} must be a compressed index-source layer")
            for l in range(c_src, n):
                if main_ratios[l] == main_ratios[c_src]:
                    candidate_map[l] = c_src
            cap = self.candidate_topk_blocks * self.candidate_block_size
            if cap < self.index_topk:
                raise ValueError(f"Candidate block capacity ({cap}) < index_topk ({self.index_topk})")

        return SharedLayerTopology(
            layer_kv_map=kv_map,
            layer_index_k_map=idx_k_map,
            layer_index_module_map=idx_map,
            candidate_source_map=candidate_map,
            candidate_source_layer_id=c_src,
            candidate_topk_blocks=self.candidate_topk_blocks,
            candidate_block_size=self.candidate_block_size,
        )

    @property
    def yoco_enabled(self) -> bool:
        return self.n_prefill_layer < self.num_hidden_layers

    @property
    def dflash_enabled(self) -> bool:
        return self.num_nextn_predict_layers > 0 and self.dspark_block_size > 1

    @property
    def active_compress_ratios(self) -> tuple[int, ...]:
        return tuple(sorted({r for r in self.compress_ratios[: self.num_hidden_layers] if r > 0}))

    @classmethod
    def from_hf_dict(cls, data: dict[str, Any]) -> V41Config:
        text = data.get("text_config", data)
        rope_scaling_raw = text.get("rope_scaling")
        rope_scaling = (
            RoPEScalingConfig(
                rope_type=rope_scaling_raw.get("rope_type", "yarn"),
                factor=float(rope_scaling_raw["factor"]),
                beta_fast=float(rope_scaling_raw["beta_fast"]),
                beta_slow=float(rope_scaling_raw["beta_slow"]),
                original_max_position_embeddings=int(rope_scaling_raw["original_max_position_embeddings"]),
            )
            if rope_scaling_raw
            else None
        )
        return cls(
            bos_token_id=int(data.get("bos_token_id", 0)),
            eos_token_id=int(data.get("eos_token_id", 1)),
            pad_token_id=int(data.get("pad_token_id", 2)),
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text.get("num_key_value_heads", 1)),
            head_dim=int(text["head_dim"]),
            qk_rope_head_dim=int(text["qk_rope_head_dim"]),
            q_lora_rank=int(text["q_lora_rank"]),
            o_lora_rank=int(text["o_lora_rank"]),
            o_groups=int(text["o_groups"]),
            swiglu_limit=float(text.get("swiglu_limit", 10.0)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            initializer_range=float(text.get("initializer_range", 0.02)),
            tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
            max_position_embeddings=int(text.get("max_position_embeddings", 4096)),
            rope_theta=float(text.get("rope_theta", 10000.0)),
            compress_rope_theta=float(text.get("compress_rope_theta", 160000.0)),
            rope_scaling=rope_scaling,
            n_routed_experts=int(text["n_routed_experts"]),
            n_shared_experts=int(text.get("n_shared_experts", 1)),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            scoring_func=str(text.get("scoring_func", "sqrtsoftplus")),
            topk_method=str(text.get("topk_method", "noaux_tc")),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 1.5)),
            sliding_window=int(text["sliding_window"]),
            compress_ratios=list(text["compress_ratios"]),
            kv_source_layer_ids=list(text.get("kv_source_layer_ids", [])),
            index_source_layer_ids=list(text.get("index_source_layer_ids", [])),
            index_k_source_layer_ids=(
                list(text["index_k_source_layer_ids"]) if "index_k_source_layer_ids" in text else None
            ),
            index_n_heads=int(text["index_n_heads"]),
            index_head_dim=int(text["index_head_dim"]),
            index_topk=int(text["index_topk"]),
            candidate_source_layer_id=text.get("candidate_source_layer_id"),
            candidate_topk_blocks=int(text.get("candidate_topk_blocks", 8)),
            candidate_block_size=int(text.get("candidate_block_size", 4)),
            hc_enabled=bool(text.get("hc_enabled", True)),
            hc_mult=int(text.get("hc_mult", 4)),
            hc_shifted=bool(text.get("hc_shifted", True)),
            hc_sinkhorn_iters=int(text.get("hc_sinkhorn_iters", 10)),
            hc_eps=float(text.get("hc_eps", 1e-6)),
            engram_layer_ids=list(text.get("engram_layer_ids", [])),
            engram_max_ngram_size=int(text.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(text.get("engram_vocab_size", 256)),
            engram_n_heads=int(text.get("engram_n_heads", 4)),
            engram_head_dim=int(text.get("engram_head_dim", 16)),
            engram_pad_token_id=int(text.get("engram_pad_token_id", 2)),
            num_nextn_predict_layers=int(text.get("num_nextn_predict_layers", 0)),
            dspark_block_size=int(text.get("dspark_block_size", 4)),
            dspark_noise_token_id=int(text.get("dspark_noise_token_id", 3)),
            dspark_target_layer_ids=list(text.get("dspark_target_layer_ids", [])),
            dspark_markov_rank=int(text.get("dspark_markov_rank", 0)),
            dspark_n_routed_experts=int(text.get("dspark_n_routed_experts", text["n_routed_experts"])),
            dspark_num_experts_per_tok=int(text.get("dspark_num_experts_per_tok", text["num_experts_per_tok"])),
        )


def load_v41_config(path: str | Path) -> V41Config:
    """Load `V41Config` from a JSON file or a directory containing `config.json`."""
    p = Path(path).expanduser()
    if p.is_dir():
        p = p / "config.json"
    return V41Config.from_hf_dict(json.loads(p.read_text(encoding="utf-8")))
