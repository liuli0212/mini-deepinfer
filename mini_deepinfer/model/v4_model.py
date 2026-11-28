"""DeepSeek-V4.1 完整主模型实现：组装 mHC、Engram、V4Attention、DeepSeekMoE、YoCo 与 DFlash。

【教学导读】
本模块展示了单层 `DeepseekV41DecoderLayer` 与完整主干 `DeepseekV41Model` 的精确数据流：
1. **单层内部执行顺序 (`DeepseekV41DecoderLayer.forward`)**：
   - **上一步延迟合并 (`mhc_post`)**：将上一子层（或词嵌入扩展）的输出并入 `[N, hc_mult, H]` 多路残差干道 `trunk`。
   - **Engram 介入点**：若本层配置了 `EngramLayer`，此时直接对多路干道 `trunk` 做 N-gram 哈希查表与门控融合。
   - **Attention 前置聚合 (`hc_attn.pre_norm_forward`)**：将多路干道加权坍缩为单路 `attn_in [N, H]`，
     同时在此处捕获 DFlash 目标层特征以及首个 YoCo 消费层的 `shared_hidden`。
   - **混合注意力 (`self_attn`)**：执行 MLA + SWA/CA + 稀疏 Indexer 注意力。
   - **FFN 前置合并与聚合 (`mhc_post -> hc_ffn.pre_norm_forward`)**：将 `attn_out` 写回干道并再次坍缩为 `ffn_in`。
   - **MoE 专家计算 (`mlp`)**：执行 `DeepSeekMoE`，并将输出与 `HCLazyPostData` 留给下一层开头合并。
2. **DFlash 跨层特征抽取**：
   主模型前向结束时，将 `dspark_target_layer_ids`（例如第 3、4、5 层）捕获的 `attn_in` 拼接后，
   调用 `dflash.update_main_cache` 写入 DFlash 专属的 SWA 环形缓存。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.config import LayerAttnSpec, V41Config
from mini_deepinfer.engine.cache import KVCachePool, LayerKVCache
from mini_deepinfer.engine.metadata import CrossLayerRuntime, InputMetadata
from mini_deepinfer.layers.attention import V4Attention
from mini_deepinfer.layers.engram import EngramLayer, build_engram_layers
from mini_deepinfer.layers.mhc import (
    HCHead,
    HCLazyPostData,
    MHCSubLayer,
    expand_to_mhc,
    make_identity_pre_mix,
    mhc_post,
    mhc_pre_apply_mix,
)
from mini_deepinfer.layers.moe import DeepSeekMoE
from mini_deepinfer.layers.primitives import RMSNorm
from mini_deepinfer.model.dflash import DFlashModule


class DeepseekV41DecoderLayer(nn.Module):
    """DeepSeek-V4.1 单个 Transformer 解码器层：mHC (+ 可选 Engram) -> V4Attention -> mHC -> DeepSeekMoE。"""

    def __init__(
        self,
        cfg: V41Config,
        spec: LayerAttnSpec,
        *,
        engram_layer: EngramLayer | None = None,
        dflash_target_slot: int | None = None,
    ) -> None:
        super().__init__()
        self.layer_id = spec.layer_id
        self.hc_enabled = cfg.hc_enabled
        self.hc_mult = cfg.hc_mult
        self.hc_shifted = cfg.hc_shifted
        self.engram = engram_layer
        self.dflash_target_slot = dflash_target_slot
        self.is_first_yoco_consumer = cfg.yoco_enabled and spec.layer_id == cfg.n_prefill_layer

        if self.hc_enabled:
            self.hc_attn = MHCSubLayer(cfg, spec.layer_id)
            self.hc_ffn = MHCSubLayer(cfg, spec.layer_id)
            self.attn_norm = None
            self.ffn_norm = None
        else:
            self.hc_attn = None
            self.hc_ffn = None
            self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.self_attn = V4Attention(cfg, spec)
        self.mlp = DeepSeekMoE(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            n_routed_experts=cfg.n_routed_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            n_shared_experts=cfg.n_shared_experts,
            routed_scaling_factor=cfg.routed_scaling_factor,
            swiglu_limit=cfg.swiglu_limit,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: HCLazyPostData | torch.Tensor | None,
        kv_cache: LayerKVCache,
        input_metadata: InputMetadata,
        cross_layer_runtime: CrossLayerRuntime,
        dflash_features: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, HCLazyPostData | torch.Tensor]:
        if self.hc_enabled:
            assert self.hc_attn is not None and self.hc_ffn is not None
            if residual is None:
                trunk = expand_to_mhc(hidden_states, self.hc_mult)
                prev_pre = (
                    make_identity_pre_mix(hidden_states.shape[0], self.hc_mult, hidden_states.device)
                    if self.hc_shifted
                    else None
                )
            else:
                assert isinstance(residual, HCLazyPostData)
                trunk = mhc_post(hidden_states, residual.residual, residual.post_mix, residual.comb_res_mix)
                prev_pre = residual.pre_mix

            # Engram intervenes on the mHC residual trunk right after post and before pre.
            if self.engram is not None and input_metadata.ngram_token_ids is not None:
                trunk = self.engram(trunk, input_metadata.ngram_token_ids)

            attn_in, lazy = self.hc_attn.pre_norm_forward(trunk, prev_pre)
        else:
            assert self.attn_norm is not None and self.ffn_norm is not None
            res = hidden_states if residual is None else hidden_states + residual  # type: ignore[operator]
            attn_in = self.attn_norm(res)
            lazy = res

        # Capture DFlash target-layer feature (attention input representation).
        if self.dflash_target_slot is not None and dflash_features is not None:
            dflash_features[self.dflash_target_slot] = attn_in

        # First YoCo consumer layer captures `shared_hidden` for downstream YoCo consumers.
        if self.is_first_yoco_consumer and cross_layer_runtime.shared_hidden is None:
            cross_layer_runtime.shared_hidden = attn_in

        attn_out = self.self_attn(attn_in, kv_cache, input_metadata, cross_layer_runtime)

        if self.hc_enabled:
            assert self.hc_ffn is not None and isinstance(lazy, HCLazyPostData)
            trunk = mhc_post(attn_out, lazy.residual, lazy.post_mix, lazy.comb_res_mix)
            ffn_in, lazy = self.hc_ffn.pre_norm_forward(trunk, lazy.pre_mix)
            ffn_out = self.mlp(ffn_in)
            return ffn_out, lazy

        assert self.ffn_norm is not None and isinstance(lazy, torch.Tensor)
        res = lazy + attn_out
        ffn_out = self.mlp(self.ffn_norm(res))
        return ffn_out, res


class DeepseekV41Model(nn.Module):
    """DeepSeek-V4.1 backbone (embeddings + N decoder layers + mHC fold + final RMSNorm)."""

    def __init__(self, cfg: V41Config, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.engram_layers = build_engram_layers(cfg, seed=seed)

        target_map = {lid: slot for slot, lid in enumerate(cfg.dspark_target_layer_ids)}
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(
                    cfg,
                    spec,
                    engram_layer=self.engram_layers[str(spec.layer_id)] if str(spec.layer_id) in self.engram_layers else None,
                    dflash_target_slot=target_map.get(spec.layer_id),
                )
                for spec in cfg.layer_specs
            ]
        )
        self.hc_enabled = cfg.hc_enabled
        self.hc_shifted = cfg.hc_shifted
        self.hc_head = HCHead(cfg) if (self.hc_enabled and not self.hc_shifted) else None
        self.output_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        input_metadata: InputMetadata,
        cache_pool: KVCachePool,
        dflash: DFlashModule | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_metadata.input_ids)  # [total_q, H]
        residual: HCLazyPostData | torch.Tensor | None = None
        cross_layer_runtime = CrossLayerRuntime()

        collect_dflash = dflash is not None and len(self.cfg.dspark_target_layer_ids) > 0
        dflash_features: list[torch.Tensor | None] | None = (
            [None] * len(self.cfg.dspark_target_layer_ids) if collect_dflash else None
        )

        for i, layer in enumerate(self.layers):
            hidden_states, residual = layer(
                hidden_states,
                residual,
                cache_pool.main_caches[i],
                input_metadata,
                cross_layer_runtime,
                dflash_features=dflash_features,
            )

        if dflash is not None and dflash_features is not None:
            stacked = torch.cat([f for f in dflash_features if f is not None], dim=-1)
            dflash.update_main_cache(stacked, input_metadata, cache_pool.dflash_caches)

        if self.hc_enabled:
            assert isinstance(residual, HCLazyPostData)
            trunk = mhc_post(hidden_states, residual.residual, residual.post_mix, residual.comb_res_mix)
            if self.hc_shifted:
                assert residual.pre_mix is not None
                hidden_states = mhc_pre_apply_mix(trunk, residual.pre_mix)
            else:
                assert self.hc_head is not None
                hidden_states = self.hc_head(trunk)
        else:
            assert isinstance(residual, torch.Tensor)
            hidden_states = hidden_states + residual

        return self.output_norm(hidden_states)


class DeepseekV41ForCausalLM(nn.Module):
    """Complete DeepSeek-V4.1 CausalLM with optional DFlash speculative head and dummy weight init."""

    def __init__(self, cfg: V41Config, *, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = DeepseekV41Model(cfg, seed=seed)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        self.dflash: DFlashModule | None = (
            DFlashModule(cfg, self.model.embed_tokens, self.lm_head) if cfg.dflash_enabled else None
        )
        self.init_dummy_weights(seed=seed)

    def init_dummy_weights(self, seed: int = 0) -> None:
        """Deterministic, well-conditioned random initialization (`load_format='dummy'`).

        Preserves mHC initial base/scale/fn semantics and attention sink zeros so activations
        stay well-scaled without NaN/Inf across long contexts and float16/bfloat16/float32.
        """
        gen = torch.Generator(device="cpu").manual_seed(seed)
        std = self.cfg.initializer_range

        with torch.no_grad():
            for name, p in self.named_parameters():
                if any(
                    tag in name
                    for tag in (
                        "norm.weight",
                        "weight_hidden",
                        "weight_embed",
                        "hc_attn.base",
                        "hc_ffn.base",
                        "hc_attn.scale",
                        "hc_ffn.scale",
                        "hc_head.base",
                        "hc_head.scale",
                        "attn_sink",
                        "e_score_correction_bias",
                    )
                ):
                    continue
                if name.endswith(".fn"):
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * (std * 0.1))
                elif p.ndim >= 2:
                    fan_in = p.shape[-1]
                    scale = min(std, 1.0 / math.sqrt(max(fan_in, 1)))
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * scale)
                else:
                    p.zero_()

    @torch.inference_mode()
    def forward(
        self,
        input_metadata: InputMetadata,
        cache_pool: KVCachePool,
        *,
        use_dflash: bool = True,
    ) -> torch.Tensor:
        """Run main backbone forward and return normalized `hidden_states [total_q, hidden_size]`."""
        return self.model(input_metadata, cache_pool, dflash=self.dflash if use_dflash else None)

    @torch.inference_mode()
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project selected hidden states `[M, hidden_size]` to FP32 logits `[M, vocab_size]`."""
        return F.linear(hidden_states.float(), self.lm_head.weight.float())

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
