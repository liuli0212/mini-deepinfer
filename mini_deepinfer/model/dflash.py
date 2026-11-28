"""DFlash / DSpark 投机解码模块（MTP 块并行草稿网络 + 低秩 Markov 偏置 + ConfidenceHead）。

【教学导读】
传统的 Multi-Token Prediction (MTP) 往往需要串行自回归跑多个草稿步，而 DeepSeek-V4.1 的 DFlash/DSpark
采用**单次块并行前向 + 串行轻量 Markov 采样**的两阶段设计：
1. **阶段一：主模型特征缓存写入 (`update_main_cache`)**
   当主模型执行 Prefill 或验证已接受 Token 时，抽取主模型多层特征拼接后投影为每个 DFlash 层的 Key，
   存入 `dflash_caches` 的 SWA 环形缓冲区。
2. **阶段二：块并行草稿提议 (`propose`)**
   - 构造长度为 `block_len` 的输入块 `[golden_token, noise_token, ..., noise_token]`（首个是已确认的
     golden token，后面填固定噪声占位符 `dspark_noise_token_id`）。
   - 一次性并行通过 `num_nextn_predict_layers` 层 `DFlashDecoderLayer`（内部注意力允许块内各位置互相看到，
     并同时关注窗口内的主模型历史 Key）。
   - 得到块内各位置的隐状态 `hidden_3d[:, step_i, :]` 后，按步依次叠加基于上一步采样词 `prev_tokens` 的
     **低秩 Markov 转移偏置 (`markov_w1 -> markov_w2`)**，从而在无需重跑 Transformer 层的前提下引入相邻词依赖！
   - 同时由 `ConfidenceHead` 输出每步草稿被主模型接受的置信度估计。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mini_deepinfer.config import V41Config
from mini_deepinfer.engine.cache import LayerKVCache
from mini_deepinfer.engine.metadata import DFlashPredictOutput, InputMetadata
from mini_deepinfer.layers.attention import DFlashAttention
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


class ConfidenceHead(nn.Module):
    """草稿置信度预测头：计算接受概率 `sigmoid(cat([hidden, markov_emb]) @ W / T)`。"""

    def __init__(self, hidden_size: int, markov_rank: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size + markov_rank, 1, bias=False)
        self.temperature = max(float(temperature), 1e-5)

    def forward(self, hidden: torch.Tensor, markov_emb: torch.Tensor | None = None) -> torch.Tensor:
        features = torch.cat((hidden, markov_emb), dim=-1) if markov_emb is not None else hidden
        logits = F.linear(features.float(), self.proj.weight.float()).squeeze(-1)
        scaled = (logits / self.temperature).clamp(-60.0, 60.0)
        return torch.sigmoid(scaled)


class DFlashDecoderLayer(nn.Module):
    """One DFlash draft transformer layer (mHC + DFlashAttention + DeepSeekMoE)."""

    def __init__(self, cfg: V41Config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hc_enabled = cfg.hc_enabled
        self.hc_mult = cfg.hc_mult
        self.hc_shifted = cfg.hc_shifted

        if self.hc_enabled:
            self.hc_attn = MHCSubLayer(cfg, layer_id)
            self.hc_ffn = MHCSubLayer(cfg, layer_id)
            self.attn_norm = None
            self.ffn_norm = None
        else:
            self.hc_attn = None
            self.hc_ffn = None
            self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.self_attn = DFlashAttention(cfg, layer_id)
        self.mlp = DeepSeekMoE(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            n_routed_experts=cfg.dspark_n_routed_experts,
            num_experts_per_tok=cfg.dspark_num_experts_per_tok,
            n_shared_experts=cfg.n_shared_experts,
            routed_scaling_factor=cfg.routed_scaling_factor,
            swiglu_limit=cfg.swiglu_limit,
        )

    def forward_drafts(
        self,
        hidden_states: torch.Tensor,
        residual: HCLazyPostData | torch.Tensor | None,
        kv_cache: LayerKVCache,
        state_slots: list[int],
        base_positions: list[int],
        block_size: int,
    ) -> tuple[torch.Tensor, HCLazyPostData | torch.Tensor]:
        if self.hc_enabled:
            assert self.hc_attn is not None and self.hc_ffn is not None
            if residual is None:
                trunk = expand_to_mhc(hidden_states, self.hc_mult)
                prev_pre = make_identity_pre_mix(hidden_states.shape[0], self.hc_mult, hidden_states.device) if self.hc_shifted else None
            else:
                assert isinstance(residual, HCLazyPostData)
                trunk = mhc_post(hidden_states, residual.residual, residual.post_mix, residual.comb_res_mix)
                prev_pre = residual.pre_mix
            attn_in, lazy = self.hc_attn.pre_norm_forward(trunk, prev_pre)
            attn_out = self.self_attn.forward_drafts(attn_in, kv_cache, state_slots, base_positions, block_size)

            trunk = mhc_post(attn_out, lazy.residual, lazy.post_mix, lazy.comb_res_mix)
            ffn_in, lazy = self.hc_ffn.pre_norm_forward(trunk, lazy.pre_mix)
            ffn_out = self.mlp(ffn_in)
            return ffn_out, lazy

        assert self.attn_norm is not None and self.ffn_norm is not None
        res = hidden_states if residual is None else hidden_states + residual  # type: ignore[operator]
        attn_out = self.self_attn.forward_drafts(self.attn_norm(res), kv_cache, state_slots, base_positions, block_size)
        res = res + attn_out
        ffn_out = self.mlp(self.ffn_norm(res))
        return ffn_out, res


class DFlashModule(nn.Module):
    """DeepSeek-V4.1 DFlash/DSpark speculative decoding head."""

    def __init__(
        self,
        cfg: V41Config,
        embed_tokens: nn.Embedding,
        lm_head: nn.Linear,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.num_layers = cfg.num_nextn_predict_layers
        self.block_size = cfg.dspark_block_size
        self.noise_token_id = cfg.dspark_noise_token_id
        self.target_layer_ids = list(cfg.dspark_target_layer_ids)
        self.hc_enabled = cfg.hc_enabled
        self.hc_shifted = cfg.hc_shifted

        num_targets = max(1, len(self.target_layer_ids))
        self.projection = nn.Linear(cfg.hidden_size * num_targets, cfg.hidden_size, bias=False)
        self.projection_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.main_kv_proj = nn.Linear(cfg.hidden_size, self.num_layers * cfg.head_dim, bias=False)

        self.layers = nn.ModuleList(
            [DFlashDecoderLayer(cfg, cfg.num_hidden_layers + i) for i in range(self.num_layers)]
        )
        self.hc_head = HCHead(cfg) if (self.hc_enabled and not self.hc_shifted) else None
        self.post_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.markov_rank = cfg.dspark_markov_rank
        if self.markov_rank > 0:
            self.markov_w1 = nn.Embedding(cfg.vocab_size, self.markov_rank)
            self.markov_w2 = nn.Linear(self.markov_rank, cfg.vocab_size, bias=False)
        else:
            self.markov_w1 = None
            self.markov_w2 = None

        self.confidence_head = ConfidenceHead(
            hidden_size=cfg.hidden_size,
            markov_rank=self.markov_rank,
            temperature=cfg.confidence_head_temperature,
        )

    def update_main_cache(
        self,
        dflash_features: torch.Tensor,  # [total_q, num_targets * hidden_size]
        input_metadata: InputMetadata,
        dflash_caches: list[LayerKVCache],
    ) -> None:
        """Project target-layer features and write main-token keys to each DFlash layer's SWA cache."""
        main_hiddens = self.projection_norm(self.projection(dflash_features))
        main_k = self.main_kv_proj(main_hiddens).view(-1, self.num_layers, self.cfg.head_dim)
        for i, layer in enumerate(self.layers):
            layer.self_attn.update_main_cache(main_k[:, i], dflash_caches[i], input_metadata)

    @torch.inference_mode()
    def propose(
        self,
        golden_tokens: torch.Tensor,  # [num_seqs], int64
        state_slots: list[int],
        base_positions: list[int],
        dflash_caches: list[LayerKVCache],
        *,
        num_drafts: int | None = None,
        temperatures: list[float] | None = None,
        generators: list[torch.Generator] | None = None,
        return_probs: bool = False,
    ) -> DFlashPredictOutput:
        """Propose `num_drafts` speculative tokens per sequence in one block-parallel pass."""
        num_seqs = golden_tokens.shape[0]
        device = golden_tokens.device
        steps = self.block_size - 1 if num_drafts is None else min(num_drafts, self.block_size)
        block_len = max(steps, 1)

        # Build draft input block: [golden_token, noise, noise, ...] of length `block_len`
        draft_init = torch.full((num_seqs, block_len), self.noise_token_id, dtype=torch.long, device=device)
        draft_init[:, 0] = golden_tokens
        h = self.embed_tokens(draft_init.reshape(-1))  # [num_seqs * block_len, H]

        residual: HCLazyPostData | torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            h, residual = layer.forward_drafts(h, residual, dflash_caches[i], state_slots, base_positions, block_len)

        if self.hc_enabled:
            assert isinstance(residual, HCLazyPostData)
            trunk = mhc_post(h, residual.residual, residual.post_mix, residual.comb_res_mix)
            if self.hc_shifted:
                assert residual.pre_mix is not None
                hidden_before_norm = mhc_pre_apply_mix(trunk, residual.pre_mix)
            else:
                assert self.hc_head is not None
                hidden_before_norm = self.hc_head(trunk)
        else:
            assert isinstance(residual, torch.Tensor)
            hidden_before_norm = h + residual

        hidden_normed = self.post_norm(hidden_before_norm)  # [num_seqs * block_len, H]
        hidden_3d = hidden_normed.view(num_seqs, block_len, -1)
        hidden_pre_3d = hidden_before_norm.view(num_seqs, block_len, -1)

        prev_tokens = golden_tokens
        draft_ids_list: list[torch.Tensor] = []
        conf_list: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []

        for step_i in range(steps):
            step_h = hidden_3d[:, step_i, :]  # [num_seqs, H]
            logits = F.linear(step_h.float(), self.lm_head.weight.float())  # [num_seqs, V]
            if self.markov_w1 is not None and self.markov_w2 is not None:
                w1 = self.markov_w1(prev_tokens)
                logits = logits + F.linear(w1.float(), self.markov_w2.weight.float())
            else:
                w1 = None

            conf = self.confidence_head(hidden_pre_3d[:, step_i, :], w1)
            conf_list.append(conf)

            # Sample draft token (greedy if temperature == 0 else categorical)
            next_toks = torch.empty(num_seqs, dtype=torch.long, device=device)
            step_probs = torch.empty_like(logits) if return_probs else None
            for s in range(num_seqs):
                temp = 0.0 if temperatures is None else temperatures[s]
                if temp <= 0.0:
                    next_toks[s] = logits[s].argmax(dim=-1)
                    if step_probs is not None:
                        step_probs[s] = 0.0
                        step_probs[s, next_toks[s]] = 1.0
                else:
                    p = (logits[s] / temp).softmax(dim=-1)
                    gen = generators[s] if generators is not None else None
                    sampled = torch.multinomial(p.to("cpu"), num_samples=1, generator=gen).squeeze(-1)
                    next_toks[s] = sampled.to(device)
                    if step_probs is not None:
                        step_probs[s] = p

            draft_ids_list.append(next_toks)
            if step_probs is not None:
                probs_list.append(step_probs)
            prev_tokens = next_toks

        return DFlashPredictOutput(
            draft_token_ids=torch.stack(draft_ids_list, dim=1),  # [num_seqs, steps]
            confidence_rates=torch.stack(conf_list, dim=1),  # [num_seqs, steps]
            draft_probs=torch.stack(probs_list, dim=1) if return_probs else None,
        )
