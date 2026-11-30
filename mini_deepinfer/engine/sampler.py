r"""确定性采样器与投机解码拒绝采样验证 (`verify_speculative_tokens`)。

【教学导读】
投机解码 (Speculative Decoding) 的核心数学承诺是：**加速推理的同时，绝不改变主模型原本的输出分布**。
本模块的 `verify_speculative_tokens` 接收主模型在 `[golden_token, draft_1, ..., draft_K]` 共 `K+1` 个位置
并行算出的 `target_logits [K+1, vocab_size]`，分两种模式验证：
1. **贪婪模式 (`temperature <= 0`)**：
   逐个对比主模型 `argmax(target_logits[k])` 与草稿 `draft_tokens[k]`：
   - 若相等，接受该草稿并继续检查下一个；
   - 若不等，直接输出主模型的 `argmax` 作为修正 Token 并立即终止本轮验证（后续草稿全部作废）；
   - 若全部 `K` 个草稿均匹配，则额外从最后一个位置 `target_logits[K]` 免费采样出 1 个 **Bonus Token**（单步吐出 `K+1` 个 Token！）。
2. **随机采样模式 (`temperature > 0`，Leviathan et al., 2023 拒绝采样)**：
   设主模型分布为 $p(x)$，草稿模型分布为 $q(x)$，对第 $k$ 个草稿词 $d_k$：
   - 以概率 $\min\left(1, \frac{p(d_k)}{q(d_k)}\right)$ 接受 $d_k$；
   - 一旦拒绝，从残差修正分布 $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$ 中重采样 1 个修正词并终止本轮验证。

   **无损证明（为什么输出分布严格等于 $p(x)$）**：
   对任意词 $x$，它被最终输出有两条互斥路径：
   - **路径 A（抽中 $x$ 且被接受）**：概率为 $q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) = \min(p(x), q(x))$；
   - **路径 B（发生拒绝后重采样选中 $x$）**：
     总拒绝概率 $P(\text{reject}) = 1 - \sum_v \min(p(v), q(v)) = \sum_v \max(0, p(v) - q(v))$（即代码中的 `res_sum`）。
     条件概率 $P(\text{重采样选 } x \mid \text{reject}) = \frac{\max(0, p(x) - q(x))}{\text{res\_sum}}$，两者相乘约去 `res_sum`，得 $\max(0, p(x) - q(x))$。
   两条路径相加：$\min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$，因此输出分布与主模型完全一致。
"""

from __future__ import annotations

import math

import torch

from mini_deepinfer.engine.metadata import SamplingParams


def _filter_and_softmax(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Apply temperature, top-k, and top-p filtering to 1D FP32 logits and return probabilities."""
    scaled = logits.float() / max(params.temperature, 1e-6)
    if params.top_k > 0 and params.top_k < scaled.numel():
        top_vals, _ = torch.topk(scaled, k=params.top_k)
        threshold = top_vals[-1]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

    probs = scaled.softmax(dim=-1)

    if 0.0 < params.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative probability >= top_p.
        remove_mask = (cum_probs - sorted_probs) >= params.top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-20)
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)

    return probs


def sample_token(
    logits_1d: torch.Tensor,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> tuple[int, float]:
    """Sample one token from 1D logits, returning `(token_id, logprob)`."""
    log_probs_raw = logits_1d.float().log_softmax(dim=-1)
    if params.temperature <= 0.0:
        tok = int(logits_1d.argmax(dim=-1).item())
        return tok, float(log_probs_raw[tok].item())

    probs = _filter_and_softmax(logits_1d, params).to("cpu")
    tok = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    lp = math.log(max(float(probs[tok].item()), 1e-20))
    return tok, lp


def verify_speculative_tokens(
    target_logits: torch.Tensor,  # [1 + num_drafts, vocab_size]
    draft_tokens: list[int],
    draft_probs: torch.Tensor | None,  # [num_drafts, vocab_size] or None
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[float], int]:
    """Verify `draft_tokens` against main-model `target_logits`.

    Guarantees:
    - Under greedy decoding (`temperature <= 0`), output tokens are 100% identical
      token-for-token to non-speculative greedy decoding.
    - Under stochastic decoding (`temperature > 0`), applies exact speculative
      rejection sampling (Leviathan et al., 2023) preserving the target distribution.

    Returns:
        `(emitted_tokens, emitted_logprobs, num_accepted_drafts)` where
        `len(emitted_tokens) == num_accepted_drafts + 1`.
    """
    num_drafts = len(draft_tokens)
    assert target_logits.shape[0] == num_drafts + 1

    emitted: list[int] = []
    emitted_lps: list[float] = []
    accepted = 0

    if params.temperature <= 0.0:
        for k in range(num_drafts):
            log_p = target_logits[k].float().log_softmax(dim=-1)
            target_tok = int(target_logits[k].argmax(dim=-1).item())
            if target_tok == draft_tokens[k]:
                emitted.append(target_tok)
                emitted_lps.append(float(log_p[target_tok].item()))
                accepted += 1
            else:
                emitted.append(target_tok)
                emitted_lps.append(float(log_p[target_tok].item()))
                return emitted, emitted_lps, accepted

        # All drafts accepted -> emit bonus token from final position.
        bonus_tok, bonus_lp = sample_token(target_logits[num_drafts], params, generator)
        emitted.append(bonus_tok)
        emitted_lps.append(bonus_lp)
        return emitted, emitted_lps, accepted

    # Stochastic exact speculative rejection sampling.
    for k in range(num_drafts):
        p = _filter_and_softmax(target_logits[k], params).to("cpu")
        d_tok = draft_tokens[k]
        if draft_probs is not None:
            q = draft_probs[k].float().to("cpu")
            q_d = float(q[d_tok].item())
        else:
            q = None
            q_d = 1.0
        p_d = float(p[d_tok].item())
        # 接受路径概率贡献：q(x) * min(1, p(x)/q(x)) = min(p(x), q(x))
        accept_prob = min(1.0, p_d / max(q_d, 1e-12))
        u = float(torch.rand((), generator=generator).item())
        if u < accept_prob:
            emitted.append(d_tok)
            emitted_lps.append(math.log(max(p_d, 1e-20)))
            accepted += 1
        else:
            # 拒绝路径概率贡献：P(reject) * (max(0, p(x)-q(x)) / res_sum)，其中 P(reject) == res_sum 互相约去
            residual = (p - q).clamp_min(0.0) if q is not None else p
            res_sum = float(residual.sum().item())
            dist = residual / res_sum if res_sum > 1e-12 else p
            corr_tok = int(torch.multinomial(dist, num_samples=1, generator=generator).item())
            emitted.append(corr_tok)
            emitted_lps.append(math.log(max(float(p[corr_tok].item()), 1e-20)))
            return emitted, emitted_lps, accepted

    bonus_tok, bonus_lp = sample_token(target_logits[num_drafts], params, generator)
    emitted.append(bonus_tok)
    emitted_lps.append(bonus_lp)
    return emitted, emitted_lps, accepted
