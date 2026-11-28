# Mini-DeepInfer (DeepSeek-V4.1 精简版推理引擎)

一个可在 **Mac (Apple Silicon CPU / MPS)** 和 **Linux (CPU / CUDA)** 上零依赖权重直接运行的 **DeepSeek-V4.1 架构精简推理引擎**（纯 PyTorch 实现）。

专为学习、单步调试和快速验证 DeepSeek-V4.1 架构与推理引擎核心机制而设计，默认使用 `load_format="dummy"` 确定性合成权重，兼容 DeepSeek-V4.1 HuggingFace `config.json` 格式。

## 还原的核心特性

### 模型架构（忠实对齐 DeepSeek-V4.1）
- **mHC (Manifold-Constrained Hyper-Connections)**：`hc_mult`-way 残差干道、动态混合系数、**Sinkhorn-Knopp 双随机矩阵归一化**、支持 `hc_shifted=True/False` 及 `HCHead`。
- **MLA + SWA / CA 混合压缩注意力**：
  - `Wq.A -> RMSNorm -> Wq.B` 低秩查询投影 + **YaRN RoPE**（`interleaved` 布局）
  - **SWA 滑动窗口分支**（环形缓存 + 可学习 attention sink）
  - **CA 压缩注意力分支**：支持 `compress_ratio=0`（纯 SWA）、`C1`、`C2`（门控 Softmax 加权压缩 + 跨步 `state_cache`）
  - **Sparse MQA Indexer**：`sum_h w_h * relu(q_h · k)` + **Candidate Blocks** 粗筛 + Top-K 精筛
  - **跨层共享拓扑 (`SharedLayerTopology`)**：严格校验 `index-topk ⊆ index-K ⊆ KV` 分段细化链，消费者层零拷贝复用源层缓存
  - **Conjugate RoPE + 分组 `Wv` einsum** 输出投影
  - **YoCo (You Only Cache Once)** 边界共享 `shared_hidden` 与 Prefill SWA 截断
- **Engram N-gram Hash 稀疏记忆**：全局互素分桶表、滚动哈希查找、门控融合进 mHC 残差干道。
- **DeepSeekMoE**：`sqrtsoftplus` 路由打分 + `noaux_tc` 负载均衡偏置 + `routed_scaling_factor` + SwiGLU clamp + 共享专家。
- **DFlash / DSpark 投机解码**：采集主模型目标层特征写入 DFlash 专属 SWA 缓存，块并行 draft + Markov 低秩偏置 + `ConfidenceHead` + 主模型多 token 验证与 KV/State 回滚。

### 推理引擎运行时
- **混合分页 KV/State 缓存池 (`KVCachePool`)**：Paged CA/ICA Block Pool + Per-Seq SWA Ring Cache + C2 State Ring Cache + `BlockAllocator`。
- **Continuous Batching + Chunked Prefill 调度器 (`Scheduler`)**。
- **采样与投机验证 (`sampler.py`)**：Greedy / Temperature / Top-K / Top-P / 确定性随机种子，以及严格等价的贪婪/随机拒绝采样验证。

## 快速开始

### 1. 安装依赖（推荐 `uv`）

```bash
# 使用 uv（推荐）
uv sync --extra dev
```

<details>
<summary>或使用标准 venv + pip</summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

</details>

### 2. 运行示例与测试

```bash
# 运行离线推理示例（对比自回归 vs DFlash 投机解码 + Continuous Batching）
uv run python examples/offline_inference.py --device cpu
uv run python examples/offline_inference.py --device mps   # Apple Silicon GPU

# 运行延迟与吞吐基准测试
uv run python examples/benchmark.py --device cpu
uv run python examples/benchmark.py --device mps

# 运行完整测试套件（含 Prefill / Chunked Prefill / Decode 数值严格等价、DFlash 贪婪等价测试）
uv run pytest -v
```

## 项目结构

```text
mini-deepinfer/
├── configs/
│   └── mini_v41.json             # 精简版 DeepSeek-V4.1 配置（约 3M 参数，可单机秒级验证）
├── examples/
│   ├── offline_inference.py      # 自回归 vs DFlash 投机解码 + Continuous Batching 示例
│   └── benchmark.py              # 延迟与吞吐基准测试
├── mini_deepinfer/
│   ├── config.py                 # V41Config 解析与 SharedLayerTopology 校验
│   ├── tokenizer.py              # 零外部依赖 UTF-8 ByteTokenizer
│   ├── layers/                   # mHC、MLA/SWA/CA、C1/C2 压缩、Sparse MQA Indexer、Engram、MoE
│   ├── model/                    # DeepSeek-V4.1 主模型与 DFlash/DSpark 投机解码模块
│   └── engine/                   # 混合分页 KV/State 缓存池、Continuous Batching 调度器、采样与验证
└── tests/                        # 数值等价性与各组件单元测试
```

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
