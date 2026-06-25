# slime 核心包 — 源码架构分析

> 最后更新：2026-06-13
> 一句话定位：分布式 RL 后训练框架，通过 Ray 调度将 Megatron-LM 训练与 SGLang 推理解耦，实现 LLM 规模化强化学习

## 1. 系统概述

slime 是一个分布式强化学习（RL）后训练框架，专为大语言模型设计。其核心职责是将推理生成（rollout）与梯度训练（train）两个计算密集阶段解耦并高效调度，使得 GRPO、PPO、REINFORCE++ 等策略优化算法能在数百 GPU 的集群上稳定运行。

框架采用三层架构：Ray 作为分布式编排层，负责 GPU 资源分配、Actor 生命周期管理和跨节点通信；Megatron-LM 作为训练后端，提供 TP/PP/DP/CP/EP 五维并行和高效的梯度累积流水线；SGLang 作为推理后端，以独立进程运行高吞吐 serving 引擎，通过 sglang_router 做负载均衡。三者通过权重同步管道（NCCL broadcast 或 delta disk sync）闭环连接——训练完成后将 Megatron 格式权重转换为 HuggingFace 格式并广播至 SGLang 引擎，实现 on-policy 训练。

| 指标 | 数值 |
|------|------|
| 生产文件数 | 116 个（115 .py + 1 .cu） |
| 生产代码行数 | 23,616 行 |
| 测试文件数 | 60 个 |
| 测试代码行数 | 9,632 行 |
| 支持的 RL 算法 | 5（GRPO / GSPO / PPO / REINFORCE++ / REINFORCE++ Baseline） |
| 支持的模型架构 | 12+（GLM4/GLM4MoE/GLM5/GPT-OSS/Qwen2/Qwen3/Qwen3MoE/Qwen3.5/Qwen3-Next/Qwen3-VL/LLaMA/DeepSeekV3/MIMO） |
| CLI 参数数量 | 约 160 个（通过 argparse 注册） |
| 自定义钩子路径 | 18 个 `--custom-*-path` 参数 |

## 2. 总体流程图

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                              slime 训练循环主流程                                        │
│                                                                                         │
│  ┌──────────────┐      ┌───────────────┐      ┌──────────────┐      ┌──────────────┐   │
│  │  ① 数据准备   │─────▶│  ② Rollout    │─────▶│  ③ 样本处理   │─────▶│  ④ 训练步骤  │   │
│  │              │      │   生成         │      │   与分发      │      │              │   │
│  │ DataSource   │      │ SGLang 推理    │      │ 奖励计算      │      │ Megatron     │   │
│  │ 提取 prompt  │      │ + RM 打分     │      │ 优势估计      │      │ 前向+反向    │   │
│  │              │      │              │      │ DP 数据分片   │      │ 梯度更新     │   │
│  └──────────────┘      └───────────────┘      └──────────────┘      └──────────────┘   │
│         │                                                                    │          │
│         │                    ┌──────────────┐                                │          │
│         │                    │  ⑤ 权重同步   │◀───────────────────────────────┘          │
│         │                    │              │                                           │
│         │                    │ Megatron→HF  │                                           │
│         │                    │ NCCL/Disk    │                                           │
│         │                    │ 广播至SGLang  │                                           │
│         │                    └──────┬───────┘                                           │
│         │                           │                                                   │
│         │◀──────────────────────────┘                                                   │
│         │                                                                               │
│         ├──── ⑥ 评估（可选，eval_interval 触发）                                         │
│         ├──── ⑦ 检查点保存（可选，save_interval 触发）                                    │
│         └──── 循环 → 回到 ①                                                             │
│                                                                                         │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 子模块导航表

| # | 模块 | 文档链接 | 源码位置 | 行数 | 一句话概述 |
|---|------|---------|---------|------|----------|
| 1 | 核心工具库 | [01-core-utilities.md](01-core-utilities.md) | `slime/utils/` | ~7,700 | 参数解析、PPO 数学、类型定义、HTTP/分布式通信、追踪、日志 |
| 2 | Agent 框架 | [02-agent-framework.md](02-agent-framework.md) | `slime/agent/` | 605 | 模型输出解析、沙箱执行、多轮轨迹管理 |
| 3 | SGLang 推理后端 | [03-sglang-inference-backend.md](03-sglang-inference-backend.md) | `slime/backends/sglang_utils/` | 1,055 | SGLang 引擎生命周期管理、参数解析、多模型配置 |
| 4 | 权重格式转换 | [04-weight-conversion.md](04-weight-conversion.md) | `megatron_to_hf/` + `kernels/` | ~2,700 | Megatron→HF 权重转换器、FP8/INT4 量化内核、后处理 |
| 5 | Megatron 训练核心 | [05-megatron-training-core.md](05-megatron-training-core.md) | `megatron_utils/` 核心文件 | ~4,700 | 损失函数、训练循环、模型初始化、CP 支持、数据迭代 |
| 6 | 权重同步管道 | [06-weight-synchronization.md](06-weight-synchronization.md) | `update_weight/` | ~2,100 | NCCL/Disk/Tensor 三种传输模式的权重同步 |
| 7 | Rollout 生成 | [07-rollout-generation.md](07-rollout-generation.md) | `slime/rollout/` | ~3,000 | SGLang 推理调用、奖励模型集成、动态采样过滤 |
| 8 | Ray 编排层 | [08-ray-orchestration.md](08-ray-orchestration.md) | `slime/ray/` | 1,916 | RolloutManager、GPU 放置组、训练-推理协调 |

## 4. 组件依赖拓扑

```
placement_group.py（入口：create_placement_groups / create_training_models / create_rollout_manager）
├── RayTrainGroup (actor_group.py)
│   └── MegatronTrainRayActor (backends/megatron_utils/actor.py)
│       ├── initialize_model_and_optimizer (model.py)
│       │   ├── get_model_provider_func (model_provider.py)
│       │   └── load_checkpoint (checkpoint.py)
│       ├── loss.py（policy_loss_function / value_loss_function / sft_loss_function）
│       │   └── ppo_utils.py（compute_policy_loss / compute_approx_kl / GAE）
│       ├── data.py（DataIterator / get_batch）
│       │   └── cp_utils.py（Context Parallel 序列分片）
│       ├── UpdateWeightFromDistributed / Delta / Tensor (update_weight/)
│       │   ├── megatron_to_hf/（12 个模型转换器）
│       │   │   └── processors/（FP8/INT4 量化后处理）
│       │   └── hf_weight_iterator_direct / bridge
│       └── TensorBackuper（actor/ref/teacher 权重切换）
│
└── RolloutManager (ray/rollout.py)
    ├── RolloutServer → ServerGroup → SGLangEngine (sglang_engine.py)
    │   └── sglang_config.py（SglangConfig / ModelConfig / ServerGroupConfig）
    ├── DataSource → RolloutDataSourceWithBuffer (rollout/data_source.py)
    ├── generate_rollout (rollout/sglang_rollout.py)
    │   ├── GenerateState（全局生成状态、信号量、DP 平衡）
    │   ├── generate → SGLang HTTP /generate
    │   └── async_rm → rm_hub/（deepscaler / math_utils / gpqa / f1 / ifbench）
    ├── _convert_samples_to_train_data（Sample → 训练 dict）
    └── build_dp_schedule (utils/dp_schedule.py)
```

## 5. 关键架构决策

1. **训练与推理进程完全隔离** — SGLang 作为独立 HTTP 服务运行，不共享 GPU 显存管理。这允许训练使用 Megatron 的张量/流水线并行，推理使用 SGLang 自身的 TP/DP，两者并行策略独立演进。colocate 模式下通过 `torch_memory_saver` 交替休眠/唤醒实现 GPU 复用。

2. **基于 argparse.Namespace 的全局配置** — 约 160 个 CLI 参数通过 `get_slime_extra_args_provider()` 分类注册，在 `slime_validate_args()` 中做交叉验证。选择 argparse 而非 OmegaConf/Hydra 是因为需要与 Megatron 的参数系统无缝合并（Megatron 自身使用 argparse）。

3. **load_function() 作为统一扩展机制** — 所有 18 个 `--custom-*-path` 参数通过 `slime.utils.misc.load_function("module.path.func")` 动态加载用户代码。这避免了为每种自定义行为设计独立的插件注册表。

4. **Sample dataclass 作为全链路数据载体** — `slime.utils.types.Sample` 从数据加载到 rollout 到训练全程携带 prompt/response/reward/loss_mask/metadata，通过 `to_dict()/from_dict()` 序列化穿越 Ray Actor 边界。

5. **损失函数中的零值保护** — `loss.py` 中 `loss + 0 * logits.sum()` 看似多余，实际是防止当 allgather-CP 下某些 rank 无有效 token 时，autograd 不遍历注意力路径的 backward，导致 CP gather 的 reduce-scatter 死锁。

6. **三阶段参数解析** — `parse_args()` 分三阶段：(1) `_pre_parse_mode()` 提取控制流参数（`--train-backend`, `--debug-*`），(2) SGLang 参数独立解析（`sglang_parse_args()`），(3) Megatron + slime 主参数合并。这是因为三套参数各有 `parse_known_args` 的特殊需求。

7. **权重同步的 delta 模式** — `UpdateWeightFromDistributedDelta` 维护 CPU pinned 快照，每次同步只传输字节级变化。在大 MoE 模型（如 355B）上，密度通常 < 5%，可节约 95% 以上的同步带宽。三种位置编码（indices/deltas/deltas_zstd）平衡计算与带宽。

8. **RolloutManager 作为单点协调器** — 一个 Ray remote actor 持有所有 SGLang 引擎引用、数据源和路由器。设计上是单点（非分布式），因为协调逻辑（数据分片、奖励后处理、DP schedule 计算）天然是中心化的。

9. **colocate 模式的 offload/onload 协议** — 训练和推理共享 GPU 时，严格按 "train offload → rollout onload → generate → rollout offload → train onload" 顺序执行。`ReloadableProcessGroup` monkey-patch `torch.distributed` 使 NCCL 进程组能在 offload 后重建。

10. **per-rollout-mean 损失归约** — `loss_function()` 中 `rollout_mask_sums` 携带每个 rollout 的总 loss mask 和，使得当同一 rollout 的样本分散在不同 micro-batch 时，各 micro-batch 的部分贡献加总后仍得到正确的 per-rollout token 加权均值。

## 6. 分层隔离模型

| 数据阶段 | CPU / Ray 层 | GPU 训练层 | GPU 推理层 |
|---------|-------------|-----------|-----------|
| Prompt 数据 | DataSource 管理、JSON 读取 | — | — |
| Sample 对象 | 跨 Actor 传输（Ray put/get） | — | SGLang HTTP payload |
| Rollout 批次 | RolloutManager 分片为 per-DP dict | `_get_rollout_data()` 转 GPU tensor | — |
| 训练 logits | — | Megatron forward，`[1, T, V]` | — |
| 权重 | TensorBackuper CPU 快照 | Megatron 分布式参数 | SGLang 模型权重 |
| 权重同步 | Ray ObjectRef 传递引擎句柄 | NCCL broadcast / disk 写入 | HTTP update_weights RPC |

## 7. 已知架构注意事项

| # | 问题描述 | 位置 | 严重性 | 影响 |
|---|---------|------|--------|------|
| 1 | RolloutManager 是单 Ray Actor，高并发下可能成为瓶颈 | `ray/rollout.py:361` | 中 | 协调延迟随 engine 数增长 |
| 2 | `arguments.py` 已达 1,931 行，参数分组通过嵌套闭包实现，新增参数时需找到正确的闭包 | `utils/arguments.py` | 低 | 维护成本 |
| 3 | `strict=False` 在多处 `zip()` 中使用，静默忽略长度不匹配 | 多个文件 | 低 | 潜在的数据对齐问题 |
| 4 | delta 权重同步的首次调用（`_seed_snapshot`）在大模型上需约 50 秒阻塞 | `update_weight_from_distributed_delta.py:617` | 低 | 首次同步延迟 |
| 5 | colocate 模式下 offload/onload 顺序错误会导致 CUDA OOM 或 NCCL hang | `actor.py:177-206` | 高 | 需严格遵循协议 |
