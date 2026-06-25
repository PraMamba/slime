# 核心工具库

> 源码位置：`slime/utils/`
> 文件数：34 个 | 总行数：~7,700 行
> 最后更新：2026-06-13

## 1. 模块职责概述

核心工具库提供 slime 框架全局共享的基础设施：参数解析系统、RL 算法数学实现、核心数据类型、HTTP 通信、分布式工具、日志/指标、内存管理、性能分析等。

在整体流水线中，本模块处于最底层——被所有其他模块依赖，自身不依赖 slime 的任何其他子模块（除了 `utils/arguments.py` 依赖 `backends/sglang_utils/arguments.py` 和 `utils/eval_config.py`）。

上游生产者：无（基础层）。
下游消费者：`backends/megatron_utils/`、`backends/sglang_utils/`、`ray/`、`rollout/`、`agent/` 全部直接依赖本模块。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `arguments.py` | 1931 | 全局 CLI 参数定义、三阶段解析、交叉验证 |
| `ppo_utils.py` | 681 | RL 核心数学：KL 散度、策略损失、GAE、GRPO/REINFORCE++/GSPO |
| `trace_utils.py` | 612 | 基于 span 的生成链路追踪、事件记录 |
| `reloadable_process_group.py` | 322 | 可重建的 torch.distributed 进程组（colocate offload 场景） |
| `http_utils.py` | 301 | 端口分配、HTTP 客户端（async post/get）、sglang_router 启动 |
| `data.py` | 296 | Dataset 类、JSONL 读取、chat template 应用、prompt 过滤 |
| `mask_utils.py` | 272 | 多轮对话 loss mask 生成器 |
| `seqlen_balancing.py` | 238 | Karmarkar-Karp / 贪心分区算法、first-fit bin packing |
| `wandb_utils.py` | 232 | W&B 初始化、config 构建、多角色日志 |
| `types.py` | 218 | Sample dataclass（核心数据载体）、ParamInfo、RolloutBatch |
| `eval_config.py` | 214 | EvalDatasetConfig 构建、per-dataset 参数覆盖 |
| `dp_schedule.py` | 191 | DP 训练调度：按 rollout_id 分步、per-DP-rank 分片 |
| `health_monitor.py` | 177 | SGLang 引擎健康检测（/health_generate 轮询） |
| `processing_utils.py` | 162 | Tokenizer/Processor 加载、多模态输入编码 |
| `distributed_utils.py` | 154 | GLOO 进程组初始化、分布式 masked whitening |
| `misc.py` | 148 | SingletonMeta、load_function()、group_by、chunk_named_params |
| `profile_utils.py` | 147 | TrainProfiler、torch/memray 内存分析器 |
| `metric_utils.py` | 123 | pass@k 计算、统计汇总、压缩比/重复检测 |
| `tensor_backper.py` | 115 | CPU 权重快照管理（actor/ref/teacher 切换） |
| `timer.py` | 103 | 装饰器计时器、inverse_timer、with_defer |
| `routing_replay.py` | 92 | MoE 路由重放记录与回放 |
| `flops_utils.py` | 127 | Transformer FLOPs 计算（embedding/QKV/attention/MLP/LM head） |
| `tensorboard_utils.py` | 61 | TensorBoard 适配器 |
| `logging_utils.py` | 55 | 日志配置、W&B/TB 统一 log() 接口 |
| `megatron_bridge_utils.py` | 54 | Megatron Bridge HF config 补丁 |
| `train_metric_utils.py` | 54 | 训练步骤性能日志 |
| `memory_utils.py` | 50 | GPU 显存清理、可用显存查询 |
| `async_utils.py` | 36 | 同步→异步桥接（AsyncLoopThread + run()） |
| `rocm_checkpoint_writer.py` | 27 | ROCm 平台的异步 checkpoint 写入器 |
| `train_dump_utils.py` | 22 | 训练数据调试保存 |
| `__init__.py` | 1 | 包初始化 |
| `external_utils/command_utils.py` | 262 | 外部命令执行、checkpoint 转换、HF 下载 |
| `external_utils/typer_utils.py` | 71 | dataclass 到 Typer CLI 的转换 |
| `external_utils/__init__.py` | 0 | 空 |

## 3. 核心数据结构与接口

### Sample (`types.py`)

- **类型**：dataclass
- **字段数**：22 个顶层字段 + 2 个嵌套 dataclass
- **关键字段**：
  - `tokens`: `list[int]` — 完整 token 序列（prompt + response）
  - `response_length`: `int` — 生成的 response 长度
  - `reward`: `float | dict[str, Any] | None` — 奖励值或多维奖励字典
  - `loss_mask`: `list[int] | None` — per-token 训练 mask
  - `rollout_id`: `int | None` — 所属 rollout 执行 ID
  - `rollout_log_probs`: `list[float] | None` — 推理引擎返回的 log 概率
  - `status`: `Sample.Status` — PENDING / COMPLETED / TRUNCATED / ABORTED / FAILED
  - `metadata`: `dict` — 用户自定义元数据
- **关键方法**：
  - `to_dict()` → `dict` — 序列化，用于跨 Ray Actor 传输
  - `from_dict(data)` → `Sample` — 反序列化
  - `get_reward_value(args)` → `float` — 按 `reward_key` 提取标量奖励
  - `update_from_meta_info(args, meta_info)` — 从 SGLang 返回的元信息更新状态

### Sample.SpecInfo（嵌套 dataclass）

- **字段数**：4 个
- **用途**：投机解码指标（accept rate / accept length）

### Sample.PrefixCacheInfo（嵌套 dataclass）

- **字段数**：2 个
- **用途**：前缀缓存命中统计

### EvalDatasetConfig (`eval_config.py`)

- **类型**：dataclass
- **关键字段**：
  - `name`: `str` — 数据集名称
  - `path`: `str` — 数据文件路径
  - `input_key` / `label_key`: `str` — JSON 字段映射
  - `temperature` / `top_p` / `top_k` / `max_response_len`: 采样参数覆盖
  - `rm_type` / `custom_generate_function_path`: per-dataset 自定义行为

### RolloutBatch (`types.py`)

- **类型**：类型别名 `dict[str, list[torch.Tensor] | list[int] | list[float] | list[str]]`
- **用途**：rollout 到训练的数据传输格式

### SingletonMeta (`misc.py`)

- **类型**：metaclass
- **用途**：进程级单例（如 `GenerateState`）

### ReloadableProcessGroup (`reloadable_process_group.py`)

- **类型**：class
- **用途**：monkey-patch `torch.distributed` 使 NCCL 进程组能在 colocate offload 后重建
- **关键方法**：
  - `monkey_patch_torch_dist()` — 替换 torch.distributed 函数
  - `destroy_process_groups()` — 销毁所有可重建组
  - `reload_process_groups()` — 重建所有已销毁的组

### RolloutHealthMonitor (`health_monitor.py`)

- **类型**：class
- **用途**：后台线程轮询 SGLang 引擎 `/health_generate`，超时则标记引擎为 None（触发恢复）

## 4. 算法与逻辑详解

### 参数解析流程

1. **入口** (`arguments.py:1489`): `parse_args()` 调用 `configure_logger()`
2. **Phase 1 — 预解析** (`arguments.py:1473`): `_pre_parse_mode()` 提取 `--train-backend`、`--debug-rollout-only`、`--debug-train-only`、`--load-debug-rollout-data`
3. **Phase 2 — SGLang 参数** (`arguments.py:1501`): 当不跳过 SGLang 时调用 `sglang_parse_args()`
4. **Phase 3 — Megatron + slime** (`arguments.py:1510`): `megatron_parse_args()` + `add_slime_arguments()` 注册约 160 个参数
5. **合并** (`arguments.py:1516`): 将 pre/sglang namespace 合并到 args
6. **验证** (`arguments.py:1524`): `slime_validate_args()` 做 30+ 项交叉验证

### PPO 策略损失计算

1. **入口** (`ppo_utils.py:124`): `compute_policy_loss(ppo_kl, advantages, eps_clip, eps_clip_high)`
2. **importance ratio** (`ppo_utils.py:132`): `ratio = exp(-ppo_kl)` 即 `π_new / π_old`
3. **双边 clip** (`ppo_utils.py:134`): `clamp(ratio, 1-ε, 1+ε_high) * advantages`
4. **Dual-clip PPO** (`ppo_utils.py:138`): 当 `eps_clip_c` 设置时，对负优势额外 clip 下界

### GAE（Generalized Advantage Estimation）

- **经典 GAE** (`ppo_utils.py:482`): `vanilla_gae()` — O(T) 反向扫描
- **分块 GAE** (`ppo_utils.py:506`): `chunked_gae()` — FlashLinearAttention 风格的并行前缀扫描，chunk 内 O(C²) 矩阵乘，chunk 间 O(T/C) 递推

### 关键常量与阈值

| 常量名 | 值 | 位置 | 用途 |
|--------|---|------|------|
| `eps_clip` 默认值 | `0.2` | `arguments.py:829` | PPO clip 范围 |
| `kl_coef` 默认值 | `0.0` | `arguments.py:840` | KL 惩罚系数 |
| `gamma` 默认值 | `1.0` | `arguments.py:931` | GAE 折扣因子 |
| `lambd` 默认值 | `1.0` | `arguments.py:932` | GAE λ |
| `chunk_size` 默认值 | `128` | `ppo_utils.py:512` | chunked_gae 分块大小 |
| `rollout_temperature` 默认 | `1.0` | `arguments.py:308` | 推理温度 |
| `update_weight_buffer_size` | `512 * 1024²` (512MB) | `arguments.py:482` | 权重同步分块大小 |
| `opsm_delta` 默认值 | `1e-4` | `arguments.py:1033` | OPSM 阈值 |

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  外部配置         │────▶│  arguments.py    │────▶│  所有模块         │
│                  │     │                  │     │                  │
│ CLI args + YAML  │     │ parse_args()     │     │ args namespace   │
│ --sglang-config  │     │ slime_validate   │     │ 全局配置载体      │
└──────────────────┘     └──────────────────┘     └──────────────────┘

┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  rollout 输出     │────▶│  ppo_utils.py    │────▶│  loss.py         │
│                  │     │                  │     │                  │
│ log_probs, rewards│    │ KL / advantages  │     │ 策略梯度损失      │
│ values           │     │ GAE / returns    │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

### 输入契约

- `arguments.py`: 需要 `--rollout-batch-size`（必填）、`--hf-checkpoint`（推理需要）
- `ppo_utils.py`: log_probs 和 ref_log_probs 必须是相同长度的 1D tensor
- `types.py Sample`: `from_dict()` 期望 `status` 为字符串枚举值

### 输出保证

- `parse_args()` 返回的 args 中 `offload_train` / `offload_rollout` 始终为 bool（不再是 None）
- `compute_policy_loss()` 返回 `(pg_losses, clipfrac)` 均为同形状 tensor
- `Sample.to_dict()` 输出可被 `torch.save()` 序列化

## 6. 关键设计决策与不变量

1. **`load_function()` 使用 importlib 动态导入** — 支持 `"module.path:func"` 和 `"module.path.func"` 两种格式。不使用 entry_points 或注册表，因为用户自定义函数不需要安装为 Python 包。

2. **`async_utils.run()` 桥接同步与异步** — 使用后台守护线程持有事件循环。选择单线程而非 `asyncio.run()` 是因为后者不允许在已有事件循环的上下文中嵌套调用。

3. **`reloadable_process_group` monkey-patch torch.distributed** — 替换 `new_group`、`destroy_process_group` 等 6 个函数。这是因为 Megatron 在多处缓存进程组引用，offload 后需要原地替换而不是让所有调用方感知重建。

4. **Sample 使用 dataclass 而非 Pydantic** — 与 Megatron 保持一致（无 Pydantic 依赖）。`from_dict()` 通过 `setattr` 处理未知字段，保持向后兼容。

### 不变量

- `args.offload` 在验证后被删除，由 `offload_train` 和 `offload_rollout` 替代
- `args.use_critic == (args.advantage_estimator == "ppo")`
- `over_sampling_batch_size >= rollout_batch_size`
- `kl_coef` 和 `kl_loss_coef` 不能同时非零

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | `arguments.py` 1,931 行单文件，参数分组通过嵌套闭包实现 | `arguments.py:36-1458` | 新增参数需找到正确的闭包位置 |
| 2 | `from __future__ import annotations` 使用不一致 | 多个文件 | 需按文件既有风格处理 |
| 3 | `strict=False` 在 `zip()` 中使用是既有约定但不鼓励新代码使用 | 多个文件 | 可能静默忽略长度不匹配 |

## 8. 相关测试覆盖

### 直接测试

| 测试文件 | 测试焦点 |
|---------|---------|
| `tests/utils/` 目录 | 工具函数单元测试 |
| `tests/plugin_contracts/` | 插件接口契约测试（含 Sample 序列化） |

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| `tests/test_qwen2.5_0.5B_short.py` 等 E2E 测试 | 通过完整训练流程间接测试参数解析、PPO 数学、数据类型 |
