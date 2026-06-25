# Rollout 生成

> 源码位置：`slime/rollout/`
> 文件数：21 个 | 总行数：~3,000 行
> 最后更新：2026-06-13

## 1. 模块职责概述

Rollout 生成模块实现了 RL 训练循环的推理阶段：从数据源获取 prompt、调用 SGLang 推理引擎生成 response、应用奖励模型计算奖励值、执行动态采样过滤。同时提供多种内置奖励函数（数学、代码、GPQA、IFBench）和动态过滤器。

在整体流水线中，本模块是 rollout 阶段的执行者——由 `RolloutManager.generate()` 调用，产出的 `list[Sample]` 经过后处理后交由训练阶段消费。

上游：`RolloutManager` 调用 `generate_rollout()` 函数（通过 `load_function(args.rollout_function_path)` 动态加载）。
下游：生成的 Sample 列表经 `RolloutManager._convert_samples_to_train_data()` 转换为训练数据字典。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| **顶层** | | |
| `__init__.py` | 0 | 空 |
| `base_types.py` | 26 | RolloutFnTrainOutput / RolloutFnEvalOutput 返回类型 |
| `data_source.py` | 229 | DataSource / RolloutDataSourceWithBuffer 数据管理 |
| `sglang_rollout.py` | 631 | 标准 SGLang rollout 实现（生成+RM+过滤循环） |
| `sglang_streaming_rollout.py` | 170 | 流式 rollout 变体 |
| `fully_async_rollout.py` | 256 | 全异步 rollout（后台 worker 持续生成） |
| `sft_rollout.py` | 68 | SFT rollout（无推理，直接使用 prompt+label） |
| `on_policy_distillation.py` | 67 | On-policy distillation 奖励函数和后处理 |
| `forge_load.py` | 114 | 从 debug dump 文件加载 rollout 数据 |
| `sleep_rollout.py` | 12 | 测试用空 rollout（仅 sleep） |
| `_fanout_test_helpers.py` | 115 | Fan-out 测试辅助函数 |
| **rm_hub/** | | |
| `__init__.py` | 105 | 奖励模型分发：remote_rm / async_rm / batched_async_rm |
| `math_utils.py` | 493 | 数学答案验证（SymPy 解析、LaTeX、boxed 提取） |
| `math_dapo_utils.py` | 292 | DAPO 风格数学验证（strict box / Minerva 模式） |
| `deepscaler.py` | 42 | DeepScaler 规则奖励函数 |
| `gpqa.py` | 129 | GPQA 选择题奖励（字母提取+归一化匹配） |
| `ifbench.py` | 170 | IFBench 指令遵循评估 |
| `f1.py` | 47 | F1 分数计算 |
| **filter_hub/** | | |
| `__init__.py` | 0 | 空 |
| `base_types.py` | 37 | DynamicFilterOutput / MetricGatherer / call_dynamic_filter |
| `dynamic_sampling_filters.py` | 15 | 内置过滤器：check_reward_nonzero_std |

## 3. 核心数据结构与接口

### RolloutFnTrainOutput (`base_types.py`)

- **类型**：dataclass
- **关键字段**：
  - `samples`: `list[list[Sample]]` — 生成的样本（prompt × n_samples_per_prompt）
  - `metrics`: `dict[str, Any] | None` — 可选的额外指标

### RolloutFnEvalOutput (`base_types.py`)

- **类型**：dataclass
- **关键字段**：
  - `data`: `dict[str, dict[str, list[Any]]]` — 按数据集名分组的评估结果

### GenerateState (`sglang_rollout.py`)

- **类型**：class（SingletonMeta 单例）
- **关键字段**：
  - `tokenizer` / `processor` — 共享的 tokenizer 和 processor 实例
  - `semaphore`: `asyncio.Semaphore` — 并发控制（`server_concurrency × num_engines`）
  - `sampling_params`: `dict` — 默认采样参数
  - `pendings`: `set[asyncio.Task]` — 正在执行的异步任务集合
  - `aborted`: `bool` — 终止标记
  - `remaining_batch_size`: `int` — 剩余需要的样本数
- **关键方法**：
  - `dp_rank_context()` — 上下文管理器，负载均衡选择 DP rank
  - `submit_generate_tasks(samples)` — 提交一批生成任务
  - `reset()` — 重置状态

### DataSource / RolloutDataSourceWithBuffer (`data_source.py`)

- **类型**：class
- **职责**：管理 prompt 数据的获取、缓冲、save/load
- **关键方法**：
  - `get_samples(batch_size)` → `list[list[Sample]]` — 获取一批按 group 组织的 Sample
  - `add_samples(samples)` — 将 partial rollout 的样本回收到 buffer
  - `save(rollout_id)` / `load(rollout_id)` — 数据源状态持久化

### DynamicFilterOutput (`filter_hub/base_types.py`)

- **类型**：dataclass
- **关键字段**：
  - `keep`: `bool` — 是否保留该 group
  - `reason`: `str | None` — 过滤原因

## 4. 算法与逻辑详解

### 标准 Rollout 主流程 (`sglang_rollout.py:609`)

1. **入口** (`sglang_rollout.py:609`): `generate_rollout()` 同步包装器，区分 train 和 eval 模式
2. **异步核心** (`sglang_rollout.py:396`): `generate_rollout_async()` 执行以下循环：
   - 从 `data_source.get_samples()` 获取 prompt
   - 通过 `GenerateState.submit_generate_tasks()` 提交异步生成
   - `asyncio.wait(FIRST_COMPLETED)` 收集完成的 group
   - 对每个 group 调用 `call_dynamic_filter()` 判断是否保留
   - 累积到 `target_data_size` 后结束
3. **终止处理** (`sglang_rollout.py:352`): `abort()` 取消所有 pending 请求，收集 partial samples
4. **样本过滤** (`sglang_rollout.py:478`): 可选的 `rollout_sample_filter_path` 后处理

### 单样本生成流程 (`sglang_rollout.py:152`)

1. **prompt 编码** (`sglang_rollout.py:42`): `_prepare_prompt_ids()` — 处理多模态输入、复用已有 token
2. **HTTP 请求** (`sglang_rollout.py:201`): `post(url, payload)` 发送到 SGLang router `/generate`
3. **结果更新** (`sglang_rollout.py:211`): 将生成的 token、log_prob、response 追加到 Sample
4. **状态更新** (`sglang_rollout.py:234`): `sample.update_from_meta_info()` 从 SGLang meta 提取 finish_reason

### 奖励模型分发 (`rm_hub/__init__.py`)

1. **async_rm()** (`rm_hub/__init__.py`): 主分发入口
   - `args.rm_type == "remote_rm"` → `remote_rm()` HTTP 调用外部 RM 服务
   - `args.rm_type == "deepscaler"` → `get_deepscaler_rule_based_reward()`
   - `args.rm_type == "gpqa"` → `compute_gpqa_reward()`
   - `args.rm_type == "ifbench"` → `compute_ifbench_reward()`
   - `args.custom_rm_path` → `load_function()` 加载自定义 RM
2. **batched_async_rm()** (`rm_hub/__init__.py`): 批量 RM，支持 `group_rm` 模式

### 数学答案验证 (`math_utils.py`)

核心函数 `grade_answer_sympy()` 执行多层次匹配：
1. 字符串归一化（去括号、统一分隔符）
2. SymPy 符号解析比较
3. LaTeX 解析回退
4. 浮点数值比较

### 关键常量与阈值

| 常量名 | 值 | 位置 | 用途 |
|--------|---|------|------|
| `rollout_function_path` 默认 | `"slime.rollout.sglang_rollout.generate_rollout"` | `arguments.py:296` | 默认 rollout 函数 |
| `data_source_path` 默认 | `"slime.rollout.data_source.RolloutDataSourceWithBuffer"` | `arguments.py:588` | 默认数据源类 |
| `BAD_SUBSTRINGS` | 7 个模式 | `math_utils.py` | 数学验证黑名单子串 |
| `DEFAULT_VALID_LETTERS` | `"ABCDEFGHIJ"` | `gpqa.py` | GPQA 有效选项字母 |

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  DataSource      │────▶│  sglang_rollout  │────▶│  RolloutManager  │
│                  │     │                  │     │                  │
│ prompt + label   │     │ generate →       │     │ list[Sample]     │
│ (JSONL 数据)     │     │ rm_hub 打分 →    │     │ + metrics        │
│                  │     │ filter_hub 过滤  │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  SGLang Router   │
                    │                  │
                    │  HTTP /generate  │
                    │  返回 tokens +   │
                    │  log_probs       │
                    └──────────────────┘
```

### 输入契约

- `data_source.get_samples()` 返回 `list[list[Sample]]`（prompt × n_samples_per_prompt）
- 每个 Sample 的 `prompt` 字段非空
- `args.rollout_max_response_len` 必须 ≥ 0

### 输出保证

- 返回的 `RolloutFnTrainOutput.samples` 长度等于 `rollout_batch_size`
- 每个 Sample 的 `status` 为 COMPLETED / TRUNCATED（不含 PENDING / ABORTED）
- 每个 Sample 的 `reward` 非 None（除非 `group_rm` 模式）

## 6. 关键设计决策与不变量

1. **asyncio 并发模型** — 使用 `asyncio.Semaphore` 控制对 SGLang 的并发请求数，而非线程池。因为 HTTP I/O 密集型任务适合协程，且避免 GIL 争用。

2. **GenerateState 单例** — 使用 `SingletonMeta` 确保 tokenizer/processor 只加载一次，跨 rollout 复用。`reset()` 只清理 per-rollout 状态，不重建 tokenizer。

3. **dynamic_filter 在 group 级别操作** — 过滤器判断整个 group（同一 prompt 的 N 个 response）而非单个 sample。典型过滤器如 `check_reward_nonzero_std`：当 N 个 response 的奖励方差为 0 时丢弃（DAPO 策略）。

4. **partial rollout 回收机制** — 当 `--partial-rollout` 开启时，被 abort 的样本会带着已生成的部分 response 回收到 buffer，下次 rollout 继续生成。通过 `loss_mask` 区分 on-policy 和 off-policy token。

5. **eval rollout 按 dataset 并行** — `eval_rollout()` 为每个 eval dataset 创建独立的 asyncio 协程并行执行，而非串行。

### 不变量

- `generate_rollout()` 返回的 data 按 `sample.index` 排序
- abort 后 `state.pendings` 为空集
- `GenerateState.remaining_batch_size` 在 rollout 结束时恢复为 0

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | `EVAL_PROMPT_DATASET` 全局字典缓存无 LRU 淘汰 | `sglang_rollout.py:490` | 长期运行时内存增长 |
| 2 | `grade_answer_sympy` 使用 `sympy.simplify` 可能在复杂表达式上超时 | `math_utils.py` | 奖励计算延迟 |

## 8. 相关测试覆盖

### 直接测试

| 测试文件 | 测试焦点 |
|---------|---------|
| `tests/plugin_contracts/` | rollout 函数签名契约、Sample 序列化 |

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| E2E GPU 测试 | 完整 rollout → train 流程 |
| `tests/utils/` | 数学验证函数的单元测试 |
