# Megatron 训练核心

> 源码位置：`slime/backends/megatron_utils/`（核心文件，不含 update_weight/ 和 megatron_to_hf/）
> 文件数：12 个 | 总行数：~4,700 行
> 最后更新：2026-06-13

## 1. 模块职责概述

Megatron 训练核心是 slime 的训练后端实现，封装了基于 Megatron-LM 的完整训练流程：模型初始化、流水线并行前向/反向、损失计算（策略/值函数/SFT）、优势估计、Context Parallel 支持、数据迭代、检查点管理、以及训练 Ray Actor 的生命周期管理。

在整体流水线中，本模块是训练阶段的核心引擎——接收来自 RolloutManager 的 rollout 数据，经过 log-prob 计算、优势估计、梯度更新后输出更新的模型权重。

上游：`ray/actor_group.py` 的 `RayTrainGroup` 管理 `MegatronTrainRayActor` 实例。
下游：训练完成后通过 `update_weight/` 将权重同步至 SGLang 引擎。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `actor.py` | 683 | MegatronTrainRayActor：训练 Actor 完整生命周期 |
| `loss.py` | 1239 | 损失函数：策略/值/SFT 损失、log-prob 提取、优势计算 |
| `model.py` | 960 | 训练循环：forward_only / train_one_step / train、模型初始化 |
| `data.py` | 549 | DataIterator、批次构建、rollout 数据日志 |
| `cp_utils.py` | 371 | Context Parallel 工具：序列分片、指标归约、all-gather |
| `model_provider.py` | 283 | 模型提供函数：参数冻结、critic 输出层、自定义模型 |
| `arguments.py` | 194 | Megatron 特有参数验证、默认值设置 |
| `checkpoint.py` | 157 | 检查点加载/保存封装 |
| `initialize.py` | 113 | Megatron 初始化：随机种子、分布式环境 |
| `ci_utils.py` | 84 | CI 测试辅助：MTP 梯度检查、损失验证 |
| `__init__.py` | 44 | rotary embedding 补丁 |
| `misc_utils.py` | 5 | 参数名前缀去除 |

## 3. 核心数据结构与接口

### MegatronTrainRayActor (`actor.py`)

- **类型**：class（继承 TrainRayActor）
- **关键字段**：
  - `model`: `list[DDP]` — Megatron DDP 包装的模型块
  - `optimizer`: `MegatronOptimizer` — 优化器
  - `opt_param_scheduler`: `OptimizerParamScheduler` — 学习率调度器
  - `weights_backuper`: `TensorBackuper` — CPU 权重快照管理
  - `weight_updater`: `UpdateWeightFrom*` — 权重同步实现
  - `_active_model_tag`: `str` — 当前加载的模型标签（"actor"/"ref"/"teacher"/"old_actor"）
- **关键方法**：
  - `init(args, role, with_ref, with_opd_teacher)` → `int` — 完整初始化，返回 start_rollout_id
  - `train(rollout_id, rollout_data_ref, external_data)` — 单次训练入口
  - `train_actor(rollout_id, rollout_data)` — actor 训练：ref forward → log_prob → advantages → train
  - `train_critic(rollout_id, rollout_data)` — critic 训练：values → advantages → value_loss train
  - `update_weights()` — 权重同步到 SGLang 引擎
  - `sleep()` / `wake_up()` — colocate 模式的 offload/onload
  - `save_model(rollout_id)` — 保存 Megatron + 可选 HF 检查点

### DataIterator (`data.py`)

- **类型**：class
- **职责**：将 rollout 数据组织为 micro-batch 迭代器
- **关键方法**：
  - `get_next(keys)` → `dict` — 获取下一个 micro-batch
  - `reset()` — 重置迭代位置

### loss_function (`loss.py`)

- **类型**：函数
- **签名**：`loss_function(args, batch, num_microbatches, step_global_batch_size, logits)` → `(loss, normalizer, log_dict)`
- **分发逻辑**：
  - `"policy_loss"` → `policy_loss_function()` — PPO/GRPO/GSPO/REINFORCE++ 策略梯度
  - `"value_loss"` → `value_loss_function()` — PPO 值函数 clipped 损失
  - `"sft_loss"` → `sft_loss_function()` — 监督微调 NLL 损失
  - `"custom_loss"` → `load_function(custom_loss_function_path)` — 用户自定义

### get_sum_of_sample_mean (`cp_utils.py`)

- **类型**：函数
- **职责**：构建 per-token 损失归约器，处理 CP 分片和 per-rollout 归一化
- **关键细节**：使用 `rollout_mask_sums`（每个 rollout 的总 mask 和）作为分母，使得跨 micro-batch 的部分贡献正确聚合

## 4. 算法与逻辑详解

### Actor 训练主流程 (`actor.py:440`)

1. **数据预处理** (`actor.py:397`): `_get_rollout_data()` 将 Ray Box 解包为 GPU tensor
2. **ref 模型 forward** (`actor.py:451`): 切换到 ref 权重 → `compute_log_prob()` → 切回 actor
3. **teacher 模型 forward** (`actor.py:463`): 若 OPD 开启，切换到 teacher → forward → 切回
4. **actor log_prob** (`actor.py:490`): 计算当前策略的 log_prob（可复用避免重复计算）
5. **优势估计** (`actor.py:519`): `compute_advantages_and_returns()` 计算 KL → advantages → returns
6. **训练步骤** (`actor.py:533`): `train()` 执行 Megatron 流水线并行 forward+backward
7. **权重备份** (`actor.py:552`): `weights_backuper.backup("actor")` 保存最新权重到 CPU
8. **ref 更新** (`actor.py:556`): 按 `ref_update_interval` 可选更新 ref 模型

### 策略损失计算 (`loss.py:797`)

1. **当前 log_prob** (`loss.py:834`): `get_log_probs_and_entropy()` 从 logits 计算 log_prob 和 entropy
2. **OPSM mask** (`loss.py:871`): Off-Policy Sequence Masking，基于序列级 KL 和优势符号
3. **GSPO KL** (`loss.py:881`): 序列级 KL 散度（需 CP all-gather 完整序列）
4. **策略梯度** (`loss.py:895`): `compute_policy_loss()` — ratio clip + advantages
5. **TIS 校正** (`loss.py:901`): Truncated Importance Sampling，对 off-policy 样本加权
6. **entropy 正则** (`loss.py:967`): `loss = pg_loss - entropy_coef * entropy_loss`
7. **KL 损失** (`loss.py:969`): 可选的 KL 散度损失项
8. **零值保护** (`loss.py:987`): `loss + 0 * logits.sum()` 防止 NCCL 死锁

### Context Parallel log_prob 提取

三种 CP 模式的 log_prob 提取：
1. **CP=1** (`loss.py:362`): 简单的偏移量切片
2. **zigzag CP** (`loss.py:306`): 每个样本在两个 chunk 中有交错的 token，需分别提取再拼接
3. **allgather CP** (`loss.py:338`): 每个 rank 持有全局序列的连续块，按 `[chunk_start, chunk_end)` 范围切片

### 关键常量与阈值

| 常量名 | 值 | 位置 | 用途 |
|--------|---|------|------|
| `train_memory_margin_bytes` 默认 | `1024³` (1GB) | `arguments.py:132` | offload 模式 GPU 显存预留 |
| `qkv_format` 默认 | `"thd"` | `arguments.py:110` | 变长序列拼接格式 |
| `data_pad_size_multiplier` 默认 | `128` | `arguments.py:1354` | 序列 padding 对齐倍数 |
| `recompute_loss_function` | `False` | `arguments.py:216` | 是否用 gradient checkpoint 包装 loss |

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  RolloutManager  │────▶│  actor.py        │────▶│  update_weight/  │
│                  │     │                  │     │                  │
│ rollout_data_ref │     │ _get_rollout_data│     │ 更新后的权重      │
│ (Ray Box)        │     │ → log_prob       │     │ CPU 快照          │
│                  │     │ → advantages     │     │                  │
│                  │     │ → train          │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

### 输入契约

- `rollout_data_ref` 是 `Box(ray.put(rollout_data))` 包装的字典
- 必须包含 `tokens`、`response_lengths`、`loss_masks`、`rewards` 等字段
- `tokens` 的每个元素是包含 prompt+response 的完整 token 列表

### 输出保证

- 训练后 `weights_backuper` 中的 "actor" 标签持有最新权重
- `train_one_step()` 在 `is_pipeline_last_stage()` 的 rank 上返回非空 `loss_reduced`

## 6. 关键设计决策与不变量

1. **TensorBackuper 实现多模型权重切换** — actor/ref/teacher/old_actor 共享同一组 GPU 参数，通过 CPU 快照切换。比维护多个 GPU 副本节省显存，代价是切换时需要 CPU→GPU 拷贝。

2. **`can_reuse_log_probs_in_loss` 优化** — 当满足特定条件（单步、策略损失、无 KL、无 rollout logprobs）时，跳过独立的 log_prob forward，在 loss 计算中复用 logits。节省一次完整 forward pass。

3. **per-step `global_batch_size` 而非全局常量** — `train_one_step()` 接收 `step_global_batch_size` 参数，因为动态采样/过滤可能导致每步的 rollout 数不同。LR scheduler 的 increment 也使用此值。

4. **`0 * logits.sum()` 零值保护** — 在 loss.py 和 value_loss_function 中多处出现。当 CP 下某些 rank 的 `log_probs.numel() == 0` 时，确保 autograd 图仍然遍历 logits 的 backward 路径，防止 CP all-reduce 死锁。

5. **forward pre-hook 延迟启用** — 使用 `overlap_param_gather` 时，第一个训练步禁用 forward pre-hook 以避免 checkpoint 加载错误传播到 all-gather。第一步成功后才启用。

### 不变量

- `model[0].role` 始终为 "actor" 或 "critic"
- offload 模式下 `sleep()` 前必须 `destroy_process_groups()`，`wake_up()` 后必须 `reload_process_groups()`
- `loss_function()` 返回的 `values[0]` 是 reporting denominator（per-token-loss 时为 num_tokens，否则为 0）

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | `actor.py:683` 行，承载了数据预处理、多模型切换、训练、权重更新等多个职责 | `actor.py` | 函数分解可改进 |
| 2 | zigzag CP 的 log_prob 提取逻辑复杂（源码注释 "super ugly"） | `loss.py:120` | 可读性差 |
| 3 | `reset_optimizer_states` 使用 `print` 而非 `logger` | `model.py:686` | 不符合日志规范 |
| 4 | `get_batch()` 中 bshd 模式的 max_seq_len padding 是 micro-batch 级，非全局最优 | `actor.py:249` | 可能浪费少量显存 |

## 8. 相关测试覆盖

### 直接测试

| 测试文件 | 测试焦点 |
|---------|---------|
| `tests/plugin_contracts/` | 模型提供函数、loss 函数接口契约 |

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| `tests/test_qwen2.5_0.5B_short.py` 等 E2E 测试 | 完整训练循环验证 loss 计算、权重更新、检查点保存 |
