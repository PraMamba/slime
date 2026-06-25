# Slime 训练精度对齐体系源码与 Commit History 深度分析

## 0. Executive Summary

**项目名称**: slime (distributed RL post-training framework for LLMs)

**总体判断**: **较完整** — 在 RL 训练框架中属于精度对齐意识较强的项目，已建立了从 loss scaling 数学推导到 CI 自动化验证的工程闭环，但仍有若干关键能力缺失。

**最强能力**: **Context Parallelism (CP) 下的 loss/gradient 数值不变性验证体系**。slime 拥有业界少见的、从数学推导到 CPU 单元测试到 GPU E2E 测试的完整 CP invariance 验证链，覆盖了 loss prescaling → Megatron scaling → backward → DDP grad averaging 的全链路。

**最大短板**: **缺乏系统性的 tensor dump / activation compare / operator-level 对齐工具**。没有 golden loss baseline JSON、没有逐层 activation dump hook、没有跨框架对齐工具。precision debugging 主要依赖 grad_norm 对比和 E2E 训练结果，缺乏中间层可观测性。

**最值得借鉴的源码模块**:
- `tests/test_loss_cp_invariance.py` + `tests/_cp_dist_helpers.py` — CP invariance 数学验证框架
- `tests/test_qwen3_0.6B_parallel_check.py` — 多并行策略 grad_norm 交叉验证矩阵
- `slime/backends/megatron_utils/cp_utils.py` — 带详细数学注释的 loss scaling 实现
- `slime/utils/metric_checker.py` — 可编程 CI 精度阈值检查器

**最值得研究的 commits / PR**:
- `f9f00b2c` — Fix per token loss scale and add e2e CI (#990)
- `478b8070` — Fix SP/CP gradient inflation in FLA layers (#1748)
- `4090839d` — Fix PP deadlock in distributed_masked_whiten (#393)
- `d58effa2` — Allow checking accuracy correctness programmatically (#453)
- `a863b2c5` — Support checking SGLang weight update correctness (#927)

**是否适合作为训练精度对齐基础设施参考**: **是，但需补充**。slime 在 RL 训练场景下的 loss scaling 数学正确性验证和多并行策略交叉验证方面是优秀参考。但在 tensor dump、activation 对齐、golden baseline、跨框架对齐等通用精度对齐基础设施方面需要从其他项目（如 Megatron-LM 自身的测试体系、NVIDIA TransformerEngine 的数值测试）补充。

---

## 1. 项目训练流程与精度相关架构总览

### 1.1 训练主入口

slime 的训练入口有两个：
- **同步训练**: `train.py` → `train(args)` 函数
- **异步训练**: `train_async.py` → `train(args)` 函数

两者都通过 Ray 编排：
1. `slime/ray/placement_group.py` 创建 placement group，初始化 `RolloutManager` 和 `RayTrainGroup`
2. 训练循环：rollout 生成 → 训练 step → 权重同步 → 下一轮

### 1.2 训练 step 内部流程

核心在 `slime/backends/megatron_utils/model.py` 的 `train_one_step()` 函数（约 line 400-650）：

```
forward_backward_func()  →  Megatron pipeline schedule
  ↓
loss_function() [loss.py]  →  计算 policy/value/SFT loss
  ↓
prescaling  →  loss *= num_microbatches / step_gbs * dp_cp_world_size
  ↓
Megatron scaling  →  /= num_tokens, /= num_microbatches
  ↓
backward()  →  梯度计算
  ↓
DDP grad sync  →  all-reduce average across dp_cp_group
  ↓
grad_norm check  →  NaN/Inf 检测
  ↓
optimizer.step()  →  参数更新
  ↓
weight sync  →  Megatron → HF → SGLang (NCCL broadcast)
```

### 1.3 配置系统

`slime/utils/arguments.py`（约 1700+ 行）是中央配置枢纽，精度相关参数包括：

| 参数 | 作用 | 文件位置 |
|------|------|---------|
| `--seed` | 全局随机种子 | Megatron 内置参数 |
| `--deterministic-mode` | 启用完全确定性 | `arguments.py` → `initialize.py:88-93` |
| `--attention-dropout 0.0` | 关闭 attention dropout | Megatron 内置参数 |
| `--hidden-dropout 0.0` | 关闭 hidden dropout | Megatron 内置参数 |
| `--accumulate-allreduce-grads-in-fp32` | FP32 梯度累积 | Megatron 内置参数 |
| `--attention-softmax-in-fp32` | FP32 softmax | Megatron 内置参数 |
| `--calculate-per-token-loss` | per-token loss 模式 | `arguments.py:809` |
| `--ci-test` | 启用 CI 检查 | `arguments.py:1418` |
| `--ci-save-grad-norm` / `--ci-load-grad-norm` | 梯度范数保存/对比 | `arguments.py`（由 `f9f00b2c` 引入） |
| `--ci-metric-checker-key` / `--ci-metric-checker-threshold` | 可编程指标阈值检查 | `arguments.py`（由 `d58effa2` 引入） |
| `--check-weight-update-equal` | 权重同步正确性检查 | `arguments.py`（由 `a863b2c5` 引入） |
| `--save-debug-rollout-data` / `--load-debug-rollout-data` | 调试用 rollout 数据保存/加载 | `arguments.py:1179-1205` |
| `--rollout-seed` | rollout 采样种子 | `arguments.py:383` |
| `--sglang-enable-deterministic-inference` | SGLang 确定性推理 | `sglang_rollout.py:109` |

### 1.4 随机性控制

`slime/backends/megatron_utils/initialize.py`:
- **line 14-30**: `_set_random_seed()` 设置 `random.seed()`, `np.random.seed()`, `torch.manual_seed()`, `tensor_parallel.model_parallel_cuda_manual_seed()`
- **line 23**: PP 不同 stage 使用不同 seed（`seed + 100 * pp_rank`）
- **line 26**: 可选的 DP random init（`seed + 10 * dp_rank`）
- **line 88-93**: `deterministic_mode` 启用 `torch.backends.cudnn.deterministic = True`, `torch.use_deterministic_algorithms(True, warn_only=False)`

Rollout 侧：
- `slime/rollout/sglang_rollout.py:109`: `sglang_enable_deterministic_inference` flag
- 同文件 line 45: `group_sampling_seeds` 为每个 sample 分配确定性种子（`rollout_seed + i`）

### 1.5 Mixed Precision 架构

slime 主要依赖 Megatron-LM 的 mixed precision 基础设施：
- BF16 是默认训练精度
- `--accumulate-allreduce-grads-in-fp32` 控制 grad 累积精度
- `--attention-softmax-in-fp32` 控制 attention 计算精度
- FP8 训练通过 `slime/backends/megatron_utils/kernels/` 下的自定义 CUDA kernel 支持
- FP8 推理通过 SGLang 配置（`--use-fp8-rollout`）

### 1.6 Zero-Loss Safeguard（NCCL 死锁防护）

`slime/backends/megatron_utils/loss.py` 中三处关键的 `loss += 0 * logits.sum()`（line 987, 1127, 1206）：

```python
# line 1200-1206:
# With allgather-CP, some CP ranks may have no loss-contributing tokens.
# Without this, gradient doesn't flow through their attention path, so
# the CP gather's backward (reduce-scatter) is not called, deadlocking
# other CP ranks.
if args.allgather_cp and mpu.get_context_parallel_world_size() > 1:
    loss = loss + 0 * logits.sum()
```

这是一个精度对齐中经典的"正确性 vs 通信一致性"权衡：添加零贡献项确保所有 rank 参与相同的 backward collective，防止 NCCL 死锁。

---

## 2. 精度对齐能力矩阵

| 能力项 | 是否具备 | 源码证据 | Commit/PR 证据 | 成熟度 | 备注 |
|--------|----------|----------|---------------|--------|------|
| 配置一致性扫描 | 间接存在 | `arguments.py` 的 `slime_validate_args()` | — | 1 | 有参数校验但不是精度配置专项扫描 |
| 随机种子/RNG 控制 | **明确存在** | `initialize.py:14-30`, `sglang_rollout.py:45` | `5a95c6b6` (#361) | 3 | 覆盖 Python/NumPy/PyTorch/CUDA，含 PP stage 和 DP rank 差异化 |
| 数据加载顺序确定性 | **明确存在** | `--save-debug-rollout-data` / `--load-debug-rollout-data` | `f9f00b2c` (#990) | 3 | 可保存/加载 rollout 数据确保训练数据完全一致 |
| 初始权重一致性 | **明确存在** | `--check-weight-update-equal` | `a863b2c5` (#927) | 2 | 可在训练前后对比 SGLang 权重与训练权重是否一致 |
| 单步 forward loss 对齐 | **明确存在** | `test_loss_cp_invariance.py` | `7405851f` (#1933) | 3 | CPU 单元测试 + GPU E2E 测试覆盖全 CP/DP 组合 |
| activation dump/compare | **未发现** | — | — | 0 | 没有 activation dump hook 或逐层比较工具 |
| gradient dump/compare | **明确存在** | `--ci-save-grad-norm` / `--ci-load-grad-norm` | `f9f00b2c` (#990) | 2 | 仅支持 grad_norm 级别对比，不支持逐参数/逐层梯度 dump |
| optimizer state 对齐 | 间接存在 | `test_qwen3_4B_ckpt.py`（save/load round-trip） | checkpoint CI | 2 | 通过 checkpoint save+load round-trip 间接验证 |
| scheduler/lr curve 对齐 | 间接存在 | Megatron 内置 scheduler | — | 1 | 依赖 Megatron scheduler，无独立验证 |
| loss curve golden regression | **未发现** | — | — | 0 | 无 golden loss JSON、无 baseline 数值回归 |
| mixed precision 对齐 | 间接存在 | Megatron flags + FP8 kernel | `92db5d68` (#708) | 1 | FP16/BF16 选择通过 Megatron flag；FP8 有自定义 kernel 但无对齐测试 |
| FP16/BF16/FP8 数值稳定性 | **明确存在** | `compute_approx_kl()` 的 `.float()` 转换和 clamp | `bbc9df9c`, `dd6888d5` | 2 | KL 计算强制 float32，low_var_kl 有 clamp；动态 sampling 使用 float64 |
| TF32 控制 | **未发现** | — | — | 0 | 无 `torch.backends.cuda.matmul.allow_tf32` 控制 |
| NaN/Inf/overflow 检测 | **明确存在** | `model.py:562-573` | `8533c23f` (#1762) | 3 | grad_norm 的 NaN/Inf 检测 + found_inf 处理 + 无效 step 跳过 |
| checkpoint resume 一致性 | **明确存在** | `test_qwen3_4B_ckpt.py` (5 种配置) | CI `run-ci-ckpt` label | 3 | CPU/GPU optimizer save+load 交叉测试 + async save |
| data parallel correctness | **明确存在** | `test_metric_report_dist.py` (dp=1,2,4) | `7405851f` | 3 | 多进程 gloo 测试 DP invariance |
| tensor parallel correctness | **明确存在** | `test_qwen3_0.6B_parallel_check.py` (tp=1,2,4,8) | `f9f00b2c` | 3 | E2E GPU 测试 TP grad_norm 不变性 |
| pipeline parallel correctness | **明确存在** | `test_qwen3_0.6B_parallel_check.py` (pp=1,2,4) | `f9f00b2c`, `4090839d` | 2 | E2E 测试 + 历史 PP deadlock 修复 |
| sequence parallel correctness | **明确存在** | `test_qwen3_0.6B_parallel_check.py` (with `--sequence-parallel`) | `478b8070` | 2 | SP/CP gradient inflation 修复 |
| expert parallel / MoE correctness | 间接存在 | MoE 相关测试在 `test_qwen3_30B_A3B.py` | — | 1 | E2E 训练功能测试，非专项精度对齐 |
| collective communication correctness | **明确存在** | `_AllGatherForDuplicatedComputation` | `478b8070` (#1748) | 2 | 自定义 all-gather backward 防止 gradient inflation |
| CI 精度回归测试 | **明确存在** | `e2e-test-precision` + `cpu-unittest` CI jobs | `.github/workflows/pr-test.yml.j2` | 3 | precision label 触发 GPU 测试 + CPU 单元测试自动运行 |
| 自动化二分定位能力 | **未发现** | — | — | 0 | 无 git bisect automation、无自动精度回归定位 |
| 跨硬件/跨后端对齐能力 | 间接存在 | FSDP + Megatron 双后端 | `9c909a44` (#1373) | 1 | 有 FSDP/Megatron 统一重构但无跨后端数值对齐测试 |

---

## 3. 源码证据地图

### 3.1 Loss Scaling 数学正确性体系（核心）

**文件**: `slime/backends/megatron_utils/loss.py`

loss_function() (line 1143-1239) 是精度对齐的核心枢纽：

```python
# line 1209-1217: loss prescaling
if not args.calculate_per_token_loss:
    loss = (
        loss
        * num_microbatches
        / step_global_batch_size
        * mpu.get_data_parallel_world_size(with_context_parallel=True)
    )
else:
    loss = loss * mpu.get_context_parallel_world_size()
```

这段 prescaling 的数学正确性在 `test_loss_cp_invariance.py` 中有严格的数学推导和验证（详见 3.2）。

**文件**: `slime/backends/megatron_utils/cp_utils.py`

`get_sum_of_sample_mean()` (line 53-136): 核心的 per-rollout mean reducer，处理 CP 分片后的 loss mask 切分和 per-sample/per-rollout 聚合。

`reduce_train_step_metrics()` (line 139-180): 跨 DP*CP group 的 all-reduce + CP factor 校正。详细注释说明了为什么 per-token-loss 路径需要 `cp_factor = cp_size` 而 per-rollout-mean 路径 `cp_factor = 1`。

### 3.2 CP Invariance 验证框架（最具借鉴价值）

**文件**: `tests/test_loss_cp_invariance.py`

这是 slime 最有价值的精度对齐资产。它证明了一个数学命题：

> 对于相同的 training samples，无论 (dp, cp) 如何分解，DDP all-reduce-average 之后的 gradient norm 必须相同。

测试方法：
1. 构建一个 `nn.Linear(1, 1)` 的微型模型，权重固定为 1.0
2. 使用共享的四 rollout 数据集（`FOUR_ROLLOUT_X_VALUES`）
3. 对 6 种 (dp, cp) 组合 `[(1,1), (2,1), (1,2), (2,2), (1,4), (4,1)]` 用 `mp.spawn` 启动多进程
4. 每个进程执行完整的 forward → prescaling → Megatron scaling → backward → all-reduce-average
5. 验证最终 grad 值与手推期望值 `1249.875` 的相对误差 < 1e-4

**关键设计**: 测试注释中详细标注了每一步与 Megatron 源码的映射关系（line 23-52），包括具体的源文件路径和行号，使得测试可以随 Megatron 版本更新。

**文件**: `tests/_cp_dist_helpers.py`

共享测试基础设施：
- Megatron stub (line 56-65): 在无 Megatron 的 CPU CI 环境下 stub `megatron.core.mpu`
- 四 rollout fixture (line 159-167): 精心构造的测试数据，per-rollout-mean 和 per-token-loss 路径恰好给出相同期望值 `1249.875`
- CP chunking helper (line 116-137): 使用生产代码的 `get_logits_and_tokens_offset_with_cp` 保证测试切分与生产一致

### 3.3 多并行策略 Grad Norm 交叉验证矩阵

**文件**: `tests/test_qwen3_0.6B_parallel_check.py`

这是 GPU E2E 精度验证的旗舰测试。它的核心思想是：

1. **基线运行**: 先用固定配置运行训练，保存 rollout 数据和 grad_norm
2. **交叉验证**: 加载相同 rollout 数据，用不同 (num_gpus, tp, pp, cp) 组合重新训练
3. **grad_norm 对比**: 每种配置的 grad_norm 必须与基线匹配（`rel_tol=0.01, abs_tol=0.1`）

覆盖矩阵（line 105-132）：
- `num_gpus` ∈ {8, 4, 2}
- `tp_size` ∈ {1, 2, 4, 8}
- `pp_size` ∈ {1, 2, 4}
- `cp_size` ∈ {1, 2, 4, 8}
- 两种 loss 模式：per-rollout-mean 和 per-token-loss (`--calculate-per-token-loss`)

关键精度控制参数（line 69-79）：
```
--attention-dropout 0.0
--hidden-dropout 0.0
--accumulate-allreduce-grads-in-fp32
--attention-softmax-in-fp32
```

### 3.4 MetricChecker 可编程精度检查器

**文件**: `slime/utils/metric_checker.py`（由 commit `d58effa2` 引入）

```python
class MetricChecker:
    def on_eval(self, metrics: Dict[str, float]):
        actual_value = metrics.get(self.args.ci_metric_checker_key)
        if actual_value >= self.args.ci_metric_checker_threshold:
            self._exists_check_success = True

    def dispose(self):
        assert self._exists_check_success, "..."
```

允许 CI 测试在 eval 时检查特定 metric 是否达到阈值。例如可以要求训练后 accuracy 必须 >= 某个值。

### 3.5 Weight Update Correctness 检查

**文件**: `slime/backends/sglang_utils/sglang_engine.py:369`
**文件**: `slime/ray/rollout.py:575`

通过 `--check-weight-update-equal` flag：
1. 训练前 `snapshot` SGLang 权重
2. `reset_tensors` 清除 SGLang 权重
3. 执行权重同步
4. `compare` 验证同步后的权重与 snapshot 一致

### 3.6 NaN/Inf 检测与 Invalid Step 处理

**文件**: `slime/backends/megatron_utils/model.py:562-584`

```python
grad_norm = float("nan")  # 初始化为 NaN (8533c23f 修复)
if not getattr(args, "check_for_nan_in_loss_and_grad", True):
    found_inf_flag = optimizer.prepare_grads()
    if found_inf_flag:
        valid_step = False
    else:
        grad_norm = optimizer.get_grad_norm()
        valid_step = not (math.isnan(grad_norm) or math.isinf(grad_norm))
```

### 3.7 数值稳定性技术

**文件**: `slime/utils/ppo_utils.py`

- `compute_approx_kl()` (line 12-51): 强制 `.float()` 转换防止半精度溢出；`low_var_kl` 模式使用 `torch.clamp(kl, min=-10, max=10)` 防止数值不稳定
- GAE 计算: `chunked_gae` vs `vanilla_gae` 在 `test_chunked_gae.py` 中有 `atol=1e-5` 精度对比

**文件**: `slime/rollout/filter_hub/dynamic_sampling_filters.py`（commit `dd6888d5`）

修复了 float32 精度不够的问题，改用 float64 + `> 1e-6` 阈值替代 `> 0.0` 判断。

---

## 4. Commit / PR / Issue 历史演进时间线

### 时间线 1: FP8 Scale 错误修复

| 项目 | 内容 |
|------|------|
| **时间** | 2025-07-28 |
| **commit** | `bbc9df9c` |
| **涉及文件** | `slime/backends/megatron_utils/megatron_to_hf/__init__.py` |
| **问题背景** | FP8 量化时 scale 计算使用了 `FP8_MIN` 而非 `FP8_MAX` |
| **修改内容** | `scale = block_max / FP8_MIN` → `scale = block_max / FP8_MAX` |
| **新增测试** | 无 |
| **影响范围** | FP8 权重转换精度 |
| **启发** | 量化 scale 计算是精度问题高发区，应有独立的 round-trip 精度测试 |

### 时间线 2: Deterministic Rollout 支持

| 项目 | 内容 |
|------|------|
| **时间** | 2025-09-22 |
| **commit** | `5a95c6b6` (#361) |
| **涉及文件** | `slime/rollout/sglang_rollout.py` |
| **问题背景** | rollout 采样随机性导致无法复现训练结果 |
| **修改内容** | 为每个 sample 分配确定性 `sampling_seed = rollout_seed + i` |
| **新增测试** | 无专项测试，但为后续 `--save/load-debug-rollout-data` 奠定基础 |
| **影响范围** | rollout 可复现性 |
| **启发** | 分布式训练中数据生成侧的确定性常被忽视，但对 debug 至关重要 |

### 时间线 3: PP Deadlock 修复（distributed_masked_whiten）

| 项目 | 内容 |
|------|------|
| **时间** | 2025-09-28 |
| **commit** | `4090839d` (#393) |
| **涉及文件** | `slime/backends/megatron_utils/loss.py`, `slime/utils/distributed_utils.py` |
| **问题背景** | `distributed_masked_whiten` 使用默认 world group 做 all_reduce，在 PP > 1 时跨 stage 通信导致死锁 |
| **修改内容** | 添加 `process_group` 参数，传入 `mpu.get_data_parallel_group()` |
| **新增测试** | 无专项测试 |
| **影响范围** | Pipeline Parallel 下的 advantage normalization |
| **启发** | 分布式 all_reduce 必须指定正确的 process group，这是最常见的精度/正确性 bug 来源之一 |

### 时间线 4: 可编程 Accuracy 检查器

| 项目 | 内容 |
|------|------|
| **时间** | 2025-10-10 |
| **commit** | `d58effa2` (#453) |
| **涉及文件** | `slime/utils/metric_checker.py`（新增）, `slime/ray/rollout.py`, `slime/utils/arguments.py`, `train.py`, `train_async.py` |
| **问题背景** | 需要在 CI 中自动验证训练后 accuracy 是否达标 |
| **修改内容** | 新增 `MetricChecker` 类 + `--ci-metric-checker-key`/`--ci-metric-checker-threshold` 参数 |
| **新增测试** | 本身就是测试基础设施 |
| **影响范围** | CI 精度验证能力 |
| **启发** | 可编程阈值检查器是构建精度回归体系的基础组件 |

### 时间线 5: SGLang 权重更新正确性验证

| 项目 | 内容 |
|------|------|
| **时间** | 2025-11-26 |
| **commit** | `a863b2c5` (#927) |
| **涉及文件** | `slime/backends/sglang_utils/sglang_engine.py`, `slime/ray/rollout.py`, `train.py`, `train_async.py` |
| **问题背景** | 权重从 Megatron → HF → SGLang 的同步链路可能引入精度损失 |
| **修改内容** | 新增 `check_weights(action)` API，支持 snapshot/reset/compare 三步验证 |
| **新增测试** | 通过 `--check-weight-update-equal` flag 在 E2E 测试中使用 |
| **影响范围** | 训练-推理权重同步正确性 |
| **启发** | 权重同步是 RL 训练特有的精度风险点，"从训练到推理"的权重一致性需要专项验证 |

### 时间线 6: Per-Token Loss Scale 修复 + E2E Precision CI

| 项目 | 内容 |
|------|------|
| **时间** | 2025-12-02 |
| **commit** | `f9f00b2c` (#990) |
| **涉及文件** | `slime/backends/megatron_utils/loss.py`, `model.py`, `arguments.py`, `.github/workflows/`, `tests/test_qwen3_4B_cp_loss_check.py`（新增） |
| **问题背景** | per-token loss 模式下 CP > 1 时 loss scaling 缺少 `* cp_size` |
| **修改内容** | 添加 `loss = loss * mpu.get_context_parallel_world_size()` + grad_norm save/load 对比机制 + CP loss check E2E 测试 + `e2e-test-precision` CI job |
| **新增测试** | `test_qwen3_4B_cp_loss_check.py` — 不同 (num_gpus, cp_size) 交叉 grad_norm 验证 |
| **影响范围** | CP 下的 loss 正确性 |
| **启发** | **最佳实践案例**：bug → fix → 新增 E2E test → CI job 固化，形成完整闭环 |

### 时间线 7: Weight Version Update CI 测试

| 项目 | 内容 |
|------|------|
| **时间** | 2025-12-16 |
| **commit** | `e0e840d0` (#1120) |
| **涉及文件** | `slime/backends/fsdp_utils/actor.py`, `megatron_utils/actor.py` |
| **问题背景** | 权重版本更新后需要验证正确性 |
| **修改内容** | 在 FSDP 和 Megatron actor 中添加权重版本检查 |
| **新增测试** | 间接通过 E2E 测试验证 |
| **启发** | 权重版本管理是长期训练中防止权重混乱的重要机制 |

### 时间线 8: SP/CP Gradient Inflation 修复

| 项目 | 内容 |
|------|------|
| **时间** | 2026-03-22 |
| **commit** | `478b8070` (#1748) |
| **涉及文件** | `slime_plugins/models/hf_attention.py`, `slime_plugins/models/qwen3_5.py`, `qwen3_next.py` |
| **问题背景** | FLA (linear attention) 层在 SP/CP > 1 时 gradient 被 world_size 倍 inflate |
| **修改内容** | 1) 在 SP gather 中设置 `tensor_parallel_output_grad=False`；2) 自定义 `_AllGatherForDuplicatedComputation` backward 返回 local slice 而非 reduce-scatter |
| **新增测试** | 无专项回归测试 |
| **影响范围** | 使用 HuggingFace attention 的模型在 SP/CP 下的训练正确性 |
| **启发** | **经典精度 bug**：all-gather 的 backward 默认行为（reduce-scatter）在 duplicated computation 场景下会 inflate gradient。自定义 autograd Function 是标准解法 |

### 时间线 9: Numerical Accuracy Fix in Dynamic Sampling Filter

| 项目 | 内容 |
|------|------|
| **时间** | 2026-03-07 |
| **commit** | `dd6888d5` (#1674) |
| **涉及文件** | `slime/rollout/filter_hub/dynamic_sampling_filters.py` |
| **问题背景** | float32 下 `std() > 0.0` 判断对接近零的值不稳定 |
| **修改内容** | `dtype=torch.float` → `dtype=torch.float64` + `> 1e-6` |
| **新增测试** | 无 |
| **启发** | 即使在非 loss 路径上，数值精度问题也会影响训练行为（过滤器误判导致样本被丢弃） |

### 时间线 10: Grad Norm Initialization Fix

| 项目 | 内容 |
|------|------|
| **时间** | 2026-04-07 |
| **commit** | `8533c23f` (#1762) |
| **涉及文件** | `slime/backends/megatron_utils/model.py` |
| **问题背景** | `found_inf` 跳过路径下 `grad_norm` 未初始化，后续代码可能使用未定义值 |
| **修改内容** | 添加 `grad_norm = float("nan")` 初始化 |
| **新增测试** | 无 |
| **启发** | NaN 是比未定义值更安全的默认值——后续检查能捕获它 |

### 时间线 11: CP Invariance CPU 测试框架

| 项目 | 内容 |
|------|------|
| **时间** | 2026-05-25 |
| **commit** | `7405851f` (#1933) |
| **涉及文件** | `tests/test_loss_cp_invariance.py`（新增）, `tests/_cp_dist_helpers.py`（新增）, `tests/test_metric_report_dist.py`（新增）, `tests/test_metric_report.py`（新增） |
| **问题背景** | 之前只有 GPU E2E 测试验证 CP invariance，无法在 CPU CI 上运行 |
| **修改内容** | 全新的 CPU 多进程测试框架，包含 Megatron stub、共享 fixture、数学推导注释 |
| **新增测试** | 4 个测试文件，覆盖 metric report invariance + backward grad invariance |
| **影响范围** | CI 精度验证覆盖率大幅提升（CPU CI 自动运行，无需 GPU） |
| **启发** | **核心设计模式**：用 Megatron stub + mp.spawn + gloo 在 CPU 上模拟多卡训练，验证 scaling math 正确性 |

### 时间线 12: Delta Weight Update E2E Test

| 项目 | 内容 |
|------|------|
| **时间** | 2026-05-30 |
| **commit** | `b4bff4ab` (#1991) |
| **涉及文件** | `tests/test_delta_weight_update.py`（新增） |
| **问题背景** | delta 权重同步（只同步变化部分）需要 E2E 验证 |
| **修改内容** | 新增完整 delta weight update E2E 测试 |
| **新增测试** | `test_delta_weight_update.py` |
| **启发** | 权重同步优化（delta、sparse）引入了新的精度风险，需要专项测试 |

---

## 5. 典型精度问题案例复盘

### Case 1: CP 下 Per-Token Loss Scale 缺失

**现象**: CP > 1 时 per-token-loss 路径的 loss 值偏小，导致梯度不足。

**根因**: `loss_function()` 在 non-per-token-loss 路径有 prescaling 补偿 Megatron 的 scaling，但 per-token-loss 路径漏掉了 `* cp_size`。数学上：Megatron 在 forward_step 中除以 `num_microbatches`，而每个 CP rank 的 num_tokens 已经是全量（不是 chunk），导致 CP size 倍的 under-scaling。

**如何定位**: 对比 CP=1 和 CP>1 的 grad_norm（`--ci-save-grad-norm` / `--ci-load-grad-norm`）。

**如何修复**: `loss.py:1217`: `loss = loss * mpu.get_context_parallel_world_size()`

**是否新增测试**: 是。`test_qwen3_4B_cp_loss_check.py` + `e2e-test-precision` CI job。

**借鉴**: loss scaling 的数学推导要端到端覆盖：slime prescaling × Megatron scaling × DDP averaging = 预期梯度。任何一环变化都需要重新验证。

### Case 2: SP/CP Gradient Inflation in FLA Layers

**现象**: 使用 HuggingFace attention (FLA) 且 SP 或 CP > 1 时，梯度被 world_size 倍放大，训练发散。

**根因**: PyTorch 的 `dist.nn.all_gather` 的 backward 默认执行 reduce-scatter（假设 downstream 计算是 sharded 的）。但 FLA 的 linear attention 是 duplicated computation（每个 rank 用全量数据做相同计算），所以 backward 应该只返回 local slice，而非 reduce-scatter（会把 N 个相同梯度加起来）。

**如何定位**: 对比 SP=1 和 SP>1 的梯度大小。

**如何修复**: 
1. SP: `tensor_parallel.gather_from_sequence_parallel_region(tensor_parallel_output_grad=False)`
2. CP: 自定义 `_AllGatherForDuplicatedComputation` autograd Function，backward 返回 `grads[ctx.rank]`

**是否新增测试**: 否（是本报告识别的缺口之一）。

**借鉴**: all-gather 的 backward 行为取决于 downstream 是 sharded 还是 duplicated。这是并行策略对齐中的经典陷阱。

### Case 3: FP8 Scale 计算使用错误常量

**现象**: FP8 量化后的权重数值异常偏大。

**根因**: `quantize_param()` 中 `scale = block_max / FP8_MIN` 应为 `scale = block_max / FP8_MAX`。FP8_MIN 是一个极小值，除以它导致 scale 极大，量化后的值极小。

**如何定位**: 对比量化前后权重的数值范围。

**如何修复**: `slime/backends/megatron_utils/megatron_to_hf/__init__.py`: `FP8_MIN` → `FP8_MAX`

**是否新增测试**: 否。

**借鉴**: 量化 scale 计算应有 round-trip 测试：quantize → dequantize → allclose(original)。

### Case 4: Pipeline Parallel Deadlock in Advantage Whitening

**现象**: PP > 1 时训练 hang。

**根因**: `distributed_masked_whiten()` 使用默认 `dist.all_reduce()` (world group)，但 PP > 1 时不同 stage 的 rank 不应参与同一个 all_reduce。

**如何定位**: NCCL debug log 显示 rank 在等待不属于它的 all_reduce。

**如何修复**: 添加 `process_group` 参数，传入 `mpu.get_data_parallel_group()`。

**是否新增测试**: 否。

**借鉴**: **永远不要在分布式代码中使用默认 process group**。CLAUDE.md 中的规则"Add a bare `dist.barrier()` without specifying the correct process group" 正是从这类 bug 中总结的。

### Case 5: Dynamic Sampling Filter Numerical Instability

**现象**: 奖励值接近但不完全相同时，filter 的 `std() > 0.0` 判断行为不稳定。

**根因**: float32 精度下，很小的 std 可能因浮点误差变为 exactly 0.0 或 tiny positive value，导致 filter 行为不确定。

**如何定位**: 监控被过滤掉的样本比例异常。

**如何修复**: 改用 float64 + `> 1e-6` 阈值。

**是否新增测试**: 否。

**借鉴**: 比较浮点数是否为零永远不应使用 `== 0.0` 或 `> 0.0`，应使用 epsilon 阈值。

### Case 6: Grad Norm Uninitialized on found_inf Path

**现象**: 在 `found_inf` 跳过路径下，`grad_norm` 变量可能使用未初始化的值，导致后续日志或检查行为未定义。

**根因**: `grad_norm` 在 `found_inf_flag = True` 时未被赋值，但后续代码可能访问它。

**如何定位**: 代码审查。

**如何修复**: `grad_norm = float("nan")` 初始化。

**是否新增测试**: 否。

**借鉴**: 在所有 early-return/skip 路径上，输出变量应有安全的默认值（NaN 比 0.0 更安全，因为 0.0 可能被误认为正常值）。

### Case 7: Qwen3.5 Dense Model Precision Bug in TP > 1

**现象**: Qwen3.5 dense model 在 TP > 1 时从 SGLang 获取的结果精度异常。

**根因**: SGLang 侧的 Qwen3.5 模型支持代码在 TP sharding 时存在精度问题。

**如何定位**: 对比 TP=1 和 TP>1 的 rollout 结果。

**如何修复**: SGLang patch（`docker/patch/latest/sglang.patch`）。

**是否新增测试**: 否（通过 E2E 测试间接覆盖）。

**借鉴**: 训练框架的精度问题可能来自推理引擎侧（SGLang），需要端到端验证。

---

## 6. 三阶段精度对齐流程映射

### 阶段一：训练前准备与基础对齐

| 检查项 | slime 覆盖情况 | 成熟度 |
|--------|---------------|--------|
| 配置一致性 | `slime_validate_args()` 有参数校验，但非精度专项 | 1 |
| 环境一致性 | Docker 容器化 + 固定 image version | 2 |
| seed/RNG | `_set_random_seed()` 覆盖 Python/NumPy/PyTorch/CUDA | 3 |
| 数据顺序 | `--save/load-debug-rollout-data` 可固定数据 | 3 |
| 模型结构 | 依赖 Megatron model provider，无独立结构验证 | 1 |
| 初始化权重 | `--check-weight-update-equal` 可验证同步后一致性 | 2 |
| dropout/正则 | 测试中显式 `--attention-dropout 0.0 --hidden-dropout 0.0` | 2 |
| deterministic flags | `--deterministic-mode` 启用全套确定性控制 | 3 |

**评价**: 阶段一做得**较好**。seed 控制完整，数据确定性有保障，deterministic mode 支持到位。缺少的是配置一致性扫描工具和初始化权重的逐参数对比。

### 阶段二：单卡/单步对齐

| 检查项 | slime 覆盖情况 | 成熟度 |
|--------|---------------|--------|
| forward loss | `test_cp_utils.py` 验证 reducer 输出；`test_metric_report.py` 验证报告公式 | 3 |
| activation | **未发现** | 0 |
| backward gradient | `--ci-save/load-grad-norm` 验证 grad_norm；`test_loss_cp_invariance.py` 验证 backward 数值 | 2 |
| optimizer update | 通过 checkpoint round-trip 间接验证 | 1 |
| scheduler | 无独立验证 | 0 |
| loss scaling | `loss.py:1209-1217` 有明确 prescaling + 数学推导注释 | 3 |
| tensor dump | **未发现** | 0 |
| operator-level compare | **未发现** | 0 |

**评价**: 阶段二在 loss/gradient 层面做得**不错**，但在 activation dump、optimizer state 验证、scheduler 验证方面**基本缺失**。没有逐层/逐算子对齐工具是最大短板。

### 阶段三：多步/分布式/长稳对齐

| 检查项 | slime 覆盖情况 | 成熟度 |
|--------|---------------|--------|
| loss curve | E2E 测试跑少量 step，但无 golden baseline curve | 1 |
| checkpoint resume | `test_qwen3_4B_ckpt.py` (5 种配置) | 3 |
| DP/TP/PP/SP/EP correctness | `test_qwen3_0.6B_parallel_check.py` 多策略交叉验证 | 3 |
| gradient accumulation | 通过 E2E 测试间接覆盖 | 1 |
| communication collectives | `_AllGatherForDuplicatedComputation`, process group 修复 | 2 |
| mixed precision stability | `compute_approx_kl()` float32 强制 + clamp | 2 |
| NaN/Inf monitoring | `model.py:562-573` grad_norm 检测 | 3 |
| CI regression | `e2e-test-precision` + `cpu-unittest` CI jobs | 3 |

**评价**: 阶段三在分布式 correctness 和 CI 方面做得**好**，特别是多并行策略交叉验证矩阵。loss curve golden baseline 和 gradient accumulation 的专项验证**缺失**。

---

## 7. 可复用设计模式

### Pattern 1: CPU 多进程分布式数学验证

**设计目标**: 在无 GPU 的 CI 环境中验证分布式 loss scaling 数学正确性。

**源码位置**: `tests/test_loss_cp_invariance.py` + `tests/_cp_dist_helpers.py`

**工作流程**:
1. 在 `sys.modules` 中注入 Megatron stub
2. 用 `mp.spawn` + gloo backend 启动多进程
3. 每个进程按生产代码的 scaling pipeline 计算 loss/gradient
4. 全部 (dp, cp) 组合的结果必须与手推期望值 allclose

**优点**: 无需 GPU、运行快速（< 10s）、数学推导可追溯、覆盖全 DP*CP 矩阵。

**局限**: 只验证 scaling math，不验证实际 model forward/backward 的数值精度。

**迁移建议**: 适用于任何有 DP/TP/PP/CP 多维并行的训练框架。核心思想：把 scaling 公式从模型计算中分离出来，用简单模型+已知输入验证 scaling 链路。

### Pattern 2: Debug Rollout Data Save/Load

**设计目标**: 固定训练数据输入，使不同并行配置的训练结果可比。

**源码位置**: `slime/utils/arguments.py:1179-1205` (`--save-debug-rollout-data`, `--load-debug-rollout-data`)

**工作流程**:
1. 基线运行：`--save-debug-rollout-data data.pt` 保存 rollout 数据
2. 对比运行：`--load-debug-rollout-data data.pt` 加载相同数据，用不同并行配置训练
3. 比较两次运行的 grad_norm（`--ci-save/load-grad-norm`）

**优点**: 消除了 rollout 随机性，使训练侧的数值差异可以精确归因于并行策略。

**局限**: rollout 数据格式绑定到 slime 的 `Sample` 类型，需要适配。

**迁移建议**: 任何训练框架都应支持固定数据输入模式。可以用更通用的 tensor dict 格式替代。

### Pattern 3: Grad Norm Cross-Validation Matrix

**设计目标**: 用 grad_norm 作为"训练正确性指纹"，验证不同并行策略产生相同的梯度。

**源码位置**: `tests/test_qwen3_0.6B_parallel_check.py`

**工作流程**:
1. 基线：TP=1, PP=1, CP=1, 8 GPUs → 保存 grad_norm
2. 矩阵：遍历 (gpu, tp, pp, cp) 组合 → 加载基线数据 → 比较 grad_norm
3. 容差：`rel_tol=0.01, abs_tol=0.1`

**优点**: 自动发现并行策略引入的数值偏差；用小模型(0.6B)快速验证。

**局限**: 只比较 grad_norm（标量），不能定位到具体哪一层/哪个参数有差异。

**迁移建议**: 构建类似矩阵时，建议同时保存 per-layer grad_norm dict，便于定位。

### Pattern 4: Zero-Loss Safeguard for NCCL Consistency

**设计目标**: 确保所有 rank 的 backward graph 包含相同的 collective operations。

**源码位置**: `slime/backends/megatron_utils/loss.py:985-987, 1200-1206`

**工作流程**: 当某些 rank 因数据分布不均（如 padding）没有 loss 贡献时，`loss += 0 * logits.sum()` 强制 autograd 遍历整个计算图，触发所有 collective backward。

**优点**: 简单有效地防止 NCCL 死锁。

**局限**: 增加微量计算开销；如果 logits 很大可能有 memory peak 影响。

**迁移建议**: 这是通用模式，任何使用 CP/SP 的训练框架都需要。

### Pattern 5: 可编程 CI Metric Threshold Checker

**设计目标**: 允许 CI 测试自定义检查任意 metric 是否达到阈值。

**源码位置**: `slime/utils/metric_checker.py`

**工作流程**: `--ci-metric-checker-key eval/accuracy --ci-metric-checker-threshold 0.3` → 在 eval 时自动检查 accuracy >= 0.3，否则 assertion fail。

**优点**: 泛化能力强，可用于任何 eval metric。

**局限**: 目前只支持 `>=` 阈值，不支持 `<=` 或范围检查。

**迁移建议**: 扩展为支持多种比较运算符和多 metric 组合。

### Pattern 6: Weight Sync Correctness Verification

**设计目标**: 验证 Megatron → HF → SGLang 权重同步链路的数值正确性。

**源码位置**: `slime/backends/sglang_utils/sglang_engine.py:369`, `slime/ray/rollout.py:575`

**工作流程**: snapshot → reset → sync → compare。

**优点**: 端到端验证整条权重同步链路。

**局限**: compare 的实现在 SGLang 侧，slime 代码只暴露 API。

**迁移建议**: 权重同步验证应该返回 per-tensor 的 max diff 和 relative diff，而不只是 pass/fail。

---

## 8. 缺口分析与改造建议

### P0: 必须补齐

#### P0-1: Golden Loss Baseline 机制

**问题**: 无 golden loss JSON / baseline loss curve 回归测试。训练跑完只能看"没有 crash"，不能验证"loss 值和上次一样"。

**为什么重要**: 这是训练精度对齐的核心——检测代码修改是否导致 loss 值偏移。没有 golden baseline，silent regression 无法发现。

**当前部分实现**: `--ci-save-grad-norm` / `--ci-load-grad-norm` 可以对比 grad_norm，但 (a) 只在手动配置的测试中使用，(b) 不保存完整 loss 序列。

**建议设计**: 
```python
# golden_values.json
{
  "test_qwen3_0.6B_parallel_check": {
    "step_0": {"loss": 2.345, "grad_norm": 0.123, "ppo_kl": 0.0},
    "step_1": {"loss": 2.301, "grad_norm": 0.118, "ppo_kl": 0.001}
  }
}
```
CI 测试自动对比，失败时输出 diff。

**涉及模块**: `slime/utils/metric_checker.py`（扩展）, `tests/` CI 测试

**预期收益**: 任何影响 loss 的代码变更都能在 CI 中被发现。

#### P0-2: Activation / Gradient Dump 工具

**问题**: 无 activation dump hook、无逐层 gradient dump、无 tensor compare 工具。精度问题只能通过 grad_norm（单个标量）定位。

**为什么重要**: 当 grad_norm 不匹配时，需要知道是哪一层、哪个算子导致的。单靠 grad_norm 无法定位。

**当前部分实现**: 无。

**建议设计**:
```python
class PrecisionDebugHook:
    def register(self, model):
        for name, module in model.named_modules():
            module.register_forward_hook(self._save_activation(name))
            module.register_full_backward_hook(self._save_gradient(name))

    def compare(self, other_dump, rtol=1e-5, atol=1e-8):
        for name in self.activations:
            torch.testing.assert_close(self.activations[name], other.activations[name])
```

**涉及模块**: 新增 `slime/utils/precision_debug.py`

**预期收益**: 精度 bug 定位时间从"小时级"降到"分钟级"。

### P1: 强烈建议补齐

#### P1-1: TF32 控制

**问题**: 未发现 `torch.backends.cuda.matmul.allow_tf32` 的显式控制。TF32 是 NVIDIA Ampere+ 架构的默认行为，会影响 matmul 精度。

**为什么重要**: 在不同硬件上（A100 vs H100 vs V100），TF32 行为不同，可能导致跨硬件数值不一致。

**建议**: 在 `initialize.py` 中添加 `torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32` 控制。

#### P1-2: SP/CP Gradient Inflation 回归测试

**问题**: `478b8070` 修复了 FLA 层的 gradient inflation，但**没有新增回归测试**。如果未来有人修改 attention 代码，可能重新引入这个 bug。

**建议**: 添加 CPU 单元测试验证 `_AllGatherForDuplicatedComputation` 的 backward 行为，以及 E2E 测试验证 SP>1 vs SP=1 的 grad_norm 一致性。

#### P1-3: Optimizer State Round-Trip 精度测试

**问题**: `test_qwen3_4B_ckpt.py` 验证了 checkpoint save+load 不 crash，但**没有验证 optimizer state 的数值一致性**（比如 Adam 的 exp_avg 和 exp_avg_sq）。

**建议**: 在 checkpoint round-trip 测试中添加 optimizer state tensor allclose 验证。

#### P1-4: FP8 Quantization Round-Trip Test

**问题**: FP8 scale 计算错误 (`bbc9df9c`) 曾导致严重精度问题，但仍无 quantize→dequantize round-trip 精度测试。

**建议**: 添加 `test_fp8_round_trip.py`，验证 quantize→dequantize 的 max relative error 在预期范围内。

### P2: 长期优化项

#### P2-1: 自动化 Git Bisect 精度回归定位

**问题**: 发现 loss regression 后，需要手动 bisect 找出引入回归的 commit。

**建议**: 构建 `scripts/precision_bisect.sh`，自动 git bisect + 跑精度测试。

#### P2-2: 跨框架数值对齐工具

**问题**: Megatron backend 和 FSDP backend 的数值一致性未验证。

**建议**: 添加 cross-backend 数值对比测试（同一模型、同一数据、两种 backend → 对比 loss/grad_norm）。

#### P2-3: 训练稳定性 Monitor

**问题**: 长时间训练中的 loss spike、grad explosion、NaN 等问题依赖人工监控。

**建议**: 构建 real-time 异常检测：连续 N 步 loss 增长超过阈值 → 自动保存 snapshot + 报警。

---

## 9. 推荐学习路线

### 第 1 步：读文档

1. `CLAUDE.md` — 项目全局视图和精度相关 flags
2. `.claude/rules/distributed.md` — 分布式通信规则和常见陷阱
3. `.claude/rules/testing.md` — 测试体系结构
4. `docs/en/get_started/quick_start.md` — 跑通一个训练
5. `docs/en/advanced/low-precision.md` — FP8/INT4 低精度训练

### 第 2 步：跑测试

1. `python -m pytest tests/test_cp_utils.py -v` — CP reducer 单元测试
2. `python -m pytest tests/test_loss_cp_invariance.py -v` — CP 不变性数学验证
3. `python -m pytest tests/test_metric_report.py tests/test_metric_report_dist.py -v` — 指标报告 invariance
4. `python -m pytest tests/test_chunked_gae.py -v` — GAE 数值精度
5. （需要 GPU）`python tests/test_qwen3_0.6B_parallel_check.py` — 多并行策略交叉验证

### 第 3 步：读源码（按优先级）

1. `tests/_cp_dist_helpers.py` — 理解测试框架设计（Megatron stub、fixture、helper）
2. `tests/test_loss_cp_invariance.py` — 理解 loss scaling 数学推导
3. `slime/backends/megatron_utils/cp_utils.py` — 理解 `get_sum_of_sample_mean` 和 `reduce_train_step_metrics`
4. `slime/backends/megatron_utils/loss.py` (line 1143-1239) — 理解 loss_function 和 prescaling
5. `slime/backends/megatron_utils/model.py` (line 400-650) — 理解 train_one_step 流程
6. `slime/backends/megatron_utils/initialize.py` — 理解 RNG 和 deterministic 控制
7. `slime/utils/ppo_utils.py` — 理解 KL/advantage 计算的数值稳定性技术
8. `slime_plugins/models/hf_attention.py` — 理解 `_AllGatherForDuplicatedComputation`

### 第 4 步：复现 commit 中的问题

1. **复现 CP loss scale bug** (`f9f00b2c`): checkout `f9f00b2c~1`，运行 CP>1 的测试，观察 grad_norm 偏移
2. **复现 PP deadlock** (`4090839d`): 在 PP>1 下运行 advantage normalization，观察 hang
3. **复现 gradient inflation** (`478b8070`): 在 SP>1 下运行 FLA model，观察梯度被 inflate

### 第 5 步：抽象设计模式

1. **CPU 分布式数学验证**: `test_loss_cp_invariance.py` → 提取为通用框架
2. **Grad norm cross-validation matrix**: `test_qwen3_0.6B_parallel_check.py` → 参数化并行策略组合
3. **Debug data save/load**: `--save/load-debug-rollout-data` → 通用化为 tensor dict
4. **Zero-loss safeguard**: `loss += 0 * logits.sum()` → 封装为 utility function
5. **MetricChecker**: `metric_checker.py` → 扩展为多 metric、多比较运算符

### 第 6 步：迁移到自己的训练系统

1. 实现 debug data save/load（固定训练输入）
2. 实现 grad norm save/load + cross-validation matrix
3. 移植 CPU 分布式数学验证框架（stub + mp.spawn + gloo）
4. 实现 golden loss baseline 机制（本项目缺失，需自建）
5. 实现 activation/gradient dump hook（本项目缺失，需自建）
6. 构建 CI precision regression job

---

## 10. 对我自研分布式训练系统的迁移建议

### 10.1 直接可复用的组件

| 组件 | 来源 | 迁移难度 | 优先级 |
|------|------|---------|--------|
| CPU 分布式数学验证框架 | `_cp_dist_helpers.py` + `test_loss_cp_invariance.py` | 中（需适配你的 scaling pipeline） | P0 |
| Debug data save/load | `--save/load-debug-rollout-data` 设计 | 低 | P0 |
| Grad norm save/load/compare | `--ci-save/load-grad-norm` 设计 | 低 | P0 |
| NaN/Inf grad_norm 检测 | `model.py:562-573` | 低 | P0 |
| 可编程 metric checker | `metric_checker.py` | 低 | P1 |
| Zero-loss safeguard | `loss += 0 * logits.sum()` | 低 | P0（如果你用 CP） |
| Deterministic mode flag | `initialize.py:88-93` | 低 | P1 |

### 10.2 需要自建的组件（slime 未提供）

| 组件 | 为什么 slime 没有 | 你应该怎么做 |
|------|-------------------|-------------|
| Golden loss baseline JSON | slime 的 E2E 测试依赖 grad_norm 而非固定 loss 值 | 每次发布时保存 golden_values.json，CI 测试对比 |
| Activation dump hook | slime 的 debug 粒度停留在 grad_norm 级别 | 实现 register_forward_hook 保存中间 activation |
| Per-layer gradient dump | 同上 | 实现 register_full_backward_hook 保存梯度 |
| Optimizer state allclose | checkpoint 测试只验证不 crash | 在 round-trip 测试中对比 exp_avg/exp_avg_sq |
| TF32 控制 | 未显式管理 | 在 config 中添加 allow_tf32 flag |
| 自动 bisect | 无 | 构建 precision_bisect.sh 脚本 |
| 跨框架对齐 | FSDP/Megatron 对齐尚未完成 | 添加 cross-backend loss/grad_norm 对比 |

### 10.3 迁移路线图

```
Phase 1 (Week 1-2): 基础设施
├── 实现 debug data save/load
├── 实现 grad_norm save/load/compare  
├── 实现 NaN/Inf 检测
└── 建立 CI precision test job

Phase 2 (Week 3-4): 数学验证
├── 移植 CPU 分布式验证框架
├── 构建你的 loss scaling 不变性测试
├── 实现多并行策略 grad_norm 交叉矩阵
└── 添加 golden loss baseline 机制

Phase 3 (Week 5-6): 深度工具
├── 实现 activation dump hook
├── 实现 per-layer gradient dump
├── 实现 tensor compare 工具
└── 实现 optimizer state round-trip 精度测试

Phase 4 (Week 7-8): 高级能力
├── 实现 TF32 / mixed precision 对齐测试
├── 实现跨硬件对齐验证
├── 构建自动 bisect 工具
└── 构建实时训练异常检测
```

---

## Appendix A. 检索关键词与命令记录

### Git Log 搜索

| 关键词 | 命中数 | 高价值 commit |
|--------|-------|--------------|
| `precision` | 4 | `a6334ac6`, `b843ac11`, `2b5c3eca` |
| `accuracy` | 2 | `dd6888d5`, `d58effa2` |
| `determin` | 2 | `ddfadcc4`, `5a95c6b6` |
| `golden` | 0 | — |
| `loss` | 27+ | `f9f00b2c`, `763f18d5`, `16644191`, `ba0b13a5` |
| `gradient` | 2 | `478b8070`, `cfad76e4` |
| `bf16` | 9 | `e6151d8d`, `f31830d5` |
| `fp8` | 18 | `bbc9df9c`, `05c69539`, `ed24f6e9` |
| `checkpoint` | 24+ | `16924b69`, `c497f630`, `ce4be8ec` |
| `distributed` | 18+ | `4090839d`, `efda3ccc` |
| `correctness` | 5 | `a863b2c5`, `d58effa2` |
| `seed` | 1 | `2532ae37` |
| `numerical` | 1 | `dd6888d5` |
| `nan/inf/overflow` | 28+ | `8533c23f`, `478b8070` |
| `mismatch/diverge/drift` | 2 | `6698c3d5`, `9bbe3377` |
| `all_reduce` | 1 | `4090839d` |
| `weight.*sync/update` | 30+ | `987b3149`, `a863b2c5`, `e0e840d0` |

### Source Code Grep 搜索

| 关键词 | 匹配文件数 | 关键发现 |
|--------|-----------|---------|
| `allclose` / `rtol` / `atol` | 1 | `test_chunked_gae.py` 使用 `atol=1e-5` |
| `deterministic` | 6+ | `initialize.py`, `sglang_rollout.py` |
| `manual_seed` | 1 | `initialize.py:29` |
| `torch.backends.cudnn` | 1 | `initialize.py:91-92` |
| `check_weights` | 3 | `sglang_engine.py`, `rollout.py`, `placement_group.py` |
| `0 * logits.sum()` | 3 | `loss.py:987,1127,1206` |
| `found_inf` | 2 | `model.py:565-566` |
| `isnan` / `isinf` | 2 | `model.py:571,573` |
| `ci_save_grad_norm` / `ci_load_grad_norm` | 2 | `model.py`, `arguments.py` |

### 实际检查的目录

- `tests/` — 全部 50+ 测试文件
- `.github/workflows/` — CI 配置（`.j2` 模板和生成的 `.yml`）
- `slime/backends/megatron_utils/` — loss.py, model.py, cp_utils.py, initialize.py, update_weight/
- `slime/utils/` — arguments.py, ppo_utils.py, metric_checker.py, distributed_utils.py
- `slime/rollout/` — sglang_rollout.py, filter_hub/
- `slime_plugins/models/` — hf_attention.py, qwen3_5.py
- `scripts/` — 训练脚本
- `tools/` — 权重转换工具

---

## Appendix B. 关键文件清单

| 文件路径 | 精度对齐角色 | 重要度 |
|----------|-------------|--------|
| `slime/backends/megatron_utils/loss.py` | Loss 计算、prescaling、zero-loss safeguard | ★★★★★ |
| `slime/backends/megatron_utils/cp_utils.py` | CP reducer、metric aggregation、CP factor | ★★★★★ |
| `slime/backends/megatron_utils/model.py` | Training step、grad_norm 检测、grad dump | ★★★★★ |
| `slime/backends/megatron_utils/initialize.py` | RNG 控制、deterministic mode | ★★★★ |
| `slime/utils/ppo_utils.py` | KL/advantage 数值稳定性 | ★★★ |
| `slime/utils/metric_checker.py` | 可编程 CI 精度阈值检查 | ★★★ |
| `slime/utils/distributed_utils.py` | distributed_masked_whiten (process group) | ★★★ |
| `slime/utils/arguments.py` | 所有精度相关 flag 定义 | ★★★★ |
| `slime_plugins/models/hf_attention.py` | AllGatherForDuplicatedComputation | ★★★ |
| `slime/rollout/sglang_rollout.py` | Deterministic rollout、rollout seed | ★★★ |
| `slime/rollout/filter_hub/dynamic_sampling_filters.py` | float64 精度修复 | ★★ |
| `tests/test_loss_cp_invariance.py` | CP invariance 数学验证 | ★★★★★ |
| `tests/_cp_dist_helpers.py` | 共享测试基础设施 | ★★★★★ |
| `tests/test_metric_report_dist.py` | 多进程 metric 报告 invariance | ★★★★ |
| `tests/test_metric_report.py` | 单进程 metric 报告 invariance | ★★★★ |
| `tests/test_cp_utils.py` | CP reducer 单元测试 | ★★★★ |
| `tests/test_qwen3_0.6B_parallel_check.py` | 多并行策略 E2E 交叉验证 | ★★★★★ |
| `tests/test_qwen3_4B_ckpt.py` | Checkpoint round-trip (5 配置) | ★★★ |
| `tests/test_chunked_gae.py` | GAE 数值精度 | ★★★ |
| `.github/workflows/pr-test.yml.j2` | CI 配置模板 | ★★★★ |

---

## Appendix C. 关键 commits / PR / issues 清单

| Commit | 日期 | PR# | 摘要 | 精度对齐相关性 |
|--------|------|-----|------|---------------|
| `bbc9df9c` | 2025-07-28 | — | fix fp8 scale (FP8_MIN→FP8_MAX) | ★★★★★ |
| `5a95c6b6` | 2025-09-22 | #361 | Deterministic rollout | ★★★★ |
| `4090839d` | 2025-09-28 | #393 | Fix PP deadlock in distributed_masked_whiten | ★★★★★ |
| `d58effa2` | 2025-10-10 | #453 | Allow checking accuracy correctness programmatically | ★★★★ |
| `92db5d68` | 2025-11-12 | #708 | Support fp16 training | ★★★ |
| `a863b2c5` | 2025-11-26 | #927 | Support checking SGLang weight update correctness | ★★★★ |
| `f9f00b2c` | 2025-12-02 | #990 | Fix per token loss scale + e2e CI (precision CI 起点) | ★★★★★ |
| `e0e840d0` | 2025-12-16 | #1120 | Add CI test for weight version update | ★★★ |
| `dd6888d5` | 2026-03-07 | #1674 | Fix numerical accuracy in dynamic sampling filter | ★★★ |
| `b843ac11` | 2026-03-11 | #1705 | Fix Qwen3.5 precision bug in TP>1 from SGLang | ★★★★ |
| `478b8070` | 2026-03-22 | #1748 | Fix SP/CP gradient inflation in FLA layers | ★★★★★ |
| `8533c23f` | 2026-04-07 | #1762 | Initialize grad_norm before found_inf skip path | ★★★ |
| `a6334ac6` | 2026-04-13 | — | Fix indices/bitmask precision issue (delta compression) | ★★★ |
| `7405851f` | 2026-05-25 | #1933 | CP invariance CPU test framework | ★★★★★ |
| `987b3149` | 2026-05-25 | #1806 | Delta weight sync (disk + nccl transports) | ★★★ |
| `b4bff4ab` | 2026-05-30 | #1991 | Add e2e test for delta weight update | ★★★ |

---

## Appendix D. 架构层面的精度风险补充（来自 Architect Review）

以下发现来自对核心源码的深度架构审查，补充主报告中未覆盖的精度风险：

### D.1 Advantage Whitening 方差公式不稳定

**文件**: `slime/utils/distributed_utils.py:138-142`

`distributed_masked_whiten()` 使用 `E[x²] - E[x]²` 计算方差，这是代数等价但数值劣等的形式。对于大 batch 且 advantage 值不接近零的情况，浮点消除可能产生负方差。虽然有 `epsilon` 保护，但负方差加 epsilon 仍可能产生错误的 whitening factor。

**建议**: 改用 Welford 算法或两遍方差计算。

### D.2 Rollout-Training Log-Prob 跨精度域不一致

**架构问题**: SGLang 在 BF16 精度下计算 logprob → JSON (float64) → slime 加载为 float32。Megatron 训练侧在 float32 重新计算 logprob。两条路径的精度域不同，特别是 `rollout_temperature != 1.0` 时温度缩放在不同精度下应用，导致 `train_rollout_logprob_abs_diff` 有系统性非零下限。

**证据**: `slime/backends/megatron_utils/data.py:366-370` 有 TODO: "figure out why there is a small numerical difference in log_probs and ref_log_probs in CI test"。

### D.3 FP8 量化粒度不一致

三处 FP8 量化路径使用不同粒度：
1. **TransformerEngine** (训练): block-wise FP8 via `fp8_model_init`
2. **Triton kernel** (权重同步): `blockwise_cast_to_fp8_triton` with `BLOCK_M=128, BLOCK_N=128`, epsilon=`1e-10`
3. **Per-tensor fallback** (HF 导出): `quantizer_fp8.py` with `clamp(min=1e-12)`

这意味着训练时的 FP8 量化粒度可能与权重同步时的不同，引入系统性量化误差。

### D.4 `_VocabParallelEntropy` Saved-Tensor 原地修改

**文件**: `slime/utils/ppo_utils.py:185-193`

backward 中对 `vocab_parallel_logits` 进行原地修改后恢复（`sub_` 然后 `add_`）。在 activation recomputation 上下文中，这种模式可能导致 stale tensor 读取，产生错误梯度。

### D.5 Chunked GAE BF16 累积误差

**文件**: `slime/utils/ppo_utils.py` `chunked_gae()`

矩阵乘法 `deltas_flat @ M` 在源 dtype (可能是 BF16) 下执行。对长序列（数千 token），BF16 累积误差可能显著。建议在矩阵乘法前提升到 float32。

### D.6 Reproducibility 脚本未进入 CI

**文件**: `scripts/run-qwen2.5-0.5B-reproducibility.sh`

这是唯一的专用确定性训练脚本，设置了 `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`, `NCCL_ALGO=Ring` 等环境变量，但**未集成到 CI**。确定性保证仅在手动运行时有效。

### D.7 未进入 CI 的测试文件

以下测试文件存在但**未包含在 CI 配置中**：
- `test_chunked_gae.py` — GAE 数值精度测试 (atol=1e-5)
- `test_qwen3_linear_attention_cu_seqlens.py` — 线性注意力测试
- `test_qwen3_5_mtp_bridge_mapping.py` — MTP 权重映射
- `test_reloadable_process_group_memory_check.py` — 进程组内存
- `utils/test_loss_mask_type_qwen35.py` — loss mask 类型测试
- `utils/test_mask_utils.py`, `utils/test_megatron_bridge_utils.py`, `utils/test_megatron_role_config.py`
- `utils/test_sglang_config.py`, `utils/test_trace_utils.py`

---

*本报告基于 slime commit `aa440d65` (2026-06-03) 的源码和完整 git history 分析。所有结论均有源码路径、commit hash 或测试文件作为证据支撑。标记为"未发现"的能力经过了 Appendix A 中列出的全部关键词搜索确认。分析过程使用了 3 个并行 subagent（Explore × 2 + Architect Reviewer × 1）进行源码搜索、测试/CI 分析和架构精度审查。*
