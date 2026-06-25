# upstream/main feature 与精度对齐 Debug 深度分析

分析日期：2026-06-02  
分析基准：`THUDM/slime` 的 `upstream/main@d719f0361aab548743f0a3c7a8abe0ee26b00bb1`  
本地分支：`source_code_analysis@aa440d6506f2cf02981e151d7b434b83102174d7`

## 0. 结论摘要

`upstream/main` 已经把“实现 feature”和“debug 精度对齐”沉淀成三层机制：

1. **权重对齐层**：Megatron 参数经 `megatron_to_hf` 转 HF 命名和 dtype，再通过 full/delta/colocate 路径更新 SGLang。低精度场景依赖 `hf_checkpoint/config.json` 的 `quantization_config`，FP8/INT4 的正确性取决于模型结构白名单、ignore list 和 SGLang patch 版本。
2. **logprob 对齐层**：SGLang rollout 必须返回 token-level `rollout_log_probs`；Megatron 训练端可重算 old logprob，也可用 rollout logprob；核心指标是 `train_rollout_logprob_abs_diff`，CI 已设置 `<= 0.1` 的保护。
3. **训练数学对齐层**：用固定 rollout dump 隔离随机性，再比较 KL、grad_norm、loss mask、CP/TP/PP 切分和 reducer 行为。上游多次修复都集中在 token position、loss mask、routing replay、R3/DSA 等语义边界。

四个 subagent 已完成并纳入综合：Explore 负责 gh/upstream 证据，architect 负责源码架构，code-reviewer 负责风险缺口，analyst 负责脚本/文档/测试入口盘点。

## 1. 使用的取证方式

主线程和 Explore subagent 使用了以下命令/信息源：

- `gh auth status`
- `git fetch upstream main --prune`
- `git rev-parse upstream/main FETCH_HEAD HEAD`
- `gh repo view THUDM/slime --json nameWithOwner,defaultBranchRef,description,pushedAt,updatedAt`
- `gh pr list -R THUDM/slime --state merged --limit 80 --json ...`
- `gh pr list -R THUDM/slime --state open --limit 60 --json ...`
- `gh pr view <PR> -R THUDM/slime --json number,title,mergedAt,body,files,commits,labels`
- `git log --oneline upstream/main --grep='logprob|precision|debug|delta|fp8|int4|kl|weight' --regexp-ignore-case`
- `git show upstream/main:<path>` 用于读取当前本地分支尚未包含、但已在 `upstream/main` 存在的文件。
- `rg -n` 和 `nl -ba` 用于本地源码 line-level 定位。

远端仓库元信息显示 `THUDM/slime` 默认分支是 `main`，仓库更新时间为 2026-06-02，最近 push 时间为 2026-06-01。

## 2. upstream/main 如何实现 feature 或 debug 精度对齐

### 2.1 Debug 流程文档化：PR #2001

PR #2001 `[docs] Add step-by-step debug tutorial` 已合入，修改：

- `docs/en/developer_guide/debug.md`
- `docs/zh/developer_guide/debug.md`

这组文档把精度对齐拆成可操作检查：

- 首步检查 rollout 是否 coherent。
- 检查 Megatron checkpoint 是否加载正确。
- 检查 Megatron -> SGLang 参数映射、PP layer id、`load_weights` 后参数是否一致。
- 首步检查 `log_probs` 和 `ref_log_probs` 是否相等，KL 是否为 0。
- 对 `debug-rollout-only`、`debug-train-only`、`save/load-debug-rollout-data` 做分离调试。

本地可见证据：`docs/en/developer_guide/debug.md:3-27` 是 precision alignment 流程，`docs/en/developer_guide/debug.md:28-51` 是训练/推理分离调试，`docs/en/developer_guide/debug.md:53-93` 是 INT4 checkpoint 问题和 `--check-weight-update-equal` 建议。

### 2.2 logprob 对齐进入 CI：PR #1968、#1987、#1990

PR #1968 `[ci] add check for train_rollout_logprob_abs_diff` 已合入，文件：

- `slime/backends/megatron_utils/model.py`

核心行为：

- `slime/backends/megatron_utils/loss.py:989-1003` 计算并上报 `train_rollout_logprob_abs_diff`。
- `slime/backends/megatron_utils/model.py:801-802` 在 `--ci-test` 下断言 `train/train_rollout_logprob_abs_diff <= 0.1`。

PR #1987 和 PR #1990 修正 R3/routing replay 下的 KL/logprob CI 检查：

- #1987 不再在 R3 特殊路径下盲目比较 `ref_logprob` 和 actor `logprob`。
- #1990 调整 `slime/backends/megatron_utils/data.py` 与 `model.py` 的 KL check。

这说明上游的对齐思路不是“所有 logprob 永远 bitwise 相等”，而是按路由策略、reference 计算路径和训练语义定义期望。

### 2.3 custom rollout 必须保存 rollout logprobs：PR #1995

PR #1995 `fix(multi-agent): preserve rollout logprobs` 是当前 `upstream/main` 顶部提交，修复了 multi-agent 示例中丢失 SGLang `output_token_logprobs` 的问题：

- `examples/multi_agent/agent_system.py`
- `examples/multi_agent/run-qwen3-30B-A3B-multi-agent.sh`

含义：

- 自定义 rollout/agent/multi-turn 不能只返回 token ids。
- 需要把 SGLang `meta_info["output_token_logprobs"]` 中的 token-level logprob 写入 `Sample.rollout_log_probs`。
- 训练脚本配合 `--use-rollout-logprobs`，让 old-policy logprob 与生成侧行为对齐。

本地通用路径证据：

- `slime/ray/rollout.py:735-738` 将 `Sample.rollout_log_probs` 放入训练数据。
- `slime/backends/megatron_utils/loss.py:827-849` 选择 old logprob 来源。
- `slime/backends/megatron_utils/loss.py:900-929` 在 TIS/mismatch 路径要求 `rollout_log_probs` 存在。

### 2.4 delta weight sync：feature 实现同时带精度保护，PR #1806、#1991、#1993

PR #1806 `feat: delta weight sync (disk + nccl transports)` 是非常典型的“feature + correctness contract”案例。

新增/修改包括：

- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed_delta.py`
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py`
- `slime/backends/sglang_utils/sglang_engine.py`
- `docs/en/advanced/delta-weight-sync.md`
- `docs/zh/advanced/delta-weight-sync.md`
- `examples/delta_weight_sync/*`
- `docker/patch/latest/sglang.patch`

实现要点：

- 发送端对当前权重和 pinned-CPU snapshot 做 bytewise diff。
- wire layout 是 `__positions__` + `__values__` + per-param manifest。
- 支持 `indices`、`deltas`、`deltas_zstd` 三种 position encoding。
- 支持 `disk` 和 `nccl` transport。
- 接收端用 NaN sentinel 做 selective overwrite，不做算术，所以是 lossless。

本地证据：

- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed_delta.py:1-28` 描述 delta sync 协议。
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed_delta.py:107-115` 用 view-as-integer 做 dtype-agnostic bytewise diff。
- `docs/en/advanced/delta-weight-sync.md:47-65` 说明 sender/receiver 流程与无漂移性质。
- `examples/delta_weight_sync/README.md:3-8` 明确 disk/NCCL 两种模式和 lossless by construction。

PR #1991 添加 `tests/test_delta_weight_update.py`，在 `upstream/main` 中可见：

- `tests/test_delta_weight_update.py:1-6` 说明测试覆盖 disk-backed delta weight update。
- `tests/test_delta_weight_update.py:95-101` 配置 `--update-weight-mode delta --update-weight-transport disk --update-weight-encoding deltas`。
- `tests/test_delta_weight_update.py:135-136` 检查实际写出 delta safetensors。

PR #1993 则继续 patch SGLang 0.5.12.post1 的 delta sync 支持。这个事实很重要：权重同步 feature 的正确性并不只在 slime Python 层，还依赖 docker patch 中的 SGLang 端点/loader 实现。

### 2.5 低精度转换与 SGLang patch：PR #1769、#1683、#1705 等

`git log upstream/main` 显示大量低精度相关主干修复：

- #1769 `Support FP8 conversion for Qwen3.5`
- #1683 `fix: handle Qwen3.5 in quantize_params_fp8`
- #1705 `bugfix/fix Qwen3.5 dense model precision bug in TP_SIZE>1 from sglang`
- #1642 `[docker] fix int4 qat for upgraded sglang`
- #1624 `Handle quantization formats during weight synchronization in Megatron bridge`
- #1489 `add convert hf to int4 without calibration dataset`
- #1472 `support non-symmetric int4 qat`
- #1362/#1172/#1368 INT4 RL training support

共性是：精度对齐的根因经常不是 PPO loss 本身，而是模型结构、特殊权重、dtype 协议、SGLang patch 与 Megatron-HF 映射不一致。

本地文档证据：

- `docs/en/advanced/low-precision.md:7-20` 说明 FP8 rollout + BF16 training 的转换入口。
- `docs/en/advanced/low-precision.md:60-68` 说明 FP8 training/update 当前会 dequantize -> quantize。
- `docs/en/advanced/low-precision.md:71-76` 明确 FP8 仍不完整，`--fp8-param-gather` 与 CPU Adam 有冲突。
- `docs/en/advanced/low-precision.md:77-133` 是 INT4 QAT 使用方式和环境变量。

### 2.6 debug-train-only 防御性修复：PR #1938

PR #1938 `fix: guard sglang_speculative_algorithm read in --debug-train-only mode` 已合入。

根因：

- `--debug-train-only` 会跳过 SGLang argparse。
- `_compute_spec_metrics` 直接读 `args.sglang_speculative_algorithm` 会因属性不存在崩溃。

修复方式：

- 改为 `getattr(args, "sglang_speculative_algorithm", None)`。

这类修复说明 debug 模式本身也是主干维护对象，而不是临时脚本。

### 2.7 forge_load：保留 SGLang 活性的 rollout replay，PR #1959

PR #1959 `rollout: add forge_load to replay dumped rollouts with sglang alive` 已合入。

本地证据：

- `slime/rollout/forge_load.py:1-26` 描述用途。
- `slime/utils/arguments.py:1190-1202` 描述 `--load-forge-rollout-data`。

它和 `--load-debug-rollout-data` 的关键区别是：

- `--load-debug-rollout-data` 会跳过 SGLang，进入 train-only。
- `forge_load` 复用 dump，但不设置 `debug_train_only/skip_sglang`，因此 SGLang server、router、weight_update、colocate offload/onload 都保持活跃，适合测真实显存和 weight update 行为。

## 3. 源码中已经存在的 precision/debug 模块

### 3.1 参数系统与 debug 模式

关键文件：

- `slime/utils/arguments.py`

关键点：

- `_pre_parse_mode()` 在 `slime/utils/arguments.py:1480-1486` 预解析 `--debug-rollout-only`、`--debug-train-only`、`--load-debug-rollout-data`。
- `parse_args()` 在 `slime/utils/arguments.py:1495-1503` 根据 train-only/debug data 决定是否跳过 SGLang parser。
- debug 参数在 `slime/utils/arguments.py:1177-1224` 定义，包括 `--save-debug-rollout-data`、`--load-forge-rollout-data`、`--load-debug-rollout-data-subsample`、`--save-debug-train-data`、`--dump-details`。
- `--dump-details` 在 `slime/utils/arguments.py:1778-1780` 自动生成 rollout/train dump 路径。
- `--load-debug-rollout-data` 在 `slime/utils/arguments.py:1782-1787` 强制 `debug_train_only=True`。

这些配置构成“先固定 rollout，再只跑训练”的基础设施。

### 3.2 RolloutManager：dump、load、转训练数据

关键文件：

- `slime/ray/rollout.py`

关键点：

- `_get_rollout_data()` 在 `slime/ray/rollout.py:578-608` 支持从 `load_debug_rollout_data` 加载 samples。
- `_save_debug_rollout_data()` 在 `slime/ray/rollout.py:610-627` 保存 rollout samples。
- `_convert_samples_to_train_data()` 在 `slime/ray/rollout.py:656-751` 将 `Sample` 转训练数据，包含 tokens、response_lengths、rewards、loss_masks、rollout ids/grouping、rollout logprobs、teacher logprobs。
- `slime/ray/rollout.py:690-704` 强制 loss mask 长度等于 response length，`remove_sample` 时置零。
- `slime/ray/rollout.py:735-738` 将 rollout logprobs 写进 train_data。

这一路径是对齐分析的核心，因为任何自定义 rollout 的输出最终都要落到这里。

### 3.3 Megatron data/loss/model：logprob、KL、CI 检查

关键文件：

- `slime/backends/megatron_utils/data.py`
- `slime/backends/megatron_utils/loss.py`
- `slime/backends/megatron_utils/model.py`

关键点：

- `slime/backends/megatron_utils/data.py:28-130` 构造 CP-ready batch，保留 `unconcat_tokens` 用于 logprob 对齐。
- `slime/backends/megatron_utils/data.py:261-340` 汇总 rollout_data 日志，对 log_probs、ref_log_probs、rollout_log_probs、returns、advantages 等使用 CP-correct reducer。
- `slime/backends/megatron_utils/loss.py:34-142` 的 `get_responses()` 根据 total/response length、qkv_format、CP 切分抽取 response 对齐的 logits/tokens，并要求 logits 为 `float32`。
- `slime/backends/megatron_utils/loss.py:596-625` 在计算 advantages 前处理 `rollout_log_probs`、`log_probs`、`ref_log_probs` 与 KL。
- `slime/backends/megatron_utils/loss.py:747-794` 内置 TIS/ICEPOP 风格校正函数。
- `slime/backends/megatron_utils/loss.py:797-1025` 是 policy loss 主体，包含 old logprob 来源选择、GSPO/OPSM、TIS/mismatch、KL loss、entropy loss、zero-loss safeguard 和 `train_rollout_logprob_abs_diff`。
- `slime/backends/megatron_utils/model.py:801-809` 在 `--ci-test` 下检查 train-rollout logprob diff、首步 PPO KL、首步 KL loss。

### 3.4 Actor：计算 ref/old_actor/teacher logprob、训练、dump、weight update

关键文件：

- `slime/backends/megatron_utils/actor.py`

关键点：

- `slime/backends/megatron_utils/actor.py:450-519` 在训练前切换 ref/teacher/old_actor/actor，计算 `ref_log_probs`、`teacher_log_probs`、old actor logprob，并计算 advantages/returns。
- `slime/backends/megatron_utils/actor.py:521-528` 允许 `rollout_data_postprocess` hook，再记录 rollout_data。
- `slime/backends/megatron_utils/actor.py:530-546` 执行训练并保存 train-side debug data。
- `slime/backends/megatron_utils/actor.py:595-607` debug-only 模式下跳过 weight update；否则获取 updatable engines 并走 weight updater。

### 3.5 权重同步：full、delta、colocate

关键文件：

- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py`
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed_delta.py`
- `slime/backends/sglang_utils/sglang_engine.py`
- `slime/backends/sglang_utils/sglang_config.py`

关键点：

- `UpdateWeightFromDistributed` 在 `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:23-28` 明确每个 PP rank 建组，只有 DP=TP=0 广播。
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:101-133` weight update 前 pause/flush，INT4 compressed-tensors 前后做 post_process，再 continue generation。
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:152-175` 非 expert 参数 TP all-gather、HF 转换、按 `--update-weight-buffer-size` bucket。
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:177-243` expert 参数走 EP all-gather 后转换。
- `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:245-274` 每个 bucket 获取 rollout engine lock，防止 NCCL broadcast 死锁。
- `slime/backends/sglang_utils/sglang_engine.py:421-459` 通过 HTTP 发送 names/dtypes/shapes/group_name/load_format/delta 元数据到 SGLang。
- `slime/backends/sglang_utils/sglang_engine.py:372-394` 支持 disk reload 和 delta files apply。
- `slime/backends/sglang_utils/sglang_config.py:44-100` 支持多模型时自动推断 `update_weights`，非 actor/ref/reward 冻结模型可显式 `update_weights: false`。

### 3.6 低精度与量化工具链

关键文件/脚本：

- `docs/en/advanced/low-precision.md`
- `tools/convert_hf_to_fp8.py`
- `tools/fp8_cast_bf16.py`
- `tools/convert_hf_to_int4_direct.py`
- `tools/convert_hf_to_int4.py`
- `scripts/low_precision/*.sh`
- `slime/backends/megatron_utils/kernels/fp8_kernel.py`
- `slime/backends/megatron_utils/kernels/int4_qat/`
- `slime/backends/megatron_utils/megatron_to_hf/processors/`

实操判断：

- FP8 rollout + BF16 training 是相对推荐路径。
- FP8 training 仍是实验路径。
- INT4 QAT 依赖环境变量 `OPEN_TRAINING_INT4_FAKE_QAT_FLAG` 和 `OPEN_TRAINING_INT4_GROUP_SIZE`。
- INT4 的 `quantization_config.ignore` 是高风险配置项，MoE router/gate 一类非 Linear 2D weight 如果未 ignore，可能被错误量化并在 SGLang load 时静默跳过。

### 3.7 trace/profile/metrics

关键文件：

- `slime/utils/trace_utils.py`
- `tools/trace_timeline_viewer.py`
- `tools/profile_rollout.py`
- `tools/analyze_profile.py`
- `slime/utils/train_metric_utils.py`
- `slime/utils/logging_utils.py`

用途：

- rollout dump 可离线用 timeline viewer 看 trace。
- `trace_span()`/`trace_function()` 可定位 custom generate、reward、tool call 的慢点和异常。
- `train_metric_utils` 会汇总 Timer 和 weight updater delta sync 指标。
- W&B/TensorBoard 会记录 `train/*`、`rollout/*`、`perf/*` 指标。

## 4. 脚本、文档、测试入口

### 4.1 最常用脚本

- `scripts/run-*.sh`：主训练脚本模板。
- `scripts/models/*.sh`：模型架构参数模板。
- `scripts/low_precision/run-qwen3-4b-fp8.sh`
- `scripts/low_precision/run-qwen3-30b-a3b-fp8.sh`
- `scripts/low_precision/run-qwen3-30B-A3B-int4.sh`
- `scripts/low_precision/run-qwen3-235B-A22B-int4.sh`
- `scripts/low_precision/run-moonlight-16B-A3B-int4.sh`
- `examples/delta_weight_sync/run-glm4.7-355B-A32B-delta.sh`
- `examples/train_infer_mismatch_helper/run-qwen3-4b-mis.sh`

### 4.2 最相关文档

- `docs/en/developer_guide/debug.md`
- `docs/en/advanced/low-precision.md`
- `docs/en/advanced/delta-weight-sync.md`
- `docs/en/advanced/sglang-config.md`
- `docs/en/developer_guide/ci.md`
- `examples/train_infer_mismatch_helper/README.md`
- `examples/delta_weight_sync/README.md`

`examples/train_infer_mismatch_helper/README.md:17-23` 明确 `--use-tis`、`--use-rollout-logprobs`、`--get-mismatch-metrics` 的用途；`examples/train_infer_mismatch_helper/README.md:173-194` 列出 mismatch metrics，其中包括 `train_rollout_logprob_abs_diff`。

### 4.3 测试入口

CPU/轻量：

- `tests/plugin_contracts/`
- `tests/utils/`
- `tests/test_cp_utils.py`
- `tests/test_loss_cp_invariance.py`
- `tests/test_metric_report.py`
- `tests/test_megatron_argument_validation.py`

GPU/E2E：

- `tests/test_qwen2.5_0.5B_debug_rollout_then_train.py`
- `tests/test_qwen3_0.6B_parallel_check.py`
- `tests/test_delta_weight_update.py`（已在 upstream/main）
- `tests/test_value_temperature.py`（已在 upstream/main）
- `tests/test_qwen3_4B_ckpt.py`
- `tests/test_sglang_config*.py`

`tests/test_qwen2.5_0.5B_debug_rollout_then_train.py:1-8` 是两阶段 debug 测试：先 rollout-only 保存数据，再 train-only 加载数据跑训练。`tests/test_delta_weight_update.py` 在 `upstream/main` 中验证 disk delta sync。

## 5. 当前本地分支相对 upstream/main 的关键缺口

本地 `HEAD` 相对 `upstream/main` 落后较多；最终分析以 `upstream/main@d719f036` 为主，但若继续在当前分支实现或 debug，需要注意：

1. **value head temperature bug**  
   当前本地 `loss.py` 在 `get_responses()` 中统一除以 `args.rollout_temperature`，`get_values()` 复用该路径，可能错误缩放 critic/value。`upstream/main` 已通过 `apply_temperature=False` 修复，并新增 `tests/test_value_temperature.py`。

2. **R3/routing replay KL checker 修复未必在本地完整体现**  
   上游 #1987/#1990 已避免在 routing replay 语义下做错误的 bitwise logprob 比较。

3. **delta weight update E2E 在本地工作树缺失**  
   `tests/test_delta_weight_update.py` 可通过 `git show upstream/main:tests/test_delta_weight_update.py` 读取，但本地当前文件树没有该文件。

4. **group_id / group_mask_sums 命名变化**  
   上游已将训练聚合语义从旧 `rollout_id/rollout_mask_sums` 迁移到更清晰的 group 概念，避免“rollout 执行 id”和“训练聚合组 id”混淆。

5. **SGLang patch 强依赖镜像版本**  
   `--check-weight-update-equal`、delta apply、Qwen3.5 TP precision fix 等依赖 `docker/patch/latest/sglang.patch` 或版本化 patch。若运行环境的 SGLang 不是项目预期 patch，源码侧参数可能存在但端点/行为不匹配。

## 6. 建议的精度对齐 Debug Playbook

1. **确认版本基线**  
   记录 slime commit、SGLang version/patch、Megatron commit、HF checkpoint config、`quantization_config`、训练脚本和所有 `--sglang-*` override。

2. **首步 rollout sanity**  
   使用 `--debug-rollout-only` 小 GPU 运行，确认输出 coherent。若乱码，优先查 HF checkpoint、Megatron->HF mapping、SGLang patch、INT4 ignore list、FP8 quantization config。

3. **固定 rollout 输入**  
   用 `--save-debug-rollout-data` 或 `--dump-details` 保存 rollout；再用 `--load-debug-rollout-data` 进入 train-only。这样可隔离 SGLang 随机性和 reward/tool 调用。

4. **检查 logprob/KL 指标**  
   首步检查 `log_probs/ref_log_probs`、`train_rollout_logprob_abs_diff`、`ppo_kl`、`kl_loss`、`grad_norm`。在 `--ci-test` 下利用上游已有阈值。

5. **针对 mismatch 选择策略**  
   如果只是观测，打开 `--get-mismatch-metrics` 并提供 custom TIS/MIS 函数；如果训练需要修正，使用 `--use-tis`；如果确认训练端重算 old logprob 不需要或不可靠，可考虑 `--use-rollout-logprobs`，但它不能与 `--use-tis` 同开。

6. **权重同步验证**  
   使用 `--check-weight-update-equal` 检查 Megatron -> SGLang 同步后权重是否一致；delta sync 场景关注 `perf/update_weights_density`、wire bytes、disk delta 文件是否生成。

7. **低精度专项检查**  
   FP8 检查转换脚本输出的 `config.json`、scale shape 和模型特殊权重；INT4 检查 `quantization_config.ignore` 是否覆盖 MoE router/gate、embedding、非 Linear 2D 权重。

8. **并行/CP专项检查**  
   用固定 dump 比较 TP/PP/CP 组合下的 grad_norm 和 KL。loss mask、position id、CP slice、group reducer 是优先排查点。

9. **需要 SGLang 活性时使用 forge_load**  
   如果目标是测显存、offload/onload、weight update、router 行为，不要用 `load_debug_rollout_data` 跳过 SGLang；改用 `--rollout-function-path slime.rollout.forge_load.generate_rollout --load-forge-rollout-data ...`。

## 7. 未合入但值得关注的上游公开信号

以下 PR/issue 不是 `upstream/main` 事实，不能当作主干能力描述，但值得后续跟踪：

- PR #1905：`feat: filter logits by loss_mask before log_probs/entropy computation`，减少 agentic/tool-result mask token 的 softmax 计算；尚未合入时不要假设主干已有。
- PR #1842：修 FP16 double `prepare_grads` / loss scaler double update；尚未在当前 `upstream/main` 证据链中确认合入。
- PR #1757/#1753：Kimi-K2.5 BF16/FP8/INT4 转换和 q-lora bridge update path；当作 active 方向而非主干事实。
- Issue #1695：resume 后 rollout logprob diff 高。
- Issue #795：大规模 H100 出现 NaN。
- Issue #1618：FP8 training 问题。
- Issue #1840：raw converter 导致乱码。
- Issue #1852：大模型 rollout response 异常。

## 8. 最终判断

项目已经存在比较完整的 feature/debug 基础设施：自定义 hook、debug dump/replay、train-only/rollout-only、mismatch metrics、TIS、weight checker、delta sync、low precision docs/scripts、GPU E2E 和 CI label。真正的风险不在“没有入口”，而在以下三点：

1. 低精度和权重同步跨越 Megatron、slime、SGLang patch、HF checkpoint config，必须按版本整体排查。
2. logprob/KL 对齐必须尊重 routing replay、R3、CP、loss mask、group reducer 语义，不能简单要求所有路径 bitwise 一致。
3. 当前本地分支落后 `upstream/main`，如果要继续实现 feature 或修 precision/debug 问题，应先确认是否需要 cherry-pick/merge 上游已修复的 value temperature、R3 KL check、delta E2E、debug docs 等改动。
