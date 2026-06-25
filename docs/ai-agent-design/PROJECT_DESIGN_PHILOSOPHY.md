# Project Design Philosophy

## 1. 摘要

- **"More like Flask than Django"**: slime 刻意保持轻量，避免过度抽象。内部-开源同步是首要约束，大规模重构被明确拒绝。
- **`load_function()` 是唯一的插件机制**: 所有扩展通过 `--custom-*-path` CLI 参数 + `importlib.import_module()` 动态加载实现，不使用注册表、装饰器或 entry_points。
- **6 个核心文件承载 >60% 的变更**: `arguments.py`(1841 行)、`rollout.py`(1284 行)、`loss.py`(1212 行)、`actor.py`(621 行)、`sglang_rollout.py`(624 行)、`sglang_engine.py`(616 行) 是架构的承重墙。
- **组合优先、继承极少**: 除 `RayActor → TrainRayActor → MegatronTrainRayActor` 外，几乎不使用类继承。偏好函数组合和 Strategy 注入。
- **argparse.Namespace 是全局配置总线**: 没有 Pydantic、没有 TypedDict。一个扁平的 Namespace 从 CLI 到所有组件传递。
- **零损失保护不可移除**: `loss + 0 * logits.sum()` 防止 Context Parallelism 下的 NCCL 死锁，是硬性约束。
- **内部开发优先，开源是下游发布目标**: 核心设计决策在内部完成，"sync from internal" 是常规提交模式。
- **小而聚焦的 PR 被偏好**: 中位 PR 小于 20 行变更。大 PR 几乎只来自主维护者。
- **可验证性是必须的**: 无法通过 CI 或内部训练验证的特性会被拒绝。
- **双语文档（中英文）**: 文档始终成对更新。

---

## 2. 项目目标与非目标

### 目标

- 为大规模 LLM（GLM-4.5 到 GLM-5、Qwen3、DeepSeek、LLaMA）提供高效的 RL 后训练
- 异步 rollout（SGLang）+ 分布式训练（Megatron）实现高吞吐
- 通过 `--custom-*-path` 函数加载实现可扩展性——自定义 rollout、reward、loss、generate、filter
- 支持 GRPO、PPO、GSPO、REINFORCE++、SFT 等多种算法
- 支持 colocate 和 non-colocate 部署模式

### 非目标（明确事实，来源：CONTRIBUTING.md + Issue 回复）

- **大规模代码重构**："This would add considerable overhead to syncing between the internal and open-source versions"
- **通用设计/抽象提案**：如通用数据标准、评估标准
- **独立于 RL 框架的功能**：如完整算法复现流水线
- **对 Megatron 的重大修改**
- **非 NVIDIA 硬件支持**：Ascend Docker 请求（Issue #1876, #1875）未获回应
- **未在内部使用的模型支持**：Gemma 4、OLMo 3 被明确拒绝（Issue #1885）
- **无法验证的特性**："If a feature cannot be verified through CI or routine internal training, it becomes difficult for us to ensure timely fixes"

---

## 3. 核心设计哲学

### 3.1 轻量框架，显式配置

**结论级别：明确事实**

**说明：** slime 刻意模仿 Flask 而非 Django——保持核心简单，通过显式 CLI 参数配置一切，不使用约定优于配置、自动发现或魔法注册。所有可扩展行为都通过 `--custom-*-path` 参数显式指定 Python 路径。

**证据：**
- CONTRIBUTING.md 明确声明："More like Flask than Django"
- `load_function()` 实现仅 9 行代码（`slime/utils/misc.py:9-17`），整个插件系统基于 `importlib.import_module()`
- 23+ 个 `--custom-*-path` 参数覆盖 rollout、reward、loss、generate、filter、data source、hooks 等所有扩展点
- 没有插件注册表、没有 entry_points、没有装饰器注册（`mbridge` 的 `@register_model` 是 Megatron Bridge 框架的要求，非 slime 自身设计）

**对后续开发的要求：**
- 新增扩展点必须通过 `--custom-*-path` + `load_function()` 实现
- 不要引入注册表、装饰器、自动发现机制
- 不要创建抽象基类层次结构来"统一"插件接口

---

### 3.2 组合优先，继承极少

**结论级别：明确事实**

**说明：** 除 Ray actor 继承链外，项目几乎不使用类继承。偏好函数组合、Strategy 注入和扁平模块结构。

**证据：**
- 唯一的继承链：`RayActor → TrainRayActor → MegatronTrainRayActor`（`slime/ray/ray_actor.py:4` → `slime/ray/train_actor.py:28` → `slime/backends/megatron_utils/actor.py:44`）
- Reward 函数是纯函数（`async rm(args, sample)`），不是继承自基类的方法
- Weight 转换器是独立函数（`convert_xxx_to_hf(args, name, param)`），不是工厂类
- Filter 是函数，返回 `DynamicFilterOutput`，不是 `Filter` 基类的子类
- DataSource 是唯一使用 ABC 的接口（`slime/rollout/data_source.py:17`），但实现类只有 2 个
- CLAUDE.md 明确规定："Prefer composition over inheritance: Avoid deep class hierarchies"

**对后续开发的要求：**
- 新增功能用函数，不用类
- 如果确实需要类，用 dataclass，不要创建抽象基类层次结构
- 使用 `load_function()` 注入行为，不要通过继承多态

---

### 3.3 集中式配置，扁平 Namespace

**结论级别：明确事实**

**说明：** 全部训练配置通过一个 `argparse.Namespace` 传递。没有 Pydantic、没有 TypedDict、没有分层配置对象。这与 Megatron-LM 的约定一致。

**证据：**
- `slime/utils/arguments.py` 是 1841 行的单文件，包含所有参数定义和验证
- `parse_args()` 返回 `argparse.Namespace`，被 `train.py` 传递到所有组件
- Ray actors 通过 `init.remote(args, ...)` 接收完整 args
- `slime_validate_args(args)` 在解析后执行 ~40 项交叉验证
- 唯一的例外是 `SglangConfig`（`slime/backends/sglang_utils/sglang_config.py`）和 `EvalDatasetConfig`（`slime/utils/eval_config.py`），它们是从 YAML 加载的 dataclass

**对后续开发的要求：**
- 新参数添加到 `arguments.py` 中对应的 `add_*_arguments()` 闭包
- 新的验证逻辑添加到 `slime_validate_args()`
- 不要创建新的配置对象层或 Pydantic model
- 使用 `reset_arg()` 覆盖 Megatron 默认值

---

### 3.4 向后兼容性包装器

**结论级别：明确事实**

**说明：** 当接口演进时，项目通过包装器函数保持向后兼容，而非破坏旧接口。

**证据：**
- `call_rollout_fn()` 在 `slime/rollout/base_types.py:19-26` 自动将旧格式（裸 list/dict）包装为 `RolloutFnTrainOutput`/`RolloutFnEvalOutput`
- `call_dynamic_filter()` 在 `slime/rollout/filter_hub/base_types.py:11-19` 自动将 `bool` 返回值包装为 `DynamicFilterOutput`
- Plugin contract tests 专门测试 legacy 格式兼容性（`tests/plugin_contracts/test_plugin_rollout_contracts.py:90-94`）
- `Sample.from_dict()` 通过 `setattr` 保留未知键（`slime/utils/types.py:141`）——前向兼容

**对后续开发的要求：**
- 修改接口时，添加包装器函数处理旧格式
- 在 plugin contract tests 中添加 legacy 格式测试用例
- 不要删除已有的兼容性包装器

---

### 3.5 性能意识和 GPU 内存敏感

**结论级别：强推断**

**说明：** 项目对 GPU-CPU 同步、内存使用和不必要计算高度敏感。维护者在 review 中反复关注这些问题。

**证据：**
- PR #1788 review：zhuzilin 问 "if we don't need to calculate the grad of entropy, do we still need to do `logits.clone()`?"
- `@torch.compile(dynamic=True)` 用于性能关键的数学函数（`slime/utils/ppo_utils.py:11,124,168`）
- Chunked computation 模式用于防止 OOM（`slime/utils/ppo_utils.py:649-681`）
- Weight broadcast 使用 `--update-weight-buffer-size`（默认 512MB）分块传输
- `Box` 包装器（`slime/utils/misc.py:97-103`）防止 Ray 自动解引用 ObjectRef
- CLAUDE.md 规定："Avoid GPU-CPU sync: `.item()`, `.tolist()`, `print(tensor)` cause sync"

**对后续开发的要求：**
- 不要在热路径中使用 `.item()`、`.tolist()`、`print(tensor)`
- 大张量操作使用 chunked processing
- 避免不必要的 `tensor.clone()`
- 使用 `@torch.compile` 加速数学核心函数

---

### 3.6 内部优先，开源下游

**结论级别：明确事实**

**说明：** slime 有内部代码库，开源仓库是下游发布目标。核心设计决策在内部做出，社区贡献范围被限制为 bug 修复和通用 RL 优化。

**证据：**
- "sync from internal (#XXXX)" 是常规提交模式（PR #1807, #1805, #1765）
- CONTRIBUTING.md："This would add considerable overhead to syncing between the internal and open-source versions"
- PR #1824 被作者关闭，注释 "closed in favor of #1844"——内部实现取代了社区贡献
- 维护者经常直接修复问题而非在 issue 中讨论方案（Issue #1831）
- 主维护者 zhuzilin 占 >50% 的 merged PR，且多数自合并

**对后续开发的要求：**
- 社区贡献聚焦 bug 修复和小改进
- 大特性先在 issue 中讨论可行性
- 不要假设你的设计方案会被采纳——可能已有内部实现
- 被拒绝不一定是质量问题，可能是与内部计划冲突

---

### 3.7 可验证性驱动

**结论级别：明确事实**

**说明：** 无法通过 CI 验证的特性不被接受。Plugin contract tests 在所有 PR 上自动运行。

**证据：**
- CONTRIBUTING.md："If a feature cannot be verified through CI or routine internal training, it becomes difficult for us to ensure timely fixes."
- PR #1816 被关闭，作者注明 "The local workspace used for this change does not have `torch` installed, so runtime validation still needs to happen"
- Plugin contract test suite（`tests/plugin_contracts/`）4 个文件验证所有插件接口稳定性
- CI 标签系统：`run-ci-megatron`、`run-ci-ckpt`、`run-ci-short` 等按需触发
- E2E 测试使用 `NUM_GPUS` 模块级常量，CI 读取此值分配 GPU

**对后续开发的要求：**
- 每个新特性必须有对应的测试
- 修改插件接口时必须更新 plugin contract tests
- E2E 测试必须声明 `NUM_GPUS`
- 无法在本地验证的变更必须说明如何在 CI 中验证

---

### 3.8 实用主义高于形式主义

**结论级别：强推断**

**说明：** 项目优先让代码工作和发布，而非严格遵守形式规范。提交消息风格不统一，文档跟随特性而非先于特性，部分 PR 标题极简（"fix"、"bugfix"）。

**证据：**
- 提交消息有至少 5 种不同风格共存（Conventional Commits、bracket-prefix、size-prefix、bare、minimalist）
- PR #1788 标题 "[WIP] fix loss oom" 仍被合并
- PR #1849 标题 "fix"，无 body，1.5 分钟内合并
- CLAUDE.md 规定 Conventional Commits，但历史合规率约 20%
- 主维护者自合并多数 PR，无正式 review 流程

**对后续开发的要求：**
- 新 PR 使用 Conventional Commits（`feat:`, `fix:`, `docs:`）
- 但不要因为历史 PR 不遵守而感到困惑
- 代码正确性 > 风格一致性

---

## 4. 架构总览

```
┌──────────────────────────────────────────────────────────┐
│                    Entry Points                          │
│              train.py / train_async.py                   │
│         parse_args() → train(args) / train_async(args)   │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│                 Ray Orchestration Layer                   │
│                                                          │
│  ┌─────────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │ RolloutManager   │  │ RayTrainGroup │  │ Placement  │  │
│  │ (Ray Actor, 0GPU)│  │ (Facade)      │  │ Groups     │  │
│  │ - data_source    │  │ - broadcast   │  │            │  │
│  │ - rollout fn     │  │   to workers  │  │            │  │
│  │ - reward fn      │  │              │  │            │  │
│  └─────────────────┘  └──────────────┘  └────────────┘  │
└────────────────────────┬─────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
┌─────────────────┐ ┌──────────────┐ ┌──────────────────┐
│ Megatron Backend │ │ SGLang       │ │ Rollout          │
│                  │ │ Backend      │ │                  │
│ - loss.py        │ │ - engine.py  │ │ - sglang_rollout │
│ - model.py       │ │ - config.py  │ │ - rm_hub/        │
│ - actor.py       │ │              │ │ - filter_hub/    │
│ - update_weight/ │ │              │ │ - data_source.py │
│ - megatron_to_hf/│ │              │ │                  │
│ - checkpoint.py  │ │              │ │                  │
└─────────────────┘ └──────────────┘ └──────────────────┘
          │              │              │
          ▼              ▼              ▼
┌──────────────────────────────────────────────────────────┐
│                    Utilities Layer                        │
│                                                          │
│  arguments.py | types.py | ppo_utils.py | async_utils.py │
│  misc.py (load_function, SingletonMeta, Box)             │
│  logging_utils.py | metric_utils.py | mask_utils.py      │
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│                    Plugins (slime_plugins/)               │
│                                                          │
│  mbridge/          - Weight mapping adapters             │
│  models/           - Custom Megatron model specs         │
│  rollout_buffer/   - External rollout buffer server      │
└──────────────────────────────────────────────────────────┘
```

**依赖方向**：严格自顶向下。Entry Points → Ray → Backends/Rollout → Utils。Plugins 是独立包，通过 `load_function()` 或 Megatron 原生机制加载。

**唯一的层违规**：`rollout.py` 直接导入 `sglang.srt.constants`（SGLang 内部常量），泄漏了对推理后端内部实现的感知。

---

## 5. 模块边界

### 核心模块（不可随意修改）

| 模块 | 行数 | 变更次数 | 主要所有者 | 风险 |
|------|------|---------|-----------|------|
| `slime/utils/arguments.py` | 1841 | 210 | zhuzilin | 所有组件的配置中心，修改影响全局 |
| `slime/ray/rollout.py` | 1284 | 158 | zhuzilin | 单点 Ray actor 瓶颈，协调所有 rollout/推理 |
| `slime/backends/megatron_utils/loss.py` | 1212 | 75 | zhuzilin, LiLei | 零损失保护不可移除，算法核心 |
| `slime/backends/megatron_utils/actor.py` | 621 | 130 | zhuzilin | 训练 actor 生命周期，权重备份/恢复 |
| `slime/backends/megatron_utils/update_weight/` | ~1000 | 高 | Nan, zhuzilin | NCCL 权重同步，死锁敏感 |
| `slime/utils/types.py` | ~200 | 中 | - | Sample 是核心数据类型，序列化协议 |

### 扩展模块（设计为可扩展）

| 模块 | 接口签名 | 加载方式 |
|------|---------|---------|
| Reward 函数 | `async rm(args, sample) → float` | `--custom-rm-path` |
| Rollout 函数 | `generate_rollout(args, rollout_id, data_source, evaluation) → RolloutFnTrainOutput` | `--rollout-function-path` |
| Loss 函数 | `fn(args, batch, logits, sum_of_sample_mean) → (loss, dict)` | `--custom-loss-function-path` |
| Generate 函数 | `async fn(args, sample, sampling_params, evaluation) → Sample` | `--custom-generate-function-path` |
| Data Source | `class(args)` with `get_samples/add_samples/save/load/__len__` | `--data-source-path` |
| Dynamic Filter | `fn(args, samples) → DynamicFilterOutput` | `--dynamic-sampling-filter-path` |
| Weight Converter | `convert_xxx_to_hf(args, name, param) → list[tuple[str, Tensor]]` | 内部字符串匹配调度 |
| Model Spec | `get_xxx_spec(args, config, vp_stage) → TransformerLayerSpec` | `--spec` + `import_module` |
| mbridge Adapter | `class(LLMBridge)` with `@register_model` | Megatron Bridge 框架 |

### Public API vs Internal API

| 分类 | 模块/函数 | 稳定性 |
|------|---------|--------|
| **Public** | 所有 `--custom-*-path` 接口签名 | 高（有 contract tests） |
| **Public** | `Sample` dataclass 字段 | 高（有序列化兼容性） |
| **Public** | `RolloutFnTrainOutput/RolloutFnEvalOutput` | 高（有 legacy 包装器） |
| **Public** | `DynamicFilterOutput` | 高（有 legacy 包装器） |
| **Public** | CLI 参数名 | 高（用户脚本依赖） |
| **Internal** | `RolloutManager` 内部方法 | 低（频繁重构） |
| **Internal** | `loss.py` 内部函数 | 低（算法迭代快） |
| **Internal** | Weight sync 管道细节 | 低（性能优化频繁） |
| **Internal** | `GenerateState` singleton | 低（实现细节） |

---

## 6. 已识别的设计模式

### 6.1 Dynamic Import / Strategy Injection (`load_function`)

**结论级别：明确事实**

**出现位置：**
- 定义：`slime/utils/misc.py:9-17`
- 使用：`slime/ray/rollout.py:360-367`（RolloutManager 初始化）
- 使用：`slime/rollout/rm_hub/__init__.py:57`（Reward 调度）
- 使用：`slime/backends/megatron_utils/loss.py:1175`（Custom loss）
- 使用：`slime/backends/megatron_utils/model_provider.py:62-81`（Model provider）
- 测试：`tests/plugin_contracts/test_plugin_path_loading_contracts.py`

**解决的问题：** 用户无需修改框架代码即可注入自定义行为。

**为什么是项目偏好的方式：** 最简单的扩展机制——无需注册、无需继承、无需配置文件。一个 Python 路径字符串就是全部。

**后续开发如何遵循：**
1. 在 `arguments.py` 的对应 `add_*_arguments()` 中添加 `--custom-xxx-path` 参数
2. 在调用点使用 `load_function(args.custom_xxx_path)` 当路径非空时
3. 在 `tests/plugin_contracts/` 中添加签名验证测试

**不应该怎么用：**
- 不要引入 entry_points 或自动扫描发现
- 不要创建注册装饰器
- 不要用 ABC 约束插件接口

**证据：**
- 源码：23+ 个 `--custom-*-path` 参数，35+ 处 `load_function()` 调用
- 测试：`test_plugin_path_loading_contracts.py` 验证所有路径加载
- PR：PR #1856 review 中 zhuzilin 强制要求 "please follow the naming convention, use `--custom-xxx-function-path`"

---

### 6.2 Template Method（Training Actor）

**结论级别：明确事实**

**出现位置：**
- `slime/ray/train_actor.py:28-129`（抽象基类 `TrainRayActor`）
- `slime/backends/megatron_utils/actor.py:44`（具体实现 `MegatronTrainRayActor`）

**解决的问题：** Ray actor 生命周期（分布式启动、NUMA 绑定、进程组初始化）跨后端共享，但训练逻辑（loss 计算、模型前向）是后端特有的。

**为什么是项目偏好的方式：** `TrainRayActor.init()` 提供共享的初始化逻辑（分布式 process group 设置），抽象方法 `sleep/wake_up/train/save_model/update_weights` 由具体后端实现。

**后续开发如何遵循：** 新训练后端必须继承 `TrainRayActor` 并实现全部抽象方法。

**不应该怎么用：** 不要创建 3 层以上的继承链。

**证据：**
- 源码：`train_actor.py` 定义 5 个 `abstractmethod`（lines 101-122）
- 源码：`actor.py` 继承并实现所有抽象方法

---

### 6.3 Facade（RayTrainGroup）

**结论级别：明确事实**

**出现位置：**
- `slime/ray/actor_group.py:10-150`

**解决的问题：** 隐藏管理 N 个分布式训练 worker 的复杂性，提供单一接口。

**为什么是项目偏好的方式：** `RayTrainGroup` 将 `async_train()`、`update_weights()`、`save_model()` 广播到所有 worker，使用 `ray.get()` 收集结果。

**后续开发如何遵循：** 始终通过 `RayTrainGroup` 与训练 actor 交互，不要直接调用单个 actor。

**证据：**
- 源码：`actor_group.py:111`（`async_train`）、`:136`（`update_weights`）、`:132`（`save_model`）

---

### 6.4 Strategy（Loss Function Dispatch）

**结论级别：明确事实**

**出现位置：**
- `slime/backends/megatron_utils/loss.py:1165-1175`

**解决的问题：** 不同 RL 算法和训练模式需要不同的 loss 计算。

**为什么是项目偏好的方式：** `match args.loss_type:` 分发到 `policy_loss_function`、`value_loss_function`、`sft_loss_function` 或 `load_function(args.custom_loss_function_path)`。

**后续开发如何遵循：** 新 loss 类型必须接受 `(args, batch, logits, sum_of_sample_mean)` 并返回 `(loss, reported_loss_dict)`。

**证据：**
- 源码：`loss.py:1165-1175` match 语句
- 源码：4 个内置 loss 函数 + custom 路径

---

### 6.5 Strategy（Weight Conversion）

**结论级别：明确事实**

**出现位置：**
- `slime/backends/megatron_utils/update_weight/hf_weight_iterator_base.py:4-15`
- `slime/backends/megatron_utils/megatron_to_hf/__init__.py:36-61`

**解决的问题：** 两种从 Megatron 到 HF 的权重转换方式——直接张量操作（`raw`）vs Megatron Bridge 框架（`bridge`）。

**为什么是项目偏好的方式：** `HfWeightIteratorBase.create()` 工厂方法根据 `args.megatron_to_hf_mode` 分发。每个模型的转换器遵循 `convert_xxx_to_hf(args, name, param) → list[tuple[str, Tensor]]` 签名。

**后续开发如何遵循：**
- 新模型的 `raw` 模式：在 `megatron_to_hf/` 中添加 `convert_xxx_to_hf()` 函数，并在 `__init__.py:36-61` 的分发中注册
- 新模型的 `bridge` 模式：在 `slime_plugins/mbridge/` 中添加 `@register_model` 类

**不应该怎么用：** 不要合并两种模式为一种。它们服务于不同场景。

**证据：**
- 源码：`hf_weight_iterator_base.py` 工厂方法
- 源码：`megatron_to_hf/` 13 个模型特定转换器
- 源码：`slime_plugins/mbridge/` 8 个 bridge 适配器

---

### 6.6 Composite（ServerGroup / RolloutServer）

**结论级别：明确事实**

**出现位置：**
- `slime/ray/rollout.py:38-348`

**解决的问题：** 支持异构引擎配置（不同 TP 大小、不同 worker 类型）在单一模型部署中。

**为什么是项目偏好的方式：** `ServerGroup` 管理同质 SGLang 引擎集合。`RolloutServer` 组合多个 `ServerGroup`（如 PD 解聚的 prefill + decode）。两者都有 `offload()`/`onload()` 方法递归委托给子节点。

**证据：**
- 源码：`RolloutServer.engines` 属性跨组扁平化
- 源码：PD 解聚支持需要异构引擎组

---

### 6.7 Singleton（SingletonMeta）

**结论级别：明确事实**

**出现位置：**
- 定义：`slime/utils/misc.py:20-35`
- 使用：`GenerateState`（`slime/rollout/sglang_rollout.py:83`）
- 使用：`_TensorboardAdapter`（`slime/utils/tensorboard_utils.py:16`）
- 使用：`Timer`（`slime/utils/timer.py:15`）

**解决的问题：** 进程级状态（tokenizer、TB writer、timer）只初始化一次。

**后续开发如何遵循：** 使用 `SingletonMeta` 元类，不要自己实现 singleton 模式。提供 `clear_instances()` 方法用于测试。

**证据：**
- 源码：3 个 singleton 使用者
- `SingletonMeta` 包含 `clear_instances()` 用于测试环境重置

---

### 6.8 Memento / Backup-Restore（TensorBackuper）

**结论级别：明确事实**

**出现位置：**
- `slime/backends/megatron_utils/actor.py:95-103`

**解决的问题：** GPU 内存有限——使用 CPU 备份/恢复使单个模型服务多个角色（actor、reference、teacher、old_actor）。

**为什么是项目偏好的方式：** `weights_backuper.backup(tag)` / `weights_backuper.restore(tag)` 而非保持多个 GPU 副本。`_switch_model()` 在角色间切换。

**后续开发如何遵循：** 始终通过 `TensorBackuper` 管理模型角色切换，不要手动复制权重。

**证据：**
- 源码：5 个标签（"actor", "ref", "teacher", "old_actor", "rollout_actor"）
- 源码：`_switch_model()` 在 `actor.py:254`

---

### 6.9 Distributed Lock（Ray Lock Actor）

**结论级别：明确事实**

**出现位置：**
- `slime/ray/utils.py:38-57`
- 使用：`slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:235-249`

**解决的问题：** NCCL collective 不是线程安全的，并发 broadcast 到同一 group 会死锁。

**为什么是项目偏好的方式：** Ray actor 实现分布式互斥。Spin-wait 使用 `time.sleep(0.1)`。

**后续开发如何遵循：** NCCL broadcast 到 SGLang 引擎前必须获取 lock。不要绕过。

**证据：**
- 源码：`Lock` actor 的 acquire/release 语义
- CLAUDE.md："Add a bare `dist.barrier()` without specifying the correct process group" 是 Never Do

---

### 6.10 Backward-Compatible Wrapper

**结论级别：明确事实**

**出现位置：**
- `slime/rollout/base_types.py:19-26`（`call_rollout_fn`）
- `slime/rollout/filter_hub/base_types.py:11-19`（`call_dynamic_filter`）

**解决的问题：** 插件接口演进时保持向后兼容。

**后续开发如何遵循：** 修改返回类型时，添加类似的 `isinstance` 检查和自动包装。

**证据：**
- 测试：`test_plugin_rollout_contracts.py:90-94` 专门测试 legacy 格式
- 源码：两处独立的包装器实现

---

### 6.11 Async Bridge

**结论级别：明确事实**

**出现位置：**
- `slime/utils/async_utils.py:1-37`

**解决的问题：** 同步的 Megatron 训练代码需要调用异步的 SGLang/rollout 代码。

**为什么是项目偏好的方式：** 后台事件循环线程 + `run(coro)` 辅助函数。避免 `asyncio.run()` 嵌套问题。

**后续开发如何遵循：** 使用 `slime.utils.async_utils.run(coro)` 桥接 sync 到 async，不要自己创建事件循环。

**证据：**
- 源码：懒初始化后台线程
- CLAUDE.md："Use `slime.utils.async_utils.run(coro)` to bridge sync code to async event loop"

---

## 7. gh CLI 变更脉络分析

### 7.1 Merged PR 模式

**PR 规模分布：** 中位变更 <20 行。大 PR（1000+ LOC）几乎只来自主维护者 zhuzilin。

**审查模式：** zhuzilin 是几乎所有 PR 的唯一审批者。核心团队 PR 自合并时间通常 <30 分钟。社区 bug 修复 1-2 天。

**维护者在 review 中关注的内容（来自 PR #1856, #1788, #1567, #1518, #1516, #1538 的 review comments）：**

| 关注点 | 示例 | PR |
|--------|------|-----|
| 命名规范 | "please follow the naming convention, use `--custom-xxx-function-path`" | #1856 |
| 范围最小化 | "maybe we can simply pass the data from critic to actor and leave this change to future PRs" | #1856 |
| 不必要的代码移动 | "I wonder if some of the code movement (moving log_prob down here) is necessary" | #1788 |
| 性能 | "if we don't need to calculate the grad of entropy, do we still need to do `logits.clone()`?" | #1788 |
| 关注点分离 | "shall we move the template into sglang_rollout.py? It seems like a template that is tightly connect to http payload" | #1516 |
| early return | "It will be better if we move the early return in this function to outside" | #1538 |
| 参数组织 | "we can have a new `add_on_policy_distillation_arguments` function to manage the arguments" | #1538 |
| 数据流 | "can we pass the value_refs to actor instead of materialize it in the control process?" | #1856 |

### 7.2 Rejected PR 共同问题

从 50 个已关闭 PR 中，仅 5 个未合并：

| 原因 | PR | 教训 |
|------|-----|------|
| 被内部实现取代 | #1824 | 大特性先在 issue 中确认可行性 |
| 未经运行时验证 | #1816 | "runtime validation still needs to happen" |
| 测试/意外提交 | #1869, #1868 | 确保 PR 是完整的 |
| 不完整 PR | #1817 | 无描述、标题不清 |

### 7.3 Issue 模式

- **Question**：52%（社区使用问题和间接特性请求）
- **Bug**：40%（需要复现步骤、环境细节、日志）
- **Feature Request**：0%（CONTRIBUTING.md 明确不接受独立特性请求）

**维护者响应模式：** 经常直接修复问题而非在 issue 中讨论方案。响应时间高度可变（同天到数周）。社区互助（peer support）被鼓励。

### 7.4 Revert-First 策略

当社区贡献引入 bug 时，维护者优先 revert 而非尝试修补：
- Issue #1838 → PR #1848（revert），维护者评论："Really sorry about the bug, I've revert the #1823."
- 然后在后续 PR 中正确修复

---

## 8. 高频 Contributor 设计习惯

| Contributor | 高频修改模块 | 稳定设计习惯 | 代表 commits / PR | 对后续开发的启发 |
|---|---|---|---|---|
| **Zilin Zhu (zhuzilin)** — 734 commits | `arguments.py`(106)、`rollout.py`(86)、`loss.py`(35)、`actor.py`、Docker、docs | 架构守门人；特性提交同时更新 docs(EN+ZH)、tests、Docker、scripts；频繁内部同步 | "sync from internal" 系列, v0.2.0-v0.2.4 release | 每个特性必须包含完整的配套更新（docs、tests、scripts） |
| **fzyzcjy** — 279 commits | `arguments.py`(34)、`rollout.py`(36)、`sglang_engine.py`、scripts、Docker | 极细粒度原子提交；"Super tiny"/"Tiny" 标签标注 review 负担；主导代码质量基础设施（Ruff、pre-commit）；防御性编程 | Ruff linting 4-commit campaign, megatron bridge support | 小改进独立提交，标注 review 负担级别 |
| **Nan** — 77 commits | `update_weight/`（整个子系统）、delta compression | 性能工程方法论：检测→参数扫描→文档结果→回退失败方案；git 历史用作实验笔记 | delta-compression-feature 分支 40+ commits | 性能优化使用实验驱动方法，commit message 记录原因和数据 |
| **Chengxing Xie** — 46 commits | `sglang_engine.py`、`rollout.py`、`health_monitor.py`、fault tolerance | `[Feature]`/`[Fix]` bracket-prefix；feature-then-CI 模式（特性后紧跟 CI 测试） | health monitoring, PD disaggregation, fault tolerance CI | 新特性必须配对 CI 测试 |
| **LiLei** — 35 commits | `loss.py`(9)、`data.py`、`actor.py`、PPO | 迭代循环：implement → bug fix → CI → refactor；大特性提交（16 files, 269+249 LOC） | PPO feature lifecycle: Sep 2025 → Apr 2026 | 算法实现预期有 bug-fix 周期，一开始就写 CI |
| **Shao Tang** — 31 commits | `loss.py`、`ppo_utils.py`、type annotations、docs | 最一致的 Conventional Commits 使用者；代码质量改进者——类型标注、文档、重构 | 系统性类型标注 campaign | 代码质量改进应该小而原子化 |
| **Chen-GX** — 17 commits | `loss.py`(6)、`ppo_utils.py`、REINFORCE++ | `[feat]`/`[fix]`/`[refactor]`/`[cleanup]` bracket-prefix；实现→修复→重构→清理循环 | REINFORCE++ with CP support | 算法实现遵循实现-修复-重构周期 |

---

## 9. 推荐扩展方式

| 扩展目标 | 推荐位置 | 推荐模式 | 必须测试 | 禁止做法 |
|---|---|---|---|---|
| 新 Reward 函数 | `slime/rollout/rm_hub/` 新文件 + `__init__.py` 分发 | 纯函数 `(response, label) → float`，在 `async_rm` 中添加 `elif` 分支；或使用 `--custom-rm-path` | Plugin contract test | 不要创建 Reward 基类；不要修改 `async_rm` 签名 |
| 新 Rollout 函数 | 独立模块，通过 `--rollout-function-path` 加载 | `generate_rollout(args, rollout_id, data_source, evaluation)` 签名 | Plugin contract test + E2E | 不要修改 `sglang_rollout.py` |
| 新 Loss 类型 | 独立模块，通过 `--custom-loss-function-path` 加载 | `fn(args, batch, logits, sum_of_sample_mean) → (loss, dict)` 签名 | Unit test + E2E | 不要移除零损失保护；不要修改 `loss_function()` 分发 |
| 新模型支持 | 3 处：`megatron_to_hf/` 转换器 + `slime_plugins/models/` spec + `slime_plugins/mbridge/` adapter | 每处遵循既有签名 | Plugin contract test + E2E | 不要在单个 PR 中做，分 3 个 PR |
| 新 CLI 参数 | `arguments.py` 对应的 `add_*_arguments()` 闭包 + `slime_validate_args()` | `parser.add_argument("--kebab-case", ...)` | 检查 `slime_validate_args()` | 不要在 validate 之外修改 args；不要创建新的参数文件 |
| 新 Dynamic Filter | 独立模块，通过 `--dynamic-sampling-filter-path` | `fn(args, samples) → DynamicFilterOutput` | Plugin contract test | 不要返回裸 bool（会被包装但不推荐） |
| 新 Data Source | 独立模块，通过 `--data-source-path` | 继承 `DataSource` ABC，实现 5 个方法 | Plugin contract test | 不要修改 `RolloutDataSource` |
| 新 E2E 测试 | `tests/test_xxx.py` | 声明 `NUM_GPUS`；`prepare()` + `execute()` 模式 | CI 标签触发 | 不要在 E2E 中使用 pytest fixture |
| 新 Plugin Contract Test | `tests/plugin_contracts/test_plugin_xxx_contracts.py` | 使用 `_shared.py` 的 `install_stubs()`；验证签名和返回类型 | 自动运行 | 不要依赖 GPU |
| 新文档 | `docs/en/` + `docs/zh/` 同时更新 | Sphinx RST 或 MD | 本地构建验证 | 不要只写一种语言 |
| 新依赖 | 先在 issue/PR 中讨论 | 可选依赖在函数内导入 | pre-commit | 不要添加到核心依赖除非绝对必要 |

---

## 10. 不应破坏的不变量

### 10.1 零损失保护

```python
# slime/backends/megatron_utils/loss.py:973-974, 1187-1188
loss += 0 * logits.sum()
```

**原因：** 在 Context Parallelism 下，某些 CP rank 可能没有有效 token，导致 `loss` 不参与计算图。如果 `logits` 没有梯度流，allreduce 操作会因部分 rank 缺失而死锁。`0 * logits.sum()` 确保所有 rank 的 `logits` 都参与梯度计算。

**CLAUDE.md 明确禁止移除此保护。**

### 10.2 NCCL Lock 保护

所有 NCCL broadcast 到 SGLang 引擎前必须获取 Lock actor（`slime/ray/utils.py:38-57`）。并发 broadcast 到同一 group 会死锁。

### 10.3 Offload/Onload 顺序

```
train offloads → rollout onloads → generate → rollout offloads → train onloads
```

Process groups 在 offload 前销毁，在 onload 后重建（`reloadable_process_group.py`）。

### 10.4 Process Group 必须指定

`dist.barrier()` 必须指定 `group=` 参数。裸 `dist.barrier()` 会使用默认 group，在 slime 的多 group 环境中可能死锁。

### 10.5 Plugin 接口签名

以下签名由 plugin contract tests 保护，修改需要同步更新测试：

| 接口 | 签名 | 测试 |
|------|------|------|
| Rollout 函数 | 前 4 个参数 `(args, rollout_id, data_source, evaluation)` | `test_plugin_rollout_contracts.py` |
| Generate 函数 | 前 3 个参数 `(args, sample, sampling_params)` + 可选 `evaluation` | `test_plugin_generate_contracts.py` |
| RM 函数 | 前 2 个参数 `(args, sample)` | `test_plugin_path_loading_contracts.py` |
| Dynamic Filter | 前 2 个参数 `(args, samples)` | `test_plugin_path_loading_contracts.py` |

### 10.6 Sample 序列化兼容性

`Sample.from_dict()` 通过 `setattr` 保留未知键（前向兼容）。`Sample.to_dict()` 处理嵌套 dataclass 和 Enum 序列化。不要破坏此协议。

### 10.7 CI 模板驱动

CI workflow YAML 由 `.github/workflows/pr-test.yml.j2` Jinja2 模板生成。**编辑模板，不要编辑生成的 YAML**。生成命令：`python .github/workflows/generate_github_workflows.py`。

---

## 11. 常见反模式

### 11.1 大而杂的 PR

**表现：** 单个 PR 包含多个不相关的变更，修改核心模块同时添加新特性。

**为什么不符合本项目：** PR #1856 review 中 zhuzilin 明确建议 "maybe we can simply pass the data from critic to actor and leave this change to future PRs"。项目中位 PR <20 行。

**维护者证据：** PR #1856 review comment；CONTRIBUTING.md 推荐小范围 PR

**正确做法：** 一个 PR 一个目的。如果涉及核心模块修改，单独 PR。

**PR 自查问题：**
- 这个 PR 能用一句话描述吗？
- 如果拆成两个 PR，第一个还能独立合并吗？
- 是否修改了与主要目的无关的核心模块？

---

### 11.2 绕过 `load_function()` 插件机制

**表现：** 在核心代码中硬编码自定义实现，而非通过 `--custom-*-path` + `load_function()` 注入。

**为什么不符合本项目：** 项目的核心扩展哲学是"More like Flask than Django"——所有自定义行为通过 CLI 参数指定的 Python 路径加载。

**维护者证据：** PR #1856 中 zhuzilin 强制命名规范 "--custom-xxx-function-path"

**正确做法：** 添加 `--custom-xxx-path` 参数 + `load_function()` 调用。

**PR 自查问题：**
- 这个功能是否可以作为外部函数通过 `--custom-*-path` 加载？
- 是否修改了 rm_hub/`__init__.py` 的分发逻辑而不是添加 custom path？

---

### 11.3 引入不必要的抽象层

**表现：** 创建抽象基类、注册表、工厂类来"统一"已有的简单函数接口。

**为什么不符合本项目：** 项目偏好组合而非继承，偏好纯函数而非类层次。CONTRIBUTING.md 明确拒绝"design/abstraction proposals"。

**维护者证据：** CONTRIBUTING.md："Examples of changes currently outside this scope: ... Design/abstraction proposals"

**正确做法：** 用函数，不用类。用参数传递，不用依赖注入框架。

**PR 自查问题：**
- 新增的类能否替换为函数？
- 抽象基类是否有 >2 个实现？如果只有 1-2 个，不需要抽象。
- 维护者是否需要理解新的继承链才能 review？

---

### 11.4 修改核心模块但不说明影响

**表现：** 修改 `arguments.py`、`loss.py`、`rollout.py` 或 `update_weight/` 但 PR 描述中没有解释影响范围。

**为什么不符合本项目：** CLAUDE.md 将这些列为 "Ask First" 模块。维护者在 review 中关注影响范围（PR #1856 中关于数据流的讨论）。

**正确做法：** PR 描述中明确列出：修改了什么、不修改什么、影响范围、兼容性。

**PR 自查问题：**
- 是否修改了 CLAUDE.md "Ask First" 列表中的模块？
- PR 描述是否包含"这不影响 X"？
- 是否有 CI 覆盖受影响的路径？

---

### 11.5 忽略向后兼容性

**表现：** 修改插件接口签名、删除 CLI 参数、改变 Sample 字段而不提供兼容层。

**为什么不符合本项目：** 项目有 `call_rollout_fn()` 和 `call_dynamic_filter()` 兼容包装器，有 `Sample.from_dict()` 前向兼容，有 plugin contract tests。

**维护者证据：** Plugin contract tests 专门测试 legacy 格式

**正确做法：** 添加兼容包装器（如 `call_rollout_fn` 的模式）。在 plugin contract tests 中添加 legacy 测试。

**PR 自查问题：**
- 修改是否影响 `--custom-*-path` 加载的外部函数？
- Plugin contract tests 是否仍然通过？
- 旧版本的自定义函数能否不修改就继续工作？

---

### 11.6 在 loss 计算中引入 GPU-CPU 同步

**表现：** 在 loss 函数或前向传播热路径中使用 `.item()`、`.tolist()`、`print(tensor)`。

**为什么不符合本项目：** PR #1788 review 中维护者质疑不必要的 `logits.clone()`。CLAUDE.md 明确禁止 GPU-CPU sync。

**正确做法：** 使用 `tensor.detach()` 而非 `.item()`。批量操作，不要 Python 循环。

**PR 自查问题：**
- 新代码是否在训练循环中调用 `.item()` 或 `.tolist()`？
- 是否在张量上使用 Python `for` 循环？

---

### 11.7 直接编辑 CI YAML 而非模板

**表现：** 修改 `.github/workflows/pr-test.yml` 而非 `.github/workflows/pr-test.yml.j2`。

**为什么不符合本项目：** CI 是模板生成的。直接编辑 YAML 会在下次生成时被覆盖。

**正确做法：** 编辑 `.j2` 模板，然后运行 `python .github/workflows/generate_github_workflows.py`。

---

### 11.8 无测试的特性提交

**表现：** 新增功能但不包含任何测试。

**为什么不符合本项目：** PR #1816 因无运行时验证被关闭。CONTRIBUTING.md 要求可验证性。Plugin contract tests 自动运行。

**维护者证据：** PR #1816 关闭；Chengxing Xie 的 feature-then-CI 模式

**正确做法：** 新扩展点添加 plugin contract test。新特性添加 E2E test（如果需要 GPU，使用 CI 标签）。算法变更添加 unit test。

---

### 11.9 只让代码能跑，无法解释设计

**表现：** PR 没有设计说明，只有"it works"。

**为什么不符合本项目：** 维护者在 review 中关注设计原因（PR #1788 关于 log_prob 移动的必要性；PR #1538 关于 early return 偏好）。

**正确做法：** PR 描述使用下方的 PR 设计说明模板。

---

## 12. PR 设计说明模板

```markdown
# PR Design Explanation

## Problem

这个 PR 解决什么问题？（链接到 Issue）

## Scope

这个 PR 修改什么？明确不修改什么？
- 修改：
- 不修改：

## Existing Design Followed

遵循了项目中的哪些既有设计模式、模块边界或 contributor 习惯？

证据：
- `path/to/file.py:line` -- 遵循的既有模式
- PR #xxx -- 类似的先前变更

## Alternatives Considered

考虑过哪些方案？为什么没有选择？

## Final Design

最终设计是什么？为什么符合项目设计哲学？

## Compatibility

- [ ] 不影响 public API（CLI 参数、插件接口签名）
- [ ] 不影响 Sample 序列化格式
- [ ] 不影响 loss.py 零损失保护
- [ ] 不影响 NCCL 同步协议
- [ ] Plugin contract tests 通过

## Tests

- 新增/修改了哪些测试？
- CI 标签：`run-ci-xxx`
- 如何运行：`python -m pytest tests/... -v`

## Risk

维护者需要重点审查什么？
```

---

## 13. 证据索引

### 源码证据

| 证据 | 文件 | 行号 | 支撑的判断 |
|------|------|------|-----------|
| `load_function()` 实现 | `slime/utils/misc.py` | 9-17 | 3.1 轻量框架、6.1 Strategy Injection |
| `SingletonMeta` | `slime/utils/misc.py` | 20-35 | 6.7 Singleton |
| `Box` 包装器 | `slime/utils/misc.py` | 97-103 | 3.5 性能意识 |
| `call_rollout_fn()` 兼容包装 | `slime/rollout/base_types.py` | 19-26 | 3.4 向后兼容、6.10 Wrapper |
| `call_dynamic_filter()` 兼容包装 | `slime/rollout/filter_hub/base_types.py` | 11-19 | 3.4 向后兼容、6.10 Wrapper |
| 零损失保护 | `slime/backends/megatron_utils/loss.py` | 973-974, 1187-1188 | 10.1 零损失保护 |
| Loss dispatch | `slime/backends/megatron_utils/loss.py` | 1165-1175 | 6.4 Strategy |
| `TrainRayActor` 抽象方法 | `slime/ray/train_actor.py` | 101-122 | 6.2 Template Method |
| `RayTrainGroup` facade | `slime/ray/actor_group.py` | 10-150 | 6.3 Facade |
| `Lock` actor | `slime/ray/utils.py` | 38-57 | 6.9 Distributed Lock、10.2 |
| `HfWeightIteratorBase.create()` | `slime/backends/megatron_utils/update_weight/hf_weight_iterator_base.py` | 4-15 | 6.5 Strategy |
| Weight converter dispatch | `slime/backends/megatron_utils/megatron_to_hf/__init__.py` | 36-61 | 6.5 |
| `ServerGroup` / `RolloutServer` | `slime/ray/rollout.py` | 38-348 | 6.6 Composite |
| `TensorBackuper` | `slime/backends/megatron_utils/actor.py` | 95-103 | 6.8 Memento |
| `async_utils.run()` | `slime/utils/async_utils.py` | 1-37 | 6.11 Async Bridge |
| `DataSource` ABC | `slime/rollout/data_source.py` | 17-47 | 3.2 组合优先（唯一的 ABC） |
| `Sample.from_dict()` 前向兼容 | `slime/utils/types.py` | 129-141 | 10.6 序列化兼容 |
| 23+ custom path 参数 | `slime/utils/arguments.py` | 全文 | 3.1、6.1 |
| `slime_validate_args()` | `slime/utils/arguments.py` | 1591+ | 3.3 集中式配置 |

### 测试证据

| 证据 | 文件 | 支撑的判断 |
|------|------|-----------|
| Plugin 签名验证 | `tests/plugin_contracts/test_plugin_rollout_contracts.py` | 10.5 签名稳定性 |
| Legacy 格式测试 | `tests/plugin_contracts/test_plugin_rollout_contracts.py:90-94` | 3.4 向后兼容 |
| 路径加载验证 | `tests/plugin_contracts/test_plugin_path_loading_contracts.py` | 6.1 load_function |
| Runtime hook 验证 | `tests/plugin_contracts/test_plugin_runtime_hook_contracts.py` | 6.1 |
| `install_stubs()` 依赖隔离 | `tests/plugin_contracts/_shared.py:22-47` | 3.7 可验证性 |
| GAE 参数化测试 | `tests/test_chunked_gae.py` | 测试模式 |

### 文档证据

| 证据 | 文件 | 支撑的判断 |
|------|------|-----------|
| "More like Flask than Django" | `CONTRIBUTING.md` | 3.1 轻量框架 |
| 同步成本约束 | `CONTRIBUTING.md` | 3.6 内部优先 |
| 可验证性要求 | `CONTRIBUTING.md` | 3.7 可验证性 |
| 非目标列表 | `CONTRIBUTING.md` | 2. 非目标 |
| "Ask First" 模块列表 | `CLAUDE.md` | 5. 模块边界 |
| Never Do 列表 | `CLAUDE.md` | 10. 不变量 |

### PR/Issue 证据

| 证据 | PR/Issue | 支撑的判断 |
|------|---------|-----------|
| 命名规范强制 | PR #1856 review | 11.2 命名规范 |
| 范围最小化 | PR #1856 review | 11.1 大 PR |
| 性能关注 | PR #1788 review | 3.5 性能意识 |
| 关注点分离 | PR #1516 review | 维护者设计偏好 |
| early return 偏好 | PR #1538 review | 维护者设计偏好 |
| 被内部实现取代 | PR #1824 关闭 | 3.6 内部优先 |
| 未验证被拒 | PR #1816 关闭 | 3.7 可验证性 |
| Revert-first 策略 | PR #1848 + Issue #1838 | 7.4 Revert 策略 |
| 非目标模型拒绝 | Issue #1885 | 2. 非目标 |

### Git 历史证据

| 证据 | 来源 | 支撑的判断 |
|------|------|-----------|
| 高频修改集中在 6 个文件 | `git log --name-only` 统计 | 5. 模块边界 |
| 提交消息 5 种风格 | `git log --oneline` 分析 | 3.8 实用主义 |
| zhuzilin 占 >50% commits | `git shortlog -sn` | 3.6 内部优先 |
| 双语文档成对更新 | zhuzilin commit 历史 | 8. Contributor 习惯 |
| feature-then-CI 模式 | Chengxing Xie commit 历史 | 8. Contributor 习惯 |
| delta compression 实验方法 | Nan commit 历史 | 8. Contributor 习惯 |
| PPO 实现-修复-重构周期 | LiLei commit 历史 | 8. Contributor 习惯 |

### gh CLI 命令

| 命令 | 目的 |
|------|------|
| `gh repo view --json name,owner,description,defaultBranchRef` | 仓库基本信息 |
| `gh pr list --state merged --limit 50 --json number,title,author,mergedAt,labels,additions,deletions` | Merged PR 模式分析 |
| `gh pr view <N> --json number,title,body,author,mergedAt,files,commits,comments,reviews,labels` | 关键 PR 深入分析 |
| `gh pr list --state closed --limit 50 --json number,title,author,closedAt,labels,comments,reviews` | 拒绝模式分析 |
| `gh issue list --state all --limit 100 --json number,title,author,createdAt,closedAt,labels,comments` | Issue 模式分析 |
| `gh issue view <N> --json number,title,body,comments,labels,state` | 设计讨论分析 |
| `git shortlog -sn --all` | Contributor 排名 |
| `git log --author="<X>" --stat --oneline` | 个人提交模式 |
| `git log --all --name-only --pretty=format:` | 文件变更频率 |
