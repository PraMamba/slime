# Ray 编排层

> 源码位置：`slime/ray/`
> 文件数：8 个 | 总行数：1,916 行
> 最后更新：2026-06-13

## 1. 模块职责概述

Ray 编排层是 slime 的分布式调度中枢，负责 GPU 资源分配（placement group）、训练 Actor 组管理（RayTrainGroup）、以及推理引擎协调（RolloutManager）。它是训练和推理两大子系统之间的桥梁。

在整体流水线中，本模块处于最顶层——由 slime 入口脚本直接调用，协调下游所有模块的生命周期和数据流转。

上游：slime 入口脚本（如 `scripts/run-qwen3-4B.sh` 通过 Python 入口调用 `placement_group.py`）。
下游：管理 `MegatronTrainRayActor`（训练后端）和 `SGLangEngine`（推理后端）。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `__init__.py` | 0 | 空 |
| `rollout.py` | 1325 | RolloutManager：推理协调、数据转换、训练数据分发 |
| `placement_group.py` | 207 | GPU 资源分配：placement group 创建、Actor/引擎实例化 |
| `actor_group.py` | 158 | RayTrainGroup：训练 Actor 组的广播操作封装 |
| `train_actor.py` | 128 | TrainRayActor 基类：GPU 绑定、分布式初始化 |
| `utils.py` | 56 | Ray 工具：GPU 映射、Lock Actor |
| `rollout_validation.py` | 32 | ServerGroup GPU 索引验证 |
| `ray_actor.py` | 10 | RayActor 基类（极简） |

## 3. 核心数据结构与接口

### RolloutManager (`rollout.py`)

- **类型**：`@ray.remote` class
- **职责**：推理侧的中心协调器
- **关键字段**：
  - `servers`: `dict[str, RolloutServer]` — 按模型名索引的推理服务器集合
  - `data_source`: `DataSource` — rollout 数据管理
  - `generate_rollout`: `Callable` — 动态加载的 rollout 函数
  - `rollout_engine_lock`: `Lock` — 防并发权重更新
  - `_health_monitors`: `list[RolloutHealthMonitor]` — 引擎健康监控
- **关键方法**：
  - `generate(rollout_id)` — 执行一次 rollout：生成 → 奖励 → 转换训练数据 → DP 分发
  - `eval(rollout_id)` — 执行评估 rollout
  - `get_updatable_engines_and_lock()` — 返回可更新的引擎列表和锁
  - `recover_updatable_engines()` — 恢复死掉的推理引擎
  - `offload()` / `onload()` / `onload_weights()` / `onload_kv()` — colocate 内存管理
  - `_convert_samples_to_train_data(samples)` — Sample 列表转训练数据字典
  - `_split_train_data_by_dp(data)` — 按 DP rank 分片训练数据

### RolloutServer (`rollout.py`)

- **类型**：dataclass
- **职责**：一个模型的所有推理引擎 + 路由器
- **关键字段**：
  - `server_groups`: `list[ServerGroup]` — 该模型的引擎组列表
  - `router_ip` / `router_port` — sglang_router 地址
  - `update_weights`: `bool` — 是否接受权重更新
- **关键方法**：
  - `recover()` — 恢复所有 group 中的死引擎
  - `offload()` / `onload()` / `onload_weights()` / `onload_kv()` — 分阶段内存管理

### ServerGroup (`rollout.py`)

- **类型**：dataclass
- **职责**：一组同构 SGLang 引擎
- **关键字段**：
  - `all_engines`: `list` — 引擎 Actor 列表（None 表示已死）
  - `num_gpus_per_engine`: `int` — TP 大小
  - `worker_type`: `str` — "regular" / "prefill" / "decode" / "encoder" / "placeholder"
  - `needs_offload`: `bool` — GPU 是否与 Megatron 重叠
  - `rank_offset` / `gpu_offset` — 在 placement group 中的偏移量
- **关键方法**：
  - `start_engines(port_cursors)` — 创建 Ray Actor、分配端口、调用 `engine.init()`
  - `offload()` / `onload(tags)` — 单 group 的内存管理

### RayTrainGroup (`actor_group.py`)

- **类型**：class
- **职责**：封装对训练 Actor 组的广播操作
- **关键方法**：
  - `init(args, role, ...)` — 初始化所有 Actor 并返回 start_rollout_id
  - `train(rollout_id, rollout_data_refs, ...)` — 向所有 Actor 发送训练指令
  - `update_weights()` — 向所有 Actor 发送权重同步指令
  - `save_model(rollout_id)` — 向所有 Actor 发送保存指令
  - `sleep()` / `wake_up()` — colocate 模式的 offload/onload

### TrainRayActor (`train_actor.py`)

- **类型**：class（继承 RayActor）
- **职责**：训练 Actor 基类，提供 GPU 绑定和基础生命周期
- **关键方法**：
  - `init(args, role, with_ref, with_opd_teacher)` — 设置 GPU、环境变量、分布式初始化
  - `get_local_gpu_id()` → `int` — 获取本 Actor 的物理 GPU ID

### placement_group.py 入口函数

- `create_placement_groups(args)` — 创建 Ray placement group（PACK 策略）
- `create_training_models(args, pg)` — 实例化 RayTrainGroup（actor + 可选 critic）
- `create_rollout_manager(args, pg)` — 实例化 RolloutManager

### Lock (`utils.py`)

- **类型**：`@ray.remote` class
- **职责**：分布式锁，防止并发 NCCL broadcast
- **方法**：`acquire()` / `release()`

## 4. 算法与逻辑详解

### 训练循环编排（由入口脚本驱动）

```
for rollout_id in range(num_rollout):
    # 1. Rollout
    if colocate:
        train_group.sleep()
        rollout_manager.onload()
    data_refs = rollout_manager.generate(rollout_id)

    # 2. Train
    if colocate:
        rollout_manager.offload()
        train_group.wake_up()
    train_group.train(rollout_id, data_refs)

    # 3. Weight sync
    train_group.update_weights()

    # 4. Eval / Save (可选)
    if should_eval: rollout_manager.eval(rollout_id)
    if should_save: train_group.save_model(rollout_id)
```

### Placement Group 创建 (`placement_group.py:207`)

1. **计算资源需求**: actor GPUs + critic GPUs + rollout GPUs
2. **创建 bundle**: 每个 GPU 一个 bundle，PACK 策略优先同节点
3. **排序**: 按节点 IP + GPU ID 排序，确保确定性分配
4. **返回**: `(pg, reordered_bundle_indices, reordered_gpu_ids)`

### RolloutManager.generate() 流程 (`rollout.py:489`)

1. **数据获取** (`rollout.py:578`): `_get_rollout_data()` → 调用 `generate_rollout()` 或加载 debug 数据
2. **rollout_id 验证** (`rollout.py:603`): `_validate_rollout_id_annotated()` 检查 compact rollout 的 id 一致性
3. **调试保存** (`rollout.py:496`): 可选的 `save_debug_rollout_data()`
4. **日志** (`rollout.py:497`): `_log_rollout_data()` 记录 response 长度、奖励统计等
5. **训练数据转换** (`rollout.py:501`): `_convert_samples_to_train_data()` 提取 tokens/rewards/loss_masks 等
6. **DP 分发** (`rollout.py:502`): `_split_train_data_by_dp()` 按 DP rank 分片，每片用 `ray.put()` 存储

### _convert_samples_to_train_data 详解 (`rollout.py:656`)

核心数据提取：
- `tokens` — 每个 sample 的 token 列表
- `response_lengths` / `rewards` / `truncated` — 标量信息
- `loss_masks` — 每 sample 的 per-token mask
- `rollout_mask_sums` — per-rollout 的 mask 总和（用于 loss 归约分母）
- `rollout_ids` — 每个 sample 所属的 rollout 执行 ID
- 可选字段：`rollout_log_probs`、`teacher_log_probs`、`rollout_routed_experts`

### 关键常量与阈值

| 常量名 | 值 | 位置 | 用途 |
|--------|---|------|------|
| `NOSET_VISIBLE_DEVICES_ENV_VARS_LIST` | 3 个变量 | `utils.py` | 防止 CUDA_VISIBLE_DEVICES 被 Ray 覆盖 |
| rollout 引擎 GPU 分配 | `0.2` GPU | `rollout.py:110` | 每个引擎 Actor 请求的 Ray GPU 资源 |
| 路由器启动等待 | `3` 秒 | `rollout.py:999` | 路由器进程启动后的 sleep |

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  入口脚本         │────▶│  placement_group │────▶│  RayTrainGroup   │
│                  │     │                  │     │                  │
│ parse_args()     │     │ create PG →      │     │ N × MegatronTrain│
│ launch Ray       │     │ create models →  │     │ RayActor         │
│                  │     │ create rollout   │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  RolloutManager  │
                    │                  │
                    │  ┌────────────┐  │
                    │  │RolloutServer│  │
                    │  │ ┌────────┐ │  │
                    │  │ │ Engine │ │  │
                    │  │ └────────┘ │  │
                    │  └────────────┘  │
                    └──────────────────┘
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
      ┌──────────────────┐     ┌──────────────────┐
      │  generate()      │     │  _split_by_dp()  │
      │                  │     │                  │
      │  list[Sample]    │     │  per-DP rollout  │
      │                  │     │  data (Ray Box)  │
      └──────────────────┘     └──────────────────┘
```

### 输入契约

- `placement_group.py` 要求 `args.actor_num_nodes`、`args.actor_num_gpus_per_node`、`args.rollout_num_gpus` 已设置
- `RolloutManager.__init__()` 要求 `args.rollout_function_path` 指向合法的 Python 函数路径

### 输出保证

- `generate()` 返回长度为 `dp_size` 的 `list[Box]`，每个 Box 包含该 DP rank 的训练数据
- `get_updatable_engines_and_lock()` 返回的 engines 列表中 None 表示已死引擎

## 6. 关键设计决策与不变量

1. **RolloutManager 是 `@ray.remote` Actor** — 作为中心协调器，持有所有引擎引用和数据源状态。设计上是单点，因为 DP schedule 计算和奖励后处理天然需要全局视图。

2. **ServerGroup 是 engine 组织的核心单元** — 而非 RolloutServer。同一 RolloutServer 下可以有不同 TP 大小的 group（PD 分离场景：prefill TP=2, decode TP=4）。

3. **port_cursors 跨 group 传递** — `start_engines()` 返回 `port_cursors` 给下一个 group，确保同节点上不同 group 的引擎不会竞争端口。

4. **EPD（Encoder-Decoder Disaggregation）两阶段启动** — encoder group 必须先完全启动（需要拿到 URL），然后 URL 注入 LLM group 的 `sglang_overrides`。

5. **训练数据 DP 分片基于 rollout_id** — `build_dp_schedule()` 按 `rollout_id` 分步，确保每步包含恰好 `global_batch_size` 个 rollout。支持不均匀的 per-rollout 样本数（compact/subagent 场景）。

6. **Lock 防并发 NCCL broadcast** — `rollout_engine_lock` 是一个 Ray remote Actor，用于在多个 TrainRayActor 之间协调 NCCL broadcast 的排他执行。

### 不变量

- `rollout_engines` 列表中的 None 表示该引擎已死，需要 `recover()` 恢复
- `RolloutServer.num_new_engines` 在 `update_weights` 后必须清零
- colocate 模式下 `needs_offload == True` 的 group 才参与 offload/onload

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | RolloutManager 是单 Ray Actor，无水平扩展 | `rollout.py:361` | 协调延迟随 engine 数增长 |
| 2 | `_allocate_rollout_engine_addr_and_ports_normal` 的端口分配在引擎重启时可能与 Ray 端口冲突 | `rollout.py:862` | 罕见情况下启动失败 |
| 3 | 路由器启动后硬编码 `sleep(3)` 等待 | `rollout.py:999` | 不可靠的就绪检测 |

## 8. 相关测试覆盖

### 直接测试

| 测试文件 | 测试焦点 |
|---------|---------|
| `tests/plugin_contracts/` | RayTrainGroup 接口、rollout 数据格式 |

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| E2E GPU 测试 | 完整的 placement group 创建 → 训练 → 权重同步 → rollout 循环 |
