# 权重同步管道

> 源码位置：`slime/backends/megatron_utils/update_weight/`
> 文件数：8 个 | 总行数：~2,100 行
> 最后更新：2026-06-13

## 1. 模块职责概述

权重同步管道负责在每次训练完成后，将 Megatron 格式的模型权重转换为 HuggingFace 格式并传输至 SGLang 推理引擎。支持三种传输模式：NCCL broadcast（标准）、delta NCCL（仅传输变化部分）、和 CUDA IPC tensor 直传（colocate 模式）。

在整体流水线中，本模块连接训练阶段和推理阶段——训练完成后、下一轮 rollout 之前执行，确保推理引擎使用最新的策略权重。

上游：`actor.py` 的 `update_weights()` 方法调用本模块。
下游：SGLang 引擎通过 `update_weights_from_distributed` / `update_weights_from_disk` / `update_weights_from_tensor` HTTP RPC 接收权重。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `__init__.py` | 0 | 空 |
| `common.py` | 237 | TP/EP 聚合、参数遍历、CPU 备份管理 |
| `hf_weight_iterator_base.py` | 29 | HfWeightIterator 抽象基类 |
| `hf_weight_iterator_bridge.py` | 112 | Bridge 模式：通过 Megatron Bridge 转换权重 |
| `hf_weight_iterator_direct.py` | 211 | Direct 模式：直接 TP 聚合 + HF 转换 |
| `update_weight_from_distributed.py` | 386 | 标准 NCCL broadcast 权重同步 |
| `update_weight_from_distributed_delta.py` | 856 | Delta 权重同步：字节级差异检测 + 稀疏传输 |
| `update_weight_from_tensor.py` | 276 | Colocate 模式：CUDA IPC tensor 直传 |

## 3. 核心数据结构与接口

### UpdateWeightFromDistributed (`update_weight_from_distributed.py`)

- **类型**：class
- **职责**：标准 NCCL broadcast 全量权重同步
- **关键字段**：
  - `rollout_engines`: `list[ActorHandle]` — SGLang 引擎的 Ray Actor 句柄
  - `rollout_engine_lock`: `ActorHandle` — 防并发广播的分布式锁
  - `weight_version`: `int` — 权重版本号（递增）
  - `update_weight_metrics`: `dict` — 性能指标（同步时间等）
- **关键方法**：
  - `connect_rollout_engines(engines, lock, ...)` — 创建 NCCL 进程组
  - `disconnect_rollout_engines()` — 销毁 NCCL 进程组
  - `update_weights()` — 执行权重同步（pause → broadcast → resume）
  - `_iter_non_expert_chunks()` — 遍历非 expert 参数（TP 聚合 + HF 转换）
  - `_iter_expert_chunks()` — 遍历 expert 参数（EP 聚合 + HF 转换）

### UpdateWeightFromDistributedDelta (`update_weight_from_distributed_delta.py`)

- **类型**：class（继承 UpdateWeightFromDistributed）
- **职责**：delta 模式权重同步——仅传输字节级变化
- **关键字段**：
  - `delta_state`: `DeltaState` — CPU pinned 快照管理
  - `transport`: `str` — "nccl" 或 "disk"
  - `encoding`: `DeltaEncoding` — INDICES / DELTAS / DELTAS_ZSTD
  - `writer`: `AsyncSafetensorsWriter` — disk 模式的后台文件写入器
- **关键方法**：
  - `_seed_snapshot()` — 首次调用时初始化 CPU 快照
  - `_pipeline_pass(chunk_iter, bucket, pbar)` — 1-step 预取流水线
  - `_flush_bucket(bucket, pbar)` — 刷写一个 bucket（NCCL broadcast 或 disk write）
  - `_publish_batch()` — disk 模式：触发引擎加载已写入的文件

### UpdateWeightFromTensor (`update_weight_from_tensor.py`)

- **类型**：class（继承 UpdateWeightFromDistributed）
- **职责**：colocate 模式，通过 CUDA IPC 直接在同 GPU 上传递 tensor 引用
- **实现**：序列化 tensor 的 `data_ptr()` 和元信息，SGLang 端直接读取 GPU 内存

### DeltaState (`update_weight_from_distributed_delta.py`)

- **类型**：class
- **职责**：管理每个参数的 CPU pinned 快照，支持异步 H2D/D2H 预取
- **关键方法**：
  - `prefetch_snapshot(named_tensors)` — 异步 H2D 预取上一版快照到 GPU
  - `compute_diffs(named_tensors, prefetched)` — 字节级比较产生 ParamDiff 列表
  - `update_snapshot_async(named_tensors)` — 异步 D2H 更新快照
  - `flush_snapshot()` — 阻塞等待所有 D2H 完成

### DeltaBucket (`update_weight_from_distributed_delta.py`)

- **类型**：dataclass
- **职责**：累积多个 EncodedChunk 到一个 flush 单元
- **关键字段**：
  - `pos_pieces`: `list[bytes]` — 位置编码字节块
  - `val_pieces`: `list[torch.Tensor]` — 值 tensor 列表
  - `params`: `list[DeltaParam]` — 每参数的解码清单
  - `byte_size`: `int` — 当前累积大小

### HfWeightIteratorDirect (`hf_weight_iterator_direct.py`)

- **类型**：class（继承 HfWeightIteratorBase）
- **职责**：raw 模式下的 TP 聚合和 HF 转换
- **关键方法**：
  - `__iter__()` — yield `(hf_name, hf_tensor)` 对
  - `_get_megatron_full_params()` — TP all-gather 获取完整参数

### HfWeightIteratorBridge (`hf_weight_iterator_bridge.py`)

- **类型**：class（继承 HfWeightIteratorBase）
- **职责**：bridge 模式下通过 Megatron Bridge 库转换

## 4. 算法与逻辑详解

### 标准全量同步流程

1. **暂停推理** (`update_weight_from_distributed.py`): `pause_generation()` → `flush_cache()`
2. **非 expert 参数传输**: 遍历 `_iter_non_expert_chunks()` — 每 chunk 做 TP all-gather → HF 转换 → NCCL broadcast
3. **expert 参数传输**: 遍历 `_iter_expert_chunks()` — EP all-gather → HF 转换 → NCCL broadcast
4. **后处理** (`update_weight_from_distributed.py`): 可选的 FP8 反量化等
5. **恢复推理**: `continue_generation()`

### Delta 同步流程

1. **首次调用**: `_seed_snapshot()` 从当前权重初始化 CPU pinned 快照，不联系引擎
2. **后续调用**: `update_weights()` 执行以下流水线：
   - **预取**: H2D 流上异步拷贝上一版快照到 GPU
   - **diff**: 字节级比较 `current_view(int_dtype) != snapshot_view(int_dtype)`
   - **编码**: `encode_indices()` 或 `encode_deltas()` 将稀疏位置打包
   - **bucket 累积**: 多个 chunk 的编码结果累积到 DeltaBucket
   - **flush**: 当 bucket 大小超过 `update_weight_buffer_size` 时刷写
   - **快照更新**: D2H 流上异步将新值写回 CPU 快照
3. **NCCL 传输**: 每次 flush 广播 `(__positions__, __values__)` + `DeltaSpec`
4. **Disk 传输**: 每次 flush 写入 safetensors 文件，sub-pass 结束时批量发布 RPC

### Delta 位置编码

| 编码模式 | 位宽 | 描述 |
|---------|------|------|
| `indices` | 4 bytes/pos | int32 绝对位置，最大兼容性 |
| `deltas` | 2 或 4 bytes/pos | uint16 间隔编码（max gap ≤ 65535 时），否则 uint32 回退 |
| `deltas_zstd` | 可变 | deltas + zstd L1 压缩，适合共享文件系统带宽 ≤ 300 MB/s |

### 关键常量与阈值

| 常量名 | 值 | 位置 | 用途 |
|--------|---|------|------|
| `update_weight_buffer_size` | 512MB | `arguments.py:482` | bucket flush 阈值 |
| `_EXPERT_SUBPASSES` | 4 | `update_weight_from_distributed_delta.py:647` | expert 参数分批次数 |
| 权重版本初始值 | 0 | `update_weight_from_distributed.py` | `weight_version` 起始 |

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Megatron 模型    │────▶│  common.py       │────▶│  hf_weight_iter  │
│                  │     │                  │     │                  │
│ TP/PP/EP 分片     │     │ all_gather_param │     │ HF 名称 + 形状   │
│ 参数             │     │ named_params     │     │ 完整 tensor      │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                                                          │
                              ┌────────────────────────────┤
                              ▼                            ▼
                    ┌──────────────────┐       ┌──────────────────┐
                    │  delta 模式       │       │  全量模式         │
                    │                  │       │                  │
                    │ bytewise diff →  │       │ NCCL broadcast   │
                    │ sparse encode → │       │ 到所有引擎        │
                    │ NCCL/disk flush │       │                  │
                    └──────────────────┘       └──────────────────┘
                              │                            │
                              ▼                            ▼
                    ┌──────────────────────────────────────────┐
                    │  SGLang 引擎                              │
                    │                                          │
                    │  update_weights_from_distributed / disk  │
                    └──────────────────────────────────────────┘
```

### 输入契约

- 调用 `update_weights()` 前必须已调用 `connect_rollout_engines()` 建立 NCCL 组
- delta 模式的首次调用仅初始化快照，不传输权重
- disk 模式需要 `--update-weight-delta-dir` 指向 trainer 和 engine 共享的文件系统

### 输出保证

- 同步完成后所有引擎的 `weight_version` 与 trainer 一致
- delta 模式的 `_checksum()` 校验保证传输无损

## 6. 关键设计决策与不变量

1. **PP-src rank 概念** — 只有 DP rank 0 + TP rank 0 的进程执行 HF 转换和 NCCL broadcast。其他 rank 仅参与 TP/EP 聚合的 collective。这最小化了转换和传输的冗余计算。

2. **expert 参数分 4 个 sub-pass** — `_EXPERT_SUBPASSES = 4` 将 expert 参数分成 4 批发布。这允许接收端（SGLang 引擎）在接收第 N+1 批的同时 apply 第 N 批，实现流水线化。

3. **H2D/D2H 双流预取** — DeltaState 使用两个 CUDA Stream（`h2d_stream` 和 `d2h_stream`）实现 chunk N+1 的快照预取与 chunk N 的 diff+encode 重叠。

4. **pinned CPU 快照** — 快照使用 `pin_memory=True` 分配，确保 H2D/D2H 拷贝使用 DMA 而非 CPU 分页路径。代价是 CPU 内存占用等于模型参数大小。

5. **AsyncSafetensorsWriter 后台写入** — disk 模式下，safetensors 编码和磁盘 I/O 在后台线程执行，不阻塞 GPU 计算。可选 zstd L1 压缩。

### 不变量

- `weight_version` 单调递增
- delta 模式下 `_snapshot_seeded == True` 后每次 `update_weights()` 都必须传输
- disk 模式的每个 version 目录在所有引擎确认后被清理（除非 `--update-weight-delta-keep-files`）

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | 首次 `_seed_snapshot()` 在 355B 模型上阻塞约 50 秒 | `update_weight_from_distributed_delta.py:617` | 首次同步延迟 |
| 2 | delta 模式不支持 colocate（CUDA IPC 使句柄直接跨进程，delta 的快照+diff 是纯开销） | `arguments.py:1921` | 互斥约束 |
| 3 | disk 模式依赖共享文件系统的写后读一致性 | `update_weight_from_distributed_delta.py` | NFS 等最终一致 FS 可能需要额外同步 |

## 8. 相关测试覆盖

### 直接测试

| 测试文件 | 测试焦点 |
|---------|---------|
| `tests/plugin_contracts/` | 权重同步接口契约 |

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| E2E GPU 测试 | 训练后权重同步 → 推理验证一致性 |
| CI 精度测试（`run-ci-precision`） | 多步训练后检查权重版本匹配 |
