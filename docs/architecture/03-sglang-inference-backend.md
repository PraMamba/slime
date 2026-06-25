# SGLang 推理后端

> 源码位置：`slime/backends/sglang_utils/`
> 文件数：4 个 | 总行数：1,055 行
> 最后更新：2026-06-13

## 1. 模块职责概述

SGLang 推理后端封装了 SGLang serving 引擎的完整生命周期管理：参数构建、进程启动、路由器注册、权重更新 RPC、健康检查、以及多模型/PD 分离等高级部署模式。

在整体流水线中，本模块处于推理基础设施层——由 `ray/rollout.py` 的 `start_rollout_servers()` 创建和管理，供 `rollout/sglang_rollout.py` 通过 HTTP 调用 `/generate` 端点执行推理。

上游：`ray/rollout.py` 的 `ServerGroup.start_engines()` 创建 `SGLangEngine` Ray Actor。
下游：`rollout/sglang_rollout.py` 通过 `http_utils.post()` 向 SGLang 发送推理请求。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `__init__.py` | 0 | 空包初始化 |
| `arguments.py` | 197 | SGLang 特有的 CLI 参数注册（`--sglang-*`）、参数验证 |
| `sglang_config.py` | 207 | SglangConfig / ModelConfig / ServerGroupConfig 多模型配置 |
| `sglang_engine.py` | 651 | SGLangEngine Ray Actor：进程启动、权重更新、缓存管理 |

## 3. 核心数据结构与接口

### SglangConfig (`sglang_config.py`)

- **类型**：dataclass
- **关键字段**：
  - `models`: `list[ModelConfig]` — 多模型配置列表
- **关键方法**：
  - `from_yaml(path)` → `SglangConfig` — 从 YAML 文件加载
  - `from_prefill_num_servers(args)` → `SglangConfig` — PD 分离快捷构建
  - `total_num_gpus` → `int` — 所有模型的 GPU 总数

### ModelConfig (`sglang_config.py`)

- **类型**：dataclass
- **关键字段**：
  - `name`: `str` — 模型名称（如 "default"、"ref"、"reward"）
  - `server_groups`: `list[ServerGroupConfig]` — 该模型的 server group 列表
  - `update_weights`: `bool` — 是否接受训练后的权重更新（ref/reward 模型设为 False）
  - `has_pd_disaggregation`: `bool` — 是否使用 prefill-decode 分离

### ServerGroupConfig (`sglang_config.py`)

- **类型**：dataclass
- **关键字段**：
  - `worker_type`: `str` — "regular" / "prefill" / "decode" / "encoder" / "placeholder"
  - `num_gpus`: `int` — 该 group 的 GPU 数量
  - `num_gpus_per_engine`: `int` — 每个引擎的 GPU 数（即 TP 大小）
  - `overrides`: `dict` — SGLang ServerArgs 的覆盖参数

### SGLangEngine (`sglang_engine.py`)

- **类型**：class (继承 RayActor)
- **关键方法**：
  - `init(dist_init_addr, port, nccl_port, ...)` — 启动 SGLang 进程、注册到路由器
  - `update_weights_from_tensor(serialized_named_tensors, ...)` — GPU-to-GPU 权重更新
  - `update_weights_from_distributed(names, dtypes, shapes, group_name, ...)` — NCCL 分布式权重更新
  - `update_weights_from_disk(model_path, ...)` — 从磁盘加载权重（含 delta 模式）
  - `release_memory_occupation()` / `resume_memory_occupation(tags)` — colocate 模式显存管理
  - `flush_cache()` — 清空 KV cache
  - `pause_generation()` / `continue_generation()` — 暂停/恢复推理（权重更新期间）
  - `health_generate(timeout)` → `bool` — 健康检查
  - `simulate_crash()` — CI 故障注入

## 4. 算法与逻辑详解

### SGLang 引擎启动流程

1. **构造** (`sglang_engine.py:100`): 记录 args、rank、worker_type、base_gpu_id
2. **init()** (`sglang_engine.py:117`): 格式化 IPv6 地址，调用 `_compute_server_args()` 构建 ServerArgs
3. **参数计算** (`sglang_engine.py:536`): `_compute_server_args()` 合并 base 参数 + `--sglang-*` CLI 参数 + per-group YAML overrides
4. **进程启动** (`sglang_engine.py:193`): `_init_normal()` → `launch_server_process()` → `multiprocessing.Process(target=launch_server)`
5. **健康等待** (`sglang_engine.py:79`): `_wait_server_healthy()` 轮询 `/health_generate` 直到 200
6. **路由器注册** (`sglang_engine.py:200`): 向 sglang_router 发送 POST `/workers` 注册当前引擎

### 权重更新 RPC 协议

三种权重更新方式共享同一 HTTP 接口模式：
- `update_weights_from_tensor`: colocate 模式，GPU 共享内存直传
- `update_weights_from_distributed`: 非 colocate 模式，NCCL broadcast
- `update_weights_from_disk`: delta 模式，从共享文件系统读 safetensors

所有更新前必须先 `pause_generation()` + `flush_cache()`，完成后 `continue_generation()`。

### 关键常量与阈值

| 常量名 | 值 | 位置 | 用途 |
|--------|---|------|------|
| `_EXTERNAL_ENGINE_SKIP_CHECK_FIELDS` | 9 个字段 | `sglang_engine.py:641` | 外部引擎不校验的参数列表 |
| 基础端口范围 | `15000` | `ray/rollout.py:168` | SGLang 引擎端口分配起点 |
| 路由器端口范围 | `3000-4000` | `ray/rollout.py:963` | sglang_router 随机端口范围 |

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  ray/rollout.py  │────▶│  sglang_engine   │────▶│  SGLang 进程      │
│                  │     │                  │     │                  │
│ ServerGroup      │     │ init() 启动进程   │     │ HTTP /generate   │
│ start_engines()  │     │ 注册路由器        │     │ /update_weights  │
└──────────────────┘     └──────────────────┘     └──────────────────┘

┌──────────────────┐     ┌──────────────────┐
│  update_weight/  │────▶│  sglang_engine   │
│                  │     │                  │
│ NCCL broadcast   │     │ update_weights_  │
│ 或 disk files    │     │ from_distributed │
└──────────────────┘     └──────────────────┘
```

### 输入契约

- `args.hf_checkpoint` 必须是合法的 HuggingFace checkpoint 路径
- 外部引擎模式下 `--rollout-external-engine-addrs` 必须提供 host:port 列表
- delta 更新时 `model_path` 目录必须对所有引擎可读

### 输出保证

- `init()` 成功后引擎 `/health_generate` 返回 200
- `update_weights_from_distributed()` 完成后引擎使用的权重版本一致

## 6. 关键设计决策与不变量

1. **SGLang 作为独立 HTTP 服务而非库调用** — 通过 `multiprocessing.Process` 启动独立进程，避免 GPU 上下文和内存管理与 Megatron 冲突。代价是每次通信有 HTTP 序列化开销。

2. **per-server-group overrides 机制** — YAML 配置中的 `overrides` 字段允许同一模型下的不同 group 使用不同 TP 大小、mem_fraction 等。这对 PD 分离场景（prefill TP=2, decode TP=4）至关重要。

3. **flush_cache 重试 60 秒** — 当有 pending 请求时 `/flush_cache` 不会返回 200。框架最多等待 60 秒，超时后抛出 `TimeoutError`。

### 不变量

- 每个 SGLangEngine 的 `node_rank == 0` 的引擎才注册到路由器、执行 API 调用
- `worker_type="placeholder"` 的 group 不创建引擎，仅占用 GPU slot

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | 引擎重启后端口分配从上次的 cursor 继续，可能与 Ray 使用的 10002-19999 冲突 | `ray/rollout.py:899` | 罕见情况下端口冲突 |
| 2 | `_wait_server_healthy` 无超时上限，引擎启动卡死会永久阻塞 | `sglang_engine.py:79` | 需要外部超时机制 |

## 8. 相关测试覆盖

### 直接测试

无直接单元测试。

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| E2E GPU 测试（`tests/test_qwen2.5_0.5B_short.py` 等） | 完整训练流程包含 SGLang 引擎启动和权重更新 |
