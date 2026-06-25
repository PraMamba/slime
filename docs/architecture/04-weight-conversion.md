# 权重格式转换

> 源码位置：`slime/backends/megatron_utils/megatron_to_hf/` + `kernels/` + `megatron_patch/`
> 文件数：~20 个 | 总行数：~2,700 行
> 最后更新：2026-06-13

## 1. 模块职责概述

权重格式转换模块负责将 Megatron-LM 的分布式并行格式权重（TP/PP/EP 分片）转换为 HuggingFace 标准格式，以供 SGLang 推理引擎加载。同时包含 FP8/INT4 量化内核和后处理器，以及 Megatron 内部的梯度合并补丁。

在整体流水线中，本模块处于权重同步管道的上游——每次训练完成后，`update_weight/` 模块调用本模块的转换器将当前 Megatron 参数映射为 HF 参数名和布局。

上游：`update_weight/hf_weight_iterator_direct.py` 和 `hf_weight_iterator_bridge.py` 调用 `convert_to_hf()`。
下游：转换后的 HF 格式权重被 `update_weight_from_distributed.py` 通过 NCCL 广播至 SGLang。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| **megatron_to_hf/** | | |
| `__init__.py` | 89 | 转换器注册表、`convert_to_hf()` 分发入口 |
| `qwen2.py` | 71 | Qwen2 权重转换 |
| `qwen3_5.py` | 193 | Qwen3.5 转换（含 MTP 层处理） |
| `qwen3_next.py` | 194 | Qwen3-Next 转换（含 MTP 层处理） |
| `qwen3moe.py` | 117 | Qwen3 MoE 转换 |
| `qwen3_vl.py` | 96 | Qwen3-VL 视觉语言模型转换 |
| `deepseekv3.py` | 151 | DeepSeek-V3 转换 |
| `glm4.py` | 75 | GLM-4 转换 |
| `glm4moe.py` | 139 | GLM-4 MoE 转换 |
| `gpt_oss.py` | 105 | GPT-OSS 转换 |
| `llama.py` | 53 | LLaMA 转换 |
| `mimo.py` | 75 | MIMO 转换（复用 qwen2 + 自定义 MTP） |
| **processors/** | | |
| `__init__.py` | 18 | 量化后处理分发 |
| `padding_remover.py` | 12 | 参数名前缀去除 |
| `quantizer_compressed_tensors.py` | 295 | INT4 GPTQ 风格量化（WQLinear_GEMM 打包） |
| `quantizer_fp8.py` | 113 | FP8 逐块量化（使用 Triton 内核） |
| **kernels/** | | |
| `fp8_kernel.py` | 79 | FP8 Triton blockwise cast 内核 |
| `int4_qat/fake_int4_quant_cuda.cu` | 368 | INT4 QAT CUDA 内核（1x32/32x1/common 量化） |
| `int4_qat/setup.py` | 51 | CUDA 扩展编译配置 |
| **megatron_patch/** | | |
| `__init__.py` | 1 | 重导出 |
| `megatron_chunked_grad_coalesce_patch.py` | 146 | Megatron 梯度合并补丁（FSDP 兼容） |
| **其他** | | |
| `sglang.py` | 43 | SGLang 工具函数重导出（量化/序列化相关） |
| `misc_utils.py` | 5 | `strip_param_name_prefix()` |
| `hf_checkpoint_saver.py` | 199 | HF 格式 checkpoint 保存（safetensors 分片写入） |

## 3. 核心数据结构与接口

### 转换器函数签名（统一模式）

每个模型的转换器遵循相同签名：
```
def convert_XXX_to_hf(name, megatron_model, args, hf_config, num_query_groups, ...)
    -> Iterator[tuple[str, torch.Tensor]]
```
- **输入**：Megatron 参数名、模型对象、配置
- **输出**：`(hf_param_name, hf_tensor)` 迭代器，逐参数 yield

### convert_to_hf (`megatron_to_hf/__init__.py`)

- **类型**：函数
- **职责**：根据 `model_name` 分发到具体转换器
- **模型名映射**：
  - `qwen2forcastlm` → `convert_qwen2_to_hf`
  - `glm4forcaustlm` → `convert_glm4_to_hf`
  - `deepseekv3forcaustlm` → `convert_deepseekv3_to_hf`
  - 等 12 个映射

### WQLinear_GEMM (`quantizer_compressed_tensors.py`)

- **类型**：class（辅助量化打包）
- **职责**：将 FP16/BF16 权重打包为 INT4 GPTQ 格式（qweight/qzeros/scales）

### save_hf_model_direct (`hf_checkpoint_saver.py`)

- **类型**：函数
- **职责**：在 TP/PP 并行下安全保存 HF 格式 checkpoint
- **实现**：仅 PP 最后一级 + TP rank 0 + DP rank 0 执行实际写入

## 4. 算法与逻辑详解

### Megatron → HF 权重转换流程

1. **调用入口** (`__init__.py:89`): `convert_to_hf()` 根据 `model_name.lower()` 查表
2. **TP 聚合** (`hf_weight_iterator_direct.py`): 通过 `all_gather_param()` 将 TP 分片聚合为完整参数
3. **名称映射**: 各转换器将 Megatron 参数名（如 `decoder.layers.0.self_attention.linear_qkv.weight`）映射为 HF 名（如 `model.layers.0.self_attn.q_proj.weight`）
4. **QKV 拆分**: 大多数模型将 Megatron 的融合 QKV 权重拆分为独立的 Q/K/V 投影
5. **Gate-Up 拆分**: MLP 的融合 `linear_fc1` 拆分为 `gate_proj` + `up_proj`
6. **MoE 处理**: MoE 模型需额外处理 `experts.local_experts.N.` → `experts.N.` 的路径转换
7. **MTP 层处理** (`qwen3_5.py:44`, `qwen3_next.py:44`): Multi-Token Prediction 层的独立转换逻辑
8. **后处理** (`processors/__init__.py:18`): 可选的 FP8/INT4 量化后处理

### FP8 量化内核

1. **Triton 实现** (`fp8_kernel.py:79`): `blockwise_cast_to_fp8_triton()` 按 128 元素 block 做逐块 FP8 量化
2. **Scale 计算**: 每个 block 取 `amax`，除以 `fp8_max`（448.0 for E4M3）得到缩放因子

### INT4 CUDA 量化内核

1. **三种模式** (`fake_int4_quant_cuda.cu`):
   - `1x32`: 每个元素独立量化（group_size=1）
   - `32x1`: 每 32 个元素共享一个 scale（group_size=32）
   - `common`: 通用 group_size
2. **Warp Reduce**: 使用 `__shfl_down_sync` 做 warp 级 min/max 归约

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Megatron 模型    │────▶│  megatron_to_hf  │────▶│  update_weight   │
│                  │     │                  │     │                  │
│ TP/PP 分片参数    │     │ all_gather →     │     │ HF 格式 tensor   │
│ 融合 QKV/MLP     │     │ 名称映射 → 拆分  │     │ NCCL broadcast   │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                              │
                              ▼ （可选）
                         ┌──────────────────┐
                         │  processors/     │
                         │                  │
                         │ FP8/INT4 量化    │
                         │ padding 去除     │
                         └──────────────────┘
```

### 输入契约

- Megatron 模型已完成 TP/PP 初始化
- `model_name` 必须在 `convert_to_hf()` 的映射表中有对应条目

### 输出保证

- 转换后的参数名和形状与 HuggingFace 模型定义一致
- 量化后的权重格式与 SGLang 加载器兼容

## 6. 关键设计决策与不变量

1. **每模型一个转换器文件** — 而非通用的参数名规则引擎。因为不同模型的 QKV 布局、MoE 结构、MTP 层处理差异显著，规则引擎的复杂度不低于独立实现。

2. **转换器返回迭代器** — yield 逐参数结果，允许调用方在接收到一个参数后立即开始传输，不需要等待所有参数转换完成。这对大模型（数百 GB）的流水线化传输至关重要。

3. **量化后处理与转换解耦** — `processors/` 作为可选后处理步骤，在转换完成后按需应用。这允许同一转换器支持 FP16/BF16/FP8/INT4 多种精度。

4. **`_cached_tensors` 全局缓存** — `megatron_to_hf/__init__.py` 中的 `_cached_tensors` dict 缓存已转换的张量。用于 MoE 模型中共享参数（如 shared_expert）只转换一次。

### 不变量

- 转换器 yield 的每个 `(name, tensor)` 中 name 唯一（同一转换批次内不重复）
- FP8 量化后的 scale tensor 命名遵循 `{param_name}_scale` 约定

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | 新模型需要手动添加转换器文件和注册表条目 | `megatron_to_hf/__init__.py` | 扩展成本 |
| 2 | INT4 CUDA 内核需要编译安装 | `kernels/int4_qat/setup.py` | 首次使用需编译 |

## 8. 相关测试覆盖

### 直接测试

| 测试文件 | 测试焦点 |
|---------|---------|
| `tests/plugin_contracts/` | 权重转换器的接口契约验证 |

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| E2E GPU 测试 | 训练 → 权重同步 → 推理验证隐式测试转换正确性 |
