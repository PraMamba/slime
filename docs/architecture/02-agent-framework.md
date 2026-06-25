# Agent 框架

> 源码位置：`slime/agent/`
> 文件数：4 个 | 总行数：605 行
> 最后更新：2026-06-13

## 1. 模块职责概述

Agent 框架为多轮交互式 RL 训练提供基础设施：模型输出解析（tool use / XML 格式）、代码执行沙箱（E2B）、以及多轮轨迹的 token 级管理（segment 拆分、log_prob 对齐、fan-out 样本生成）。

在整体流水线中，本模块为 `rollout/` 层的可选扩展——当用户通过 `--custom-generate-function-path` 或 `--custom-rollout-function-path` 指定多轮 agent rollout 时，rollout 函数会调用本模块的解析和轨迹管理功能。

上游：`rollout/sglang_rollout.py` 的 `generate_and_rm()` 通过 custom function 调用。
下游：生成的 `Sample` 对象（含 token segments）进入 `RolloutManager._convert_samples_to_train_data()`。

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `__init__.py` | 1 | 包初始化（仅 docstring） |
| `parsing.py` | 110 | 模型输出解析：提取 tool use 调用、XML 格式解析 |
| `sandbox.py` | 281 | 代码执行沙箱：E2B 云沙箱集成、Protocol 定义 |
| `trajectory.py` | 213 | 多轮轨迹管理：turn segment、log_prob 对齐、fan-out |

## 3. 核心数据结构与接口

### ParsedModelOutput (`parsing.py`)

- **类型**：dataclass
- **关键字段**：
  - `text`: `str` — 模型原始输出文本
  - `tool_uses`: `list[dict]` — 解析出的 tool 调用列表
- **关键方法**：
  - `parse_model_output(text)` → `ParsedModelOutput` — 主入口
  - `parse_tool_uses(text)` → `list[dict]` — JSON 格式 tool 解析
  - `parse_xml_tool_uses(text)` → `list[dict]` — XML 格式 tool 解析

### Sandbox (`sandbox.py`)

- **类型**：Protocol
- **职责**：定义代码执行沙箱接口
- **实现类**：`E2BSandbox` — 基于 E2B 云平台的沙箱实现
- **关键方法**：
  - `execute(code)` — 执行代码并返回结果

### TurnRecord / TokenSegment / TurnSegment (`trajectory.py`)

- **类型**：dataclass
- **职责**：表示多轮对话中的 token 级 segment，支持将一次 rollout 拆分为多个训练样本
- **关键函数**：
  - `make_turn_segment(...)` — 从 token 序列构建 turn segment
  - `merge_turns(segments)` — 合并相邻 turn
  - `fan_out_sample_segments(sample, segments)` — 将一个 rollout 展开为多个训练 Sample
  - `write_segment_to_sample(segment, sample)` — 将 segment 写入 Sample 的 tokens/loss_mask

## 4. 算法与逻辑详解

### 模型输出解析流程

1. **入口** (`parsing.py`): `parse_model_output(text)` 尝试提取 tool 调用
2. **JSON 模式** (`parsing.py`): `parse_tool_uses()` 查找 JSON 格式的 function call
3. **XML 模式** (`parsing.py`): `parse_xml_tool_uses()` 解析 `<tool_use>` XML 标签
4. **输出**: `ParsedModelOutput` 包含原始文本和提取的 tool 调用列表

### 多轮轨迹 fan-out

1. **构建 segments**: 每轮对话（user→model→tool→model→...）被拆分为 `TurnSegment`
2. **log_prob 对齐**: `_output_log_probs()` 从完整序列的 log_probs 中提取每个 turn 的切片
3. **fan-out**: `fan_out_sample_segments()` 将一个完整轨迹 Sample 拆分为多个训练 Sample，每个 Sample 对应轨迹的一个 prefix（即 turn 1, turn 1+2, turn 1+2+3, ...）
4. **共享 rollout_id**: 所有 fan-out 的 Sample 共享同一 `rollout_id`，确保损失归约正确计数

## 5. 数据流（输入/输出）

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  SGLang 生成输出  │────▶│  agent/          │────▶│  RolloutManager  │
│                  │     │                  │     │                  │
│ 模型文本 + tool  │     │ 解析 → 执行 →    │     │ list[Sample]     │
│ 调用请求         │     │ 多轮拼接 → fan-out│     │ (带 rollout_id)  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

### 输入契约

- 模型输出文本需包含可识别的 tool 调用标记（JSON 或 XML 格式）
- E2B 沙箱需要有效的 API key（通过环境变量）

### 输出保证

- fan-out 生成的所有 Sample 共享相同 `rollout_id`
- 每个 Sample 的 `tokens` 和 `loss_mask` 长度一致

## 6. 关键设计决策与不变量

1. **Protocol 定义沙箱接口而非抽象基类** — 允许任何实现 `execute()` 的对象作为沙箱，不强制继承关系。

2. **fan-out 使用 prefix 策略** — 每个训练 Sample 包含从开头到当前 turn 的完整 prefix，而非单独的 turn。这使得每个 Sample 都是独立的训练输入，不需要外部上下文。

### 不变量

- `_common_prefix_len()` 始终返回两个 token 序列的最长公共前缀长度
- fan-out 生成的 Sample 数量等于轨迹中的 turn 数

## 7. 已知问题与限制

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| 1 | E2BSandbox 依赖外部云服务，无离线 fallback | `sandbox.py` | 需要网络连接和 API key |

## 8. 相关测试覆盖

### 直接测试

无直接单元测试。

### 间接测试

| 测试文件 | 覆盖方式 |
|---------|---------|
| `examples/multi_agent/` 示例 | 通过多轮 agent 示例间接测试解析和轨迹管理 |
