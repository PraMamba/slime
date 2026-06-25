# KernelWiki Training Library Analysis Report: slime

**Library**: slime (distributed RL post-training framework for LLMs)
**GitHub URL**: slimerl/slime
**Analysis Date**: 2026-05-28
**Source Path**: `/root/slime/.worktrees/source_code_analysis`
**Library Type**: **Orchestration Framework** (1 CUDA kernel, ~3 Triton kernels, 5 TileLang kernels, 0 C++ extension entry points in main build)
**Dimension Emphasis Rationale**: As an orchestration framework, Dimensions 2-4 (communication, parallelism, memory) receive deep treatment. Dimension 1 replaces kernel-by-kernel analysis with dependency graph analysis. Dimensions 5-6 (precision, profiling) are covered for slime-specific contributions.

---

## Dimension 1: Compute Kernels

### Library Type Classification

slime is an **orchestration framework** with minimal in-house GPU kernels. It contains only 1 CUDA C++ file, 1 Triton kernel file in core, and 5 TileLang kernel files in model plugins. It has zero C++ extension entry points in its main build system (the single CUDA extension uses a standalone `setup.py` that must be built separately). The vast majority of GPU compute is provided by upstream libraries: Megatron-LM, TransformerEngine, FlashAttention, PyTorch, NCCL, TileLang, NVIDIA Apex, and flash-linear-attention (fla). Slime's role is to orchestrate these libraries for RL post-training workflows, not to implement GPU kernels.

### Kernel File Census

Total kernel files: **8**
- CUDA/C++: **1 file** in `slime/backends/megatron_utils/kernels/int4_qat/`
- Triton: **2 files** -- `slime/backends/megatron_utils/kernels/fp8_kernel.py` (core), `tools/fp8_cast_bf16.py` (tooling)
- TileLang: **5 files** in `slime_plugins/models/glm5/ops/` -- `tilelang_indexer_fwd.py`, `tilelang_indexer_bwd.py`, `tilelang_sparse_mla_fwd.py`, `tilelang_sparse_mla_bwd.py`; and 1 custom autograd wrapper in `slime_plugins/models/learnable_softmax_attention.py` (delegates to FlashAttention kernels)
- Extension entry points: **1** -- `slime/backends/megatron_utils/kernels/int4_qat/setup.py` (standalone `CUDAExtension`, not wired into main `pyproject.toml`)

### In-House Kernels

| Kernel | File Path | Type | Description |
|--------|-----------|------|-------------|
| `int4_quant_1x32_kernel` / `int4_quant_32x1_kernel` / `int4_quant_common_kernel` | `slime/backends/megatron_utils/kernels/int4_qat/fake_int4_quant_cuda.cu` (lines 30-259) | CUDA C++ | Fake INT4 quantization with symmetric/asymmetric modes. Computes per-block (1x32, 32x1, or arbitrary MxN) min/max via warp shuffle reductions, then quantizes to 4-bit range with scale and zero-point output. Used during weight conversion for INT4 QAT checkpoint export. |
| `_blockwise_cast_to_fp8_triton` | `slime/backends/megatron_utils/kernels/fp8_kernel.py` (lines 24-58) | Triton | Blockwise cast of BF16/FP32 tensors to FP8 (e4m3fn) format. Computes per-block absmax, derives scale, and clamps to FP8 range. Used in FP8 weight quantization during Megatron-to-HF conversion. |
| `weight_dequant_kernel` | `tools/fp8_cast_bf16.py` (lines 14-26) | Triton | FP8 weight dequantization -- multiplies FP8 weight blocks by per-block scale factors to recover BF16 values. Used for HuggingFace checkpoint conversion from FP8 to BF16 format. |
| `tl_indexer_fwd_impl` + `clean_logits_` | `slime_plugins/models/glm5/ops/tilelang_indexer_fwd.py` (lines 13-118) | TileLang | DSA (Dynamic Sparse Attention) indexer forward pass. Computes attention-like logits between query index vectors and key index vectors with learnable head weights, producing per-token sparse selection logits. Implements batched GEMM with causal sequence masking via `cu_seqlen` bounds. |
| `tl_indexer_bwd_impl` | `slime_plugins/models/glm5/ops/tilelang_indexer_bwd.py` (lines 17-136) | TileLang | DSA indexer backward pass. Computes gradients for `dIndexQ`, `dWeights`, and `dIndexK` using three GEMM operations per block with atomic_add for scattered `dIndexK` accumulation across topk indices. |
| `sparse_mla_fwd` | `slime_plugins/models/glm5/ops/tilelang_sparse_mla_fwd.py` (lines 7-169) | TileLang | Sparse Multi-Latent Attention forward pass. Implements online softmax (FlashAttention-style) over sparse topk KV positions with split head/tail dimensions. Returns output and log-sum-exp (LSE) for backward. |
| `preprocess` + `bwd` + `postprocess` | `slime_plugins/models/glm5/ops/tilelang_sparse_mla_bwd.py` (lines 8-309) | TileLang | Sparse MLA backward pass (3-kernel pipeline). `preprocess` computes `Delta = sum(O * dO)`, `bwd` computes `dQ` and `dKV` using the derivative of softmax attention with atomic accumulation for `dKV`, `postprocess` casts accumulated FP32 `dKV` back to BF16. |
| `_LearnableSoftmaxFlashAttnVarlen` | `slime_plugins/models/learnable_softmax_attention.py` (lines 23-177) | PyTorch autograd.Function wrapping FlashAttention | Custom forward/backward extending FlashAttention with learnable per-head softmax offset. Forward: calls `flash_attn_varlen_func`, applies `sigmoid(lse - offset)` scaling. Backward: scales `d_out` by sigmoid, delegates to `_wrapped_flash_attn_varlen_backward`, then computes `d_offset` gradient. |
| `_VocabParallelEntropy` | `slime/utils/ppo_utils.py` (lines 162-194) | PyTorch autograd.Function | Numerically stable vocab-parallel entropy computation with custom backward. Forward: all-reduce max/sum across TP ranks, compute softmax and entropy. Backward: analytically derives gradient reusing saved softmax tensors (in-place ops for memory efficiency). |

### Kernel Dependency Graph

| Provider Library | Kernel Types Provided | Import/Include Evidence |
|-----------------|----------------------|------------------------|
| **Megatron-LM** (megatron.core) | Forward/backward scheduling (`get_forward_backward_func`), pipeline parallelism, DDP gradient sync (`finalize_model_grads`), optimizer (`get_megatron_optimizer`), fused cross-entropy (`fused_vocab_parallel_cross_entropy`), tensor parallelism, model architecture (GPTModel, transformer layers), checkpoint I/O | `model.py` lines 14-23, `loss.py` line 8, `ppo_utils.py` line 153, `model_provider.py` lines 9-18, `initialize.py` lines 6-9 |
| **TransformerEngine** (transformer_engine) | FP8 model initialization, TE-accelerated transformer layers (fused LayerNorm, fused attention, fused GEMM with FP8), TEDotProductAttention | `model_provider.py` line 187, lines 135/159/167, `gpt_oss.py` line 41, all mbridge plugins |
| **FlashAttention** (flash_attn) | Varlen flash attention forward (`flash_attn_varlen_func`), varlen flash attention backward (`_wrapped_flash_attn_varlen_backward`) | `learnable_softmax_attention.py` line 19, `flash_dot_product_attention.py` line 11 |
| **PyTorch** (torch) | `torch.autograd` (custom forward/backward functions), `torch.compile` (JIT compilation of KL/policy loss), `torch.distributed` (all-reduce, broadcast, all-gather for DP/TP/PP/CP communication), `torch.nn.functional`, `torch.cuda` (stream management, synchronization), `torch.utils.checkpoint` (activation checkpointing for loss recomputation) | Throughout codebase; `ppo_utils.py` lines 11/124 (`@torch.compile`), `loss.py` line 9 (`checkpoint`), `model.py` line 6 |
| **NCCL** (via torch.distributed) | GPU-to-GPU collective communication: broadcast (weight sync), all-reduce (gradient sync, advantage whitening), all-gather (TP weight gathering, CP sequence gathering) | `update_weight/common.py` lines 35/83, `distributed_utils.py` line 131, `megatron_chunked_grad_coalesce_patch.py` line 112 |
| **TileLang** (tilelang) | JIT-compiled GPU kernels for Dynamic Sparse Attention: indexer fwd/bwd, sparse MLA fwd/bwd. Uses `T.gemm`, `T.atomic_add`, `T.alloc_shared`/`T.alloc_fragment` | `tilelang_indexer_fwd.py` lines 3-5, `tilelang_sparse_mla_fwd.py` lines 3-4 |
| **Triton** (triton) | JIT-compiled quantization kernels (FP8 blockwise cast, FP8 weight dequantization) | `fp8_kernel.py` lines 2-3, `tools/fp8_cast_bf16.py` lines 8-9 |
| **NVIDIA Apex** (apex) | Fused rotary position embedding for THD format (`fused_apply_rotary_pos_emb_thd`) | `glm5/glm5.py` line 484 |
| **flash-linear-attention** (fla) | Gated delta rule kernels (`chunk_gated_delta_rule`), fused RMSNorm gated, short convolution ops | `qwen_gdn_backend.py` line 31, `qwen3_next.py` line 15, `qwen3_5.py` line 13 |
| **FlashQLA** (flash_qla) | Optimized gated delta rule for Qwen GDN architecture (requires SM90+, CUDA 12.8+) | `qwen_gdn_backend.py` line 38 |
| **torch_memory_saver** | CUDA memory management for colocate mode: GPU-CPU weight migration (`sleep()`/`wake_up()`) | `slime/backends/megatron_utils/__init__.py` lines 7-17, `slime/ray/actor_group.py` line 63 |
| **SGLang** (sglang, sglang_router) | Inference engine kernels (attention, sampling, KV cache management) -- used via HTTP API, not direct kernel calls | `slime/rollout/sglang_rollout.py` line 13 |
| **Ray** | Distributed actor orchestration, placement groups, object store -- CPU-side orchestration, no GPU kernels | `slime/ray/train_actor.py` line 7, `slime/ray/rollout.py` line 12 |

### Training-Specific Kernel Orchestration

Slime orchestrates the training backward pass entirely through Megatron-LM's pipeline:

1. **Forward-Backward Scheduling**: `slime/backends/megatron_utils/model.py` lines 550-560 call `get_forward_backward_func()` from `megatron.core.pipeline_parallel`, which handles micro-batch scheduling, pipeline parallelism (1F1B or interleaved), and autograd backward invocation. Slime never calls `.backward()` directly.

2. **Loss Computation Pipeline**: `slime/backends/megatron_utils/loss.py` (1240 lines) implements the complete RL loss computation chain:
   - Log-probability extraction via `megatron.core.fusions.fused_vocab_parallel_cross_entropy` (`ppo_utils.py` line 153) -- a fused CUDA kernel that combines softmax + cross-entropy across TP ranks
   - Custom `_VocabParallelEntropy` autograd function (`ppo_utils.py` lines 162-194) for entropy computation with manual backward
   - PPO clipped policy loss via `@torch.compile`-decorated `compute_policy_loss` (`ppo_utils.py` lines 124-148) and `compute_approx_kl` (line 11)
   - Zero-loss safeguard `loss + 0 * logits.sum()` (loss.py line 1206) to prevent NCCL deadlock when CP ranks have no loss-contributing tokens

3. **Gradient Finalization**: `megatron.core.distributed.finalize_model_grads` handles gradient sync across DP/TP/PP ranks. Slime monkey-patches this with chunked grad coalescing (`megatron_chunked_grad_coalesce_patch.py`) to reduce peak memory during TP-side all-reduce, splitting gradient buffers into ~1 GiB chunks instead of one large flatten.

4. **Optimizer Step**: Megatron's `get_megatron_optimizer` handles gradient clipping, scaling, and parameter updates. Slime checks `grad_norm` for NaN/Inf (model.py lines 563-573) and delegates `optimizer.step()` (line 584) entirely to Megatron.

5. **Activation Checkpointing**: `torch.utils.checkpoint.checkpoint` is optionally applied to the entire loss function (loss.py line 1196, `args.recompute_loss_function`) to trade compute for memory.

### Fused Operations Orchestrated

| Operation | Provider | Evidence |
|-----------|----------|----------|
| Fused vocab-parallel cross-entropy | Megatron-LM (`megatron.core.fusions.fused_cross_entropy`) | `ppo_utils.py` line 153 |
| Fused rotary position embedding (THD) | NVIDIA Apex (`apex.transformer.functional`) | `glm5/glm5.py` line 484 |
| FP8 model initialization | TransformerEngine (`transformer_engine.pytorch`) | `model_provider.py` line 187 |
| TE transformer layers (fused LayerNorm + attention + GEMM) | TransformerEngine (via Megatron spec) | `model_provider.py` line 167 |
| Fused RMSNorm + gating | flash-linear-attention (`fla.modules`) | `qwen3_next.py` line 15, `qwen3_5.py` line 13 |
| `torch.compile` policy loss | PyTorch Inductor | `ppo_utils.py` lines 11, 124 |
| Chunked gradient coalescing (all-reduce) | PyTorch + NCCL (slime patch) | `megatron_chunked_grad_coalesce_patch.py` lines 67-125 |
| Sparse MLA fwd+bwd (online softmax) | TileLang (in-house kernels) | `glm5/ops/sparse_mla.py` |
| DSA Indexer fwd+bwd (GEMM + topk) | TileLang (in-house kernels) | `glm5/ops/indexer.py` |
| Learnable softmax attention | FlashAttention + PyTorch (in-house wrapper) | `learnable_softmax_attention.py` |
| Gated delta rule (linear attention) | fla or FlashQLA | `qwen_gdn_backend.py` lines 28-44 |

### Proposed New kernel_types

| Tag | Representative File | Description |
|-----|---------------------|-------------|
| `quantization-int4` | `slime/backends/megatron_utils/kernels/int4_qat/fake_int4_quant_cuda.cu` | Fake INT4 quantization with per-block scale/zero-point for QAT weight export |
| `quantization-fp8-cast` | `slime/backends/megatron_utils/kernels/fp8_kernel.py` | Blockwise FP8 cast (BF16/FP32 to e4m3fn) with per-block absmax scaling |
| `quantization-fp8-decast` | `tools/fp8_cast_bf16.py` | FP8 weight dequantization (e4m3fn to BF16) for checkpoint conversion |
| `sparse-attention-indexer` | `slime_plugins/models/glm5/ops/tilelang_indexer_fwd.py` | Dynamic Sparse Attention indexer: GEMM-based logit computation with causal masking |
| `sparse-mla` | `slime_plugins/models/glm5/ops/tilelang_sparse_mla_fwd.py` | Sparse Multi-Latent Attention: online softmax over sparse topk KV positions |
| `learnable-softmax-attn` | `slime_plugins/models/learnable_softmax_attention.py` | FlashAttention wrapper adding learnable per-head softmax offset |
| `vocab-parallel-entropy` | `slime/utils/ppo_utils.py` | Custom autograd function for numerically stable vocab-parallel entropy with TP all-reduce |
| `rl-policy-loss-compiled` | `slime/utils/ppo_utils.py` | `torch.compile`-decorated PPO clipped policy loss and KL divergence computation |

---

## Dimension 2: Communication Kernels and Strategies

### Communication Architecture Overview

Slime operates with a **two-level communication architecture** reflecting its role as an orchestration framework that bridges Megatron-LM training with SGLang inference:

**Level 1 -- Intra-training communication (Megatron/NCCL):** Within the training cluster, slime relies on Megatron-LM's native distributed communication for gradient synchronization, tensor parallelism, pipeline parallelism, context parallelism, and expert parallelism. Slime does not implement its own collective kernels; it consumes `torch.distributed` collectives through Megatron's process groups (TP, PP, DP, CP, EP). Slime does, however, monkey-patch `torch.distributed` via `ReloadableProcessGroup` to support NCCL process group teardown and recreation during GPU offload/onload cycles in colocated mode.

**Level 2 -- Cross-system communication (Ray + NCCL weight sync):** Between the Megatron training actors and SGLang inference engines, slime uses Ray for orchestration control flow (`.remote()` calls, `ray.get()` for synchronization, `ray.put()` for data sharing) and NCCL broadcast for actual weight tensor transfer. The weight sync pipeline is slime's most significant communication contribution, with three distinct transport modes: NCCL broadcast (distributed mode), CUDA IPC via Gloo gather (colocated mode), and disk-based safetensors (cross-datacenter mode).

A separate **Gloo process group** is maintained alongside NCCL for control-plane barriers and object-gathering operations that do not require GPU-direct paths.

### Collective Operations Used

| Operation | Context | Provider | File Path |
|-----------|---------|----------|-----------|
| `dist.broadcast` (NCCL, async) | Weight sync: training rank 0 broadcasts HF-converted weight buckets to all SGLang engine ranks | `torch.distributed` via custom NCCL process group | `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py` (line 363) |
| `dist.all_gather` (NCCL, async) | TP weight reconstruction: gathers tensor-parallel shards into full parameters before HF conversion | `torch.distributed` via Megatron TP/expert-TP groups | `slime/backends/megatron_utils/update_weight/common.py` (lines 35, 83) |
| `dist.all_gather` (NCCL, async) | EP weight reconstruction: gathers expert-parallel shards across expert model parallel group | `torch.distributed` via Megatron EP group | `slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py` (line 228) |
| `dist.broadcast` (NCCL, async) | PP weight distribution: broadcasts parameters across pipeline-parallel ranks for "direct" iterator | `torch.distributed` via Megatron PP group | `slime/backends/megatron_utils/update_weight/hf_weight_iterator_direct.py` (lines 72-73) |
| `dist.all_reduce` (NCCL) | Gradient sync for TP-replicated parameters; chunked via slime's grad coalesce patch | `torch.distributed` via Megatron TP group | `slime/backends/megatron_utils/megatron_patch/megatron_chunked_grad_coalesce_patch.py` (line 112) |
| `dist.all_reduce` (NCCL) | Log-probability computation: MAX + SUM reduction for numerically stable cross-entropy over vocab-parallel shards | `torch.distributed` via Megatron TP group | `slime/utils/ppo_utils.py` (lines 172, 176, 179) |
| `dist.all_reduce` (NCCL) | Global whitening: aggregates sum, sum-of-squares, mask-count across DP group for advantage normalization | `torch.distributed` via DP group | `slime/utils/distributed_utils.py` (line 131) |
| `dist.all_reduce` (NCCL) | CP loss aggregation: reduces per-CP-rank loss contributions across DP*CP group | Megatron via `reduce_train_step_metrics` | `slime/backends/megatron_utils/cp_utils.py` (line 146+) |
| `dist.barrier` (Gloo) | Synchronization gates before/after weight update phases, offload/onload transitions | `torch.distributed` via Gloo group | Multiple files in `update_weight/` |
| `dist.all_gather_object` (Gloo) | Metadata exchange: parameter info, expert names, file lists | `torch.distributed` via Gloo/EP/PP groups | `update_weight_from_distributed.py` (line 216) |
| `dist.gather_object` (Gloo) | Colocated IPC: gathers serialized tensor handles from TP ranks to the engine-local root | `torch.distributed` via per-engine Gloo group | `slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py` (line 259) |
| `dist.nn.all_reduce` | CP context-parallel log-probability aggregation within loss computation | `torch.distributed.nn` (functional autograd) | `slime/backends/megatron_utils/loss.py` (line 216) |

### Weight Synchronization Pipeline

Slime's weight synchronization pipeline is its most architecturally distinctive communication subsystem. It transfers updated model weights from the Megatron training cluster to SGLang inference engines after each training step. Three transport modes are available.

#### Mode 1: Distributed Full-Sync (`UpdateWeightFromDistributed`)

Default mode for non-colocated deployments.

**Pipeline stages:**

1. **Pause generation**: Rank 0 calls `engine.pause_generation.remote()` + `engine.flush_cache.remote()` via Ray on all SGLang engines.
2. **Gloo barrier**: All training ranks synchronize.
3. **Non-expert parameter pass**: For each non-expert parameter:
   - All TP ranks execute `dist.all_gather()` on the Megatron TP group to reconstruct the full parameter.
   - Only the PP source rank (DP=0, TP=0) converts from Megatron naming/layout to HuggingFace format.
   - Parameters are bucketed up to `--update-weight-buffer-size` bytes before flushing.
4. **Bucket flush**: For each bucket:
   - Ray lock acquired (prevents concurrent NCCL broadcasts causing deadlock).
   - Metadata (names, dtypes, shapes) sent to engines via Ray `.remote()` calls.
   - Tensor data broadcast from training rank 0 to all engine ranks via `dist.broadcast(param.data, 0, group=group, async_op=True)`.
   - Ray lock released.
5. **Expert parameter pass**: Same as non-expert, but adds EP all-gather to reconstruct experts sharded across EP ranks.
6. **Resume generation**: Rank 0 calls `engine.continue_generation.remote()`.

**NCCL group creation**: A dedicated NCCL process group named `slime-pp_{pp_rank}` is created per pipeline stage. The group includes training rank 0 plus all SGLang engine GPU ranks. Uses TCP-based rendezvous.

#### Mode 2: Delta Sync (`UpdateWeightFromDistributedDelta`)

Optimization that only transfers changed weights:

1. **Snapshot management**: Pinned-CPU snapshot of all HF weights maintained; seeded on first call.
2. **Bytewise diff**: Per-element comparison via integer reinterpretation.
3. **Sparse encoding**: `indices` (int32 positions) or `deltas`/`deltas_zstd` (gap-encoded uint16/uint32 with optional zstd compression).
4. **Pipelined prefetch**: 1-step H2D lookahead on side CUDA stream while current chunk computes diffs.
5. **Two transports**: `nccl` (broadcasts position+value tensor pairs) or `disk` (safetensors files with async I/O).
6. **Checksum verification**: `torch.hash_tensor` XOR-reduce on both positions and values.

#### Mode 3: Colocated Tensor Sync (`UpdateWeightFromTensor`)

Used when training and inference share the same GPUs (`--colocate`):

1. CUDA IPC transfer via `FlattenedTensorBucket` -> `MultiprocessingSerializer` -> Gloo `gather_object` -> Ray IPC.
2. Distributed fallback for remote engines not on the same nodes.
3. IPC cleanup via `torch.cuda.ipc_collect()` after each bucket.

### Communication-Compute Overlap Patterns

| Pattern | Mechanism | Evidence |
|---------|-----------|---------|
| **Async TP all-gather** | Launches all `dist.all_gather(async_op=True)` operations then waits all handles | `slime/backends/megatron_utils/update_weight/common.py`, `all_gather_params_async()` (lines 53-115) |
| **Async NCCL broadcast** | Weight bucket broadcasts use `dist.broadcast(async_op=True)` in a loop | `update_weight_from_distributed.py` (lines 361-365) |
| **H2D/D2H snapshot pipelining** | Dedicated CUDA streams for snapshot transfers overlapping with diff computation | `update_weight_from_distributed_delta.py`, `DeltaState.prefetch_snapshot()` (lines 273-288) |
| **Async disk I/O** | Background daemon thread for safetensors serialization + zstd compression + file write | `update_weight_from_distributed_delta.py`, `AsyncSafetensorsWriter` (lines 403-474) |
| **TP comm overlap** | Megatron's native TP comm-compute overlap via `_initialize_tp_communicators()` | `slime/backends/megatron_utils/initialize.py` (lines 95-98) |
| **Chunked grad allreduce** | Patches Megatron's TP grad sync to use size-bounded chunks | `megatron_chunked_grad_coalesce_patch.py` |
| **Async rollout generation** | `train_async.py` starts next rollout before current training step completes | `train_async.py` (lines 35-43) |
| **Expert sub-pass pipelining** | Delta sync splits expert parameters into 4 sub-passes with publish barriers between each | `update_weight_from_distributed_delta.py` (lines 630-647) |

### Advanced Communication Features Checklist

- [ ] **Symmetric memory support (NVLS/multimem)**: No
- [ ] **Device API / GPU-initiated communication**: No
- [ ] **Copy Engine zero-SM collectives**: No
- [ ] **PyTorch SymmetricMemory API**: No
- [ ] **Alternative backend support**: Partial (NCCL + Gloo dual backend)
- [x] **Reloadable process groups**: Yes -- `ReloadableProcessGroup` supports teardown and recreation of NCCL groups during GPU offload/onload cycles
- [x] **Communication memory safety**: Yes -- `_wrap_low_level_call()` checks available GPU memory before each NCCL operation, clearing caches if free memory < 3 GB

### Ray Orchestration Communication

Ray serves as slime's **control-plane communication layer**:

- **Data transfer**: `ray.put()`/`Box` for rollout data via Ray object store
- **Synchronous coordination**: `ray.get()` for phase barriers
- **Async pipelining**: `train_async.py` starts next rollout before blocking on current training
- **Lock-based deadlock prevention**: Ray `Lock` actor serializes NCCL broadcasts from multiple PP stages
- **Offload lifecycle**: Ray coordinates the offload/onload sequence in colocate mode
- **Health monitoring**: `RolloutHealthMonitor` checks engine liveness via Ray

### Proposed New Communication kernel_types

| Tag | Representative File | Description |
|-----|---------------------|-------------|
| `cross-system-nccl-broadcast` | `update_weight_from_distributed.py` | NCCL broadcast spanning independent process hierarchies (Megatron to SGLang) |
| `delta-sparse-broadcast` | `update_weight_from_distributed_delta.py` | Sparse weight sync: bytewise diff, gap-encoded position packing, selective broadcast |
| `ipc-tensor-transfer` | `update_weight_from_tensor.py` | CUDA IPC-based zero-copy tensor transfer between colocated processes |
| `chunked-grad-allreduce` | `megatron_chunked_grad_coalesce_patch.py` | TP gradient sync chunked into 1 GiB pieces to reduce peak memory |

### Proposed New Communication techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `snapshot-prefetch-pipelining` | `DeltaState.prefetch_snapshot()` | Dedicated CUDA streams for H2D snapshot transfers, overlapping with diff computation |
| `lock-guarded-cross-system-broadcast` | `update_weight_from_distributed.py` (lines 258-273) | Ray-based distributed lock prevents NCCL deadlock from concurrent PP stage broadcasts |
| `dual-backend-process-groups` | `distributed_utils.py`, `reloadable_process_group.py` | Parallel NCCL (GPU tensors) and Gloo (CPU barriers, object gather) process groups |
| `memory-checked-collectives` | `_wrap_low_level_call()` in `reloadable_process_group.py` | Every NCCL collective wrapped with pre-call GPU memory check |
| `async-safetensors-disk-transport` | `AsyncSafetensorsWriter` in `update_weight_from_distributed_delta.py` | Background thread for serialization + zstd compression + atomic file writes |
| `expert-subpass-pipelining` | `_EXPERT_SUBPASSES = 4` in `update_weight_from_distributed_delta.py` | Splits expert parameter processing into sub-passes for receiver-side overlap |
| `ray-object-store-data-plane` | `train.py`, `rollout.py` | Ray object store as data plane for rollout data transfer with zero-copy deserialization |

---

## Dimension 3: Parallelism Strategies

### Supported Parallelism Dimensions

| Dimension | Abbreviation | Supported | Configuration Flag | Communication Pattern Triggered | Provider |
|-----------|-------------|-----------|--------------------|---------------------------------|----------|
| Data Parallel | DP | Yes | Computed: `world_size / (TP * PP * CP * EP)` | AllReduce (gradients) | Megatron DDP |
| Tensor Parallel | TP | Yes | `--tensor-model-parallel-size` | AllGather + ReduceScatter (fwd/bwd) | Megatron TP |
| Pipeline Parallel | PP | Yes | `--pipeline-model-parallel-size` | P2P Send/Recv | Megatron PP schedules |
| Context Parallel | CP | Yes | `--context-parallel-size` | AllReduce (zigzag ring) or AllGather (DSA mode) | Megatron CP + slime cp_utils |
| Expert Parallel | EP | Yes | `--expert-model-parallel-size` | AllToAll (token dispatch) | Megatron MoE + optional DeepEP |
| Expert Tensor Parallel | ETP | Yes | `--expert-tensor-parallel-size` | AllGather within expert TP group | Megatron ETP |
| Sequence Parallel | SP | Yes | `--sequence-parallel` | AllGather / ReduceScatter | Megatron SP |
| Virtual Pipeline Parallel | VPP | Yes | `--num-layers-per-virtual-pipeline-stage` | Interleaved microbatch scheduling | Megatron VPP |

### Parallelism Argument System

Slime acts as an orchestration layer passing parallelism dimensions through to Megatron-LM. Slime adds the following on top of Megatron:

1. **`--allgather-cp`** (`slime/utils/arguments.py:260-264`): Enables alternative CP layout for DSA models (DeepSeek-V3.2, GLM-5.1). Instead of zigzag ring-attention CP, concatenates all sequences first then slices contiguously across CP ranks.

2. **`--use-tp-pp-dp-mapping`**: Changes process group ordering from `tp-cp-ep-dp-pp` to `tp-cp-ep-pp-dp`.

3. **`--use-distributed-optimizer`**: Forced to `True` -- slime always uses Megatron's ZeRO-style distributed optimizer.

4. **`--decoder-first-pipeline-num-layers` / `--decoder-last-pipeline-num-layers`**: Asymmetric PP stage sizing.

5. **Cluster arguments**: `--actor-num-nodes`, `--actor-num-gpus-per-node`, `--rollout-num-gpus`, `--rollout-num-gpus-per-engine`, `--colocate`.

### Ray Actor Topology

**Training Group** (`RayTrainGroup`):
- `actor_num_nodes * actor_num_gpus_per_node` GPUs
- One `MegatronTrainRayActor` per GPU (`num_gpus_per_actor=0.4` for colocate)
- Intra-training NCCL communication via `torch.distributed`

**Rollout Group** (managed by `RolloutManager`):
- `rollout_num_gpus` GPUs (or same GPUs in colocate mode)
- Grouped into `ServerGroup`s with `num_gpus_per_engine` GPUs each
- Internal TP/EP/DP via `--sglang-tp-size`, `--sglang-ep-size`, `--sglang-dp-size`

**Weight Sync Topology**:
- Per-PP-stage NCCL groups `"slime-pp_{pp_rank}"`
- Only DP=0, TP=0 rank per PP stage as source
- Non-expert params: TP AllGather then NCCL broadcast
- Expert params: TP AllGather + EP AllGather then broadcast

### Context Parallel Support

CP is deeply integrated by slime through `slime/backends/megatron_utils/cp_utils.py`.

**Two CP modes**:

1. **Zigzag CP** (default): Sequences split into `2 * cp_size` chunks; rank `r` gets chunks `r` and `2*cp_size - r - 1`. Ring-attention where each rank attends to local tokens while exchanging KV with neighbors.

2. **AllGather CP** (DSA models, `--allgather-cp`): All sequences concatenated first, then contiguously split. Supported only for DSA architectures (DeepSeek-V3.2, GLM-5.1-MoE-DSA).

**CP-aware loss computation** (`loss.py`): `get_responses()` handles three code paths: no CP, zigzag CP, and allgather CP. `get_sum_of_sample_mean()` computes correct per-sample mean loss when tokens are distributed across CP ranks. `all_gather_with_cp()` reconstructs full response tensors via differentiable all-reduce across the CP group.

**CP invariance testing** (`tests/test_loss_cp_invariance.py`): Verifies gradient norms are identical regardless of CP size.

### Pipeline Scheduling Strategies

| Schedule | Description | Evidence |
|----------|-------------|----------|
| 1F1B (default) | One forward, one backward per microbatch | `model.py:367, 550` via `get_forward_backward_func()` |
| Interleaved 1F1B | Virtual pipeline stages with interleaved schedule | VPP via `--num-layers-per-virtual-pipeline-stage` |
| Combined 1F1B | Build-schedule-plan mode | `model.py:515-525` |
| Forward-only | Inference-only pipeline pass | `model.py:367-391` |

### Parallelism-Communication Mapping

| Parallelism Dim | Communication Ops Triggered | Provider | Hot Path |
|-----------------|---------------------------|----------|----------|
| DP | AllReduce (gradient sync) | Megatron DDP | Training backward |
| TP | AllGather (forward), ReduceScatter (backward) | Megatron TP / TE | Every layer |
| SP | AllGather + ReduceScatter (LayerNorm, dropout) | Megatron SP | Every layer |
| PP | P2P Send/Recv (activations) | Megatron pipeline | Between stages |
| CP | AllReduce (ring-attention KV exchange) | Megatron CP | Attention |
| EP | AllToAll (token dispatch/combine) | Megatron MoE / DeepEP | MoE layer |
| ETP | AllGather (expert weights) | Megatron ETP | MoE layer |
| Weight sync | TP AllGather + NCCL Broadcast | Slime `update_weight` | Between train/rollout |

### Production Parallelism Configurations

| Model | Scale | TP | PP | CP | EP | Training GPUs | Mode |
|-------|-------|----|----|----|----|---------------|------|
| Qwen3-4B | 4B dense | 2 | 1 | 1 | 1 | 8 (1 node) | Colocate |
| Qwen3-32B | 32B dense | 4 | 1 | 1 | 1 | 8 | Colocate |
| Qwen3-235B-A22B | 235B MoE | 4 | 4 | 2 | 16 | 64 (8 nodes) | Separate |
| GLM-5-744B-A40B | 744B MoE | 4 | 4 | 2 | 32 | 256 (32 nodes) | Colocate |
| DeepSeek-R1 | 671B MoE | 8 | 4 | 4 | 32 | 128 (16 nodes) | Colocate |

### Proposed New Parallelism techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `allgather-cp-dsa` | `_validate_allgather_cp_supported()` | AllGather-based CP for DSA models: contiguous (non-zigzag) sequence splitting |
| `grad-coalesce-chunked` | `megatron_chunked_grad_coalesce_patch.py` | Chunked gradient coalescing for TP-side grad sync, configurable chunk size |
| `reloadable-nccl-groups` | `ReloadableProcessGroup` | Destroyable and recreatable NCCL process groups for offload/onload cycles |
| `memory-aware-comm` | `_wrap_low_level_call()` | NCCL ops wrapped with memory check; cache cleared if free < 3 GB |
| `per-pp-stage-weight-sync` | `"slime-pp_{pp_rank}"` groups | One NCCL group per PP stage for parallel weight broadcast |
| `hybrid-ipc-nccl-weight-sync` | `UpdateWeightFromTensor._send_hf_params()` | CUDA IPC for local + NCCL broadcast for remote engines in same sync |
| `delta-weight-sync` | `UpdateWeightFromDistributedDelta` | Byte-level diff with gap-delta encoding and zstd compression |

---

## Dimension 4: Memory Management

### Memory Architecture Overview

RL post-training presents a unique memory challenge: the same cluster (and often the same GPUs) must run both a **training engine** (Megatron-LM with full optimizer states, gradients, and activations) and an **inference engine** (SGLang with KV caches, model weights, and CUDA graphs) within a single training loop iteration.

Slime's memory management operates across three layers:

1. **Orchestration layer** (`train.py`, `RolloutManager`, `RayTrainGroup`): coordinates the offload/onload dance between training and inference.
2. **Training backend layer** (`MegatronTrainRayActor`, `torch_memory_saver`): manages GPU-CPU migration of model parameters, optimizer states, and gradient buffers.
3. **Communication layer** (`ReloadableProcessGroup`, weight update buffers, chunked grad coalesce): controls memory consumed by NCCL collectives and weight synchronization.

### Colocate Mode Memory Management

When `--colocate` is set, training and inference share the **exact same GPUs**. Each training actor gets `num_gpus_per_actor=0.4` fractional GPUs, allowing both train and rollout actors on the same physical GPU.

**Colocate implies offload** (`slime/utils/arguments.py:1816-1820`):
```python
if args.colocate:
    if args.offload_train is None:
        args.offload_train = True
    if args.offload_rollout is None:
        args.offload_rollout = True
```

**The colocate lifecycle** (`train.py:67-99`):

```
[Per-rollout loop]
  1. rollout_manager.generate()          -- SGLang occupies GPU
  2. rollout_manager.offload()           -- SGLang releases GPU memory to CPU
  3. actor_model.train()                 -- Megatron onloads, trains, auto-offloads
  4. rollout_manager.onload_weights()    -- SGLang restores weights from CPU
  5. actor_model.update_weights()        -- Push new weights via IPC
  6. rollout_manager.onload_kv()         -- SGLang restores KV cache + CUDA graphs
  7. (repeat)
```

### Offload/Onload Lifecycle

**Training side: `torch_memory_saver`** (`slime/backends/megatron_utils/actor.py:177-206`):

- `LD_PRELOAD` environment variable loads `torch_memory_saver_hook_mode_preload.abi3.so`
- **`sleep()`**: `clear_memory()` -> `destroy_process_groups()` -> `torch_memory_saver.pause()` (GPU tensors migrated to CPU)
- **`wake_up()`**: `torch_memory_saver.resume()` (restore from CPU) -> `clear_memory()` -> `reload_process_groups()`
- **Memory margin**: `--train-memory-margin-bytes` (default 1 GiB) reserves headroom during resume
- **Deep EP integration**: `deep_ep.Buffer.__init__` monkey-patched to exclude communication buffers from TMS tracking

**Inference side**: `release_memory_occupation()` / `resume_memory_occupation(tags)` with multi-stage resume (`["weights"]`, `["kv_cache", "cuda_graph"]`).

### Memory Component Analysis

| Component | Storage Format | Sharding Strategy | Communication Kernel Triggered |
|-----------|---------------|-------------------|---------------------------------|
| Model parameters | BF16 (default) or FP16 | TP + PP + EP | All-gather (TP), broadcast (weight sync) |
| Optimizer states (Adam) | FP32 exp_avg + exp_avg_sq | Distributed optimizer (ZeRO-style across DP ranks) | Reduce-scatter (grad sync), all-gather (param gather) |
| Gradient buffers | BF16 (accumulated in FP32 via `--accumulate-allreduce-grads-in-fp32`) | Same as optimizer | All-reduce (DP), all-reduce (TP non-tensor-parallel grads) |
| Activations | BF16 | Recomputed per-layer (full recompute typical) | None (local only) |
| KV cache (SGLang) | BF16, controlled by `mem_fraction_static` | Per-engine (TP within engine) | None during inference |
| Weight backup (TensorBackuper) | CPU pinned memory | Per-rank, one copy per model tag | GPU-to-CPU async copy, CPU-to-GPU restore |
| Weight update buffer | GPU BF16/FP8 | Bucketed to `--update-weight-buffer-size` (default 512 MiB) | NCCL broadcast or IPC gather |

### Activation Checkpointing Strategies

| Strategy | Description | Memory-Compute Tradeoff | Evidence |
|----------|-------------|------------------------|----------|
| `--recompute-granularity full --recompute-method uniform --recompute-num-layers 1` | Recomputes all activations per transformer layer during backward | Maximum memory savings; ~33% compute overhead | Used in **all** production scripts |
| `--recompute-granularity selective` | Recomputes only attention activations | Moderate savings | Supported but not used in scripts |
| No recompute | All activations cached | Fastest but highest memory | Not used in practice |

### Loss Function Recomputation

`--recompute-loss-function` (`slime/utils/arguments.py:214-216`) wraps the entire loss computation in `torch.utils.checkpoint.checkpoint` (loss.py line 1196). During forward, loss intermediates (log_probs, advantages, clipped ratios, KL terms) are not saved; recomputed during backward.

### Gradient Accumulation

- **Dynamic batching** (`--use-dynamic-batch-size --max-tokens-per-gpu N`): Samples packed via first-fit bin packing, each bin capped at `max_tokens_per_gpu * cp_size` tokens.
- **Static batching** (`--micro-batch-size N`): Fixed number of samples per micro-batch.
- Gradient all-reduce happens once per training step (after all micro-batches), not per micro-batch.
- `overlap_grad_reduce` enables overlapping all-reduce with backward of last micro-batch.

### Memory Optimization Techniques

| Technique | Description | Memory Savings | Evidence |
|-----------|-------------|----------------|----------|
| Chunked grad coalesce | Splits TP-side grad all-reduce into 1 GiB chunks | Reduces peak contiguous allocation | `megatron_chunked_grad_coalesce_patch.py` |
| Weight update bucketing | Partitions params into `--update-weight-buffer-size` buckets (default 512 MiB) | Bounds peak GPU memory during broadcast | `update_weight_from_distributed.py:158-203` |
| Log-prob chunked computation | `--log-probs-chunk-size` splits [T,V] logits into N-row chunks | Reduces peak softmax memory | `ppo_utils.py:649-681` |
| TensorBackuper CPU copies | Weights backed up to pinned CPU memory for model switching | Only one model on GPU at a time | `tensor_backper.py:55-61` |
| IPC collect after chunks | `torch.cuda.ipc_collect()` after each weight chunk in colocate | Reclaims IPC handle memory | `update_weight_from_tensor.py:173-179` |
| Distributed optimizer | Always enabled; shards optimizer states across DP ranks | Per-GPU memory reduced by 1/DP_size | `megatron_arguments.py:149` |
| Optimizer CPU offload | `--optimizer-cpu-offload` moves optimizer states to CPU | Frees GPU for optimizer states entirely | `run-deepseek-r1.sh:101` |
| Manual GC alignment | `--manual-gc` disables Python GC during training | Prevents GC jitter and fragmentation desync | `model.py:701-706` |
| Selective process group teardown | NCCL groups destroyed during sleep | Frees GPU memory held by NCCL communicators | `reloadable_process_group.py:161-187` |
| Host memory cache flush | `torch._C._host_emptyCache()` during sleep | Reduces host memory pressure | `memory_utils.py:16` |

### Memory Profiling and Monitoring

1. **Per-operation logging**: `print_memory(msg)` reports GPU free/total/allocated/reserved and host stats at strategic points.
2. **Communication-level checking**: Every NCCL collective wrapped with 3 GB free memory check; triggers `clear_memory()` if low.
3. **PyTorch profiler**: `TrainProfiler` with `profile_memory=True, with_flops=True`.
4. **Memory snapshots**: `torch.cuda.memory._record_memory_history(max_entries=1000000)` + OOM observer auto-dump.
5. **Memray**: Python-level memory profiler with native traces via `memray.Tracker`.

### Memory Estimation (from production scripts)

| Model | GPUs | Recompute | Optimizer CPU Offload | Colocate | Weight Buffer |
|-------|------|-----------|----------------------|----------|---------------|
| Qwen3-4B | 8 | full/uniform/1 | No | Yes | 512 MiB |
| DeepSeek-R1 (671B) | 128+ | full/uniform/1 | Yes | Yes | 512 MiB |
| Qwen3-235B-A22B | 64+ | full/uniform/1 | Yes | No | 4 GiB |

### Proposed New Memory techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `colocate-offload-onload` | `actor.py:177-206`, `train.py:67-99` | GPU-CPU weight migration cycle between training and inference via torch_memory_saver |
| `reloadable-process-groups` | `reloadable_process_group.py` | NCCL group teardown/recreation for GPU memory reclamation |
| `log-prob-chunked-softmax` | `ppo_utils.py:649-681` | Memory-bounded log-probability computation via chunked softmax |
| `weight-update-bucketing` | `update_weight_from_distributed.py` | Configurable bucket size bounds memory during weight broadcast |

---

## Dimension 5: Precision Management

### Precision Architecture Overview

Slime operates with a three-layer precision architecture:

1. **Training Precision (Megatron-LM + TransformerEngine)**: FP8 blockwise training via TE's `fp8_model_init` and `fp8_autocast`. Master weights and optimizer states remain in BF16/FP32 upstream.

2. **Weight Conversion Precision (In-House Kernels)**: Slime owns Triton/CUDA kernels for FP8 and INT4 quantization during the Megatron-to-HF weight conversion pipeline. Dispatched based on `quantization_config["quant_method"]` from HF checkpoint's `config.json`.

3. **Inference Precision (SGLang)**: SGLang engines receive weights in the target quantized format (FP8 E4M3 or INT4 compressed-tensors).

### FP8 Scaling Strategies Found

| Strategy | Implementation | Granularity | Data Format | Scale Factor Type | GPU Support | Evidence |
|----------|---------------|-------------|-------------|-------------------|-------------|----------|
| Per-block (in-house Triton) | `blockwise_cast_to_fp8_triton()` | Configurable blocks (default 128x128) | E4M3 | FP32 per-block absmax | SM80+ | `fp8_kernel.py:52-58` |
| Per-tensor | `_quantize_param()` | Whole tensor | E4M3 | FP32 global absmax | Any CUDA | `quantizer_fp8.py:109-111` |
| Per-block (PyTorch) | `block_fp8()` | Configurable (e.g. 128x128) | E4M3 | FP32 per-block max | Any CUDA | `convert_hf_to_fp8.py:39-70` |
| Per-channel | `channel_fp8()` | Per output row | E4M3 | FP32 per-channel max | Any CUDA | `convert_hf_to_fp8.py:73-78` |
| UE8M0 (DeepGEMM compat) | `quant_weight_ue8m0()` via SGLang import | Block-level with UE8M0 scale encoding | E4M3 | UE8M0 (8-bit unsigned exponent) | H100+ (SM90a) | `quantizer_fp8.py:99-103` |
| TE Blockwise (training) | TransformerEngine `--fp8-recipe blockwise` | Per-block within GEMM | E4M3 (forward) | Dynamic per-block via TE | H100+ | `run-qwen3-30b-a3b-fp8.sh:89-90` |

### In-House Precision Kernels

| Kernel | File Path | Language | Purpose | Details |
|--------|-----------|---------|---------|---------|
| Blockwise FP8 Cast | `slime/backends/megatron_utils/kernels/fp8_kernel.py` | Triton | Cast BF16/FP32 to FP8 E4M3 with per-block scale during weight sync | 2D grid, configurable block size, contiguous/non-contiguous paths |
| FP8 Dequant | `tools/fp8_cast_bf16.py` | Triton | Dequantize FP8 E4M3 to BF16 for checkpoint conversion | Block-level dequant with 2-file LRU cache |
| Fake INT4 Quant | `slime/backends/megatron_utils/kernels/int4_qat/fake_int4_quant_cuda.cu` | CUDA C++ | Fake INT4 quantization for QAT | Three specialized kernels (1x32, 32x1, generic), symmetric/asymmetric modes, warp-level reductions |

### Weight Conversion Precision Pipeline

```
Megatron BF16 weights
  --> TP all-gather
  --> convert_to_hf() (model-specific weight mapping)
  --> quantize_params() dispatch:
      if quant_method == "fp8":
        --> If weight_block_size AND DeepGEMM: quant_weight_ue8m0()
        --> Else if weight_block_size: blockwise_cast_to_fp8_triton()
        --> Else: per-tensor absmax / FP8_MAX cast
      if quant_method == "compressed-tensors":
        --> pack_layer() using fake_int4_quant_cuda
        --> quantize() to int8/uint8 then pack_to_int32()
      else (unknown, e.g. "mxfp4"):
        --> Pass through BF16 as-is
  --> NCCL broadcast to SGLang engines
```

### FP8 Training Integration

Slime integrates with TransformerEngine via `model_provider.py:185-198`:
- `fp8_model_init(model, fp8_e4m3)` when `--fp8-param-gather` is set
- `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` in all FP8 training scripts
- Training-inference alignment: FP8 training + FP8 rollout reduces mismatch

### INT4 QAT System

Controlled by environment variables:
- `OPEN_TRAINING_INT4_FAKE_QAT_FLAG=1` -- enables fake INT4 in forward pass
- `OPEN_TRAINING_INT4_GROUP_SIZE=128` (or 32)

CUDA kernel: Symmetric (4-bit signed [-7,7]) and asymmetric (4-bit unsigned [0,15]) modes with warp-level shuffle reductions. Built for SM80/86/89/90/90a.

### Precision per Training Component

| Component | Forward Pass | Backward Pass | Optimizer Step | Evidence |
|-----------|-------------|---------------|----------------|----------|
| Linear layers (TE) | FP8 E4M3 | FP8 via TE autograd | BF16/FP32 master weights | `low-precision.md:41` |
| Embeddings | BF16 | BF16 | BF16 | `convert_hf_to_fp8.py:133` |
| LM Head | BF16 | BF16 | BF16 | `convert_hf_to_fp8.py:129` |
| LayerNorm | BF16 | BF16 | BF16 | Excluded from FP8 |
| Router/Gate | BF16 | BF16 | BF16 | `convert_hf_to_fp8.py:131-132` |
| Attention softmax | FP32 | FP32 | N/A | `--attention-softmax-in-fp32` |
| Logits (loss) | FP32 (asserted) | FP32 | N/A | `loss.py:66` |
| KL / rewards / advantages | FP32 | N/A (detached) | N/A | `loss.py:615,633,653,666` |
| Gradient all-reduce | FP32 | N/A | N/A | `--accumulate-allreduce-grads-in-fp32` |
| Optimizer states | N/A | N/A | FP32 (Adam m/v) | `run-qwen3-30b-a3b-fp8.sh:113-116` |

### FP8 Communication Integration

- [ ] **FP8 AllGather in FSDP2**: No (slime uses Megatron TP/PP/EP/CP, not FSDP2)
- [ ] **FP8 ReduceScatter**: No (gradients use FP32 all-reduce)
- [ ] **NVLink-SHARP FP8 reduction**: No
- [x] **FP8 weight broadcast**: Yes -- quantized FP8 weights (1 byte/element + scale) broadcast via NCCL, ~50% bandwidth reduction vs BF16
- [x] **INT4 packed weight broadcast**: Yes -- INT4 packed weights (int32, 8 weights/word), ~75% bandwidth reduction

### Precision-Related Arguments

**Slime-defined**:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--save-hf` | str | None | Save HF checkpoint; preserves quantization_config |
| `--update-weight-buffer-size` | int | 512MB | Buffer size for chunked weight sync |
| `--megatron-to-hf-mode` | {raw, bridge} | raw | Conversion mode; raw applies quantize_params() |

**Megatron-LM pass-through** (used in scripts): `--bf16`, `--fp8-format`, `--fp8-recipe`, `--fp8-param-gather`, `--accumulate-allreduce-grads-in-fp32`, `--attention-softmax-in-fp32`, `--optimizer-cpu-offload`

**Environment variables**: `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1`, `OPEN_TRAINING_INT4_FAKE_QAT_FLAG=1`, `OPEN_TRAINING_INT4_GROUP_SIZE=128`

### UE8M0 / MXFP-Style Scale Format Support

Slime supports UE8M0 scale encoding for DeepGEMM compatibility:
- `should_deepgemm_weight_requant_ue8m0()` checks target engine requirements
- `quant_weight_ue8m0()` produces FP8 E4M3 with UE8M0-encoded scales
- `tools/convert_hf_to_fp8.py` accepts `--scale-fmt ue8m0`

### Proposed New Precision techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `fp8-blockwise-weight-sync` | `fp8_kernel.py` | Blockwise FP8 quantization during weight sync with per-block scaling |
| `ue8m0-scale-encoding` | `quantizer_fp8.py:99-103` | MXFP-style UE8M0 scale format for DeepGEMM compatibility |
| `int4-qat-ste` | `fake_int4_quant_cuda.cu` | INT4 QAT with Straight-Through Estimator using CUDA warp-level quantization |
| `fp8-weight-broadcast` | `update_weight_from_distributed.py` | FP8-quantized weight broadcast achieving 50% bandwidth reduction |

---

## Dimension 6: Profiling and Observability

### Profiling Infrastructure

Slime provides a layered profiling architecture built around `TrainProfiler` (`slime/utils/profile_utils.py`), which coordinates PyTorch profiler traces and memory snapshots. The profiler is instantiated once per Megatron training actor and provides hooks for three targets:

- **`train_overall`**: Wraps the entire training loop
- **`train_actor`**: Wraps the actor training microbatch iteration loop
- **`train_log_probs`**: Wraps the log-probability computation loop

Selected via `--profile-target` (accepts multiple values). Underlying `torch.profiler.profile` configured with `record_shapes=True, with_stack=True, profile_memory=True, with_flops=True`. Traces exported to TensorBoard format.

For rollout profiling: `tools/profile_rollout.py` sends HTTP requests to SGLang `/start_profile` and `/stop_profile` endpoints. Results analyzed by `tools/analyze_profile.py` (730 lines), which produces GPU kernel breakdown, CUDA Graph analysis, GPU utilization, communication overhead, and cross-rank comparison.

### Built-in Profiling Capabilities

| Feature | Supported | Integration Method | Evidence |
|---------|-----------|-------------------|----------|
| PyTorch Profiler (training) | Yes | `TrainProfiler` wrapping `torch.profiler.profile` | `profile_utils.py:60-78` |
| PyTorch Profiler (rollout) | Yes | HTTP API to SGLang engines | `tools/profile_rollout.py:17-32` |
| Torch Memory Snapshots | Yes | `torch.cuda.memory._record_memory_history` | `profile_utils.py:103-127` |
| Memray (Python memory) | Yes | `memray.Tracker` with native traces | `profile_utils.py:130-147` |
| OOM Observer | Yes | `torch._C._cuda_attach_out_of_memory_observer` | `profile_utils.py:114-119` |
| NVTX / nsys annotations | No | Not natively annotated | -- |
| Trace Analyzer | Yes | Kernel classification, GPU util, gap analysis | `tools/analyze_profile.py` |
| W&B experiment tracking | Yes | Primary + secondary runs with namespaces | `wandb_utils.py` |
| TensorBoard | Yes | `_TensorboardAdapter` singleton | `tensorboard_utils.py` |
| SGLang Prometheus metrics | Yes | Scraped from `sglang_router /engine_metrics` | `wandb_utils.py:82-135` |

### Performance Metrics Collected

| Metric | Description | Evidence |
|--------|-------------|----------|
| `train/loss` | Total training loss per step | `loss.py:995` |
| `train/pg_loss` | Policy gradient loss | `loss.py:996` |
| `train/entropy_loss` | Entropy regularization loss | `loss.py:997` |
| `train/pg_clipfrac` | PPO clip fraction | `loss.py:998` |
| `train/ppo_kl` | KL divergence (PPO) | `loss.py:999` |
| `train/train_rollout_logprob_abs_diff` | Train-rollout log-prob drift (CI-checked <= 0.1) | `loss.py:989-1003` |
| `train/grad_norm` | Gradient norm | `model.py:569,789` |
| `perf/actor_train_tflops` | Training TFLOPS (3x multiplier for fwd+bwd+optim) | `train_metric_utils.py:41` |
| `perf/actor_train_tok_per_s` | Training tokens/second | `train_metric_utils.py:42` |
| `perf/step_time` | Total step time | `train_metric_utils.py:47` |
| `perf/wait_time_ratio` | Orchestration bubble ratio | `train_metric_utils.py:48` |
| `perf/tokens_per_gpu_per_sec` | Rollout throughput | `rollout.py:1258` |
| `perf/non_generation_time/*` | Reward model + post-processing overhead | `rollout.py:1253` |

### Health Monitoring

`RolloutHealthMonitor` (`slime/utils/health_monitor.py`):
- Daemon thread calls `engine.health_generate.remote(timeout=check_timeout)` at configurable intervals
- On failure: kills failed engine and co-located engines, replaces dead actors
- Configuration: `--rollout-health-check-interval` (30s), `--rollout-health-check-timeout` (30s)
- CI fault injection for testing fault tolerance

### Timer Architecture

`Timer` class (`slime/utils/timer.py`) tracks wall-clock durations:
- `train_wait`: Time waiting for rollout data (measures orchestration bubble)
- `train`: Active training time
- `actor_train`: Megatron forward-backward-optimizer step
- `log_probs`: Reference/old log-probability computation time
- `inverse_timer` context manager seamlessly pauses `train_wait` and starts `train`

### FLOPS Computation

`slime/utils/flops_utils.py`:
- Supports dense and MoE models (with `moe_router_topk`, `moe_ffn_hidden_size`)
- Handles MLA/GQA attention (with `q_lora_rank`, `kv_lora_rank`, `qk_head_dim`)
- Training TFLOPS uses 3x multiplier (forward + backward + optimizer step)

### Recommended Profiling Dimensions for KernelWiki

| Dimension | What It Measures | Tool | Key Metrics |
|-----------|-----------------|------|-------------|
| Training compute efficiency | GPU utilization during Megatron steps | `--use-pytorch-profiler --profile-target train_overall` | TFLOPS, kernel occupancy |
| Rollout inference throughput | SGLang decode performance | `tools/profile_rollout.py` + `tools/analyze_profile.py` | tokens/s/GPU, GPU utilization |
| Communication overhead | NCCL all-reduce, broadcast costs | `tools/analyze_profile.py` cross-rank analysis | NCCL kernel %, comm/compute ratio |
| Memory lifecycle | GPU memory across offload/onload | `--record-memory-history` | Peak allocated, OOM events |
| Orchestration bubble | Time training waits for rollout | Built-in Timer | `perf/wait_time_ratio` |
| Weight sync latency | Time to broadcast updated weights | Timer around `update_weights` | Update weight duration |
| Reward model overhead | Non-generation time during rollout | Per-sample tracking | `perf/non_generation_time/*` |

### Proposed New Profiling techniques

| Tag | Evidence | Description |
|-----|----------|-------------|
| `nvtx-annotations` | No NVTX ranges found | Add `torch.cuda.nvtx.range_push/pop` for hierarchical nsys timeline |
| `offload-lifecycle-timeline` | Events logged via `print_memory` but not structured | Emit structured JSON timeline for colocate memory lifecycle |
| `flops-utilization-ratio` | TFLOPS computed but not compared to hardware peak | Compute MFU as `measured_tflops / hardware_peak_tflops` |
| `comm-compute-overlap-metric` | Megatron uses `param_sync_func` but no measurement exists | Instrument overlap between gradient all-reduce and next microbatch forward |

---

## Synthesis: Expansion Decision Summary

### S.1 Library Classification

| Property | Value |
|----------|-------|
| Library | slime |
| GitHub URL | slimerl/slime |
| Type | training-orchestration (with minimal in-house compute kernels) |
| Contains CUDA Kernels | Yes (1 CUDA C++ + 2 Triton + 5 TileLang) |
| Primary Knowledge Dimensions | Dim 2 (Communication -- weight sync pipeline), Dim 3 (Parallelism -- CP integration, 8 dimensions), Dim 4 (Memory -- colocate offload/onload) |
| Recommended KernelWiki Priority | P0 (core training orchestration framework with unique weight sync, colocate memory management, and CP-aware RL loss) |

### S.2 Proposed Tags (for controlled vocabulary YAML)

```yaml
kernel_types:
  # New from slime
  - quantization-int4          # Fake INT4 quantization with per-block scale/zero-point for QAT
  - quantization-fp8-cast      # Blockwise FP8 cast (BF16/FP32 to e4m3fn) with per-block absmax
  - quantization-fp8-decast    # FP8 weight dequantization (e4m3fn to BF16)
  - sparse-attention-indexer   # DSA indexer: GEMM-based logit computation with causal masking
  - sparse-mla                 # Sparse Multi-Latent Attention: online softmax over sparse topk KV
  - learnable-softmax-attn     # FlashAttention wrapper with learnable per-head softmax offset
  - vocab-parallel-entropy     # Numerically stable vocab-parallel entropy with TP all-reduce
  - rl-policy-loss-compiled    # torch.compile-decorated PPO/GRPO policy loss computation
  - cross-system-nccl-broadcast  # NCCL broadcast spanning Megatron-to-SGLang process boundaries
  - delta-sparse-broadcast     # Sparse weight sync: bytewise diff with gap-encoded position packing
  - ipc-tensor-transfer        # CUDA IPC-based zero-copy tensor transfer between colocated processes
  - chunked-grad-allreduce     # TP gradient sync chunked into configurable pieces

techniques:
  # New from slime
  - colocate-offload-onload    # GPU-CPU weight migration cycle via torch_memory_saver
  - reloadable-nccl-groups     # NCCL group teardown/recreation for GPU memory reclamation
  - allgather-cp-dsa           # AllGather-based CP for DSA models (non-zigzag contiguous splitting)
  - grad-coalesce-chunked      # Chunked gradient coalescing for TP-side grad sync
  - memory-aware-comm          # NCCL ops wrapped with pre-call GPU memory check
  - delta-weight-sync          # Byte-level diff with gap-delta encoding and zstd compression
  - snapshot-prefetch-pipelining  # H2D/D2H transfer pipelining with dedicated CUDA streams
  - lock-guarded-cross-system-broadcast  # Ray lock prevents concurrent PP-stage broadcast deadlock
  - dual-backend-process-groups  # Parallel NCCL (GPU tensors) and Gloo (CPU barriers) groups
  - expert-subpass-pipelining  # Expert parameters split into sub-passes for receiver-side overlap
  - fp8-blockwise-weight-sync  # Blockwise FP8 quantization during weight sync
  - ue8m0-scale-encoding       # MXFP-style UE8M0 scale format for DeepGEMM compatibility
  - int4-qat-ste              # INT4 QAT with Straight-Through Estimator
  - fp8-weight-broadcast       # FP8-quantized weight broadcast (50% bandwidth reduction)
  - log-prob-chunked-softmax   # Memory-bounded log-prob via chunked softmax
  - weight-update-bucketing    # Configurable bucket size bounds memory during weight broadcast
  - async-safetensors-disk-transport  # Background thread for serialization + zstd + atomic writes
  - ray-object-store-data-plane  # Ray object store for rollout data transfer
  - compute-comm-overlap       # FSDP2/TP backward ReduceScatter overlapped with gradient computation

hardware_features:
  # No new hardware features (slime orchestrates upstream hardware-aware libraries)

source_categories:
  - training-orchestration     # RL post-training orchestration framework connecting training + inference
```

### S.3 Wiki Page Topics

| # | Wiki Subdirectory | Proposed Page ID | Title | Source Evidence | Related Existing KernelWiki Pages |
|---|-------------------|------------------|-------|----------------|-----------------------------------|
| 1 | training/ | training-weight-sync-pipeline | Cross-System Weight Synchronization Pipeline | `slime/backends/megatron_utils/update_weight/` | -- |
| 2 | training/ | training-colocate-offload | GPU Memory Colocate Offload/Onload for RL Training | `slime/backends/megatron_utils/actor.py`, `reloadable_process_group.py` | -- |
| 3 | training/ | training-rl-loss-computation | RL Loss Computation Pipeline (PPO/GRPO/GSPO) | `slime/backends/megatron_utils/loss.py`, `ppo_utils.py` | -- |
| 4 | training/ | training-fp8-weight-conversion | FP8 Weight Conversion Pipeline for Training-Inference Alignment | `slime/backends/megatron_utils/kernels/fp8_kernel.py`, `quantizer_fp8.py` | -- |
| 5 | training/ | training-int4-qat | INT4 QAT with Fake Quantization for RL Training | `slime/backends/megatron_utils/kernels/int4_qat/` | -- |
| 6 | communication/ | comm-delta-weight-sync | Delta Weight Synchronization with Sparse Encoding | `update_weight_from_distributed_delta.py` | -- |
| 7 | communication/ | comm-reloadable-process-groups | Reloadable NCCL Process Groups for Offload Cycles | `reloadable_process_group.py` | -- |
| 8 | parallelism/ | parallel-cp-aware-rl-loss | Context Parallel Integration with RL Loss Functions | `cp_utils.py`, `loss.py` | -- |
| 9 | parallelism/ | parallel-ray-train-inference-topology | Ray Actor Topology for Training-Inference Orchestration | `slime/ray/` | -- |
| 10 | training/ | training-sparse-mla | Sparse Multi-Latent Attention (TileLang Kernels) | `slime_plugins/models/glm5/ops/` | -- |

### S.4 Repository Mappings (slug -> org/repo)

```python
# For the PR candidate search script
"slime": "slimerl/slime",

# For the PR page generation script
"slime": "slimerl/slime",
```

### S.5 Keyword-to-Tag Mappings (for automated PR tagger)

```python
# keyword -> kernel_type tag
"int4_quant": "quantization-int4",
"fake_int4": "quantization-int4",
"fp8_cast": "quantization-fp8-cast",
"blockwise_cast_to_fp8": "quantization-fp8-cast",
"fp8_decast": "quantization-fp8-decast",
"fp8_cast_bf16": "quantization-fp8-decast",
"weight_dequant": "quantization-fp8-decast",
"sparse_mla": "sparse-mla",
"indexer_fwd": "sparse-attention-indexer",
"indexer_bwd": "sparse-attention-indexer",
"learnable_softmax": "learnable-softmax-attn",
"vocab_parallel_entropy": "vocab-parallel-entropy",
"policy_loss": "rl-policy-loss-compiled",
"compute_policy_loss": "rl-policy-loss-compiled",
"compute_approx_kl": "rl-policy-loss-compiled",
"update_weight": "cross-system-nccl-broadcast",
"nccl_broadcast": "cross-system-nccl-broadcast",
"delta_sync": "delta-sparse-broadcast",
"bytewise_diff": "delta-sparse-broadcast",
"ipc_tensor": "ipc-tensor-transfer",
"update_weights_from_tensor": "ipc-tensor-transfer",
"chunked_grad": "chunked-grad-allreduce",
"grad_coalesce": "chunked-grad-allreduce",

# keyword -> technique tag
"offload": "colocate-offload-onload",
"onload": "colocate-offload-onload",
"torch_memory_saver": "colocate-offload-onload",
"colocate": "colocate-offload-onload",
"reloadable_process_group": "reloadable-nccl-groups",
"reload_process_groups": "reloadable-nccl-groups",
"destroy_process_groups": "reloadable-nccl-groups",
"allgather_cp": "allgather-cp-dsa",
"allgather-cp": "allgather-cp-dsa",
"grad_coalesce_chunk": "grad-coalesce-chunked",
"SLIME_GRAD_COALESCE": "grad-coalesce-chunked",
"delta_weight": "delta-weight-sync",
"delta_sync": "delta-weight-sync",
"snapshot_prefetch": "snapshot-prefetch-pipelining",
"prefetch_snapshot": "snapshot-prefetch-pipelining",
"fp8_param_gather": "fp8-blockwise-weight-sync",
"ue8m0": "ue8m0-scale-encoding",
"deepgemm_weight_requant": "ue8m0-scale-encoding",
"int4_qat": "int4-qat-ste",
"FAKE_QAT_FLAG": "int4-qat-ste",
"log_probs_chunk_size": "log-prob-chunked-softmax",
"update_weight_buffer_size": "weight-update-bucketing",
"AsyncSafetensorsWriter": "async-safetensors-disk-transport",

# keyword -> hardware_feature tag
# (none -- slime orchestrates upstream libraries that exploit hardware features)
```

### S.6 PR Search Keywords (for candidate ledger)

```yaml
keywords_used:
  - update_weight
  - weight_sync
  - offload
  - onload
  - colocate
  - reloadable_process_group
  - fp8
  - int4
  - qat
  - quantiz
  - delta_sync
  - sparse_mla
  - indexer
  - context_parallel
  - allgather_cp
  - grad_coalesce
  - loss
  - ppo
  - grpo
  - gspo
  - reinforce
  - advantage
  - entropy
  - policy_loss
  - torch_memory_saver
  - memory_saver
  - rollout
  - sglang
  - megatron
  - ray
  - placement_group
  - health_monitor
  - profiler
  - mbridge
  - tilelang
```

### S.7 Inclusion Policy Lane

```yaml
training-orchestration:
  description: |
    Captures PRs from slime that modify RL training orchestration, weight sync,
    memory management, parallelism integration, precision management, or custom kernels.
    Skips pure docs, examples, CI-only, and formatting changes.
  capture_criteria:
    - changed_paths_match:
        - "slime/backends/megatron_utils/update_weight/**"
        - "slime/backends/megatron_utils/loss.py"
        - "slime/backends/megatron_utils/model.py"
        - "slime/backends/megatron_utils/actor.py"
        - "slime/backends/megatron_utils/kernels/**"
        - "slime/backends/megatron_utils/megatron_to_hf/**"
        - "slime/backends/megatron_utils/megatron_patch/**"
        - "slime/backends/megatron_utils/cp_utils.py"
        - "slime/utils/ppo_utils.py"
        - "slime/utils/reloadable_process_group.py"
        - "slime/utils/distributed_utils.py"
        - "slime/ray/**"
        - "slime_plugins/models/**/*.py"
        - "slime_plugins/mbridge/**"
        - "tools/convert_*.py"
        - "tools/fp8_*.py"
    - title_contains_any:
        - weight
        - sync
        - offload
        - onload
        - colocate
        - fp8
        - int4
        - qat
        - quantiz
        - loss
        - ppo
        - grpo
        - gspo
        - entropy
        - advantage
        - context_parallel
        - allgather_cp
        - delta
        - sparse_mla
        - indexer
        - mbridge
        - megatron
        - sglang
        - rollout
        - profiler
  skip_criteria:
    - changed_paths_match_only:
        - "docs/**"
        - "examples/**"
        - "*.md"
        - ".github/**"
        - "imgs/**"
    - pure_config_only: true
```

### S.8 Schema Extensions (if any)

Proposed new optional frontmatter fields for Wiki pages from this library:

- `scope: training-orchestration` -- distinguishes from compute kernel libraries and inference engines
- `communication_mode: cross-system | intra-training` -- whether the pattern bridges process boundaries
- `memory_lifecycle: offload | onload | static` -- whether the technique involves GPU-CPU migration
- `parallelism_dimensions: [dp, tp, pp, cp, ep, sp]` -- which parallelism dimensions are relevant
- `precision_pipeline_stage: training | weight-conversion | inference` -- where in the pipeline precision applies

### S.9 Hardware Features Relevant to This Library's Training Workloads

| Hardware Feature | Inference Relevance | Training Relevance | Specific Impact on slime |
|-----------------|--------------------|--------------------|--------------------------|
| NVLink 5 (1.8 TB/s) | Partial | Core | Doubles gradient AllReduce bandwidth and weight sync broadcast throughput |
| NVSwitch 4 (NVL72, 130 TB/s) | Partial | Core | Enables all-to-all bandwidth for MoE expert parallel at scale |
| NVLink-SHARP FP8 | No | Core | Could reduce gradient AllReduce bandwidth by 4x (not yet integrated) |
| Symmetric Memory (9x latency) | Partial | Core | Could accelerate small-message collectives in weight sync (not yet integrated) |
| Copy Engine (zero-SM transfer) | Partial | Core | Could free SMs during weight sync broadcast (not yet integrated) |
| MXFP8 hardware (Blackwell) | Yes | Core | UE8M0 scale format support enables DeepGEMM-compatible weight conversion |
| 192 MB L2 Cache (3.8x H100) | Beneficial | Beneficial | Improves activation recomputation and loss function recomputation |
| 192 GB HBM3e @ 8 TB/s | Core | Core | Larger models fit per GPU in colocate mode; fewer offload cycles needed |

### S.10 Upstream/Downstream Dependencies to Also Track

| Slug | GitHub URL | Relationship | Justification |
|------|-----------|-------------|---------------|
| megatron-lm | NVIDIA/Megatron-LM | kernel-provider | Provides all training compute kernels, parallelism, optimizer, gradient sync |
| transformer-engine | NVIDIA/TransformerEngine | kernel-provider | FP8 training kernels, fused LayerNorm, fused attention |
| sglang | sgl-project/sglang | runtime-dependency | Inference engine for rollout generation; weight sync target |
| nccl | NVIDIA/nccl | communication-backend | All NCCL collectives for gradient sync and weight broadcast |
| flash-attn | Dao-AILab/flash-attention | kernel-provider | FlashAttention kernels used in custom learnable softmax attention |
| ray | ray-project/ray | runtime-dependency | Distributed actor orchestration, placement groups, object store |
| torch-memory-saver | -- | runtime-dependency | GPU-CPU memory migration for colocate offload/onload |
| tilelang | -- | kernel-provider | TileLang JIT-compiled kernels for DSA indexer and sparse MLA |
| fla | sustcsonglin/flash-linear-attention | kernel-provider | Gated delta rule kernels for Qwen GDN architecture |
| deep-ep | -- | communication-backend | Optional DeepEP for MoE expert parallel communication |
