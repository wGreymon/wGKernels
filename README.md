# wGKernel

`wGKernel` 是一个面向通用高性能算子工程师方向的学习与实践仓库，用于系统实现、优化并记录各类高性能算子。

这个仓库的目标是开发达到工业级实现的 kernel，包括：

- 算子数学定义与输入输出语义
- 朴素实现与高性能实现
- 正确性验证
- benchmark 与性能对比
- 优化思路沉淀，例如 `tiling`、`vectorization`、`memory coalescing`、`shared memory`、`warp-level optimization`、`fusion`

## 项目目标

- 面向求职场景，系统实现高频高价值算子
- 形成可展示的高性能算子作品集
- 持续积累 CUDA / CPU / 量化 / 融合优化经验
- 为后续面试准备提供统一的代码与文档入口

## 当前范围

当前阶段以 NVIDIA GPU 和 CPU baseline 为主，按同一算子、多种实现路线推进：

1. `cpu/`：CPU 朴素实现，作为正确性基线。
2. `simd/`：CPU 指令集加速实现。
3. `cuda/`：纯手写 CUDA kernel。
4. `cutlass/`：调用 CUTLASS 组件实现算子，作为工业级 GPU 实现参考。
5. `metaX/`：沐曦计算平台实现或占位，当前按平台目录保留结构。

## 规划方向

当前仓库同时面向 **CV（CNN / 检测 / ViT）** 与 **LLM（含 VLM / MoE 推理服务）** 两大方向，围绕以下算子大类展开，并跨算子推进 **`FP16 / BF16`（及后续 `FP8 / INT8`）多精度支持**：

1. `gemm / matmul`
2. `gemv`
3. `reduce`（含 `row-wise softmax` / `logsumexp`）
4. `norm`
5. `embedding / indexing`
6. `activation`
7. `elementwise`
8. `attention`（Prefill FlashAttention + Decode Split-KV / PagedAttention + Linear Attention）
9. `rope / position_encoding`（1D RoPE、2D / M-RoPE）
10. `kv_cache`（Paged `reshape_and_cache` 等 KV 写入与量化原语）
11. `moe / grouped_gemm`（`grouped_gemm`、`moe_topk_router`、`token_permute / unpermute`）
12. `sampling & scan`（Top-K / Top-P / Min-P 无排序 Rejection Sampling、并行前缀和 `scan`）
13. `convolution`
14. `pooling`
15. `resize / cv_postprocess`（Nearest / Bilinear `resize2d`、`gpu_nms`、`grid_sample`）
16. `layout`
17. `quantization`（Weight-Only W4A16/W8A16 与 W8A8 INT8/FP8）
18. `fused ops`（LLM `SwiGLU` / `Residual+RMSNorm` / `QKNorm+RoPE` 与 CV `Conv2d+Bias+SiLU` 等）

## 实现原则

每个算子尽量按照统一方式推进：

1. 明确问题定义与接口形式
2. 实现 baseline 版本
3. 实现高性能版本
4. 完成正确性验证
5. 补充 benchmark、profiling 与优化记录

## 项目结构

```text
wGKernels/
├── CMakeLists.txt
├── cmake/
├── include/
├── cpu/
├── simd/
├── cuda/
├── cutlass/
├── metaX/
├── python/
├── tests/
├── benchmarks/
├── ncu/
└── README.md
```

各目录职责如下：

- `cmake/`：统一管理 CMake 模块、CUDA 配置与公共构建逻辑
- `include/`：公共头文件与对外接口声明（`cpu/`、`cuda/` 等）
- `cpu/`：CPU 朴素 baseline
- `simd/`：CPU 指令集加速实现（占位）
- `cuda/`：纯手写 CUDA kernel 实现及 `cuda/common/` 公共 CUDA 基础设施
- `cutlass/`：基于 CUTLASS 的 GPU 算子实现（占位）
- `metaX/`：沐曦计算平台实现或占位
- `python/`：按后端拆分的零拷贝 `pybind11` 扩展模块（`wgkernel_cpu`、`wgkernel_cuda`）
- `tests/`：统一正确性测试与一键测试入口 `tests/run_tests.py`
- `benchmarks/`：各后端性能 benchmark 与工业实现对标
- `ncu/`：Nsight Compute 脚本、指标集合、报告与分析记录
- `docs/`：可选的本地笔记目录（默认 `.gitignore` 忽略）

## 正确性与性能对标

项目将“正确性验证”和“性能 benchmark”分开维护。

正确性测试默认优先对齐 `PyTorch`，性能 benchmark 则按算子类别分别对齐工业界常用实现：

| 类别 | 正确性参考 | 性能对标 |
| --- | --- | --- |
| `gemm / gemv` | `PyTorch matmul` | `cuBLAS / cuBLASLt / CUTLASS` |
| `reduce` | `PyTorch` | `PyTorch / FlashInfer` |
| `norm` | `PyTorch` | `PyTorch / FlashInfer` |
| `embedding / indexing` | `PyTorch` | `PyTorch` |
| `activation` | `PyTorch` | `PyTorch` |
| `elementwise` | `PyTorch` | `PyTorch` |
| `attention` | `PyTorch reference attention / SDPA` | `FlashInfer / FlashAttention` |
| `rope / position_encoding` | `PyTorch` | `FlashInfer` |
| `kv_cache` | `PyTorch` | `FlashInfer` |
| `moe / grouped_gemm` | `PyTorch` | `FlashInfer / CUTLASS` |
| `sampling & scan` | `PyTorch topk / sort / cumsum` | `FlashInfer / CUB` |
| `convolution` | `PyTorch conv` | `cuDNN / CUTLASS` |
| `pooling` | `PyTorch max_pool2d / avg_pool2d` | `cuDNN / PyTorch` |
| `resize / cv_postprocess` | `PyTorch interpolate / torchvision.ops.nms / grid_sample` | `PyTorch / TensorRT / 理论带宽` |
| `quantization` | `PyTorch / reference implementation` | `cuBLASLt / CUTLASS / FlashInfer` |
| `layout` | `PyTorch cat / permute / clone` | `effective bandwidth ceiling` |
| `fused ops` | `PyTorch 组合表达式` | `FlashInfer / cuDNN / PyTorch fused` |

## 算子实现性能表

本仓库的性能记录以 `CPU baseline` 为锚点。每个算子先记录 CPU 朴素实现的 latency，
之后再记录 CUDA、CUTLASS、PyTorch 等实现的 latency，便于横向计算加速比。

核心指标：

```text
speedup_vs_cpu = cpu_baseline_latency / implementation_latency
```

`speedup_vs_cpu > 1.0x` 表示该实现快于 CPU baseline。

完整 benchmark 命令、多规模曲线、NCU/perf 分析放在各算子的 `profiling/` 文档中；
README 只维护最适合横向比较的代表性结果。

| category | op | shape/computing size | dtype | cpu | python/pytorch | cuda | cutlass | note |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `activation` | `silu` / `relu` / `gelu` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
|  | `sigmoid` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
|  | `exp` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
| `elementwise` | `add / sub / mul / div / bias_add` | `shape=(16384,4096)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
| `embedding / indexing` | `embedding / slice / gather / scatter` | `weight=(128000,4096), indices=(8,4096)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
| `gemm / matmul` | `sgemm / batched_sgemm / hgemm` | `M=N=K=4096` | `fp32/fp16` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
| `attention` | `self_attention` | `batch=4, q=2048, kv=2048, d=128, vd=128` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA (`standard`/`flash_like`) ready |
| `convolution` | `conv2d_nchw` | `n=8, cin=256, cout=256, h=w=56, k=3` | `fp32` | TBD | TBD | TBD | TBD | CPU naive + CUDA 4 algos ready |
| `norm` | `batchnorm2d_inference_nchw` | `shape=(64,512,14,14)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
|  | `rmsnorm / layernorm / groupnorm` | `shape=(8,4096,4096)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
| `pooling` | `maxpool2d / avgpool2d / global_avgpool2d` | `shape=(32,256,112,112), k=2,s=2` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
| `layout` | `concat / permute / copy / transpose` | `shape=(16,128,56,56)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA baselines ready |
| `reduce` | `sum` | `numel=67,108,864` | `fp32` | TBD | TBD | 1.0816 ms | TBD | CUDA handwritten v2, [analysis](tests/test_reduce/profiling/reduce_performance_analysis.md) |
|  | `max` | `numel=67,108,864` | `fp32` | TBD | TBD | 1.0812 ms | TBD | CUDA handwritten v2, [analysis](tests/test_reduce/profiling/reduce_performance_analysis.md) |
|  | `argmax` | `numel=67,108,864` | `fp32` | TBD | TBD | 1.1303 ms | TBD | CUDA handwritten v1, [analysis](tests/test_reduce/profiling/reduce_performance_analysis.md) |
|  | `softmax` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA multi-pass baselines ready |

维护规则：

1. 同一个 `op + shape/problem size + dtype` 下，必须先有 `cpu` baseline 行。
2. `cpu`、`cuda`、`cutlass`、`python/pytorch` 列均记录 latency，默认单位为 `ms`。
3. Python 测试脚本会覆盖多个 shape；README 性能表只记录该算子测试集合中最大的 `shape/computing size`，用于展示最直观的加速比。
4. 完整多规模 benchmark 放到对应算子的 `profiling/` 文档。
5. 加速比由同一行的 `CPU latency / backend latency` 计算；不同 shape 不直接比较。
6. 每次更新性能数字时，同步记录硬件、软件版本和 benchmark 命令。

## 构建与测试

项目使用 `CMake` 管理构建，会自动从当前 `Python3` 环境检测 `pybind11`：

```bash
cmake -S . -B build
cmake --build build -j
```

常用选项：

- `-DWGKERNEL_ENABLE_CPU=ON/OFF`
- `-DWGKERNEL_ENABLE_CUDA=ON/OFF`
- `-DWGKERNEL_BUILD_PYTHON=ON/OFF`
- `-DWGKERNEL_BUILD_BENCHMARKS=ON/OFF`
- `-DWGKERNEL_ENABLE_TESTS=ON/OFF`
- `-DCMAKE_CUDA_ARCHITECTURES=native`

运行统一测试与单个算子脚本（`test_utils.py` 会自动探测 `build/python`，无需手动设置 `PYTHONPATH`）：

```bash
# CTest 快速回归（覆盖 12 类 CPU 算子与全部 18 类 GPU quick 用例；GPU-only 算子在 CPU 后端自动 [SKIP]）
ctest --test-dir build --output-on-failure

# 一键运行全量测试（支持 --quick、--profile、--filter）
python3 tests/run_tests.py --device cuda
python3 tests/run_tests.py --device cpu --quick

# 运行单个算子测试脚本
python3 tests/test_reduce/scripts/test_reduce.py --device cuda
python3 tests/test_attention/scripts/test_attention.py --device cuda
python3 tests/test_moe/scripts/test_moe.py --device cuda
python3 tests/test_conv2d/scripts/test_conv2d.py --device cuda
python3 tests/test_activation/scripts/test_activation.py --device cpu --op-name silu
```

## 当前实现进度

目前全部 **18 大类算子**均已在 **CUDA（`wgkernel_cuda`，66 个导出算子）** 完成 v1 baseline 与 PyTorch 对拍验证；**CPU（`wgkernel_cpu`，43 个导出算子）** 覆盖前 12 个基础与序列核心大类（含 `self_attention`），其余 7 类 GPU 专项扩展在 CPU 测试中通过 `resolve_ops` 自动 `[SKIP]`。

> 状态说明：
> `Not Started`：尚未开始
> `In Progress`：v1 baseline 与正确性测试就绪，继续推进高性能优化 / 多精度（FP16/BF16/INT8/FP8） / NCU benchmark
> `Done`：当前阶段完成并通过基本验证

| 类别 | 代表算子 | 当前状态 | 已实现（CPU / CUDA） | 下一步优化重点 |
| --- | --- | --- | --- | --- |
| `reduce` | `reduce_sum`、`reduce_max`、`reduce_argmax`、`softmax`、`row_softmax`、`logsumexp` | `In Progress` | CPU + CUDA：`reduce_sum`、`reduce_max`、`reduce_argmax`、`softmax`、`row_softmax`、`logsumexp` | online single-pass 融合、warp/vec4 与 benchmark |
| `convolution` | `conv2d_nchw`（`naive`、`im2col_gemm`、`direct_tiled`、`implicit_gemm`） | `In Progress` | CPU：`conv2d_nchw`；CUDA：4 种算法 | SM89 分块 / Tensor Core、CUTLASS 与 `cuDNN` 对标 |
| `activation` | `silu`、`sigmoid`、`exp`、`relu`、`gelu` | `In Progress` | CPU + CUDA：5 个算子全覆盖 | `float4` 向量化读写与多精度模板 |
| `elementwise` | `add`、`sub`、`mul`、`div`、`bias_add` | `In Progress` | CPU + CUDA：5 个算子全覆盖 | `float4` 向量化读写与通用 broadcast |
| `norm` | `batchnorm2d_inference_nchw`、`rmsnorm`、`layernorm`、`groupnorm` | `In Progress` | CPU + CUDA：4 个算子全覆盖 | `float4` vectorized norm 与 `FP16/BF16` 支持 |
| `pooling` | `maxpool2d_nchw`、`avgpool2d_nchw`、`global_avgpool2d_nchw` | `In Progress` | CPU + CUDA：3 个算子全覆盖 | shared memory tiling 与 benchmark driver |
| `layout` | `concat_nchw_axis1`、`permute_nchw_to_nhwc`、`permute_nhwc_to_nchw`、`copy_1d`、`transpose_2d` | `In Progress` | CPU + CUDA：5 个算子全覆盖 | bank-conflict-free shared tile `transpose` 与向量化 |
| `embedding / indexing` | `embedding`、`slice_1d`、`gather_1d`、`scatter_1d`、`topk_1d`、`sort_1d` | `In Progress` | CPU + CUDA：6 个算子全覆盖 | 并行 bitonic/radix `sort_1d` 与块级 `topk_1d` |
| `gemm / matmul` | `sgemm`（`naive`/`tiled`）、`batched_sgemm`、`hgemm` | `In Progress` | CPU + CUDA：`sgemm`、`batched_sgemm`、`hgemm` | SM89 double-buffer / Tensor Core WMMA/MMA 与 `cuBLAS` 对标 |
| `gemv` | `sgemv`、`batched_sgemv` | `In Progress` | CPU + CUDA：`sgemv`、`batched_sgemv` | `float4` 向量化 warp-reduce 与 `hgemv` |
| `rope / position_encoding` | `rope_1d`、`rope_2d` | `In Progress` | CPU + CUDA：`rope_1d`、`rope_2d` | 原地 RoPE、`FP16/BF16` 与 M-RoPE 变体 |
| `kv_cache` | `reshape_and_cache` | `In Progress` | CUDA only：`reshape_and_cache` | `FP16/BF16/FP8` 写入、向量化与 HND/NHD 布局扩展 |
| `attention` | `self_attention`（`standard`/`flash_like`）、`paged_attention_decode`、`linear_attention` | `In Progress` | CPU：`self_attention`；CUDA：`self_attention`（2 算法）、`paged_attention_decode`、`linear_attention` | Split-KV Decode、SM89 Tensor Core Prefill 与 `FlashInfer` 对标 |
| `moe / grouped_gemm` | `moe_topk_router`、`moe_token_permute`、`moe_token_unpermute`、`grouped_sgemm` | `In Progress` | CUDA only：4 个算子全覆盖 | 持久化 Tile `grouped_gemm` 与无原子 Warp-Aggregated Combine |
| `sampling & scan` | `prefix_sum_1d`、`topk_topp_sampling` | `In Progress` | CUDA only：`prefix_sum_1d`（多级递归 scan）、`topk_topp_sampling` | Decoupled Lookback `scan`、大词表与无排序 Rejection Sampling |
| `resize / cv_postprocess` | `resize2d_nearest_nchw`、`resize2d_bilinear_nchw`、`grid_sample_nchw`、`nms_2d` | `In Progress` | CUDA only：4 个算子全覆盖 | Bitmask 多块并行 `nms_2d` 与纹理/向量化访存 |
| `quantization` | `quantize_per_tensor_int8`、`dequantize_per_tensor_int8`、`quantize_per_token_int8`、`w8a8_gemm`、`w8a16_gemv` | `In Progress` | CUDA only：5 个算子全覆盖 | `dp4a` / Tensor Core INT8/FP8、`W4A16` 与量化融合 |
| `fused ops` | `fused_swiglu`、`fused_residual_rmsnorm`、`fused_bias_relu`、`fused_bias_gelu`、`fused_conv2d_bias_silu` | `In Progress` | CUDA only：5 个算子全覆盖 | 向量化访存、`QKNorm+RoPE` 与 `FlashInfer` 对标 |

## 后续计划（P0 / P1 / P2 梯队路线）

全仓库接口将同步补齐 **横切基础能力**：将 `FP16 / BF16`（及量化所需 `FP8 / INT8`）作为一等公民接入 C++/CUDA 核函数与零拷贝 Python 绑定。算子按三梯队聚焦推进：

- **P0（核心王牌 — 卷到 SM89 屋顶线，配齐 C++/CUDA benchmark + NCU 完整分析，对标 cuBLAS / FlashInfer / CUTLASS / cuDNN）**：
  `GEMM (SGEMM / HGEMM Tensor Core)`、`GEMV`、`Attention (Prefill FlashAttention + Decode Split-KV PagedAttention)`、`Reduce / Row-wise Softmax / RMSNorm`、`Conv2d (Implicit GEMM / Tensor Core)`、`Transpose (Bank-conflict-free)`
- **P1（高频刚需 — 补齐 CV + LLM Serving 完整拼图）**：
  `RoPE (1D / 2D / M-RoPE)`、`Paged KV Cache (reshape_and_cache)`、`Fused SwiGLU`、`Fused Residual+RMSNorm`、`Resize2d (Nearest/Bilinear)`、`Scan (Prefix Sum)`、`Top-K / Top-P / Min-P Sampling`
- **P2（高阶差异化加分项）**：
  `Grouped GEMM & MoE Permute/Unpermute`、`Quantization (W4A16 / W8A8 / FP8)`、`GPU Bitmask NMS / GridSample`、`Linear Attention (Gated DeltaNet) + Causal Conv1d`、`Conv2d + Bias + SiLU`、`AvgPool2d / Global AvgPool2d`

## 维护方式

当某个算子完成后，更新上表中的：

- `当前状态`
- `已实现（CPU / CUDA）`
- `待实现与优化重点`
