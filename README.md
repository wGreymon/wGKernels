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
| `activation` | `silu` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
|  | `sigmoid` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
|  | `exp` | `numel=67,108,864` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
| `elementwise` | `add / sub / mul` | `shape=(16384,4096)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
| `embedding / indexing` | `embedding` | `weight=(128000,4096), indices=(8,4096)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
| `gemm / matmul` | `sgemm` | `M=N=K=4096` | `fp32` | TBD | TBD | TBD | TBD | CPU scalar baseline ready |
| `attention` | `self_attention` | `batch=4, q=2048, kv=2048, d=128, vd=128` | `fp32` | TBD | TBD | TBD | TBD | CPU scalar baseline ready |
| `convolution` | `conv2d_nchw` | `n=8, cin=256, cout=256, h=w=56, k=3` | `fp32` | TBD | TBD | TBD | TBD | CPU naive + CUDA 4 algos ready |
| `norm` | `batchnorm2d_inference_nchw` | `shape=(64,512,14,14)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
|  | `rmsnorm` | `shape=(8,4096,4096)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA warp-reduce baselines ready |
| `pooling` | `maxpool2d_nchw` | `shape=(32,256,112,112), k=2,s=2` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
| `layout` | `concat / permute / copy` | `shape=(16,128,56,56)` | `fp32` | TBD | TBD | TBD | TBD | CPU + CUDA naive baselines ready |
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
# CTest 快速回归（覆盖 CPU quick + CUDA quick）
ctest --test-dir build --output-on-failure

# 一键运行全量测试（支持 --quick、--profile、--filter）
python3 tests/run_tests.py --device cuda
python3 tests/run_tests.py --device cpu --quick

# 运行单个算子测试脚本
python3 tests/test_reduce/scripts/test_reduce.py --device cuda
python3 tests/test_conv2d/scripts/test_conv2d.py --device cuda
python3 tests/test_activation/scripts/test_activation.py --device cpu --op-name silu
```

## 当前实现进度

> 状态说明：
> `Not Started`：尚未开始
> `In Progress`：正在推进（含 baseline / 部分算法）
> `Done`：当前阶段完成并通过基本验证

| 类别 | 代表算子 | 当前状态 | 已实现（CPU / CUDA） | 待实现与优化重点 |
| --- | --- | --- | --- | --- |
| `reduce` | `sum`、`max`、`argmax`、`softmax`、`row-wise softmax`、`logsumexp` | `In Progress` | CPU + CUDA：`sum`、`max`、`argmax`、`softmax`（1D） | `row-wise softmax`、`logsumexp`、单 pass warp/block 优化 |
| `convolution` | `conv2d`、`depthwise`、`im2col`、`implicit_gemm` | `In Progress` | CPU：`conv2d_nchw`；CUDA：`naive`、`im2col_gemm`、`direct_tiled`、`implicit_gemm` | SM89 分块/Tensor Core、CUTLASS 与 `cuDNN` 对标 |
| `activation` | `silu`、`sigmoid`、`exp`、`relu`、`gelu` | `In Progress` | CPU + CUDA：`silu`、`sigmoid`、`exp` | `float4` 向量化读写、`relu` / `gelu` |
| `elementwise` | `add`、`sub`、`mul`、`div` | `In Progress` | CPU + CUDA：`add`、`sub`、`mul` | `float4` 向量化读写、broadcast、`div` |
| `norm` | `batchnorm2d`、`rmsnorm`、`layernorm` | `In Progress` | CPU + CUDA：`batchnorm2d_inference_nchw`、`rmsnorm` | `layernorm`、`groupnorm`、vectorized `rmsnorm` |
| `pooling` | `maxpool2d_nchw`、`avgpool2d`、`global_avgpool2d` | `In Progress` | CPU + CUDA：`maxpool2d_nchw` | `avgpool2d`、`global_avgpool2d`、shared memory tiling |
| `layout` | `concat`、`permute`、`copy_1d`、`transpose` | `In Progress` | CPU + CUDA：`concat_nchw_axis1`、`permute_nchw_to_nhwc`、`permute_nhwc_to_nchw`、`copy_1d` | shared memory bank-conflict-free `transpose` |
| `embedding / indexing` | `embedding`、`slice_1d`、`gather_1d`、`topk_1d`、`sort_1d` | `In Progress` | CPU + CUDA：`embedding`、`slice_1d`、`gather_1d`、`topk_1d`、`sort_1d` | 并行 bitonic/radix `sort_1d` 与块级 `topk_1d` |
| `gemm / matmul` | `sgemm`、`hgemm`、`bf16 gemm`、`batched gemm` | `In Progress` | CPU：`sgemm` | CUDA Core Tiled SGEMM -> SM89 Tensor Core `hgemm`、`cuBLAS` 对标 |
| `attention` | `self_attention`、Prefill `FlashAttention`、Decode `Split-KV/PagedAttention`、Linear Attention | `In Progress` | CPU：`self_attention` | CUDA standard / Prefill FlashAttention / Decode Split-KV PagedAttention、Linear Attention（Gated DeltaNet） |
| `gemv` | `sgemv`、`hgemv`、`batched gemv` | `Not Started` | - | CPU + CUDA warp-reduce `sgemv` / `hgemv` |
| `rope / position_encoding` | `rope_1d`、`rope_2d`、`mrope` | `Not Started` | - | CPU + CUDA 原地 `rope`、多模态 `2D / M-RoPE` |
| `kv_cache` | `reshape_and_cache`（Paged KV NHD/HND） | `Not Started` | - | Paged KV Cache 写入与 fp16/bf16/fp8 转换 |
| `moe / grouped_gemm` | `grouped_gemm`、`moe_topk_router`、`token_permute / unpermute` | `Not Started` | - | 变长 $M$ `grouped_gemm`、MoE Dispatch/Combine |
| `sampling & scan` | `topk_topp_sampling`、`min_p_sampling`、`prefix_sum (scan)` | `Not Started` | - | 并行 Blelloch/Decoupled Lookback `scan`、FlashInfer 风格无排序 Rejection Sampling |
| `resize / cv_postprocess` | `resize2d (nearest / bilinear)`、`gpu_nms`、`grid_sample` | `Not Started` | - | YOLOX/分割上采样插值、Bitmask `gpu_nms`、`grid_sample` |
| `quantization` | W4A16/W8A16（Weight-Only）、W8A8（INT8/FP8）、`quantize/dequantize` | `Not Started` | - | Decode 访存受限 W4A16 GEMV 与 Prefill Tensor Core W8A8/FP8 GEMM |
| `fused ops` | LLM（`SwiGLU`、`Residual+RMSNorm`、`QKNorm+RoPE`）、CV（`Conv2d+Bias+SiLU`、`Bias+ReLU/GELU`） | `Not Started` | - | 带宽受限高收益融合算子，对标 `FlashInfer / PyTorch` |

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
