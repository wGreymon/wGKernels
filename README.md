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

当前仓库计划围绕以下算子大类展开：

1. `gemm / matmul`
2. `gemv`
3. `reduce`
4. `norm`
5. `embedding / indexing`
6. `activation`
7. `elementwise`
8. `attention`
9. `convolution`
10. `pooling`
11. `layout`
12. `quantization`
13. `fused ops`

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
| `gemm / gemv` | `PyTorch matmul` | `cuBLAS / cuBLASLt` |
| `reduce` | `PyTorch` | `PyTorch` |
| `norm` | `PyTorch` | `PyTorch` |
| `embedding / indexing` | `PyTorch` | `PyTorch` |
| `activation` | `PyTorch` | `PyTorch` |
| `elementwise` | `PyTorch` | `PyTorch` |
| `attention` | `PyTorch reference attention / SDPA` | `FlashAttention` |
| `convolution` | `PyTorch conv` | `cuDNN` |
| `pooling` | `PyTorch max_pool2d` | `cuDNN / PyTorch` |
| `quantization` | `PyTorch / reference implementation` | `cuBLASLt / CUTLASS` |
| `layout` | `PyTorch cat / permute / clone` | `effective bandwidth ceiling` |
| `fused ops` | `PyTorch 组合表达式` | `PyTorch / fused reference implementation` |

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
| `reduce` | `sum`、`max`、`argmax`、`softmax`、`logsumexp` | `In Progress` | CPU + CUDA：`sum`、`max`、`argmax`、`softmax` | row-wise reduce、`logsumexp`、单 pass warp/block 优化 |
| `convolution` | `conv2d`、`depthwise`、`im2col`、`implicit_gemm` | `In Progress` | CPU：`conv2d_nchw`；CUDA：`naive`、`im2col_gemm`、`direct_tiled`、`implicit_gemm` | CUTLASS / Tensor Core / SM89 分块优化与 `cuDNN` 对标 |
| `activation` | `silu`、`sigmoid`、`exp`、`relu`、`gelu` | `In Progress` | CPU + CUDA：`silu`、`sigmoid`、`exp` | 向量化读写（`float4`）、`relu` / `gelu` |
| `elementwise` | `add`、`sub`、`mul`、`div` | `In Progress` | CPU + CUDA：`add`、`sub`、`mul` | 向量化读写、broadcast、`div` |
| `norm` | `batchnorm2d`、`rmsnorm`、`layernorm` | `In Progress` | CPU + CUDA：`batchnorm2d_inference_nchw`、`rmsnorm` | `layernorm`、`groupnorm`、vectorized rmsnorm |
| `pooling` | `maxpool2d_nchw`、`avgpool2d` | `In Progress` | CPU + CUDA：`maxpool2d_nchw` | `avgpool2d`、shared memory tiling |
| `layout` | `concat`、`permute`、`copy_1d`、`transpose` | `In Progress` | CPU + CUDA：`concat_nchw_axis1`、`permute_nchw_to_nhwc`、`permute_nhwc_to_nchw`、`copy_1d` | shared memory bank-conflict-free `transpose` |
| `embedding / indexing` | `embedding`、`slice_1d`、`gather_1d`、`topk_1d`、`sort_1d` | `In Progress` | CPU + CUDA：`embedding`、`slice_1d`、`gather_1d`、`topk_1d`、`sort_1d` | 并行 bitonic/radix `sort_1d` 与块级 `topk_1d` |
| `gemm / matmul` | `sgemm`、`hgemm`、`batched gemm` | `In Progress` | CPU：`sgemm` | CUDA shared tiling / SM89 Tensor Core、`cuBLAS` 对标 |
| `attention` | `self_attention`、`flash attention` | `In Progress` | CPU：`self_attention` | CUDA standard / online-softmax tiled flash attention |
| `gemv` | `sgemv`、`batched gemv` | `Not Started` | - | CPU + CUDA warp-reduce `sgemv` |
| `quantization` | `quantize`、`dequantize`、`int8 gemm`、`fp8 ops` | `Not Started` | - | `quantize`、`dequantize`、`int8 gemm`、`fp8 ops` |
| `fused ops` | `bias+relu`、`bias+gelu`、`residual+rmsnorm` | `Not Started` | - | `bias+relu`、`bias+gelu`、`residual+rmsnorm` |

## 后续计划

- 优先补齐 CUDA `gemm`、`gemv`、`attention` baseline 并进入 SM89 性能优化
- 为每类算子补齐 C++ benchmark driver 与 NCU profiling 分析
- 推进 CUTLASS 与 CUDA Core / Tensor Core 实现的横向对标

## 维护方式

当某个算子完成后，更新上表中的：

- `当前状态`
- `已实现（CPU / CUDA）`
- `待实现与优化重点`
