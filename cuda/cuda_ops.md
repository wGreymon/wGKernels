# CUDA 算子开发计划

`cuda/` 目录用于存放各类 CUDA 高性能算子的实现、公共运行时工具（`cuda/common/`）、benchmark 和 profiling 记录。

当前阶段目标：

- 同时覆盖常见 **CV（CNN / 检测 / ViT）** 与 **LLM（含 VLM / MoE 推理服务）** 核心算子。
- 每个算子先实现清晰、安全的 naive/baseline 版本，并通过 `wgkernel_cuda` 零拷贝 `torch.Tensor` 接口对齐 PyTorch。
- 逐步引入 **`FP16 / BF16`（及后续 `FP8 / INT8`）** 模板支持，按 P0/P1/P2 梯队补充 C++ benchmark driver、NCU Roofline 分析与 SM89 性能优化。
- 优先对齐 NVIDIA CUDA 平台，CV 算子主要对标 `cuDNN / CUTLASS`，LLM Serving 算子主要对标 `FlashInfer / cuBLASLt`。

## 状态说明

| 状态 | 含义 |
| --- | --- |
| `Not Started` | 尚未开始 |
| `Planned` | 已规划目录或文档，但还没有实现 |
| `Correctness Ready` | 已有 CUDA 实现并通过 Python 对拍测试（含边界与大 shape） |
| `Benchmark Ready` | 已有 C++/CUDA benchmark 与性能对标 |
| `Optimizing` | 正在进行性能优化与 NCU 分析 |
| `Done` | 当前阶段完成 |

## 总览

| 类别 | 目录 | 当前状态 | 正确性参考 | 性能对标 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| `reduce` | `cuda/reduce/` | `Benchmark Ready` | PyTorch (`sum`, `max`, `argmax`, `softmax`) | PyTorch / FlashInfer | 补 `row-wise softmax`、`logsumexp` 与单 pass 融合 |
| `convolution` | `cuda/convolution/` | `Correctness Ready` | PyTorch `conv2d`（4 种算法已对拍） | cuDNN / CUTLASS | 补 `conv2d_benchmark.cu` 并优化 shared tiling / Tensor Core |
| `activation` | `cuda/activation/` | `Correctness Ready` | PyTorch (`silu`, `sigmoid`, `exp`) | PyTorch | 向量化读写（`float4`）、补 `relu`/`gelu` 与 benchmark driver |
| `elementwise` | `cuda/elementwise/` | `Correctness Ready` | PyTorch (`add`, `sub`, `mul`) | PyTorch | 向量化读写、broadcast、补 `div` 与 benchmark driver |
| `norm` | `cuda/norm/` | `Correctness Ready` | PyTorch (`batchnorm2d`, `rmsnorm`) | PyTorch / FlashInfer | 补 `layernorm`、`groupnorm` 与 vectorized `rmsnorm` |
| `pooling` | `cuda/pooling/` | `Correctness Ready` | PyTorch `max_pool2d` | PyTorch / cuDNN | 补 `avgpool2d`、`global_avgpool2d`、tiling 与 benchmark driver |
| `layout` | `cuda/layout/` | `Correctness Ready` | PyTorch (`cat`, `permute`, `clone`) | effective bandwidth | 补 bank-conflict-free `transpose` 与向量化 |
| `embedding / indexing` | `cuda/embedding_indexing/` | `Correctness Ready` | PyTorch (`embedding`, `slice`, `gather`, `topk`, `sort`) | PyTorch | 用并行 bitonic/radix 替换单线程 naive `topk/sort` |
| `gemm / matmul` | `cuda/gemm/` | `Planned` | PyTorch / cuBLAS | cuBLAS / cuBLASLt / CUTLASS | P0：实现 CUDA Core SGEMM -> SM89 Tensor Core HGEMM 并对标 cuBLAS |
| `gemv` | `cuda/gemv/` | `Planned` | PyTorch | cuBLAS / 理论带宽 | P0：实现 warp-reduce SGEMV / HGEMV baseline |
| `attention` | `cuda/attention/` | `Planned` | PyTorch SDPA | FlashInfer / FlashAttention | P0：Prefill FlashAttention + Decode Split-KV PagedAttention + Linear Attention |
| `rope / position_encoding` | `cuda/rope/` | `Planned` | PyTorch | FlashInfer | P1：实现 1D RoPE 与多模态 2D / M-RoPE |
| `kv_cache` | `cuda/kv_cache/` | `Planned` | PyTorch | FlashInfer | P1：实现 Paged KV `reshape_and_cache`（fp16/bf16/fp8） |
| `moe / grouped_gemm` | `cuda/moe/` | `Planned` | PyTorch | FlashInfer / CUTLASS | P2：实现变长 $M$ `grouped_gemm`、`moe_topk_router`、`token_permute/unpermute` |
| `sampling & scan` | `cuda/sampling/` | `Planned` | PyTorch `topk`/`sort`/`cumsum` | FlashInfer / CUB | P1：实现并行 `scan` 与无排序 Top-K/Top-P/Min-P Rejection Sampling |
| `resize / cv_postprocess` | `cuda/resize/` | `Planned` | PyTorch / torchvision | PyTorch / TensorRT | P1/P2：实现 Nearest/Bilinear `resize2d`、Bitmask `gpu_nms`、`grid_sample` |
| `quantization` | `cuda/quantization/` | `Planned` | PyTorch / reference | cuBLASLt / CUTLASS / FlashInfer | P2：拆分 Weight-Only（W4A16/W8A16 GEMV）与 W8A8（INT8/FP8 GEMM）两条线 |
| `fused ops` | `cuda/fused_ops/` | `Planned` | PyTorch 组合表达式 | FlashInfer / cuDNN / fused reference | P1/P2：`SwiGLU`、`Residual+RMSNorm`、`QKNorm+RoPE`、`Conv2d+Bias+SiLU` |

## YOLOX 相关算子落点

| YOLOX 算子 | CUDA 目录 | 当前实现 | 备注 |
| --- | --- | --- | --- |
| `Conv2d` | `cuda/convolution/` | `conv2d_nchw`（`naive` / `im2col_gemm` / `direct_tiled` / `implicit_gemm`） | 支持 bias、stride、padding、dilation、groups |
| `BatchNorm2d` | `cuda/norm/` | `batchnorm2d_inference_nchw` | 推理态 per-channel affine |
| `RMSNorm` | `cuda/norm/` | `rmsnorm` | 块内 warp shuffle 归约 + `rsqrtf` |
| `SiLU / Swish` | `cuda/activation/` | `silu` | unary elementwise |
| `Sigmoid` | `cuda/activation/` | `sigmoid` | unary elementwise |
| `Exp` | `cuda/activation/` | `exp` | bbox decode 相关 |
| `Add / Sub / Mul` | `cuda/elementwise/` | `add` / `sub` / `mul` | binary elementwise |
| `MaxPool2d` | `cuda/pooling/` | `maxpool2d_nchw` | SPP 模块 |
| `Concat` | `cuda/layout/` | `concat_nchw_axis1` | 当前支持 NCHW channel 维拼接 |
| `Reshape / View` | `cuda/layout/` | `copy_1d` | view 通常是 metadata，不一定需要 kernel |
| `Permute` | `cuda/layout/` | `permute_nchw_to_nhwc`、`permute_nhwc_to_nchw` | 覆盖 NCHW / NHWC 转换 |
| `Embedding` | `cuda/embedding_indexing/` | `embedding` | 查表索引（64-bit 展平下标） |
| `Slice / Strided Slice` | `cuda/embedding_indexing/` | `slice_1d` | 1D strided slice baseline |
| `Gather` | `cuda/embedding_indexing/` | `gather_1d` | 1D gather（带边界校验） |
| `TopK / Sort` | `cuda/embedding_indexing/` | `topk_1d`、`sort_1d` | 单线程确定性 tie-break baseline，待并行化 |

## 短期优先级（对齐 P0 / P1 / P2）

1. **横切基础**：为公共头文件与零拷贝 Python 绑定提前扩展 `FP16 / BF16`（及后续量化 `INT8 / FP8`）类型支持。
2. **P0 核心算子**：
   - `cuda/gemm/`：CUDA Core Tiled SGEMM -> 向量化双缓冲 -> SM89 Tensor Core HGEMM，并对标 `cuBLAS`。
   - `cuda/gemv/` & `cuda/reduce/` & `cuda/norm/` & `cuda/layout/`：补齐 `gemv`、`row-wise softmax`、`vectorized rmsnorm` 与 bank-conflict-free `transpose`。
   - `cuda/attention/`：实现 Standard Attention -> Prefill FlashAttention -> Decode Split-KV PagedAttention，并对标 `FlashInfer`。
   - 为 `Conv2d`、`RMSNorm`、`Activation/Elementwise` 补充 `benchmarks/cuda/*_benchmark.cu` 与 NCU profiling 分析。
3. **P1 高频拼图**：补齐 `RoPE (1D / 2D / M-RoPE)`、Paged KV Cache `reshape_and_cache`、`Fused SwiGLU` / `Residual+RMSNorm`、`Resize2d`、并行 `scan` 与无排序 `Top-K / Top-P / Min-P Sampling`。
4. **P2 高阶加分**：推进 `Grouped GEMM & MoE`、`W4A16 / W8A8 / FP8` 量化、`GPU Bitmask NMS / GridSample` 以及 `Linear Attention / Causal Conv1d`。

## 正确性测试现状

| 测试文件 | 覆盖算子 | 状态 |
| --- | --- | --- |
| `tests/test_reduce/scripts/test_reduce.py` | `sum`、`max`、`argmax`、`softmax` | `Done` |
| `tests/test_conv2d/scripts/test_conv2d.py` | `conv2d`（4 种算法） | `Done` |
| `tests/test_activation/scripts/test_activation.py` | `silu`、`sigmoid`、`exp` | `Done` |
| `tests/test_elementwise/scripts/test_elementwise.py` | `add`、`sub`、`mul` | `Done` |
| `tests/test_embedding_indexing/scripts/test_embedding_indexing.py` | `embedding`、`slice_1d`、`gather_1d`、`topk_1d`、`sort_1d` | `Done` |
| `tests/test_layout/scripts/test_layout.py` | `concat_nchw_axis1`、`permute_nchw_to_nhwc`、`permute_nhwc_to_nchw`、`copy_1d` | `Done` |
| `tests/test_norm/scripts/test_norm.py` | `batchnorm2d_inference_nchw`、`rmsnorm` | `Done` |
| `tests/test_pooling/scripts/test_pooling.py` | `maxpool2d_nchw` | `Done` |

## Benchmark 计划

| benchmark | 覆盖算子 | 对标 |
| --- | --- | --- |
| `benchmarks/cuda/reduce_benchmark.cu` | reduce (`sum`, `max`, `argmax`) | PyTorch (`bench_reduce_torch.py`) |
| `benchmarks/cuda/conv2d_benchmark.cu` | Conv2d | cuDNN / PyTorch |
| `benchmarks/cuda/gemm_benchmark.cu` | SGEMM / HGEMM | cuBLAS / cuBLASLt |
| `benchmarks/cuda/activation_benchmark.cu` | unary activation | PyTorch / 理论带宽 |
| `benchmarks/cuda/elementwise_benchmark.cu` | binary elementwise | PyTorch / 理论带宽 |
| `benchmarks/cuda/transform_benchmark.cu` | concat、permute、copy | 理论带宽 |

## 优化路线

### Conv2d

1. naive direct convolution
2. 支持常见 YOLOX shape correctness
3. im2col + GEMM / direct tiled / implicit GEMM
4. benchmark 对齐 PyTorch / cuDNN
5. shared memory bank conflict 消除与寄存器分块 / Tensor Core / CUTLASS convolution

### Elementwise / Activation

1. one thread per element baseline
2. `float4` vectorized load/store
3. fast math / approximation
4. memory bandwidth benchmark
5. 后续再考虑 fusion

### Pooling / Resize / Transform

1. naive baseline
2. coalesced read/write
3. shared memory tile 优化（消除 transpose bank conflict）
4. benchmark effective bandwidth
5. 特化 YOLOX 常见 shape

## 记录原则

- 算子目录不强制保留 `notes.md`，只有需要记录设计、实验或总结时再创建。
- 本文件维护 CUDA 算子开发计划和状态总览。
- 状态变更后同步更新本文件。
- benchmark 结果和 NCU 分析放到 `tests/test_<算子>/profiling/` 或 `ncu/notes/`。
