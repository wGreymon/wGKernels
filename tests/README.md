# Tests

`tests/` 用于存放统一的正确性测试，覆盖所有后端的算子数值验证。

## 测试原则

测试脚本默认承担正确性验证职责：脚本运行时在目标设备上构造 `torch.Tensor` 输入、调用统一后端扩展模块 `wgkernel_<device>`（零拷贝读写 `torch.Tensor`），并与 `PyTorch` 对拍。如果结果不满足误差阈值，脚本会直接抛出 `AssertionError` 并失败。

每个算子的 case 设计分两档规模：

- `--quick` 档（`tiny / edge / medium`）：覆盖单元素（`1`）、非 2 的幂、全负数、越界 padding、非方形 shape、多分组/空洞卷积等边界情况，兼顾快速回归与正确性兜底（CTest 默认执行此档）。
- 完整档（默认不加 `--quick`）：在保留边界 case 的基础上叠加 `large / throughput_like`（如 `67M` 元素、大模型隐层维、ResNet/YOLOX 常见 shape）。

> 说明：README 性能表只记录最大规模或代表性 `shape`；完整延迟测试和 Nsight Compute 分析集中在 `benchmarks/` 与各算子的 `profiling/` 目录。

## 组织方式

- `tests/test_utils.py`：公共 CLI 参数（`--device`、`--op-name`、`--quick`、`--profile`、`--module-dir`）、自动定位 `build/python`、基于 `torch.cuda.Event` / `perf_counter` 的计时工具、统一的 `assert_allclose` / `assert_scalar_close` 与 `resolve_ops`（未实现算子在 `--op-name all` 下自动打印 `[SKIP]`）。
- `tests/run_tests.py`：一键发现并顺序执行全部 `tests/test_*/scripts/test_*.py`，汇总通过/失败数量并返回非零退出码。
- 第一层按算子分目录，例如 `tests/test_reduce/`、`tests/test_conv2d/`、`tests/test_layout/`：
  - `scripts/test_<算子>.py`：调用统一的 `wgkernel_<device>` Python API（CPU 模块也兼容 `numpy.ndarray` 输入）。
  - `profiling/`：可选目录，用于存放该算子的性能分析报告与 profiler 数据。

## 常见命令

```bash
# CTest 快速验证（cpu + cuda）
ctest --test-dir build --output-on-failure

# 一键运行全量测试（无需手动指定 PYTHONPATH）
python3 tests/run_tests.py --device cuda
python3 tests/run_tests.py --device cuda --quick
python3 tests/run_tests.py --device cuda --filter conv2d

# 运行单个算子测试或附加延迟对比（--profile）
python3 tests/test_reduce/scripts/test_reduce.py --device cuda
python3 tests/test_reduce/scripts/test_reduce.py --device cuda --op-name softmax
python3 tests/test_conv2d/scripts/test_conv2d.py --device cuda --profile
python3 tests/test_layout/scripts/test_layout.py --device cpu
python3 tests/test_attention/scripts/test_attention.py --device cpu --quick
```

当前已接通并编译的 pybind 模块为 `wgkernel_cpu` 和 `wgkernel_cuda`。`simd`、`cutlass`、`metax` 后端在接入统一 API 后即可直接复用同一套测试脚本运行。
