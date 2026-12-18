import math
import sys
import time
from importlib import import_module
from pathlib import Path

import torch


DEVICE_CHOICES = ("cpu", "simd", "cuda", "cutlass", "metax")
GPU_DEVICES = frozenset({"cuda", "cutlass", "metax"})


def is_gpu_device(device_name: str) -> bool:
    return device_name in GPU_DEVICES


def add_device_argument(parser, default: str = "cuda") -> None:
    parser.add_argument(
        "--device",
        default=default,
        choices=DEVICE_CHOICES,
        type=str,
        help="operator backend/device to run",
    )


def add_common_arguments(parser, op_choices, default_device: str = "cuda") -> None:
    parser.add_argument("--module-dir", default=None, help="directory containing built wgkernel_<device> extension")
    add_device_argument(parser, default=default_device)
    parser.add_argument("--op-name", default="all", choices=["all", *op_choices])
    parser.add_argument("--profile", action="store_true", help="run latency comparison against PyTorch")
    parser.add_argument("--quick", action="store_true", help="run tiny/edge and medium cases only")


def require_device_available(device_name: str) -> str:
    if is_gpu_device(device_name) and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is required for device '{device_name}'")
    return device_name


def torch_device(device_name: str, device_id: int = 0) -> torch.device:
    if device_name in {"cpu", "simd"}:
        return torch.device("cpu")
    if is_gpu_device(device_name):
        return torch.device(f"cuda:{device_id}")
    raise RuntimeError(f"unsupported device '{device_name}'")


def load_wgkernel(module_dir: str | None, device_name: str = "cuda"):
    device_name = require_device_available(device_name)

    if module_dir:
        sys.path.insert(0, module_dir)
    else:
        repo_root = Path(__file__).resolve().parents[1]
        default_module_dir = repo_root / "build" / "python"
        if default_module_dir.exists():
            sys.path.insert(0, str(default_module_dir))

    module_name = f"wgkernel_{device_name}"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise RuntimeError(
                f"Python module '{module_name}' is not built or not found. "
                f"Build the {device_name} pybind module first, or pass --module-dir."
            ) from exc
        raise


def resolve_ops(wgk, op_name: str, op_to_attr: dict[str, str]) -> list[str]:
    backend = getattr(wgk, "__backend__", "unknown")
    if op_name != "all":
        attr = op_to_attr[op_name]
        if not hasattr(wgk, attr):
            raise RuntimeError(f"backend '{backend}' does not implement op '{op_name}' (missing '{attr}')")
        return [op_name]

    supported = []
    for name, attr in op_to_attr.items():
        if hasattr(wgk, attr):
            supported.append(name)
        else:
            print(f"   [SKIP] op '{name}' is not implemented on backend '{backend}'")
    return supported


def sync_device(device_name: str = "cuda") -> None:
    if is_gpu_device(device_name) and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_ms(func, device_name: str, warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        func()
    sync_device(device_name)

    if is_gpu_device(device_name):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(repeat):
            func()
        end_event.record()
        torch.cuda.synchronize()
        return start_event.elapsed_time(end_event) / repeat

    start = time.perf_counter()
    for _ in range(repeat):
        func()
    return (time.perf_counter() - start) * 1000.0 / repeat


def benchmark(
    torch_func,
    wgkernel_func,
    device_name: str = "cuda",
    warmup: int = 10,
    repeat: int = 100,
) -> tuple[float, float]:
    torch_ms = _measure_ms(torch_func, device_name, warmup, repeat)
    wgkernel_ms = _measure_ms(wgkernel_func, device_name, warmup, repeat)
    return torch_ms, wgkernel_ms


def maybe_print_benchmark(
    profile: bool,
    torch_func,
    wgkernel_func,
    device_name: str,
    warmup: int = 10,
    repeat: int = 50,
) -> None:
    if not profile:
        return
    torch_ms, wgkernel_ms = benchmark(torch_func, wgkernel_func, device_name, warmup=warmup, repeat=repeat)
    speedup = torch_ms / wgkernel_ms if wgkernel_ms > 0 else float("inf")
    print(f"      torch={torch_ms:.4f} ms wgkernel={wgkernel_ms:.4f} ms speedup={speedup:.3f}x")


def assert_allclose(name: str, actual, expected: torch.Tensor, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    actual_tensor = torch.as_tensor(actual, dtype=expected.dtype, device=expected.device).reshape(expected.shape)
    if expected.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
        if not torch.equal(actual_tensor, expected):
            mismatch_count = int((actual_tensor != expected).sum().item())
            raise AssertionError(f"{name} exact mismatch: {mismatch_count} differing elements")
        return

    if not torch.allclose(actual_tensor, expected, atol=atol, rtol=rtol):
        max_diff = (actual_tensor - expected).abs().max().item()
        raise AssertionError(f"{name} mismatch: max abs diff={max_diff}")


def assert_scalar_close(name: str, actual: float, expected: float, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    if math.isnan(actual) or math.isnan(expected):
        if not (math.isnan(actual) and math.isnan(expected)):
            raise AssertionError(f"{name} NaN mismatch: actual={actual}, expected={expected}")
        return
    if math.isinf(actual) or math.isinf(expected):
        if actual != expected:
            raise AssertionError(f"{name} inf mismatch: actual={actual}, expected={expected}")
        return
    if math.fabs(actual - expected) > atol + rtol * math.fabs(expected):
        raise AssertionError(f"{name} scalar mismatch: actual={actual}, expected={expected}")
