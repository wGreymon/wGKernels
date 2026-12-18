import argparse
import os
import sys

import torch

TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, TEST_ROOT)

from test_utils import (
    add_common_arguments,
    assert_allclose,
    assert_scalar_close,
    load_wgkernel,
    maybe_print_benchmark,
    resolve_ops,
    torch_device,
)


OP_TO_ATTR = {
    "sum": "reduce_sum",
    "max": "reduce_max",
    "argmax": "reduce_argmax",
    "softmax": "softmax",
}

QUICK_CASES = [
    {"name": "single", "numel": 1, "seed": 3, "dist": "uniform"},
    {"name": "neg_31", "numel": 31, "seed": 7, "dist": "negative"},
    {"name": "non_pow2_257", "numel": 257, "seed": 11, "dist": "uniform"},
    {"name": "multi_block_4096", "numel": 4096, "seed": 19, "dist": "uniform"},
]

LARGE_CASES = [
    {"name": "large_1m", "numel": 1_048_576, "seed": 11, "dist": "uniform"},
    {"name": "large_4m", "numel": 4_194_304, "seed": 23, "dist": "uniform"},
    {"name": "large_16m", "numel": 16_777_216, "seed": 31, "dist": "uniform"},
    {"name": "large_64m", "numel": 67_108_864, "seed": 47, "dist": "uniform"},
]


def make_input(case: dict, device_name: str) -> torch.Tensor:
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    tensor = torch.empty(case["numel"], device=device, dtype=torch.float32)
    if case["dist"] == "negative":
        return tensor.uniform_(-10.0, -0.1, generator=generator)
    return tensor.uniform_(-1.0, 1.0, generator=generator)


def test_one_reduce(wgk, op_name: str, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op {op_name:<8} case={case['name']} numel={case['numel']} seed={case['seed']}")
    values = make_input(case, device_name)

    if op_name == "sum":
        actual = float(wgk.reduce_sum(values))
        expected = float(values.sum().item())
        assert_scalar_close("reduce_sum", actual, expected, atol=1e-2, rtol=1e-4)
        torch_fn = lambda: values.sum().item()
        wgk_fn = lambda: wgk.reduce_sum(values)
    elif op_name == "max":
        actual = float(wgk.reduce_max(values))
        expected = float(values.max().item())
        assert_scalar_close("reduce_max", actual, expected, atol=1e-6, rtol=1e-6)
        torch_fn = lambda: values.max().item()
        wgk_fn = lambda: wgk.reduce_max(values)
    elif op_name == "argmax":
        actual = int(wgk.reduce_argmax(values))
        expected = int(values.argmax().item())
        if actual != expected:
            raise AssertionError(f"argmax mismatch: actual={actual}, expected={expected}")
        torch_fn = lambda: values.argmax().item()
        wgk_fn = lambda: wgk.reduce_argmax(values)
    elif op_name == "softmax":
        actual = wgk.softmax(values)
        expected = torch.softmax(values, dim=0)
        assert_allclose("softmax", actual, expected, atol=1e-5, rtol=1e-5)
        torch_fn = lambda: torch.softmax(values, dim=0)
        wgk_fn = lambda: wgk.softmax(values)
    else:
        raise ValueError(f"unsupported op: {op_name}")

    maybe_print_benchmark(profile, torch_fn, wgk_fn, device_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    cases = QUICK_CASES if args.quick else (QUICK_CASES + LARGE_CASES)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing reduce ({args.op_name}) on {args.device}")
    for op_name in ops:
        for case in cases:
            test_one_reduce(wgk, op_name, case, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
