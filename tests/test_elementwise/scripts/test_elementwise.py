import argparse
import os
import sys

import torch

TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, TEST_ROOT)

from test_utils import (
    add_common_arguments,
    assert_allclose,
    load_wgkernel,
    maybe_print_benchmark,
    resolve_ops,
    torch_device,
)


OP_CASES = {
    "add": {"wgkernel": "add", "torch": torch.add, "atol": 1e-6, "rtol": 1e-6},
    "sub": {"wgkernel": "sub", "torch": torch.sub, "atol": 1e-6, "rtol": 1e-6},
    "mul": {"wgkernel": "mul", "torch": torch.mul, "atol": 1e-6, "rtol": 1e-6},
    "div": {"wgkernel": "div", "torch": torch.div, "atol": 1e-5, "rtol": 1e-5},
    "bias_add": {"wgkernel": "bias_add", "atol": 1e-6, "rtol": 1e-6},
}

QUICK_CASES = [
    ((1,), 3),
    ((31,), 5),
    ((17, 29), 7),
    ((1024, 1024), 13),
]

LARGE_CASES = [
    ((1024, 4096), 11),
    ((4096, 4096), 23),
    ((8192, 4096), 31),
    ((16384, 4096), 47),
]


def make_inputs(op_name: str, shape: tuple[int, ...], seed: int, device_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(seed)
    lhs = torch.empty(shape, device=device, dtype=torch.float32).uniform_(-6.0, 6.0, generator=generator)
    if op_name == "bias_add":
        rhs = torch.empty(shape[-1], device=device, dtype=torch.float32).uniform_(-2.0, 2.0, generator=generator)
        return lhs, rhs
    if op_name == "div":
        mag = torch.empty(shape, device=device, dtype=torch.float32).uniform_(0.5, 4.0, generator=generator)
        sign = torch.where(
            torch.rand(shape, device=device, generator=generator) < 0.5,
            torch.ones(shape, device=device, dtype=torch.float32),
            -torch.ones(shape, device=device, dtype=torch.float32),
        )
        return lhs, mag * sign
    rhs = torch.empty(shape, device=device, dtype=torch.float32).uniform_(-6.0, 6.0, generator=generator)
    return lhs, rhs


def test_one_elementwise(
    wgk, op_name: str, shape: tuple[int, ...], seed: int, device_name: str, profile: bool
) -> None:
    print(f"   op {op_name:<8} shape={shape} seed={seed}")
    op_case = OP_CASES[op_name]
    lhs, rhs = make_inputs(op_name, shape, seed, device_name)

    wgkernel_func = getattr(wgk, op_case["wgkernel"])
    if op_name == "bias_add":
        torch_fn = lambda: lhs + rhs
    else:
        torch_fn = lambda: op_case["torch"](lhs, rhs)

    actual = wgkernel_func(lhs, rhs)
    expected = torch_fn()
    assert_allclose(op_name, actual, expected, atol=op_case["atol"], rtol=op_case["rtol"])
    maybe_print_benchmark(profile, torch_fn, lambda: wgkernel_func(lhs, rhs), device_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_CASES.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    cases = QUICK_CASES if args.quick else (QUICK_CASES + LARGE_CASES)
    ops = resolve_ops(wgk, args.op_name, {k: v["wgkernel"] for k, v in OP_CASES.items()})

    print(f"Testing elementwise ({args.op_name}) on {args.device}")
    for op_name in ops:
        for shape, seed in cases:
            test_one_elementwise(wgk, op_name, shape, seed, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
