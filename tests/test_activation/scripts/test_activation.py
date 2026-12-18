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
    "silu": {
        "wgkernel": "silu",
        "torch": torch.nn.functional.silu,
        "atol": 1e-5,
        "rtol": 1e-5,
    },
    "sigmoid": {
        "wgkernel": "sigmoid",
        "torch": torch.sigmoid,
        "atol": 1e-6,
        "rtol": 1e-6,
    },
    "exp": {
        "wgkernel": "exp",
        "torch": torch.exp,
        "atol": 1e-5,
        "rtol": 1e-5,
    },
    "relu": {
        "wgkernel": "relu",
        "torch": torch.relu,
        "atol": 0.0,
        "rtol": 0.0,
    },
    "gelu": {
        "wgkernel": "gelu",
        "torch": lambda x: torch.nn.functional.gelu(x, approximate="none"),
        "atol": 1e-5,
        "rtol": 1e-5,
    },
}

QUICK_CASES = [
    ((1,), 3),
    ((31,), 5),
    ((257,), 7),
    ((17, 29), 11),
    ((1024, 1024), 19),
]

LARGE_CASES = [
    ((1_048_576,), 11),
    ((4_194_304,), 23),
    ((16_777_216,), 31),
    ((67_108_864,), 47),
]


def make_input(shape: tuple[int, ...], seed: int, device_name: str) -> torch.Tensor:
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.empty(shape, device=device, dtype=torch.float32).uniform_(-6.0, 6.0, generator=generator)


def test_one_activation(wgk, op_name: str, shape: tuple[int, ...], seed: int, device_name: str, profile: bool) -> None:
    print(f"   op {op_name:<8} shape={shape} seed={seed}")
    op_case = OP_CASES[op_name]
    values = make_input(shape, seed, device_name)

    wgkernel_func = getattr(wgk, op_case["wgkernel"])
    actual = wgkernel_func(values)
    expected = op_case["torch"](values)
    assert_allclose(op_name, actual, expected, atol=op_case["atol"], rtol=op_case["rtol"])

    maybe_print_benchmark(
        profile,
        lambda: op_case["torch"](values),
        lambda: wgkernel_func(values),
        device_name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_CASES.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    cases = QUICK_CASES if args.quick else (QUICK_CASES + LARGE_CASES)
    ops = resolve_ops(wgk, args.op_name, {k: v["wgkernel"] for k, v in OP_CASES.items()})

    print(f"Testing activation ({args.op_name}) on {args.device}")
    for op_name in ops:
        for shape, seed in cases:
            test_one_activation(wgk, op_name, shape, seed, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
