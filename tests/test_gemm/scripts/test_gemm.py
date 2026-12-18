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
    "sgemm": {"wgkernel": "sgemm", "atol": 1e-4, "rtol": 1e-4},
}

QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 3, "m": 1, "n": 1, "k": 1},
    {"name": "odd_small", "seed": 7, "m": 3, "n": 5, "k": 7},
    {"name": "medium_rect", "seed": 13, "m": 32, "n": 64, "k": 48},
]

LARGE_CASES = [
    {"name": "decode_projection", "seed": 11, "m": 1, "n": 4096, "k": 4096},
    {"name": "prefill_projection", "seed": 23, "m": 512, "n": 4096, "k": 4096},
    {"name": "mlp_up_projection", "seed": 31, "m": 1024, "n": 11008, "k": 4096},
    {"name": "large_square", "seed": 47, "m": 4096, "n": 4096, "k": 4096},
]


def make_inputs(case: dict, device_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    lhs = torch.randn(case["m"], case["k"], device=device, generator=generator)
    rhs = torch.randn(case["k"], case["n"], device=device, generator=generator)
    return lhs, rhs


def test_sgemm(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op sgemm case={case['name']} m={case['m']} n={case['n']} k={case['k']}")
    lhs, rhs = make_inputs(case, device_name)
    expected = torch.matmul(lhs, rhs)
    actual = wgk.sgemm(lhs, rhs)
    assert_allclose("sgemm", actual, expected, atol=OP_CASES["sgemm"]["atol"], rtol=OP_CASES["sgemm"]["rtol"])
    maybe_print_benchmark(profile, lambda: torch.matmul(lhs, rhs), lambda: wgk.sgemm(lhs, rhs), device_name)


def test_one_gemm(wgk, op_name: str, case: dict, device_name: str, profile: bool) -> None:
    if op_name == "sgemm":
        test_sgemm(wgk, case, device_name, profile)
        return
    raise ValueError(f"unsupported op: {op_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_CASES.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    cases = QUICK_CASES if args.quick else (QUICK_CASES + LARGE_CASES)
    ops = resolve_ops(wgk, args.op_name, {k: v["wgkernel"] for k, v in OP_CASES.items()})

    print(f"Testing gemm ({args.op_name}) on {args.device}")
    for op_name in ops:
        for case in cases:
            test_one_gemm(wgk, op_name, case, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
