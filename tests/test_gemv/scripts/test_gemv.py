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


OP_TO_ATTR = {
    "sgemv": "sgemv",
    "batched_sgemv": "batched_sgemv",
}

SGEMV_QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 3, "m": 1, "k": 1},
    {"name": "odd_small", "seed": 7, "m": 31, "k": 63},
    {"name": "medium_rect", "seed": 13, "m": 128, "k": 256},
]

SGEMV_LARGE_CASES = [
    {"name": "llm_qkv_proj", "seed": 23, "m": 4096, "k": 4096},
    {"name": "llm_up_proj", "seed": 31, "m": 11008, "k": 4096},
]

BATCHED_QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 5, "b": 1, "m": 1, "k": 1},
    {"name": "odd_batch", "seed": 11, "b": 4, "m": 37, "k": 73},
]

BATCHED_LARGE_CASES = [
    {"name": "batch_decode_heads", "seed": 41, "b": 16, "m": 512, "k": 1024},
]


def test_sgemv(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op sgemv case={case['name']} m={case['m']} k={case['k']}")
    device = torch_device(device_name)
    gen = torch.Generator(device=device).manual_seed(case["seed"])
    mat = torch.randn(case["m"], case["k"], device=device, generator=gen)
    vec = torch.randn(case["k"], device=device, generator=gen)

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        expected = torch.mv(mat, vec)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev

    actual = wgk.sgemv(mat, vec)
    assert_allclose("sgemv", actual, expected, atol=1e-3, rtol=1e-4)
    maybe_print_benchmark(profile, lambda: torch.mv(mat, vec), lambda: wgk.sgemv(mat, vec), device_name)


def test_batched_sgemv(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op batched_sgemv case={case['name']} b={case['b']} m={case['m']} k={case['k']}")
    device = torch_device(device_name)
    gen = torch.Generator(device=device).manual_seed(case["seed"])
    mat = torch.randn(case["b"], case["m"], case["k"], device=device, generator=gen)
    vec = torch.randn(case["b"], case["k"], device=device, generator=gen)

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        expected = torch.bmm(mat, vec.unsqueeze(-1)).squeeze(-1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev

    actual = wgk.batched_sgemv(mat, vec)
    assert_allclose("batched_sgemv", actual, expected, atol=1e-3, rtol=1e-4)
    maybe_print_benchmark(
        profile, lambda: torch.bmm(mat, vec.unsqueeze(-1)).squeeze(-1), lambda: wgk.batched_sgemv(mat, vec), device_name
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing gemv ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "sgemv":
            cases = SGEMV_QUICK_CASES if args.quick else (SGEMV_QUICK_CASES + SGEMV_LARGE_CASES)
            for case in cases:
                test_sgemv(wgk, case, args.device, args.profile)
        elif op_name == "batched_sgemv":
            cases = BATCHED_QUICK_CASES if args.quick else (BATCHED_QUICK_CASES + BATCHED_LARGE_CASES)
            for case in cases:
                test_batched_sgemv(wgk, case, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
