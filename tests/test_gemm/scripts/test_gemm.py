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
    "sgemm": "sgemm",
    "batched_sgemm": "batched_sgemm",
    "hgemm": "hgemm",
}

SGEMM_QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 3, "m": 1, "n": 1, "k": 1},
    {"name": "odd_small", "seed": 7, "m": 3, "n": 5, "k": 7},
    {"name": "medium_rect", "seed": 13, "m": 32, "n": 64, "k": 48},
]

SGEMM_LARGE_CASES = [
    {"name": "decode_projection", "seed": 11, "m": 1, "n": 4096, "k": 4096},
    {"name": "prefill_projection", "seed": 23, "m": 512, "n": 4096, "k": 4096},
    {"name": "mlp_up_projection", "seed": 31, "m": 1024, "n": 11008, "k": 4096},
]

BATCHED_QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 5, "b": 1, "m": 1, "n": 1, "k": 1},
    {"name": "odd_batch", "seed": 11, "b": 3, "m": 17, "n": 29, "k": 23},
]

BATCHED_LARGE_CASES = [
    {"name": "attn_proj_batched", "seed": 29, "b": 8, "m": 256, "n": 256, "k": 128},
]

HGEMM_QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 3, "m": 1, "n": 1, "k": 1},
    {"name": "odd_small", "seed": 7, "m": 19, "n": 23, "k": 31},
]

HGEMM_LARGE_CASES = [
    {"name": "llm_proj_1024", "seed": 19, "m": 512, "n": 1024, "k": 1024},
]


def _matmul_fp32_ref(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return torch.matmul(lhs, rhs)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def test_sgemm(wgk, case: dict, device_name: str, profile: bool) -> None:
    device = torch_device(device_name)
    gen = torch.Generator(device=device).manual_seed(case["seed"])
    lhs = torch.randn(case["m"], case["k"], device=device, generator=gen)
    rhs = torch.randn(case["k"], case["n"], device=device, generator=gen)
    expected = _matmul_fp32_ref(lhs, rhs)

    algos = ["naive", "tiled"] if device_name == "cuda" else ["naive"]
    for algo in algos:
        print(f"   op sgemm({algo}) case={case['name']} m={case['m']} n={case['n']} k={case['k']}")
        actual = wgk.sgemm(lhs, rhs, algo=algo)
        assert_allclose(f"sgemm({algo})", actual, expected, atol=1e-3, rtol=1e-4)
        maybe_print_benchmark(profile, lambda: torch.matmul(lhs, rhs), lambda: wgk.sgemm(lhs, rhs, algo=algo), device_name)


def test_batched_sgemm(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op batched_sgemm case={case['name']} b={case['b']} m={case['m']} n={case['n']} k={case['k']}")
    device = torch_device(device_name)
    gen = torch.Generator(device=device).manual_seed(case["seed"])
    lhs = torch.randn(case["b"], case["m"], case["k"], device=device, generator=gen)
    rhs = torch.randn(case["b"], case["k"], case["n"], device=device, generator=gen)
    expected = _matmul_fp32_ref(lhs, rhs)
    actual = wgk.batched_sgemm(lhs, rhs)
    assert_allclose("batched_sgemm", actual, expected, atol=1e-3, rtol=1e-4)
    maybe_print_benchmark(profile, lambda: torch.matmul(lhs, rhs), lambda: wgk.batched_sgemm(lhs, rhs), device_name)


def test_hgemm(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op hgemm case={case['name']} m={case['m']} n={case['n']} k={case['k']}")
    device = torch_device(device_name)
    gen = torch.Generator(device=device).manual_seed(case["seed"])
    lhs = torch.randn(case["m"], case["k"], device=device, generator=gen, dtype=torch.float16)
    rhs = torch.randn(case["k"], case["n"], device=device, generator=gen, dtype=torch.float16)
    expected = torch.matmul(lhs, rhs)
    actual = wgk.hgemm(lhs, rhs)
    assert_allclose("hgemm", actual, expected, atol=1e-1, rtol=1e-2)
    maybe_print_benchmark(profile, lambda: torch.matmul(lhs, rhs), lambda: wgk.hgemm(lhs, rhs), device_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing gemm ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "sgemm":
            cases = SGEMM_QUICK_CASES if args.quick else (SGEMM_QUICK_CASES + SGEMM_LARGE_CASES)
            for case in cases:
                test_sgemm(wgk, case, args.device, args.profile)
        elif op_name == "batched_sgemm":
            cases = BATCHED_QUICK_CASES if args.quick else (BATCHED_QUICK_CASES + BATCHED_LARGE_CASES)
            for case in cases:
                test_batched_sgemm(wgk, case, args.device, args.profile)
        elif op_name == "hgemm":
            cases = HGEMM_QUICK_CASES if args.quick else (HGEMM_QUICK_CASES + HGEMM_LARGE_CASES)
            for case in cases:
                test_hgemm(wgk, case, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
