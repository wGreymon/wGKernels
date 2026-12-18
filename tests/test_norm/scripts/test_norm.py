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
    "batchnorm2d_inference_nchw": {"wgkernel": "batchnorm2d_inference_nchw", "atol": 1e-6, "rtol": 1e-6},
    "rmsnorm": {"wgkernel": "rmsnorm", "atol": 1e-5, "rtol": 1e-5},
}


def make_batchnorm_inputs(case: dict, device_name: str):
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    values = torch.randn(case["n"], case["c"], case["h"], case["w"], device=device, generator=generator)
    scale = torch.randn(case["c"], device=device, generator=generator)
    bias = torch.randn(case["c"], device=device, generator=generator)
    return values, scale, bias


def test_batchnorm2d_inference_nchw(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op batchnorm2d_inference_nchw case={case['name']} shape=({case['n']}, {case['c']}, {case['h']}, {case['w']})")
    values, scale, bias = make_batchnorm_inputs(case, device_name)
    expected = values * scale.reshape(1, case["c"], 1, 1) + bias.reshape(1, case["c"], 1, 1)
    actual = wgk.batchnorm2d_inference_nchw(values, scale, bias)
    op_case = OP_CASES["batchnorm2d_inference_nchw"]
    assert_allclose("batchnorm2d_inference_nchw", actual, expected, op_case["atol"], op_case["rtol"])
    maybe_print_benchmark(
        profile,
        lambda: values * scale.reshape(1, case["c"], 1, 1) + bias.reshape(1, case["c"], 1, 1),
        lambda: wgk.batchnorm2d_inference_nchw(values, scale, bias),
        device_name,
    )


def make_rmsnorm_inputs(case: dict, device_name: str):
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    values = torch.randn(case["shape"], device=device, generator=generator)
    weight = torch.randn(case["shape"][-1], device=device, generator=generator)
    return values, weight


def test_rmsnorm(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(f"   op rmsnorm case={case['name']} shape={case['shape']} eps={case['eps']}")
    values, weight = make_rmsnorm_inputs(case, device_name)
    torch_fn = lambda: values * torch.rsqrt(values.pow(2).mean(dim=-1, keepdim=True) + case["eps"]) * weight
    expected = torch_fn()
    actual = wgk.rmsnorm(values, weight, case["eps"])
    op_case = OP_CASES["rmsnorm"]
    assert_allclose("rmsnorm", actual, expected, op_case["atol"], op_case["rtol"])
    maybe_print_benchmark(profile, torch_fn, lambda: wgk.rmsnorm(values, weight, case["eps"]), device_name)


def test_one_norm(wgk, op_name: str, device_name: str, quick: bool, profile: bool) -> None:
    if op_name == "batchnorm2d_inference_nchw":
        quick_cases = [
            {"name": "tiny_1x1", "seed": 3, "n": 1, "c": 1, "h": 1, "w": 1},
            {"name": "non_pow2", "seed": 7, "n": 2, "c": 8, "h": 7, "w": 13},
        ]
        large_cases = [
            {"name": "resnet_stem", "seed": 11, "n": 8, "c": 64, "h": 112, "w": 112},
            {"name": "resnet_stage2", "seed": 23, "n": 16, "c": 128, "h": 56, "w": 56},
            {"name": "resnet_stage3", "seed": 31, "n": 32, "c": 256, "h": 28, "w": 28},
            {"name": "resnet_stage4", "seed": 47, "n": 64, "c": 512, "h": 14, "w": 14},
        ]
        cases = quick_cases if quick else (quick_cases + large_cases)
        for case in cases:
            test_batchnorm2d_inference_nchw(wgk, case, device_name, profile)
        return

    if op_name == "rmsnorm":
        quick_cases = [
            {"name": "tiny_1x1", "seed": 5, "shape": (1, 1), "eps": 1.0e-6},
            {"name": "odd_dims", "seed": 13, "shape": (2, 7, 31), "eps": 1.0e-5},
            {"name": "medium_256", "seed": 29, "shape": (4, 64, 256), "eps": 1.0e-6},
        ]
        large_cases = [
            {"name": "hidden_2048", "seed": 59, "shape": (4, 1024, 2048), "eps": 1.0e-6},
            {"name": "hidden_4096", "seed": 71, "shape": (4, 2048, 4096), "eps": 1.0e-6},
            {"name": "hidden_5120", "seed": 89, "shape": (8, 2048, 5120), "eps": 1.0e-6},
            {"name": "long_context_4096", "seed": 97, "shape": (8, 4096, 4096), "eps": 1.0e-6},
        ]
        cases = quick_cases if quick else (quick_cases + large_cases)
        for case in cases:
            test_rmsnorm(wgk, case, device_name, profile)
        return

    raise ValueError(f"unsupported op: {op_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_CASES.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, {k: v["wgkernel"] for k, v in OP_CASES.items()})

    print(f"Testing norm ({args.op_name}) on {args.device}")
    for op_name in ops:
        test_one_norm(wgk, op_name, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
