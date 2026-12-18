import argparse
import os
import sys

import torch
import torch.nn.functional as F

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
    "maxpool2d_nchw": {"wgkernel": "maxpool2d_nchw", "atol": 0.0, "rtol": 0.0},
}


def make_input(case: dict, device_name: str) -> torch.Tensor:
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    return torch.randn(case["n"], case["c"], case["h"], case["w"], device=device, generator=generator)


def test_maxpool2d_nchw(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(
        f"   op maxpool2d_nchw case={case['name']} "
        f"shape=({case['n']}, {case['c']}, {case['h']}, {case['w']}) "
        f"kernel=({case['k_h']}, {case['k_w']}) stride=({case['stride_h']}, {case['stride_w']}) "
        f"pad=({case['pad_h']}, {case['pad_w']})"
    )
    values = make_input(case, device_name)
    torch_fn = lambda: F.max_pool2d(
        values,
        kernel_size=(case["k_h"], case["k_w"]),
        stride=(case["stride_h"], case["stride_w"]),
        padding=(case["pad_h"], case["pad_w"]),
    )
    expected = torch_fn()
    actual = wgk.maxpool2d_nchw(
        values,
        k_h=case["k_h"],
        k_w=case["k_w"],
        stride_h=case["stride_h"],
        stride_w=case["stride_w"],
        pad_h=case["pad_h"],
        pad_w=case["pad_w"],
    )
    op_case = OP_CASES["maxpool2d_nchw"]
    assert_allclose("maxpool2d_nchw", actual, expected, op_case["atol"], op_case["rtol"])
    maybe_print_benchmark(
        profile,
        torch_fn,
        lambda: wgk.maxpool2d_nchw(
            values,
            k_h=case["k_h"],
            k_w=case["k_w"],
            stride_h=case["stride_h"],
            stride_w=case["stride_w"],
            pad_h=case["pad_h"],
            pad_w=case["pad_w"],
        ),
        device_name,
    )


def test_one_pooling(wgk, op_name: str, device_name: str, quick: bool, profile: bool) -> None:
    if op_name != "maxpool2d_nchw":
        raise ValueError(f"unsupported op: {op_name}")

    quick_cases = [
        {"name": "tiny_1x1", "seed": 3, "n": 1, "c": 1, "h": 1, "w": 1, "k_h": 1, "k_w": 1, "stride_h": 1, "stride_w": 1, "pad_h": 0, "pad_w": 0},
        {"name": "non_pow2", "seed": 7, "n": 2, "c": 4, "h": 9, "w": 11, "k_h": 3, "k_w": 3, "stride_h": 2, "stride_w": 2, "pad_h": 1, "pad_w": 1},
    ]
    large_cases = [
        {"name": "resnet_stem_pool", "seed": 11, "n": 8, "c": 64, "h": 112, "w": 112, "k_h": 3, "k_w": 3, "stride_h": 2, "stride_w": 2, "pad_h": 1, "pad_w": 1},
        {"name": "feature_pool_56", "seed": 23, "n": 16, "c": 128, "h": 56, "w": 56, "k_h": 2, "k_w": 2, "stride_h": 2, "stride_w": 2, "pad_h": 0, "pad_w": 0},
        {"name": "spp_5x5", "seed": 31, "n": 8, "c": 256, "h": 56, "w": 56, "k_h": 5, "k_w": 5, "stride_h": 1, "stride_w": 1, "pad_h": 2, "pad_w": 2},
        {"name": "large_feature_pool", "seed": 47, "n": 32, "c": 256, "h": 112, "w": 112, "k_h": 2, "k_w": 2, "stride_h": 2, "stride_w": 2, "pad_h": 0, "pad_w": 0},
    ]
    cases = quick_cases if quick else (quick_cases + large_cases)
    for case in cases:
        test_maxpool2d_nchw(wgk, case, device_name, profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_CASES.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, {k: v["wgkernel"] for k, v in OP_CASES.items()})

    print(f"Testing pooling ({args.op_name}) on {args.device}")
    for op_name in ops:
        test_one_pooling(wgk, op_name, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
