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
    torch_device,
)


ALGOS = ("naive", "im2col_gemm", "direct_tiled", "implicit_gemm")

QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 1, "n": 1, "c_in": 4, "h_in": 5, "w_in": 7, "c_out": 6, "k_h": 1, "k_w": 1},
    {
        "name": "dilated_grouped",
        "seed": 2,
        "n": 2,
        "c_in": 6,
        "h_in": 11,
        "w_in": 13,
        "c_out": 8,
        "k_h": 3,
        "k_w": 3,
        "stride_h": 2,
        "stride_w": 1,
        "pad_h": 2,
        "pad_w": 2,
        "dilation_h": 2,
        "dilation_w": 2,
        "groups": 2,
    },
    {
        "name": "no_bias_small",
        "seed": 3,
        "n": 2,
        "c_in": 8,
        "h_in": 16,
        "w_in": 16,
        "c_out": 12,
        "k_h": 3,
        "k_w": 3,
        "pad_h": 1,
        "pad_w": 1,
        "bias": False,
    },
]

LARGE_CASES = [
    {
        "name": "imagenet_stem",
        "seed": 1,
        "n": 8,
        "c_in": 3,
        "h_in": 224,
        "w_in": 224,
        "c_out": 64,
        "k_h": 7,
        "k_w": 7,
        "stride_h": 2,
        "stride_w": 2,
        "pad_h": 3,
        "pad_w": 3,
    },
    {
        "name": "resnet_stage2",
        "seed": 2,
        "n": 16,
        "c_in": 64,
        "h_in": 56,
        "w_in": 56,
        "c_out": 128,
        "k_h": 3,
        "k_w": 3,
        "stride_h": 2,
        "stride_w": 2,
        "pad_h": 1,
        "pad_w": 1,
    },
    {
        "name": "resnet_stage3",
        "seed": 3,
        "n": 32,
        "c_in": 128,
        "h_in": 28,
        "w_in": 28,
        "c_out": 256,
        "k_h": 3,
        "k_w": 3,
        "stride_h": 2,
        "stride_w": 2,
        "pad_h": 1,
        "pad_w": 1,
    },
    {
        "name": "depthwise_large",
        "seed": 4,
        "n": 16,
        "c_in": 256,
        "h_in": 56,
        "w_in": 56,
        "c_out": 256,
        "k_h": 3,
        "k_w": 3,
        "stride_h": 1,
        "stride_w": 1,
        "pad_h": 1,
        "pad_w": 1,
        "groups": 256,
    },
    {
        "name": "pointwise_large",
        "seed": 5,
        "n": 16,
        "c_in": 1024,
        "h_in": 14,
        "w_in": 14,
        "c_out": 4096,
        "k_h": 1,
        "k_w": 1,
    },
    {
        "name": "no_bias_large",
        "seed": 6,
        "n": 8,
        "c_in": 256,
        "h_in": 56,
        "w_in": 56,
        "c_out": 256,
        "k_h": 3,
        "k_w": 3,
        "pad_h": 1,
        "pad_w": 1,
        "bias": False,
    },
]


def selected_algos(op_name: str, device_name: str) -> list[str]:
    if device_name == "cpu":
        if op_name == "all":
            for algo in ALGOS:
                if algo != "naive":
                    print(f"   [SKIP] algo '{algo}' is not implemented on backend 'cpu'")
            return ["naive"]
        if op_name != "naive":
            raise RuntimeError("CPU backend currently supports only op-name 'naive'")
        return ["naive"]
    if op_name == "all":
        return list(ALGOS)
    return [op_name]


def torch_conv2d(input_tensor, weight_tensor, bias_tensor, case: dict):
    return F.conv2d(
        input_tensor,
        weight_tensor,
        bias=bias_tensor,
        stride=(case.get("stride_h", 1), case.get("stride_w", 1)),
        padding=(case.get("pad_h", 0), case.get("pad_w", 0)),
        dilation=(case.get("dilation_h", 1), case.get("dilation_w", 1)),
        groups=case.get("groups", 1),
    )


def wgkernel_conv2d(wgk, algo: str, input_tensor, weight_tensor, bias_tensor, case: dict):
    return wgk.conv2d_nchw(
        input_tensor,
        weight_tensor,
        bias_tensor,
        stride_h=case.get("stride_h", 1),
        stride_w=case.get("stride_w", 1),
        pad_h=case.get("pad_h", 0),
        pad_w=case.get("pad_w", 0),
        dilation_h=case.get("dilation_h", 1),
        dilation_w=case.get("dilation_w", 1),
        groups=case.get("groups", 1),
        algo=algo,
    )


def make_tensors(case: dict, device_name: str):
    device = torch_device(device_name)
    groups = case.get("groups", 1)
    use_bias = case.get("bias", True)
    generator = torch.Generator(device=device).manual_seed(case["seed"])

    input_tensor = torch.randn(case["n"], case["c_in"], case["h_in"], case["w_in"], device=device, generator=generator)
    weight_tensor = torch.randn(
        case["c_out"],
        case["c_in"] // groups,
        case["k_h"],
        case["k_w"],
        device=device,
        generator=generator,
    )
    bias_tensor = torch.randn(case["c_out"], device=device, generator=generator) if use_bias else None
    return input_tensor, weight_tensor, bias_tensor


def test_op_conv2d(wgk, case: dict, algo: str, device_name: str, profile: bool) -> None:
    print(f"   algo {algo:<14} case={case['name']}")
    input_tensor, weight_tensor, bias_tensor = make_tensors(case, device_name)
    with torch.backends.cudnn.flags(allow_tf32=False):
        reference = torch_conv2d(input_tensor, weight_tensor, bias_tensor, case)
    actual = wgkernel_conv2d(wgk, algo, input_tensor, weight_tensor, bias_tensor, case)
    assert_allclose(f"conv2d({algo}, {case['name']})", actual, reference, atol=1e-3, rtol=1e-4)

    maybe_print_benchmark(
        profile,
        lambda: torch_conv2d(input_tensor, weight_tensor, bias_tensor, case),
        lambda: wgkernel_conv2d(wgk, algo, input_tensor, weight_tensor, bias_tensor, case),
        device_name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, ALGOS)
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    cases = QUICK_CASES if args.quick else (QUICK_CASES + LARGE_CASES)
    algos = selected_algos(args.op_name, args.device)

    print(f"Testing conv2d ({args.op_name}) on {args.device}")
    for algo in algos:
        for case in cases:
            test_op_conv2d(wgk, case, algo, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
