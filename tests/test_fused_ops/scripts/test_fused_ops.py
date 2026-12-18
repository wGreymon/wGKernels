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


OP_TO_ATTR = {
    "fused_swiglu": "fused_swiglu",
    "fused_residual_rmsnorm": "fused_residual_rmsnorm",
    "fused_bias_relu": "fused_bias_relu",
    "fused_bias_gelu": "fused_bias_gelu",
    "fused_conv2d_bias_silu": "fused_conv2d_bias_silu",
}


def torch_fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def torch_fused_residual_rmsnorm(input_t: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    updated_res = input_t + residual
    rms = torch.rsqrt(updated_res.pow(2).mean(dim=-1, keepdim=True) + eps)
    return updated_res * rms * weight, updated_res


def torch_fused_bias_act(x: torch.Tensor, bias: torch.Tensor, kind: str) -> torch.Tensor:
    b = bias.view(1, -1) if x.ndim == 2 else bias.view(1, -1, 1, 1)
    y = x + b
    return F.relu(y) if kind == "relu" else F.gelu(y)


def torch_fused_conv2d_bias_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
) -> torch.Tensor:
    with torch.backends.cudnn.flags(allow_tf32=False):
        y = F.conv2d(x, weight, bias=bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
        return F.silu(y)


def test_fused_swiglu(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_1d", "seed": 3, "shape": (19,)},
        {"name": "mlp_2d", "seed": 11, "shape": (32, 128)},
    ]
    if not quick:
        cases.append({"name": "llm_ffn", "seed": 23, "shape": (4, 128, 1024)})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op fused_swiglu case={case['name']} shape={case['shape']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        gate = torch.randn(case["shape"], device=device, generator=gen)
        up = torch.randn(case["shape"], device=device, generator=gen)
        expected = torch_fused_swiglu(gate, up)
        actual = wgk.fused_swiglu(gate, up)
        assert_allclose("fused_swiglu", actual, expected, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(profile, lambda: torch_fused_swiglu(gate, up), lambda: wgk.fused_swiglu(gate, up), device_name)


def test_fused_residual_rmsnorm(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_2d", "seed": 5, "shape": (7, 17), "eps": 1e-6},
        {"name": "seq_3d_wide", "seed": 13, "shape": (3, 19, 300), "eps": 1e-5},
    ]
    if not quick:
        cases.append({"name": "transformer_hidden", "seed": 29, "shape": (8, 128, 1024), "eps": 1e-6})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op fused_residual_rmsnorm case={case['name']} shape={case['shape']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["shape"], device=device, generator=gen)
        res = torch.randn(case["shape"], device=device, generator=gen)
        w = torch.randn(case["shape"][-1], device=device, generator=gen)
        exp_out, exp_res = torch_fused_residual_rmsnorm(x, res, w, case["eps"])
        act_out, act_res = wgk.fused_residual_rmsnorm(x, res, w, case["eps"])
        assert_allclose("fused_residual_rmsnorm.updated_residual", act_res, exp_res, atol=1e-5, rtol=1e-5)
        assert_allclose("fused_residual_rmsnorm.output", act_out, exp_out, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(
            profile,
            lambda: torch_fused_residual_rmsnorm(x, res, w, case["eps"]),
            lambda: wgk.fused_residual_rmsnorm(x, res, w, case["eps"]),
            device_name,
        )


def test_fused_bias_act(wgk, device_name: str, quick: bool, profile: bool, op_name: str) -> None:
    kind = "relu" if op_name == "fused_bias_relu" else "gelu"
    cases = [
        {"name": "linear_2d", "seed": 7, "shape": (17, 65)},
        {"name": "conv_4d_nchw", "seed": 19, "shape": (3, 12, 15, 19)},
    ]
    if not quick:
        cases.append({"name": "vit_mlp_large", "seed": 31, "shape": (256, 1024)})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op {op_name} case={case['name']} shape={case['shape']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["shape"], device=device, generator=gen)
        bias = torch.randn(case["shape"][1], device=device, generator=gen)
        expected = torch_fused_bias_act(x, bias, kind)
        fn = wgk.fused_bias_relu if kind == "relu" else wgk.fused_bias_gelu
        actual = fn(x, bias)
        assert_allclose(op_name, actual, expected, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(profile, lambda: torch_fused_bias_act(x, bias, kind), lambda: fn(x, bias), device_name)


def test_fused_conv2d_bias_silu(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {
            "name": "basic_with_bias",
            "seed": 3,
            "n": 2,
            "ci": 3,
            "hi": 9,
            "wi": 11,
            "co": 8,
            "kh": 3,
            "kw": 3,
            "stride": (1, 2),
            "pad": (1, 1),
            "dilation": (1, 1),
            "groups": 1,
            "bias": True,
        },
        {
            "name": "grouped_dilated_nobias",
            "seed": 17,
            "n": 2,
            "ci": 6,
            "hi": 14,
            "wi": 12,
            "co": 10,
            "kh": 3,
            "kw": 3,
            "stride": (2, 1),
            "pad": (2, 1),
            "dilation": (2, 1),
            "groups": 2,
            "bias": False,
        },
    ]
    if not quick:
        cases.append(
            {
                "name": "yolo_stem_3x3",
                "seed": 37,
                "n": 2,
                "ci": 16,
                "hi": 32,
                "wi": 32,
                "co": 32,
                "kh": 3,
                "kw": 3,
                "stride": (2, 2),
                "pad": (1, 1),
                "dilation": (1, 1),
                "groups": 1,
                "bias": True,
            }
        )

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op fused_conv2d_bias_silu case={case['name']} "
            f"n={case['n']} ci={case['ci']} co={case['co']} groups={case['groups']} bias={case['bias']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["n"], case["ci"], case["hi"], case["wi"], device=device, generator=gen) * 0.5
        w = (
            torch.randn(
                case["co"], case["ci"] // case["groups"], case["kh"], case["kw"], device=device, generator=gen
            )
            * 0.25
        )
        b = torch.randn(case["co"], device=device, generator=gen) * 0.25 if case["bias"] else None

        expected = torch_fused_conv2d_bias_silu(x, w, b, case["stride"], case["pad"], case["dilation"], case["groups"])
        actual = wgk.fused_conv2d_bias_silu(
            x,
            w,
            b,
            case["stride"][0],
            case["stride"][1],
            case["pad"][0],
            case["pad"][1],
            case["dilation"][0],
            case["dilation"][1],
            case["groups"],
        )
        assert_allclose("fused_conv2d_bias_silu", actual, expected, atol=1e-4, rtol=1e-4)
        maybe_print_benchmark(
            profile,
            lambda: torch_fused_conv2d_bias_silu(x, w, b, case["stride"], case["pad"], case["dilation"], case["groups"]),
            lambda: wgk.fused_conv2d_bias_silu(
                x,
                w,
                b,
                case["stride"][0],
                case["stride"][1],
                case["pad"][0],
                case["pad"][1],
                case["dilation"][0],
                case["dilation"][1],
                case["groups"],
            ),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing fused_ops ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "fused_swiglu":
            test_fused_swiglu(wgk, args.device, args.quick, args.profile)
        elif op_name == "fused_residual_rmsnorm":
            test_fused_residual_rmsnorm(wgk, args.device, args.quick, args.profile)
        elif op_name in ("fused_bias_relu", "fused_bias_gelu"):
            test_fused_bias_act(wgk, args.device, args.quick, args.profile, op_name)
        elif op_name == "fused_conv2d_bias_silu":
            test_fused_conv2d_bias_silu(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
