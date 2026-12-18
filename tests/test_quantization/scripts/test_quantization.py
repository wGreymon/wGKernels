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
    "quantize_per_tensor_int8": "quantize_per_tensor_int8",
    "dequantize_per_tensor_int8": "dequantize_per_tensor_int8",
    "quantize_per_token_int8": "quantize_per_token_int8",
    "w8a8_gemm": "w8a8_gemm",
    "w8a16_gemv": "w8a16_gemv",
}


def torch_quantize_per_tensor_int8(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.clamp(torch.round(x / scale), -128.0, 127.0).to(torch.int8)


def torch_dequantize_per_tensor_int8(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


def torch_quantize_per_token_int8(x: torch.Tensor):
    max_abs = x.abs().amax(dim=-1)
    scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(x / scales.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    return q, scales


def torch_w8a8_gemm(
    act_int8: torch.Tensor,
    weight_int8: torch.Tensor,
    act_scales: torch.Tensor,
    weight_scales: torch.Tensor,
) -> torch.Tensor:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        acc = torch.matmul(act_int8.to(torch.float32), weight_int8.to(torch.float32).t())
        return acc * act_scales.unsqueeze(1) * weight_scales.unsqueeze(0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def torch_w8a16_gemv(
    x_fp16: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scales: torch.Tensor,
) -> torch.Tensor:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        acc = torch.matmul(weight_int8.to(torch.float32), x_fp16.to(torch.float32))
        return (acc * weight_scales).to(torch.float16)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_per_tensor(wgk, device_name: str, quick: bool, profile: bool, op_name: str) -> None:
    cases = [
        {"name": "tiny_1d_clamp", "seed": 3, "shape": (17,), "scale": 0.05},
        {"name": "matrix_2d", "seed": 11, "shape": (32, 64), "scale": 0.12},
    ]
    if not quick:
        cases.append({"name": "tensor_4d", "seed": 23, "shape": (4, 16, 32, 32), "scale": 0.08})

    device = torch_device(device_name)
    for case in cases:
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        if op_name == "quantize_per_tensor_int8":
            print(f"   op quantize_per_tensor_int8 case={case['name']} shape={case['shape']}")
            # Perturb slightly off exact 0.5 boundaries so banker's rounding matches deterministically.
            x = torch.randn(case["shape"], device=device, generator=gen) * 8.0 + 1e-4
            expected = torch_quantize_per_tensor_int8(x, case["scale"])
            actual = wgk.quantize_per_tensor_int8(x, case["scale"])
            # Allow off-by-1 only if rounding at exact half occurs, though normal distribution won't hit .5; assert exact.
            assert_allclose("quantize_per_tensor_int8", actual, expected, atol=0, rtol=0)
            maybe_print_benchmark(
                profile,
                lambda: torch_quantize_per_tensor_int8(x, case["scale"]),
                lambda: wgk.quantize_per_tensor_int8(x, case["scale"]),
                device_name,
            )
        else:
            print(f"   op dequantize_per_tensor_int8 case={case['name']} shape={case['shape']}")
            q = torch.randint(-128, 128, case["shape"], dtype=torch.int8, device=device, generator=gen)
            expected = torch_dequantize_per_tensor_int8(q, case["scale"])
            actual = wgk.dequantize_per_tensor_int8(q, case["scale"])
            assert_allclose("dequantize_per_tensor_int8", actual, expected, atol=1e-6, rtol=1e-6)
            maybe_print_benchmark(
                profile,
                lambda: torch_dequantize_per_tensor_int8(q, case["scale"]),
                lambda: wgk.dequantize_per_tensor_int8(q, case["scale"]),
                device_name,
            )


def test_per_token(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "small_with_zero_row", "seed": 5, "tokens": 6, "dim": 33},
        {"name": "multi_warp", "seed": 17, "tokens": 19, "dim": 300},
    ]
    if not quick:
        cases.append({"name": "llm_hidden", "seed": 31, "tokens": 128, "dim": 1024})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op quantize_per_token_int8 case={case['name']} shape=({case['tokens']},{case['dim']})")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["tokens"], case["dim"], device=device, generator=gen) * 3.0
        if case["name"] == "small_with_zero_row":
            x[2].zero_()
        exp_q, exp_s = torch_quantize_per_token_int8(x)
        act_q, act_s = wgk.quantize_per_token_int8(x)
        assert_allclose("quantize_per_token_int8.scales", act_s, exp_s, atol=1e-6, rtol=1e-6)
        assert_allclose("quantize_per_token_int8.q", act_q.to(torch.int32), exp_q.to(torch.int32), atol=1, rtol=0)
        maybe_print_benchmark(
            profile,
            lambda: torch_quantize_per_token_int8(x),
            lambda: wgk.quantize_per_token_int8(x),
            device_name,
        )


def test_w8a8_gemm(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_nonaligned", "seed": 7, "m": 13, "n": 19, "k": 29},
        {"name": "tile_multi", "seed": 19, "m": 49, "n": 65, "k": 83},
    ]
    if not quick:
        cases.append({"name": "linear_w8a8", "seed": 37, "m": 128, "n": 256, "k": 512})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op w8a8_gemm case={case['name']} m={case['m']} n={case['n']} k={case['k']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        act_int8 = torch.randint(-64, 64, (case["m"], case["k"]), dtype=torch.int8, device=device, generator=gen)
        weight_int8 = torch.randint(-64, 64, (case["n"], case["k"]), dtype=torch.int8, device=device, generator=gen)
        act_scales = torch.rand(case["m"], device=device, generator=gen) * 0.05 + 0.01
        weight_scales = torch.rand(case["n"], device=device, generator=gen) * 0.05 + 0.01

        expected = torch_w8a8_gemm(act_int8, weight_int8, act_scales, weight_scales)
        actual = wgk.w8a8_gemm(act_int8, weight_int8, act_scales, weight_scales)
        assert_allclose("w8a8_gemm", actual, expected, atol=1e-4, rtol=1e-4)
        maybe_print_benchmark(
            profile,
            lambda: torch_w8a8_gemm(act_int8, weight_int8, act_scales, weight_scales),
            lambda: wgk.w8a8_gemm(act_int8, weight_int8, act_scales, weight_scales),
            device_name,
        )


def test_w8a16_gemv(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_decode_vec", "seed": 9, "n": 17, "k": 33},
        {"name": "decode_proj", "seed": 21, "n": 129, "k": 300},
    ]
    if not quick:
        cases.append({"name": "llm_mlp_gemv", "seed": 41, "n": 512, "k": 1024})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op w8a16_gemv case={case['name']} n={case['n']} k={case['k']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x_fp16 = (torch.randn(case["k"], device=device, generator=gen) * 0.25).to(torch.float16)
        weight_int8 = torch.randint(-64, 64, (case["n"], case["k"]), dtype=torch.int8, device=device, generator=gen)
        weight_scales = torch.rand(case["n"], device=device, generator=gen) * 0.02 + 0.005

        expected = torch_w8a16_gemv(x_fp16, weight_int8, weight_scales)
        actual = wgk.w8a16_gemv(x_fp16, weight_int8, weight_scales)
        assert_allclose("w8a16_gemv", actual, expected, atol=1e-2, rtol=1e-2)
        maybe_print_benchmark(
            profile,
            lambda: torch_w8a16_gemv(x_fp16, weight_int8, weight_scales),
            lambda: wgk.w8a16_gemv(x_fp16, weight_int8, weight_scales),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing quantization ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name in ("quantize_per_tensor_int8", "dequantize_per_tensor_int8"):
            test_per_tensor(wgk, args.device, args.quick, args.profile, op_name)
        elif op_name == "quantize_per_token_int8":
            test_per_token(wgk, args.device, args.quick, args.profile)
        elif op_name == "w8a8_gemm":
            test_w8a8_gemm(wgk, args.device, args.quick, args.profile)
        elif op_name == "w8a16_gemv":
            test_w8a16_gemv(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
