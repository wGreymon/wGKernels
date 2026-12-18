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
    "concat_nchw_axis1": "concat_nchw_axis1",
    "permute_nchw_to_nhwc": "permute_nchw_to_nhwc",
    "permute_nhwc_to_nchw": "permute_nhwc_to_nchw",
    "copy_1d": "copy_1d",
    "transpose_2d": "transpose_2d",
}


def test_concat_nchw_axis1(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_1x1", "seed": 1, "n": 1, "c_a": 1, "c_b": 1, "h": 1, "w": 1},
        {"name": "non_pow2", "seed": 5, "n": 2, "c_a": 7, "c_b": 11, "h": 13, "w": 19},
    ]
    if not quick:
        cases.append({"name": "yolox_neck", "seed": 17, "n": 8, "c_a": 128, "c_b": 128, "h": 56, "w": 56})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op concat_nchw_axis1 case={case['name']} n={case['n']} c=({case['c_a']},{case['c_b']}) hw=({case['h']},{case['w']})")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        a = torch.randn(case["n"], case["c_a"], case["h"], case["w"], device=device, generator=gen)
        b = torch.randn(case["n"], case["c_b"], case["h"], case["w"], device=device, generator=gen)
        expected = torch.cat([a, b], dim=1)
        actual = wgk.concat_nchw_axis1(a, b)
        assert_allclose("concat_nchw_axis1", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(profile, lambda: torch.cat([a, b], dim=1), lambda: wgk.concat_nchw_axis1(a, b), device_name)


def test_permute_nchw_to_nhwc(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_1x1", "seed": 2, "n": 1, "c": 1, "h": 1, "w": 1},
        {"name": "non_pow2", "seed": 7, "n": 2, "c": 7, "h": 13, "w": 19},
    ]
    if not quick:
        cases.append({"name": "resnet_feature", "seed": 19, "n": 16, "c": 128, "h": 56, "w": 56})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op permute_nchw_to_nhwc case={case['name']} shape=({case['n']},{case['c']},{case['h']},{case['w']})")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["n"], case["c"], case["h"], case["w"], device=device, generator=gen)
        expected = x.permute(0, 2, 3, 1).contiguous()
        actual = wgk.permute_nchw_to_nhwc(x)
        assert_allclose("permute_nchw_to_nhwc", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(
            profile, lambda: x.permute(0, 2, 3, 1).contiguous(), lambda: wgk.permute_nchw_to_nhwc(x), device_name
        )


def test_permute_nhwc_to_nchw(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_1x1", "seed": 3, "n": 1, "h": 1, "w": 1, "c": 1},
        {"name": "non_pow2", "seed": 11, "n": 2, "h": 13, "w": 19, "c": 7},
    ]
    if not quick:
        cases.append({"name": "resnet_feature", "seed": 23, "n": 16, "h": 56, "w": 56, "c": 128})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op permute_nhwc_to_nchw case={case['name']} shape=({case['n']},{case['h']},{case['w']},{case['c']})")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["n"], case["h"], case["w"], case["c"], device=device, generator=gen)
        expected = x.permute(0, 3, 1, 2).contiguous()
        actual = wgk.permute_nhwc_to_nchw(x)
        assert_allclose("permute_nhwc_to_nchw", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(
            profile, lambda: x.permute(0, 3, 1, 2).contiguous(), lambda: wgk.permute_nhwc_to_nchw(x), device_name
        )


def test_copy_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single", "seed": 4, "shape": (1,)},
        {"name": "non_pow2", "seed": 13, "shape": (257,)},
    ]
    if not quick:
        cases.append({"name": "large_16m", "seed": 31, "shape": (16_777_216,)})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op copy_1d case={case['name']} shape={case['shape']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["shape"], device=device, generator=gen)
        expected = x.clone()
        actual = wgk.copy_1d(x)
        assert_allclose("copy_1d", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(profile, lambda: x.clone(), lambda: wgk.copy_1d(x), device_name)


def test_transpose_2d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_1x1", "seed": 5, "rows": 1, "cols": 1},
        {"name": "non_square", "seed": 17, "rows": 37, "cols": 73},
    ]
    if not quick:
        cases.append({"name": "large_4k", "seed": 41, "rows": 2048, "cols": 4096})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op transpose_2d case={case['name']} shape=({case['rows']},{case['cols']})")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["rows"], case["cols"], device=device, generator=gen)
        expected = x.t().contiguous()
        actual = wgk.transpose_2d(x)
        assert_allclose("transpose_2d", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(profile, lambda: x.t().contiguous(), lambda: wgk.transpose_2d(x), device_name)


TEST_FUNCS = {
    "concat_nchw_axis1": test_concat_nchw_axis1,
    "permute_nchw_to_nhwc": test_permute_nchw_to_nhwc,
    "permute_nhwc_to_nchw": test_permute_nhwc_to_nchw,
    "copy_1d": test_copy_1d,
    "transpose_2d": test_transpose_2d,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing layout ({args.op_name}) on {args.device}")
    for op_name in ops:
        TEST_FUNCS[op_name](wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
