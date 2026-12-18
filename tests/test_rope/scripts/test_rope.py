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
    "rope_1d": "rope_1d",
    "rope_2d": "rope_2d",
}


def torch_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(2)
    s = sin.unsqueeze(0).unsqueeze(2)
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


def torch_rope_2d(
    x: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor, cos_w: torch.Tensor, sin_w: torch.Tensor
) -> torch.Tensor:
    q = x.shape[-1] // 4
    x0, x1, y0, y1 = x[..., :q], x[..., q : 2 * q], x[..., 2 * q : 3 * q], x[..., 3 * q :]
    ch = cos_h.view(1, x.shape[1], 1, 1, q)
    sh = sin_h.view(1, x.shape[1], 1, 1, q)
    cw = cos_w.view(1, 1, x.shape[2], 1, q)
    sw = sin_w.view(1, 1, x.shape[2], 1, q)
    return torch.cat(
        [x0 * ch - x1 * sh, x0 * sh + x1 * ch, y0 * cw - y1 * sw, y0 * sw + y1 * cw],
        dim=-1,
    )


def test_rope_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_decode", "seed": 3, "b": 1, "s": 1, "h": 2, "d": 8},
        {"name": "odd_seq", "seed": 7, "b": 2, "s": 31, "h": 8, "d": 64},
    ]
    if not quick:
        cases.append({"name": "llm_prefill_2k", "seed": 23, "b": 2, "s": 2048, "h": 16, "d": 128})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op rope_1d case={case['name']} shape=({case['b']},{case['s']},{case['h']},{case['d']})")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["b"], case["s"], case["h"], case["d"], device=device, generator=gen)
        angles = torch.randn(case["s"], case["d"] // 2, device=device, generator=gen)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        expected = torch_rope_1d(x, cos, sin)
        actual = wgk.rope_1d(x, cos, sin)
        assert_allclose("rope_1d", actual, expected, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(profile, lambda: torch_rope_1d(x, cos, sin), lambda: wgk.rope_1d(x, cos, sin), device_name)


def test_rope_2d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_grid", "seed": 5, "b": 1, "hg": 2, "wg": 3, "h": 2, "d": 8},
        {"name": "vit_patch_grid", "seed": 13, "b": 2, "hg": 14, "wg": 16, "h": 8, "d": 64},
    ]
    if not quick:
        cases.append({"name": "vit_large_grid", "seed": 31, "b": 2, "hg": 48, "wg": 48, "h": 16, "d": 64})

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op rope_2d case={case['name']} "
            f"shape=({case['b']},{case['hg']},{case['wg']},{case['h']},{case['d']})"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["b"], case["hg"], case["wg"], case["h"], case["d"], device=device, generator=gen)
        q = case["d"] // 4
        ah = torch.randn(case["hg"], q, device=device, generator=gen)
        aw = torch.randn(case["wg"], q, device=device, generator=gen)
        cos_h, sin_h = torch.cos(ah), torch.sin(ah)
        cos_w, sin_w = torch.cos(aw), torch.sin(aw)
        expected = torch_rope_2d(x, cos_h, sin_h, cos_w, sin_w)
        actual = wgk.rope_2d(x, cos_h, sin_h, cos_w, sin_w)
        assert_allclose("rope_2d", actual, expected, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(
            profile,
            lambda: torch_rope_2d(x, cos_h, sin_h, cos_w, sin_w),
            lambda: wgk.rope_2d(x, cos_h, sin_h, cos_w, sin_w),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing rope ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "rope_1d":
            test_rope_1d(wgk, args.device, args.quick, args.profile)
        elif op_name == "rope_2d":
            test_rope_2d(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
