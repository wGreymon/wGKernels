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
    "self_attention": {"wgkernel": "self_attention", "atol": 1e-5, "rtol": 1e-5},
}

QUICK_CASES = [
    {"name": "tiny_1x1", "seed": 3, "batch": 1, "q_len": 1, "kv_len": 1, "head_dim": 8, "value_dim": 8, "causal": False},
    {"name": "non_square_non_causal", "seed": 7, "batch": 2, "q_len": 17, "kv_len": 23, "head_dim": 32, "value_dim": 16, "causal": False},
    {"name": "small_causal", "seed": 11, "batch": 2, "q_len": 32, "kv_len": 32, "head_dim": 32, "value_dim": 32, "causal": True},
]

LARGE_CASES = [
    {"name": "short_context", "seed": 11, "batch": 1, "q_len": 128, "kv_len": 128, "head_dim": 128, "value_dim": 128, "causal": False},
    {"name": "prefill_512", "seed": 23, "batch": 1, "q_len": 512, "kv_len": 512, "head_dim": 128, "value_dim": 128, "causal": True},
    {"name": "prefill_1024", "seed": 31, "batch": 2, "q_len": 1024, "kv_len": 1024, "head_dim": 128, "value_dim": 128, "causal": True},
    {"name": "long_context", "seed": 47, "batch": 4, "q_len": 2048, "kv_len": 2048, "head_dim": 128, "value_dim": 128, "causal": True},
]


def make_tensors(case: dict, device_name: str):
    device = torch_device(device_name)
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    q = torch.randn(case["batch"], case["q_len"], case["head_dim"], device=device, generator=generator)
    k = torch.randn(case["batch"], case["kv_len"], case["head_dim"], device=device, generator=generator)
    v = torch.randn(case["batch"], case["kv_len"], case["value_dim"], device=device, generator=generator)
    return q, k, v


def torch_self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    q4 = q.unsqueeze(1)
    k4 = k.unsqueeze(1)
    v4 = v.unsqueeze(1)
    return F.scaled_dot_product_attention(q4, k4, v4, is_causal=causal).squeeze(1)


def test_self_attention(wgk, case: dict, device_name: str, profile: bool) -> None:
    print(
        f"   op self_attention case={case['name']} "
        f"b={case['batch']} q={case['q_len']} kv={case['kv_len']} "
        f"d={case['head_dim']} vd={case['value_dim']} causal={case['causal']}"
    )
    q, k, v = make_tensors(case, device_name)
    expected = torch_self_attention(q, k, v, case["causal"])
    actual = wgk.self_attention(q, k, v, case["causal"])
    op_case = OP_CASES["self_attention"]
    assert_allclose("self_attention", actual, expected, atol=op_case["atol"], rtol=op_case["rtol"])
    maybe_print_benchmark(
        profile,
        lambda: torch_self_attention(q, k, v, case["causal"]),
        lambda: wgk.self_attention(q, k, v, case["causal"]),
        device_name,
    )


def test_one_attention(wgk, op_name: str, case: dict, device_name: str, profile: bool) -> None:
    if op_name == "self_attention":
        test_self_attention(wgk, case, device_name, profile)
        return
    raise ValueError(f"unsupported op: {op_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_CASES.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    cases = QUICK_CASES if args.quick else (QUICK_CASES + LARGE_CASES)
    ops = resolve_ops(wgk, args.op_name, {k: v["wgkernel"] for k, v in OP_CASES.items()})

    print(f"Testing attention ({args.op_name}) on {args.device}")
    for op_name in ops:
        for case in cases:
            test_one_attention(wgk, op_name, case, args.device, args.profile)

    print("\033[92mTest passed!\033[0m\n")
