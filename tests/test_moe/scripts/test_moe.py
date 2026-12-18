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
    "moe_topk_router": "moe_topk_router",
    "moe_token_permute": "moe_token_permute",
    "moe_token_unpermute": "moe_token_unpermute",
    "grouped_sgemm": "grouped_sgemm",
}


def torch_moe_topk_router(logits: torch.Tensor, top_k: int, renormalize: bool = True):
    probs = torch.softmax(logits, dim=-1)
    weights, ids = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=True)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids


def torch_moe_token_permute(hidden_states: torch.Tensor, topk_ids: torch.Tensor, num_experts: int):
    flat_ids = topk_ids.reshape(-1)
    top_k = topk_ids.shape[1]
    sorted_token_indices = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=num_experts)
    expert_offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device=hidden_states.device)
    expert_offsets[1:] = torch.cumsum(counts, dim=0)
    token_indices = torch.div(sorted_token_indices, top_k, rounding_mode="floor")
    permuted_hidden = hidden_states[token_indices]
    return permuted_hidden, sorted_token_indices, expert_offsets


def torch_moe_token_unpermute(
    permuted_outputs: torch.Tensor,
    sorted_token_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    num_tokens, top_k = topk_weights.shape
    out_dim = permuted_outputs.shape[1]
    flat_weights = topk_weights.reshape(-1)[sorted_token_indices].unsqueeze(-1)
    weighted = permuted_outputs * flat_weights
    token_indices = torch.div(sorted_token_indices, top_k, rounding_mode="floor")
    out = torch.zeros(num_tokens, out_dim, dtype=permuted_outputs.dtype, device=permuted_outputs.device)
    out.index_add_(0, token_indices, weighted)
    return out


def torch_grouped_sgemm(inputs: torch.Tensor, weights: torch.Tensor, expert_offsets: torch.Tensor) -> torch.Tensor:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        num_experts = weights.shape[0]
        n_dim = weights.shape[2]
        out = torch.empty(inputs.shape[0], n_dim, dtype=inputs.dtype, device=inputs.device)
        offsets_cpu = expert_offsets.tolist()
        for e in range(num_experts):
            start, end = offsets_cpu[e], offsets_cpu[e + 1]
            if end > start:
                out[start:end] = torch.matmul(inputs[start:end], weights[e])
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_moe_topk_router(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "mixtral_8_top2", "seed": 3, "tokens": 17, "experts": 8, "top_k": 2, "renorm": True},
        {"name": "deepseek_64_top6_norenorm", "seed": 11, "tokens": 33, "experts": 64, "top_k": 6, "renorm": False},
    ]
    if not quick:
        cases.append({"name": "moe_256_top8", "seed": 23, "tokens": 256, "experts": 256, "top_k": 8, "renorm": True})

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op moe_topk_router case={case['name']} "
            f"tokens={case['tokens']} experts={case['experts']} k={case['top_k']} renorm={case['renorm']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        logits = torch.randn(case["tokens"], case["experts"], device=device, generator=gen) * 2.0
        exp_w, exp_ids = torch_moe_topk_router(logits, case["top_k"], case["renorm"])
        act_w, act_ids = wgk.moe_topk_router(logits, case["top_k"], case["renorm"])
        assert_allclose("moe_topk_router.ids", act_ids, exp_ids, atol=0, rtol=0)
        assert_allclose("moe_topk_router.weights", act_w, exp_w, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(
            profile,
            lambda: torch_moe_topk_router(logits, case["top_k"], case["renorm"]),
            lambda: wgk.moe_topk_router(logits, case["top_k"], case["renorm"]),
            device_name,
        )


def test_moe_permute_unpermute(wgk, device_name: str, quick: bool, profile: bool, op_name: str) -> None:
    cases = [
        {"name": "sparse_with_empty_experts", "seed": 5, "tokens": 11, "dim": 16, "experts": 8, "top_k": 2},
        {"name": "multi_block_permute", "seed": 17, "tokens": 140, "dim": 64, "experts": 16, "top_k": 4},
    ]
    if not quick:
        cases.append({"name": "batch_moe_permute", "seed": 29, "tokens": 512, "dim": 128, "experts": 64, "top_k": 6})

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op {op_name} case={case['name']} "
            f"tokens={case['tokens']} dim={case['dim']} experts={case['experts']} k={case['top_k']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        hidden = torch.randn(case["tokens"], case["dim"], device=device, generator=gen)
        logits = torch.randn(case["tokens"], case["experts"], device=device, generator=gen)
        topk_w, topk_ids = torch_moe_topk_router(logits, case["top_k"], renormalize=True)
        # Deliberately leave expert 0 empty in first case to cover empty-expert edge case.
        if case["name"] == "sparse_with_empty_experts":
            topk_ids = torch.clamp(topk_ids, min=1)

        exp_perm, exp_idx, exp_off = torch_moe_token_permute(hidden, topk_ids, case["experts"])
        act_perm, act_idx, act_off = wgk.moe_token_permute(hidden, topk_ids, case["experts"])

        if op_name == "moe_token_permute":
            assert_allclose("moe_token_permute.offsets", act_off, exp_off, atol=0, rtol=0)
            assert_allclose("moe_token_permute.sorted_indices", act_idx, exp_idx, atol=0, rtol=0)
            assert_allclose("moe_token_permute.permuted", act_perm, exp_perm, atol=0.0, rtol=0.0)
            maybe_print_benchmark(
                profile,
                lambda: torch_moe_token_permute(hidden, topk_ids, case["experts"]),
                lambda: wgk.moe_token_permute(hidden, topk_ids, case["experts"]),
                device_name,
            )
        else:
            perm_out = exp_perm * 1.5 + 0.25
            exp_unperm = torch_moe_token_unpermute(perm_out, exp_idx, topk_w)
            act_unperm = wgk.moe_token_unpermute(perm_out, act_idx, topk_w)
            assert_allclose("moe_token_unpermute", act_unperm, exp_unperm, atol=1e-5, rtol=1e-5)
            maybe_print_benchmark(
                profile,
                lambda: torch_moe_token_unpermute(perm_out, exp_idx, topk_w),
                lambda: wgk.moe_token_unpermute(perm_out, act_idx, topk_w),
                device_name,
            )


def test_grouped_sgemm(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_empty_expert", "seed": 7, "counts": [0, 5, 0, 19, 3], "k": 32, "n": 24},
        {"name": "non_aligned_tiles", "seed": 19, "counts": [17, 1, 33, 16, 7, 29, 0, 11], "k": 65, "n": 49},
    ]
    if not quick:
        cases.append(
            {"name": "moe_ffn_group", "seed": 37, "counts": [64, 48, 96, 32, 0, 80, 128, 16], "k": 256, "n": 512}
        )

    device = torch_device(device_name)
    for case in cases:
        counts = case["counts"]
        num_experts = len(counts)
        total_tokens = sum(counts)
        print(
            f"   op grouped_sgemm case={case['name']} "
            f"tokens={total_tokens} experts={num_experts} k={case['k']} n={case['n']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        inputs = torch.randn(total_tokens, case["k"], device=device, generator=gen) * 0.25
        weights = torch.randn(num_experts, case["k"], case["n"], device=device, generator=gen) * 0.25
        offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device=device)
        offsets[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int64, device=device), dim=0)

        expected = torch_grouped_sgemm(inputs, weights, offsets)
        actual = wgk.grouped_sgemm(inputs, weights, offsets)
        assert_allclose("grouped_sgemm", actual, expected, atol=1e-4, rtol=1e-4)
        maybe_print_benchmark(
            profile,
            lambda: torch_grouped_sgemm(inputs, weights, offsets),
            lambda: wgk.grouped_sgemm(inputs, weights, offsets),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing moe ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "moe_topk_router":
            test_moe_topk_router(wgk, args.device, args.quick, args.profile)
        elif op_name in ("moe_token_permute", "moe_token_unpermute"):
            test_moe_permute_unpermute(wgk, args.device, args.quick, args.profile, op_name)
        elif op_name == "grouped_sgemm":
            test_grouped_sgemm(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
