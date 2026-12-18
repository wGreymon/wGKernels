import argparse
import math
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
    "self_attention": "self_attention",
    "paged_attention_decode": "paged_attention_decode",
    "linear_attention": "linear_attention",
}


def torch_self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        q_len, kv_len = q.shape[1], k.shape[1]
        q_idx = torch.arange(q_len, device=q.device).unsqueeze(1)
        k_idx = torch.arange(kv_len, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def torch_paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
) -> torch.Tensor:
    batch, num_heads, head_dim = q.shape
    block_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    group_size = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros_like(q)

    for b in range(batch):
        ctx_len = int(context_lens[b].item())
        if ctx_len <= 0:
            continue
        k_tokens = []
        v_tokens = []
        for t in range(ctx_len):
            phys_block = int(block_tables[b, t // block_size].item())
            off = t % block_size
            k_tokens.append(k_cache[phys_block, off])
            v_tokens.append(v_cache[phys_block, off])
        k_seq = torch.stack(k_tokens, dim=0)  # [ctx_len, num_kv_heads, D]
        v_seq = torch.stack(v_tokens, dim=0)
        for qh in range(num_heads):
            kvh = qh // group_size
            scores = torch.matmul(k_seq[:, kvh, :], q[b, qh]) * scale
            probs = torch.softmax(scores, dim=0)
            out[b, qh] = torch.matmul(probs, v_seq[:, kvh, :])
    return out


def torch_linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0
    # Causal cumulative attention over time without materializing full S per step via einsum:
    # S_t = sum_{i<=t} phi_k_i outer v_i -> kv[b, t, d, vd]
    kv = torch.einsum("btd,btv->btdv", phi_k, v)
    kv_cumsum = torch.cumsum(kv, dim=1)
    k_cumsum = torch.cumsum(phi_k, dim=1)
    num = torch.einsum("btd,btdv->btv", phi_q, kv_cumsum)
    den = torch.einsum("btd,btd->bt", phi_q, k_cumsum).unsqueeze(-1)
    return num / (den + eps)


def make_self_attention_tensors(case: dict, device_name: str):
    device = torch_device(device_name)
    gen = torch.Generator(device=device).manual_seed(case["seed"])
    q = torch.randn(case["batch"], case["q_len"], case["head_dim"], device=device, generator=gen)
    k = torch.randn(case["batch"], case["kv_len"], case["head_dim"], device=device, generator=gen)
    v = torch.randn(case["batch"], case["kv_len"], case["value_dim"], device=device, generator=gen)
    return q, k, v


def test_self_attention(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_noncausal", "seed": 1, "batch": 1, "q_len": 4, "kv_len": 4, "head_dim": 8, "value_dim": 8, "causal": False},
        {"name": "causal_asymmetric_dims", "seed": 7, "batch": 2, "q_len": 19, "kv_len": 25, "head_dim": 40, "value_dim": 48, "causal": True},
        {"name": "multi_tile_kv", "seed": 17, "batch": 2, "q_len": 65, "kv_len": 97, "head_dim": 72, "value_dim": 64, "causal": True},
    ]
    if not quick:
        cases.append(
            {"name": "medium_seq_300", "seed": 31, "batch": 2, "q_len": 300, "kv_len": 300, "head_dim": 64, "value_dim": 64, "causal": True}
        )

    algos = ["standard", "flash_like"] if device_name == "cuda" else ["standard"]
    for case in cases:
        q, k, v = make_self_attention_tensors(case, device_name)
        expected = torch_self_attention(q, k, v, case["causal"])
        for algo in algos:
            print(
                f"   op self_attention[{algo}] case={case['name']} "
                f"b={case['batch']} q={case['q_len']} kv={case['kv_len']} "
                f"d={case['head_dim']} vd={case['value_dim']} causal={case['causal']}"
            )
            actual = wgk.self_attention(q, k, v, case["causal"], algo=algo)
            assert_allclose(f"self_attention[{algo}]", actual, expected, atol=1e-5, rtol=1e-5)
            maybe_print_benchmark(
                profile,
                lambda: torch_self_attention(q, k, v, case["causal"]),
                lambda a=algo: wgk.self_attention(q, k, v, case["causal"], algo=a),
                device_name,
            )


def test_paged_attention_decode(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_gqa", "seed": 5, "batch": 2, "heads": 4, "kv_heads": 2, "dim": 16, "block_size": 4, "num_blocks": 16, "ctx_lens": [5, 11]},
        {"name": "mha_multiblock", "seed": 13, "batch": 3, "heads": 8, "kv_heads": 8, "dim": 64, "block_size": 8, "num_blocks": 32, "ctx_lens": [1, 17, 41]},
    ]
    if not quick:
        cases.append(
            {"name": "long_context_gqa", "seed": 23, "batch": 4, "heads": 16, "kv_heads": 4, "dim": 128, "block_size": 16, "num_blocks": 128, "ctx_lens": [128, 300, 65, 257]}
        )

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op paged_attention_decode case={case['name']} "
            f"b={case['batch']} h={case['heads']}/{case['kv_heads']} d={case['dim']} ctx={case['ctx_lens']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        q = torch.randn(case["batch"], case["heads"], case["dim"], device=device, generator=gen)
        k_cache = torch.randn(case["num_blocks"], case["block_size"], case["kv_heads"], case["dim"], device=device, generator=gen)
        v_cache = torch.randn(case["num_blocks"], case["block_size"], case["kv_heads"], case["dim"], device=device, generator=gen)

        max_ctx = max(case["ctx_lens"])
        max_blocks = (max_ctx + case["block_size"] - 1) // case["block_size"]
        block_tables = torch.full((case["batch"], max_blocks), -1, dtype=torch.int32, device=device)
        perm = torch.randperm(case["num_blocks"], device=device, generator=gen).to(torch.int32)
        offset = 0
        for b, clen in enumerate(case["ctx_lens"]):
            needed = (clen + case["block_size"] - 1) // case["block_size"]
            block_tables[b, :needed] = perm[offset : offset + needed]
            offset += needed
        context_lens = torch.tensor(case["ctx_lens"], dtype=torch.int32, device=device)

        expected = torch_paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens)
        actual = wgk.paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens)
        assert_allclose("paged_attention_decode", actual, expected, atol=1e-5, rtol=1e-5)
        maybe_print_benchmark(
            profile,
            lambda: torch_paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens),
            lambda: wgk.paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens),
            device_name,
        )


def test_linear_attention(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_seq", "seed": 9, "batch": 1, "seq": 5, "dim": 8, "vdim": 6},
        {"name": "non_pow2_dim", "seed": 19, "batch": 2, "seq": 37, "dim": 48, "vdim": 32},
        {"name": "wide_dim_gt_256", "seed": 27, "batch": 1, "seq": 24, "dim": 300, "vdim": 16},
    ]
    if not quick:
        cases.append({"name": "medium_linear", "seed": 41, "batch": 2, "seq": 128, "dim": 64, "vdim": 64})

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op linear_attention case={case['name']} "
            f"b={case['batch']} s={case['seq']} d={case['dim']} vd={case['vdim']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        q = torch.randn(case["batch"], case["seq"], case["dim"], device=device, generator=gen) * 0.5
        k = torch.randn(case["batch"], case["seq"], case["dim"], device=device, generator=gen) * 0.5
        v = torch.randn(case["batch"], case["seq"], case["vdim"], device=device, generator=gen) * 0.5

        expected = torch_linear_attention(q, k, v)
        actual = wgk.linear_attention(q, k, v)
        assert_allclose("linear_attention", actual, expected, atol=1e-4, rtol=1e-4)
        maybe_print_benchmark(
            profile,
            lambda: torch_linear_attention(q, k, v),
            lambda: wgk.linear_attention(q, k, v),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing attention ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "self_attention":
            test_self_attention(wgk, args.device, args.quick, args.profile)
        elif op_name == "paged_attention_decode":
            test_paged_attention_decode(wgk, args.device, args.quick, args.profile)
        elif op_name == "linear_attention":
            test_linear_attention(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
