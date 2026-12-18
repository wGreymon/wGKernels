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
    "reshape_and_cache": "reshape_and_cache",
}


def torch_reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    block_size = key_cache.shape[1]
    num_blocks = key_cache.shape[0]
    for token_idx in range(key.shape[0]):
        slot = int(slot_mapping[token_idx].item())
        if slot < 0:
            continue
        block_idx = slot // block_size
        if block_idx >= num_blocks:
            continue
        block_offset = slot % block_size
        key_cache[block_idx, block_offset].copy_(key[token_idx])
        value_cache[block_idx, block_offset].copy_(value[token_idx])


def test_reshape_and_cache(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_decode_with_pad", "seed": 3, "tokens": 5, "blocks": 4, "block_size": 4, "heads": 2, "dim": 16, "pad": True},
        {"name": "prefill_noncontiguous_slots", "seed": 11, "tokens": 37, "blocks": 12, "block_size": 8, "heads": 4, "dim": 64, "pad": True},
    ]
    if not quick:
        cases.append({"name": "llm_kv_batch", "seed": 29, "tokens": 512, "blocks": 64, "block_size": 16, "heads": 8, "dim": 128, "pad": False})

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op reshape_and_cache case={case['name']} "
            f"tokens={case['tokens']} blocks={case['blocks']} bs={case['block_size']} "
            f"heads={case['heads']} dim={case['dim']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        key = torch.randn(case["tokens"], case["heads"], case["dim"], device=device, generator=gen)
        value = torch.randn(case["tokens"], case["heads"], case["dim"], device=device, generator=gen)

        total_slots = case["blocks"] * case["block_size"]
        perm = torch.randperm(total_slots, device=device, generator=gen)[: case["tokens"]].to(torch.int64)
        if case["pad"] and case["tokens"] >= 3:
            perm[1] = -1
            perm[-1] = -1

        init_k = torch.randn(case["blocks"], case["block_size"], case["heads"], case["dim"], device=device, generator=gen)
        init_v = torch.randn(case["blocks"], case["block_size"], case["heads"], case["dim"], device=device, generator=gen)

        ref_k = init_k.clone()
        ref_v = init_v.clone()
        act_k = init_k.clone()
        act_v = init_v.clone()

        torch_reshape_and_cache(key, value, ref_k, ref_v, perm)
        ret = wgk.reshape_and_cache(key, value, act_k, act_v, perm)
        assert ret is None, f"Expected None return from in-place reshape_and_cache, got {ret}"

        assert_allclose("reshape_and_cache.key_cache", act_k, ref_k, atol=0.0, rtol=0.0)
        assert_allclose("reshape_and_cache.value_cache", act_v, ref_v, atol=0.0, rtol=0.0)

        maybe_print_benchmark(
            profile,
            lambda: torch_reshape_and_cache(key, value, ref_k, ref_v, perm),
            lambda: wgk.reshape_and_cache(key, value, act_k, act_v, perm),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing kv_cache ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "reshape_and_cache":
            test_reshape_and_cache(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
