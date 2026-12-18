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
    "prefix_sum_1d": "prefix_sum_1d",
    "topk_topp_sampling": "topk_topp_sampling",
}


def torch_prefix_sum_1d(x: torch.Tensor, exclusive: bool) -> torch.Tensor:
    inc = torch.cumsum(x, dim=0)
    if not exclusive:
        return inc
    out = torch.empty_like(x)
    out[0] = 0.0
    if x.numel() > 1:
        out[1:] = inc[:-1]
    return out


def torch_topk_topp_sampling(
    probs: torch.Tensor,
    uniform_samples: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    batch, vocab_size = probs.shape
    sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    effective_k = vocab_size if (top_k <= 0 or top_k > vocab_size) else top_k

    out = torch.empty(batch, dtype=torch.int64, device=probs.device)
    for b in range(batch):
        cum = 0.0
        keep_count = 0
        row_p = sorted_probs[b]
        row_id = sorted_ids[b]
        for r in range(effective_k):
            if r == 0 or cum < top_p:
                cum += float(row_p[r].item())
                keep_count += 1
            else:
                break
        threshold = float(uniform_samples[b].item()) * cum
        running = 0.0
        chosen = int(row_id[keep_count - 1].item())
        for r in range(keep_count):
            running += float(row_p[r].item())
            if running > threshold:
                chosen = int(row_id[r].item())
                break
        out[b] = chosen
    return out


def test_prefix_sum_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    sizes = [1, 31, 256, 513]
    if not quick:
        sizes.append(65537)

    device = torch_device(device_name)
    for exclusive in (False, True):
        for n in sizes:
            print(f"   op prefix_sum_1d n={n} exclusive={exclusive}")
            gen = torch.Generator(device=device).manual_seed(n + (1000 if exclusive else 0))
            x = (torch.rand(n, device=device, generator=gen) - 0.5) * 2.0
            expected = torch_prefix_sum_1d(x, exclusive)
            actual = wgk.prefix_sum_1d(x, exclusive)
            tol = 5e-4 if n > 1024 else 1e-5
            assert_allclose("prefix_sum_1d", actual, expected, atol=tol, rtol=tol)
            maybe_print_benchmark(
                profile,
                lambda: torch_prefix_sum_1d(x, exclusive),
                lambda: wgk.prefix_sum_1d(x, exclusive),
                device_name,
            )


def test_topk_topp_sampling(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "tiny_topk_only", "seed": 3, "batch": 4, "vocab": 16, "top_k": 3, "top_p": 1.0, "ties": False},
        {"name": "topp_nucleus", "seed": 11, "batch": 6, "vocab": 127, "top_k": 0, "top_p": 0.75, "ties": False},
        {"name": "combined_topk_topp", "seed": 19, "batch": 8, "vocab": 256, "top_k": 10, "top_p": 0.9, "ties": False},
        {"name": "deterministic_ties_and_boundaries", "seed": 29, "batch": 4, "vocab": 8, "top_k": 4, "top_p": 0.8, "ties": True},
    ]
    if not quick:
        cases.append({"name": "vocab_2048", "seed": 41, "batch": 16, "vocab": 2048, "top_k": 50, "top_p": 0.95, "ties": False})

    device = torch_device(device_name)
    for case in cases:
        print(
            f"   op topk_topp_sampling case={case['name']} "
            f"b={case['batch']} v={case['vocab']} k={case['top_k']} p={case['top_p']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        if case["ties"]:
            probs = torch.full((case["batch"], case["vocab"]), 1.0 / case["vocab"], device=device)
            u = torch.tensor([0.0, 0.13, 0.51, 0.999], device=device, dtype=torch.float32)
        else:
            logits = torch.randn(case["batch"], case["vocab"], device=device, generator=gen) * 1.5
            probs = torch.softmax(logits, dim=-1)
            u = torch.rand(case["batch"], device=device, generator=gen) * 0.9999

        expected = torch_topk_topp_sampling(probs, u, case["top_k"], case["top_p"])
        actual = wgk.topk_topp_sampling(probs, u, case["top_k"], case["top_p"])
        assert_allclose("topk_topp_sampling", actual, expected, atol=0, rtol=0)
        maybe_print_benchmark(
            profile,
            lambda: torch_topk_topp_sampling(probs, u, case["top_k"], case["top_p"]),
            lambda: wgk.topk_topp_sampling(probs, u, case["top_k"], case["top_p"]),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing sampling ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name == "prefix_sum_1d":
            test_prefix_sum_1d(wgk, args.device, args.quick, args.profile)
        elif op_name == "topk_topp_sampling":
            test_topk_topp_sampling(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
