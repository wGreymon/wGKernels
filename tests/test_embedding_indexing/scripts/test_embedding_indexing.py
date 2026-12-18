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
    "embedding": "embedding",
    "slice_1d": "slice_1d",
    "gather_1d": "gather_1d",
    "scatter_1d": "scatter_1d",
    "topk_1d": "topk_1d",
    "sort_1d": "sort_1d",
}


def test_embedding(wgk, device_name: str, quick: bool, profile: bool) -> None:
    quick_cases = [
        {"name": "tiny_1d", "seed": 3, "num_embeddings": 16, "embedding_dim": 8, "index_shape": (5,)},
        {"name": "small_2d", "seed": 11, "num_embeddings": 1024, "embedding_dim": 256, "index_shape": (2, 128)},
    ]
    large_cases = [
        {"name": "small_llm_vocab", "seed": 11, "num_embeddings": 32000, "embedding_dim": 2048, "index_shape": (1, 512)},
        {"name": "llama_like_vocab", "seed": 23, "num_embeddings": 32000, "embedding_dim": 4096, "index_shape": (4, 1024)},
        {"name": "large_vocab", "seed": 31, "num_embeddings": 50000, "embedding_dim": 4096, "index_shape": (8, 2048)},
        {"name": "very_large_vocab", "seed": 47, "num_embeddings": 128000, "embedding_dim": 4096, "index_shape": (8, 4096)},
    ]
    cases = quick_cases if quick else (quick_cases + large_cases)
    device = torch_device(device_name)

    for case in cases:
        print(
            f"   op embedding case={case['name']} "
            f"weight=({case['num_embeddings']}, {case['embedding_dim']}) indices={case['index_shape']}"
        )
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        weight = torch.randn(case["num_embeddings"], case["embedding_dim"], device=device, generator=gen)
        indices = torch.randint(
            0, case["num_embeddings"], case["index_shape"], device=device, generator=gen, dtype=torch.int64
        )
        expected = F.embedding(indices, weight)
        actual = wgk.embedding(weight, indices)
        assert_allclose("embedding", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(profile, lambda: F.embedding(indices, weight), lambda: wgk.embedding(weight, indices), device_name)


def _reference_slice_1d(values: torch.Tensor, start: int, step: int, output_numel: int) -> torch.Tensor:
    idx = start + torch.arange(output_numel, device=values.device, dtype=torch.int64) * step
    valid = (idx >= 0) & (idx < values.numel())
    safe_idx = torch.where(valid, idx, torch.zeros_like(idx))
    return torch.where(valid, values[safe_idx], torch.zeros(output_numel, device=values.device, dtype=values.dtype))


def test_slice_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single", "seed": 1, "numel": 1, "start": 0, "step": 1, "output_numel": 1},
        {"name": "strided", "seed": 5, "numel": 31, "start": 2, "step": 3, "output_numel": 8},
        {"name": "out_of_bounds_pad", "seed": 7, "numel": 16, "start": -2, "step": 3, "output_numel": 10},
    ]
    if not quick:
        cases.append({"name": "large", "seed": 17, "numel": 4_194_304, "start": 7, "step": 3, "output_numel": 1_048_576})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op slice_1d case={case['name']} numel={case['numel']} out={case['output_numel']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        values = torch.randn(case["numel"], device=device, generator=gen)
        expected = _reference_slice_1d(values, case["start"], case["step"], case["output_numel"])
        actual = wgk.slice_1d(values, case["start"], case["step"], case["output_numel"])
        assert_allclose("slice_1d", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(
            profile,
            lambda: _reference_slice_1d(values, case["start"], case["step"], case["output_numel"]),
            lambda: wgk.slice_1d(values, case["start"], case["step"], case["output_numel"]),
            device_name,
        )


def test_gather_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single", "seed": 2, "in_numel": 1, "out_numel": 1},
        {"name": "small_dup", "seed": 9, "in_numel": 64, "out_numel": 128},
    ]
    if not quick:
        cases.append({"name": "large", "seed": 21, "in_numel": 4_194_304, "out_numel": 1_048_576})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op gather_1d case={case['name']} in={case['in_numel']} out={case['out_numel']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        values = torch.randn(case["in_numel"], device=device, generator=gen)
        indices = torch.randint(0, case["in_numel"], (case["out_numel"],), device=device, generator=gen, dtype=torch.int64)
        expected = torch.gather(values, 0, indices)
        actual = wgk.gather_1d(values, indices)
        assert_allclose("gather_1d", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(
            profile, lambda: torch.gather(values, 0, indices), lambda: wgk.gather_1d(values, indices), device_name
        )


def test_scatter_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single", "seed": 2, "dst_numel": 1, "src_numel": 1},
        {"name": "small_unique", "seed": 9, "dst_numel": 128, "src_numel": 37},
    ]
    if not quick:
        cases.append({"name": "large", "seed": 21, "dst_numel": 1_048_576, "src_numel": 262_144})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op scatter_1d case={case['name']} dst={case['dst_numel']} src={case['src_numel']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        dst = torch.randn(case["dst_numel"], device=device, generator=gen)
        indices = torch.randperm(case["dst_numel"], device=device, generator=gen, dtype=torch.int64)[: case["src_numel"]]
        src = torch.randn(case["src_numel"], device=device, generator=gen)
        expected = dst.scatter(0, indices, src)
        actual = wgk.scatter_1d(dst, indices, src)
        assert_allclose("scatter_1d", actual, expected, atol=0.0, rtol=0.0)
        maybe_print_benchmark(
            profile, lambda: dst.scatter(0, indices, src), lambda: wgk.scatter_1d(dst, indices, src), device_name
        )


def test_topk_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single", "seed": 3, "numel": 1, "k": 1, "all_negative": False, "ties": False},
        {"name": "ties_neg", "seed": 7, "numel": 31, "k": 7, "all_negative": True, "ties": True},
        {"name": "medium_512", "seed": 11, "numel": 512, "k": 16, "all_negative": False, "ties": False},
    ]
    if not quick:
        cases.append({"name": "naive_cap_2048", "seed": 19, "numel": 2048, "k": 32, "all_negative": False, "ties": False})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op topk_1d case={case['name']} numel={case['numel']} k={case['k']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        if case["ties"]:
            values = torch.randint(-20, -1, (case["numel"],), device=device, generator=gen).to(torch.float32)
        elif case["all_negative"]:
            values = -torch.rand(case["numel"], device=device, generator=gen) - 0.1
        else:
            values = torch.randn(case["numel"], device=device, generator=gen)

        sorted_vals, sorted_idx = torch.sort(values, descending=True, stable=True)
        expected_vals = sorted_vals[: case["k"]]
        expected_idx = sorted_idx[: case["k"]]
        actual_vals, actual_idx = wgk.topk_1d(values, case["k"])
        assert_allclose("topk_1d.values", actual_vals, expected_vals, atol=0.0, rtol=0.0)
        assert_allclose("topk_1d.indices", actual_idx, expected_idx)
        maybe_print_benchmark(profile, lambda: torch.topk(values, case["k"]), lambda: wgk.topk_1d(values, case["k"]), device_name, warmup=2, repeat=10)


def test_sort_1d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single", "seed": 3, "numel": 1, "descending": False, "ties": False},
        {"name": "ties_asc", "seed": 7, "numel": 64, "descending": False, "ties": True},
        {"name": "ties_desc", "seed": 13, "numel": 127, "descending": True, "ties": True},
    ]
    if not quick:
        cases.append({"name": "naive_cap_1024", "seed": 23, "numel": 1024, "descending": True, "ties": False})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op sort_1d case={case['name']} numel={case['numel']} desc={case['descending']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        if case["ties"]:
            values = torch.randint(-10, 10, (case["numel"],), device=device, generator=gen).to(torch.float32)
        else:
            values = torch.randn(case["numel"], device=device, generator=gen)

        expected_vals, expected_idx = torch.sort(values, descending=case["descending"], stable=True)
        actual_vals, actual_idx = wgk.sort_1d(values, case["descending"])
        assert_allclose("sort_1d.values", actual_vals, expected_vals, atol=0.0, rtol=0.0)
        assert_allclose("sort_1d.indices", actual_idx, expected_idx)
        maybe_print_benchmark(
            profile,
            lambda: torch.sort(values, descending=case["descending"], stable=True),
            lambda: wgk.sort_1d(values, case["descending"]),
            device_name,
            warmup=2,
            repeat=10,
        )


TEST_FUNCS = {
    "embedding": test_embedding,
    "slice_1d": test_slice_1d,
    "gather_1d": test_gather_1d,
    "scatter_1d": test_scatter_1d,
    "topk_1d": test_topk_1d,
    "sort_1d": test_sort_1d,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing embedding_indexing ({args.op_name}) on {args.device}")
    for op_name in ops:
        TEST_FUNCS[op_name](wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
