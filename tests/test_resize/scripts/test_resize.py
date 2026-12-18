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
    "resize2d_nearest_nchw": "resize2d_nearest_nchw",
    "resize2d_bilinear_nchw": "resize2d_bilinear_nchw",
    "grid_sample_nchw": "grid_sample_nchw",
    "nms_2d": "nms_2d",
}


def torch_nms_2d(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.shape[0] == 0:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
    order = torch.argsort(scores, descending=True, stable=True).tolist()
    boxes_cpu = boxes.detach().cpu()
    kept = []
    suppressed = [False] * len(order)
    for pos_i, idx_i in enumerate(order):
        if suppressed[pos_i]:
            continue
        kept.append(idx_i)
        x1_i, y1_i, x2_i, y2_i = boxes_cpu[idx_i].tolist()
        area_i = max(0.0, x2_i - x1_i) * max(0.0, y2_i - y1_i)
        for pos_j in range(pos_i + 1, len(order)):
            if suppressed[pos_j]:
                continue
            idx_j = order[pos_j]
            x1_j, y1_j, x2_j, y2_j = boxes_cpu[idx_j].tolist()
            xx1 = max(x1_i, x1_j)
            yy1 = max(y1_i, y1_j)
            xx2 = min(x2_i, x2_j)
            yy2 = min(y2_i, y2_j)
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            area_j = max(0.0, x2_j - x1_j) * max(0.0, y2_j - y1_j)
            uni = area_i + area_j - inter
            iou = inter / uni if uni > 0.0 else 0.0
            if iou > iou_threshold:
                suppressed[pos_j] = True
    return torch.tensor(kept, dtype=torch.int64, device=boxes.device)


def test_resize2d(wgk, device_name: str, quick: bool, profile: bool, op_name: str) -> None:
    cases = [
        {"name": "upsample_odd", "seed": 3, "n": 2, "c": 3, "ih": 7, "iw": 5, "oh": 11, "ow": 9},
        {"name": "downsample", "seed": 13, "n": 2, "c": 4, "ih": 16, "iw": 12, "oh": 5, "ow": 7},
    ]
    if not quick:
        cases.append({"name": "vit_feature_map", "seed": 29, "n": 2, "c": 32, "ih": 56, "iw": 56, "oh": 112, "ow": 112})

    device = torch_device(device_name)
    for case in cases:
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["n"], case["c"], case["ih"], case["iw"], device=device, generator=gen)
        if op_name == "resize2d_nearest_nchw":
            print(f"   op resize2d_nearest_nchw case={case['name']} {(case['ih'], case['iw'])}->{(case['oh'], case['ow'])}")
            expected = F.interpolate(x, size=(case["oh"], case["ow"]), mode="nearest")
            actual = wgk.resize2d_nearest_nchw(x, case["oh"], case["ow"])
            assert_allclose("resize2d_nearest_nchw", actual, expected, atol=0.0, rtol=0.0)
            maybe_print_benchmark(
                profile,
                lambda: F.interpolate(x, size=(case["oh"], case["ow"]), mode="nearest"),
                lambda: wgk.resize2d_nearest_nchw(x, case["oh"], case["ow"]),
                device_name,
            )
        else:
            for align_corners in (False, True):
                print(
                    f"   op resize2d_bilinear_nchw case={case['name']} "
                    f"{(case['ih'], case['iw'])}->{(case['oh'], case['ow'])} align={align_corners}"
                )
                expected = F.interpolate(x, size=(case["oh"], case["ow"]), mode="bilinear", align_corners=align_corners)
                actual = wgk.resize2d_bilinear_nchw(x, case["oh"], case["ow"], align_corners)
                assert_allclose("resize2d_bilinear_nchw", actual, expected, atol=1e-5, rtol=1e-5)
                maybe_print_benchmark(
                    profile,
                    lambda ac=align_corners: F.interpolate(x, size=(case["oh"], case["ow"]), mode="bilinear", align_corners=ac),
                    lambda ac=align_corners: wgk.resize2d_bilinear_nchw(x, case["oh"], case["ow"], ac),
                    device_name,
                )


def test_grid_sample(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "small_oob_grid", "seed": 5, "n": 2, "c": 3, "ih": 7, "iw": 9, "oh": 5, "ow": 6},
        {"name": "spatial_warp", "seed": 17, "n": 2, "c": 8, "ih": 18, "iw": 20, "oh": 24, "ow": 16},
    ]
    if not quick:
        cases.append({"name": "feature_warp_hd", "seed": 31, "n": 2, "c": 16, "ih": 64, "iw": 64, "oh": 64, "ow": 64})

    device = torch_device(device_name)
    for case in cases:
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        x = torch.randn(case["n"], case["c"], case["ih"], case["iw"], device=device, generator=gen)
        # Span [-1.25, 1.25] intentionally to test zero-padding out-of-bounds behavior.
        grid = (torch.rand(case["n"], case["oh"], case["ow"], 2, device=device, generator=gen) * 2.5) - 1.25
        for align_corners in (False, True):
            print(f"   op grid_sample_nchw case={case['name']} align={align_corners}")
            expected = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=align_corners)
            actual = wgk.grid_sample_nchw(x, grid, align_corners)
            assert_allclose("grid_sample_nchw", actual, expected, atol=1e-5, rtol=1e-5)
            maybe_print_benchmark(
                profile,
                lambda ac=align_corners: F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=ac),
                lambda ac=align_corners: wgk.grid_sample_nchw(x, grid, ac),
                device_name,
            )


def test_nms_2d(wgk, device_name: str, quick: bool, profile: bool) -> None:
    cases = [
        {"name": "single_box", "seed": 1, "n": 1, "iou": 0.5},
        {"name": "all_overlapping", "seed": 2, "n": 8, "iou": 0.5},
        {"name": "clustered_with_ties", "seed": 7, "n": 37, "iou": 0.45},
        {"name": "medium_boxes", "seed": 19, "n": 257, "iou": 0.5},
    ]
    if not quick:
        cases.append({"name": "dense_detections", "seed": 37, "n": 1000, "iou": 0.6})

    device = torch_device(device_name)
    for case in cases:
        print(f"   op nms_2d case={case['name']} n={case['n']} iou={case['iou']}")
        gen = torch.Generator(device=device).manual_seed(case["seed"])
        if case["name"] == "all_overlapping":
            boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0]], device=device).repeat(case["n"], 1)
            scores = torch.rand(case["n"], device=device, generator=gen)
        else:
            x1y1 = torch.rand(case["n"], 2, device=device, generator=gen) * 100.0
            wh = torch.rand(case["n"], 2, device=device, generator=gen) * 40.0 + 5.0
            boxes = torch.cat([x1y1, x1y1 + wh], dim=-1)
            scores = torch.rand(case["n"], device=device, generator=gen)
            if case["name"] == "clustered_with_ties":
                scores[3] = scores[0]
                scores[11] = scores[5]

        expected = torch_nms_2d(boxes, scores, case["iou"])
        actual = wgk.nms_2d(boxes, scores, case["iou"])
        assert_allclose("nms_2d", actual, expected, atol=0, rtol=0)
        maybe_print_benchmark(
            profile,
            lambda: torch_nms_2d(boxes, scores, case["iou"]),
            lambda: wgk.nms_2d(boxes, scores, case["iou"]),
            device_name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_arguments(parser, OP_TO_ATTR.keys())
    args = parser.parse_args()

    wgk = load_wgkernel(args.module_dir, args.device)
    ops = resolve_ops(wgk, args.op_name, OP_TO_ATTR)

    print(f"Testing resize ({args.op_name}) on {args.device}")
    for op_name in ops:
        if op_name in ("resize2d_nearest_nchw", "resize2d_bilinear_nchw"):
            test_resize2d(wgk, args.device, args.quick, args.profile, op_name)
        elif op_name == "grid_sample_nchw":
            test_grid_sample(wgk, args.device, args.quick, args.profile)
        elif op_name == "nms_2d":
            test_nms_2d(wgk, args.device, args.quick, args.profile)

    print("\033[92mTest passed!\033[0m\n")
