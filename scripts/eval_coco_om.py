#!/usr/bin/env python3
"""COCO val2017 mAP for DINO OMs on Ascend.

Preprocess matches official DINO / DETR eval:
  keep aspect ratio, short side 800, long side <= 1333,
  pad bottom-right to a static canvas, RGB, /255, ImageNet mean/std.
  mask is 1 on pad, 0 on valid pixels.

Two static OMs are used to reduce pad:
  landscape / square: 832x1344
  portrait:           1344x832

Postprocess is off-graph: sigmoid + topk.
pred_boxes are normalized to the valid (unpadded) region, so they
scale directly by the original image size.
DINO uses a 91-way head, so the predicted class index is the COCO category_id.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
SHORT_SIDE = 800
MAX_SIZE = 1333
LANDSCAPE_HW = (832, 1344)
PORTRAIT_HW = (1344, 832)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DINO OMs on COCO val2017")
    parser.add_argument("--model_landscape", required=True, help="OM for landscape / square images, HxW=832x1344")
    parser.add_argument("--model_portrait", required=True, help="OM for portrait images, HxW=1344x832")
    parser.add_argument("--coco_path", default="/home/data/coco")
    parser.add_argument("--img_dir", default="", help="override image dir")
    parser.add_argument("--ann_file", default="", help="override annotation json")
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--num_select", type=int, default=300)
    parser.add_argument("--score_thresh", type=float, default=0.0)
    parser.add_argument("--max_images", type=int, default=0, help="0 = all")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument(
        "--out_json",
        default="/home/DINO/eval_coco/r50_4scale_fused/detections.json",
    )
    return parser.parse_args()


def resolve_coco_paths(coco_path: str, img_dir: str, ann_file: str) -> Tuple[Path, Path]:
    root = Path(coco_path)
    if not img_dir:
        cand = [root / "images" / "val2017", root / "val2017"]
        img_dir = str(next((p for p in cand if p.is_dir()), cand[0]))
    if not ann_file:
        ann_file = str(root / "annotations" / "instances_val2017.json")
    img_path = Path(img_dir)
    ann_path = Path(ann_file)
    if not img_path.is_dir():
        raise FileNotFoundError(f"image dir not found: {img_path}")
    if not ann_path.is_file():
        raise FileNotFoundError(f"annotation file not found: {ann_path}")
    return img_path, ann_path


def get_size_with_aspect_ratio(h: int, w: int, size: int = SHORT_SIDE, max_size: int = MAX_SIZE) -> Tuple[int, int]:
    """Match DETR / DINO keep-ratio resize. Returns (resized_h, resized_w)."""
    min_original_size = float(min(h, w))
    max_original_size = float(max(h, w))
    if max_original_size / min_original_size * size > max_size:
        size = int(round(max_size * min_original_size / max_original_size))
    if (w <= h and w == size) or (h <= w and h == size):
        return h, w
    if w < h:
        ow = size
        oh = int(size * h / w)
    else:
        oh = size
        ow = int(size * w / h)
    return oh, ow


def canvas_for_image(orig_h: int, orig_w: int) -> Tuple[int, int, str]:
    if orig_w >= orig_h:
        return LANDSCAPE_HW[0], LANDSCAPE_HW[1], "landscape"
    return PORTRAIT_HW[0], PORTRAIT_HW[1], "portrait"


def preprocess(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict]:
    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    resized_h, resized_w = get_size_with_aspect_ratio(orig_h, orig_w)
    canvas_h, canvas_w, orient = canvas_for_image(orig_h, orig_w)
    if resized_h > canvas_h or resized_w > canvas_w:
        raise RuntimeError(
            f"resized {(resized_h, resized_w)} exceeds canvas {(canvas_h, canvas_w)} for {path}"
        )
    img = img.resize((resized_w, resized_h), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    canvas[:resized_h, :resized_w] = x
    mask = np.ones((1, canvas_h, canvas_w), dtype=np.float32)
    mask[:, :resized_h, :resized_w] = 0.0
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    meta = {
        "orig_h": orig_h,
        "orig_w": orig_w,
        "resized_h": resized_h,
        "resized_w": resized_w,
        "canvas_h": canvas_h,
        "canvas_w": canvas_w,
        "orient": orient,
    }
    return tensor, np.ascontiguousarray(mask, dtype=np.float32), meta


def box_cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=-1)


def pick_outputs(outputs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    logits = boxes = None
    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim == 3 and arr.shape[-1] == 91:
            logits = arr
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            boxes = arr
    if logits is None or boxes is None:
        shapes = [tuple(np.asarray(x).shape) for x in outputs]
        raise RuntimeError(f"cannot find pred_logits/pred_boxes in outputs: {shapes}")
    return logits.astype(np.float32), boxes.astype(np.float32)


def postprocess(
    logits: np.ndarray,
    boxes: np.ndarray,
    meta: Dict,
    num_select: int,
    score_thresh: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    prob = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))
    flat = prob.reshape(-1)
    k = min(num_select, flat.size)
    topk_idx = np.argpartition(-flat, k - 1)[:k]
    topk_idx = topk_idx[np.argsort(-flat[topk_idx])]
    scores = flat[topk_idx].astype(np.float32)
    labels = (topk_idx % logits.shape[2]).astype(np.int32)
    qidx = topk_idx // logits.shape[2]
    xyxy = box_cxcywh_to_xyxy(boxes[0][qidx])
    xyxy[:, [0, 2]] *= float(meta["orig_w"])
    xyxy[:, [1, 3]] *= float(meta["orig_h"])
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, meta["orig_w"])
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, meta["orig_h"])
    keep = scores >= score_thresh
    return scores[keep], labels[keep], xyxy[keep]


def coco_eval(ann_file: Path, det_file: Path, img_ids: List[int]) -> Dict:
    coco_gt = COCO(str(ann_file))
    coco_dt = coco_gt.loadRes(str(det_file))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = img_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats
    return {
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "APs": float(stats[3]),
        "APm": float(stats[4]),
        "APl": float(stats[5]),
    }


def main():
    args = parse_args()
    img_dir, ann_file = resolve_coco_paths(args.coco_path, args.img_dir, args.ann_file)
    coco = COCO(str(ann_file))
    img_ids = list(sorted(coco.imgs.keys()))
    if args.max_images > 0:
        img_ids = img_ids[: args.max_images]

    from ais_bench.infer.interface import InferSession

    print(f"model_landscape={args.model_landscape}")
    print(f"model_portrait={args.model_portrait}")
    print(f"images={img_dir}  ann={ann_file}  n={len(img_ids)}")
    sessions = {
        "landscape": InferSession(args.device_id, args.model_landscape),
        "portrait": InferSession(args.device_id, args.model_portrait),
    }

    dummy_land = (
        np.zeros((1, 3, LANDSCAPE_HW[0], LANDSCAPE_HW[1]), dtype=np.float32),
        np.zeros((1, LANDSCAPE_HW[0], LANDSCAPE_HW[1]), dtype=np.float32),
    )
    dummy_port = (
        np.zeros((1, 3, PORTRAIT_HW[0], PORTRAIT_HW[1]), dtype=np.float32),
        np.zeros((1, PORTRAIT_HW[0], PORTRAIT_HW[1]), dtype=np.float32),
    )
    for _ in range(max(args.warmup, 0)):
        sessions["landscape"].infer(list(dummy_land))
        sessions["portrait"].infer(list(dummy_port))

    detections = []
    t0 = time.time()
    infer_ms = []
    orient_counts = {"landscape": 0, "portrait": 0}
    for i, img_id in enumerate(img_ids, 1):
        info = coco.loadImgs(img_id)[0]
        tensor, mask, meta = preprocess(img_dir / info["file_name"])
        orient_counts[meta["orient"]] += 1
        t_inf = time.time()
        outputs = sessions[meta["orient"]].infer([tensor, mask])
        infer_ms.append((time.time() - t_inf) * 1000.0)
        logits, boxes = pick_outputs(outputs)
        scores, labels, xyxy = postprocess(
            logits, boxes, meta, args.num_select, args.score_thresh
        )
        for score, label, box in zip(scores, labels, xyxy):
            x1, y1, x2, y2 = box.tolist()
            detections.append(
                {
                    "image_id": int(img_id),
                    "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                }
            )
        if i % args.log_every == 0 or i == len(img_ids):
            elapsed = time.time() - t0
            print(
                f"[{i}/{len(img_ids)}] dets={len(detections)} "
                f"avg_infer={np.mean(infer_ms):.1f} ms elapsed={elapsed:.1f}s "
                f"land={orient_counts['landscape']} port={orient_counts['portrait']}",
                flush=True,
            )

    # InferSession.finalize() also tears down ACL, so keep both models loaded
    # until the process exits instead of finalizing the first session.

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(detections, f)
    print(f"wrote {len(detections)} detections -> {out_json}")

    summary = {
        "model_landscape": args.model_landscape,
        "model_portrait": args.model_portrait,
        "protocol": "short800_max1333_two_om",
        "landscape_hw": list(LANDSCAPE_HW),
        "portrait_hw": list(PORTRAIT_HW),
        "num_images": len(img_ids),
        "num_dets": len(detections),
        "orient_counts": orient_counts,
        "avg_infer_ms": float(np.mean(infer_ms) if infer_ms else 0.0),
        "elapsed_s": float(time.time() - t0),
    }
    if detections:
        summary.update(coco_eval(ann_file, out_json, img_ids))
    else:
        print("No detections.")
    summary_path = out_json.with_name(out_json.stem + "_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
