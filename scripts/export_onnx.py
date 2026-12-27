#!/usr/bin/env python3
"""Export IDEA-DINO (detection) to a single ONNX graph.

Static deploy canvases follow the official keep-ratio protocol
(short side 800, long side <= 1333) and are padded to a multiple of 64:
  landscape / square: 832x1344
  portrait:           1344x832

Inputs:
  images: [1, 3, H, W]
  mask:   [1, H, W]  # 1 = pad, 0 = valid. Pad is bottom-right.

Outputs (postprocess off-graph):
  pred_logits: [1, num_queries, num_classes]
  pred_boxes:  [1, num_queries, 4]  # normalized cxcywh, relative to the valid region

Example:
  conda activate dino
  cd DINO
  python scripts/export_onnx.py \\
    --config /path/to/your/config \\
    --checkpoint /path/to/your/checkpoint \\
    --output /path/to/your/model.onnx \\
    --height 832 --width 1344 --opset 16 --device cuda
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from util.misc import NestedTensor  # noqa: E402
from util.slconfig import SLConfig, DictAction  # noqa: E402
from main import build_model_main  # noqa: E402


class DINOExportWrapper(nn.Module):
    """images + pad mask -> (logits, boxes). mask: 1 = pad, 0 = valid."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor, mask: torch.Tensor):
        samples = NestedTensor(images, mask > 0.5)
        out = self.model(samples)
        return out["pred_logits"], out["pred_boxes"]


def build_and_load(config: str, checkpoint: str, options: dict | None, device: str):
    args = SLConfig.fromfile(config)
    if options:
        args.merge_from_dict(options)
    args.device = device
    model, _, _ = build_model_main(args)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] missing keys: {len(missing)} (up to 10): {missing[:10]}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)} (up to 10): {unexpected[:10]}")
    model.eval()
    model.aux_loss = False  # skip aux list packing during export
    model.to(device)
    return model, args


def main():
    parser = argparse.ArgumentParser(description="Export DINO detection model to ONNX")
    parser.add_argument("--config", default="config/DINO/DINO_4scale.py")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="path to .pth",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="path to output ONNX",
    )
    parser.add_argument("--height", type=int, default=832, help="fixed H (prefer multiple of 64)")
    parser.add_argument("--width", type=int, default=1344, help="fixed W (prefer multiple of 64)")
    parser.add_argument("--opset", type=int, default=16, help=">=16 required for GridSample")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--options",
        nargs="+",
        action=DictAction,
        help="override config key=value pairs",
    )
    parser.add_argument(
        "--nearest",
        action="store_true",
        help="nearest grid_sample (Ascend trial); sets DINO_GRID_SAMPLE_NEAREST=1",
    )
    args = parser.parse_args()

    if args.height % 64 != 0 or args.width % 64 != 0:
        print(
            f"[warn] H={args.height}, W={args.width} not divisible by 64; "
            "prefer multiples of 64, e.g. 832x1344 / 1344x832."
        )

    if args.nearest:
        os.environ["DINO_GRID_SAMPLE_NEAREST"] = "1"

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Building model from {args.config}")
    options = dict(args.options or {})
    is_swin = "swin" in args.config.lower() or "swin" in os.path.basename(args.checkpoint).lower()
    if is_swin:
        options["use_checkpoint"] = False
    model, _ = build_and_load(args.config, args.checkpoint, options or None, args.device)
    wrapper = DINOExportWrapper(model).eval()

    dummy = torch.randn(1, 3, args.height, args.width, device=args.device)
    dummy_mask = torch.zeros(1, args.height, args.width, device=args.device)
    dummy_mask[:, args.height // 2 :, :] = 1.0
    print(f"Dry-run forward on {tuple(dummy.shape)} mask {tuple(dummy_mask.shape)} ...")
    with torch.no_grad():
        logits, boxes = wrapper(dummy, dummy_mask)
    print(f"  pred_logits {tuple(logits.shape)}, pred_boxes {tuple(boxes.shape)}")

    print(f"Exporting ONNX -> {args.output} (opset={args.opset})")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy, dummy_mask),
            args.output,
            input_names=["images", "mask"],
            output_names=["pred_logits", "pred_boxes"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamic_axes=None,
        )
    print("Done.")
    print(
        "Preprocess: keep-ratio resize (short 800, max 1333), pad bottom-right to HxW,\n"
        "  RGB float /255, ImageNet mean/std, mask 1 on pad.\n"
        "Postprocess (host): sigmoid + topk + cxcywh_to_xyxy + scale to original size."
    )


if __name__ == "__main__":
    main()
