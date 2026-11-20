#!/usr/bin/env python3
"""Train the final ConvNeXt configuration on a local manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torchvision import models

from lidt_detection.training import load_annotation_profile, train_one
from lidt_detection.annotations import estimate_annotation_profile
from lidt_detection.datasets import load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotation-profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--epochs", type=int, default=22)
    args = parser.parse_args()

    rows = load_manifest(args.manifest, verify=True)
    if rows.session_id.str.startswith("external_").any():
        raise ValueError("The independent evaluation set must not be used for fitting")
    rectangles = (load_annotation_profile(args.annotation_profile)
                  if args.annotation_profile else estimate_annotation_profile(rows))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ema = train_one(
        rows,
        rectangles,
        seed=args.seed,
        epochs=args.epochs,
        device=device,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "annotation_profile.json").write_text(json.dumps(rectangles,indent=2)+"\n")
    checkpoint = args.output / "model.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema,
            "model_name": "convnext_base",
            "initialization": "ImageNet-1K",
            "seed": args.seed,
            "epochs": args.epochs,
        },
        checkpoint,
    )
    weights = models.ConvNeXt_Base_Weights.IMAGENET1K_V1
    weight_file = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/",1)[-1]
    (args.output / "training.json").write_text(
        json.dumps({"samples": len(rows), "seed": args.seed, "epochs": args.epochs,
                    "initialization": str(weights), "weights_url": weights.url,
                    "weights_sha256": hashlib.sha256(weight_file.read_bytes()).hexdigest()
                    if weight_file.exists() else None,
                    "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}, indent=2)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

