"""Measure full pair-prediction latency for the released model on CPU."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from lidt_detection.inference import DamagePredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pairs = [
        (args.root / "examples" / name / "before.png", args.root / "examples" / name / "after.png")
        for name in ("clear_damage_01", "discoloration_01", "no_damage_01")
    ]
    for before, after in pairs:
        if not before.is_file() or not after.is_file():
            raise FileNotFoundError(f"Missing public example pair: {before}, {after}")

    torch.set_num_interop_threads(1)
    report: dict[str, object] = {
        "model": "ConvNeXt-Base paper-inclusive-v1",
        "device": "cpu",
        "cpu_threads": {},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "iterations_per_thread_setting": args.iterations,
        "warmup_per_thread_setting": args.warmup,
        "timing_scope": "complete predict_pair call, including image loading, preprocessing, and model inference",
        "examples": [str(before.relative_to(args.root)) for before, _ in pairs],
    }

    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        load_started = time.perf_counter()
        predictor = DamagePredictor(args.checkpoint, device="cpu")
        load_seconds = time.perf_counter() - load_started

        for index in range(args.warmup):
            before, after = pairs[index % len(pairs)]
            predictor.predict_pair(before, after)

        measurements_ms: list[float] = []
        decisions: dict[str, int] = {}
        for index in range(args.iterations):
            before, after = pairs[index % len(pairs)]
            started = time.perf_counter()
            prediction = predictor.predict_pair(before, after)
            measurements_ms.append((time.perf_counter() - started) * 1000.0)
            decisions[prediction.decision] = decisions.get(prediction.decision, 0) + 1

        ordered = sorted(measurements_ms)
        report["cpu_threads"][str(threads)] = {
            "checkpoint_load_seconds": load_seconds,
            "mean_ms": statistics.mean(measurements_ms),
            "median_ms": statistics.median(measurements_ms),
            "p90_ms": ordered[min(len(ordered) - 1, int(0.90 * len(ordered)))],
            "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "std_ms": statistics.stdev(measurements_ms) if len(measurements_ms) > 1 else 0.0,
            "pairs_per_second_from_mean": 1000.0 / statistics.mean(measurements_ms),
            "decisions": decisions,
        }
        del predictor

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
