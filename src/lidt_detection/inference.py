"""Python inference interface for the locked paper model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .model import load_checkpoint
from .preprocessing import preprocess_pair


@dataclass(frozen=True)
class Prediction:
    status: str
    decision: str
    damage_probability: float
    threshold: float
    temperature: float
    adaptive_scale: float
    original_height: int
    original_width: int
    resize_scale: float
    padded: bool
    model_version: str
    advisory_only: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


class DamagePredictor:
    def __init__(
        self,
        checkpoint: str | Path,
        config: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if config is None:
            config = Path(__file__).resolve().parents[2] / "configs" / "final_model.json"
        self.config = json.loads(Path(config).read_text(encoding="utf-8"))
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = load_checkpoint(checkpoint, self.device)

    @torch.inference_mode()
    def predict_pair(
        self,
        before: str | Path,
        after: str | Path,
        *,
        annotation_rectangles: list[list[float]] | None = None,
    ) -> Prediction:
        processed = preprocess_pair(
            before,
            after,
            annotation_rectangles=annotation_rectangles,
            adaptive_percentile=float(self.config["adaptive_percentile"]),
            adaptive_floor=float(self.config["adaptive_scale_floor"]),
        )
        logits = self.model(processed.tensor.unsqueeze(0).to(self.device))[0]
        temperature = float(self.config["temperature"])
        probability = float(torch.softmax(logits / temperature, dim=0)[1].cpu())
        threshold = float(self.config["decision_threshold"])
        return Prediction(
            status="ok",
            decision="damage" if probability >= threshold else "no_damage",
            damage_probability=probability,
            threshold=threshold,
            temperature=temperature,
            adaptive_scale=processed.adaptive_scale,
            original_height=processed.original_height,
            original_width=processed.original_width,
            resize_scale=processed.resize_scale,
            padded=processed.padded,
            model_version=str(self.config["model_version"]),
        )

