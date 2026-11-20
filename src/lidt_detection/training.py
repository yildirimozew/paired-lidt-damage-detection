"""Compact training utilities matching the paper model configuration."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from .model import ConvNeXtDamageClassifier
from .preprocessing import preprocess_pair


class PairDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, rectangles: list[list[float]] | dict) -> None:
        self.rows = rows.reset_index(drop=True)
        self.rectangles = rectangles

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        image = preprocess_pair(
            row.before_path,
            row.after_path,
            annotation_rectangles=(
                self.rectangles.get(str(row.source_domain), [])
                if isinstance(self.rectangles, dict) else self.rectangles
            ),
        ).tensor
        return image, torch.tensor(int(row.binary_label), dtype=torch.long)


class SessionBalancedSampler(Sampler[list[int]]):
    """Use the experiment's full, class- and session-balanced physical batches."""

    def __init__(self, rows: pd.DataFrame, batch_size: int, seed: int) -> None:
        self.length = len(rows)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        labels = rows.binary_label.to_numpy(int)
        sessions = rows.session_id.to_numpy(str)
        self.groups = {
            label: {
                session: np.flatnonzero((labels == label) & (sessions == session))
                for session in np.unique(sessions[labels == label])
            } for label in (0, 1)
        }
        if not all(self.groups.values()):
            raise ValueError("Balanced training requires both classes")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.length / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 10_007)
        for index in range(len(self)):
            no_count = self.batch_size // 2 + int(self.batch_size % 2 and index % 2 == 0)
            batch = []
            for label, count in ((0, no_count), (1, self.batch_size - no_count)):
                mapping = self.groups[label]
                names = np.asarray(list(mapping))
                chosen = rng.choice(names, count, replace=True)
                batch.extend(int(rng.choice(mapping[str(session)])) for session in chosen)
            rng.shuffle(batch)
            yield batch


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.steps = 0
        self.state = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        decay = min(self.decay, 1.0 - 1.0 / (self.steps + 1))
        for name, value in model.named_parameters():
            self.state[name].mul_(decay).add_(value.detach(), alpha=1 - decay)
        for name, value in model.named_buffers():
            self.state[name].copy_(value)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(
    rows: pd.DataFrame,
    rectangles: list[list[float]] | dict,
    *,
    seed: int,
    epochs: int = 22,
    batch_size: int = 8,
    effective_batch_size: int = 32,
    device: torch.device,
    pretrained: bool = True,
    learning_rate: float | None = None,
) -> tuple[ConvNeXtDamageClassifier, dict[str, torch.Tensor]]:
    if epochs < 1 or batch_size < 1 or effective_batch_size % batch_size:
        raise ValueError("Epochs must be positive and effective batch divisible by physical batch")
    seed_everything(seed)
    dataset = PairDataset(rows, rectangles)
    sampler = SessionBalancedSampler(rows, batch_size=batch_size, seed=seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0,
                        pin_memory=device.type == "cuda")
    model = ConvNeXtDamageClassifier(pretrained=pretrained).to(device)
    base_lr = learning_rate if learning_rate is not None else (9.6e-5 if pretrained else 1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1.2e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    accumulation = effective_batch_size // batch_size
    ema = EMA(model)

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for parameter in model.backbone.parameters():
            parameter.requires_grad = not pretrained or epoch >= 3
        multiplier = 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))
        for group in optimizer.param_groups:
            group["lr"] = base_lr * multiplier
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), labels) / accumulation
            scaler.scale(loss).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
    return model, ema.state


def make_folds(rows: pd.DataFrame, seed: int = 20260722) -> np.ndarray:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.full(len(rows), -1, dtype=int)
    for fold, (_, test) in enumerate(
        splitter.split(rows, rows.binary_label, groups=rows.session_id)
    ):
        folds[test] = fold
    if (folds < 0).any():
        raise RuntimeError("Fold assignment is incomplete")
    return folds


def load_annotation_profile(path: str | Path | None) -> list[list[float]]:
    if path is None:
        return []
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [list(map(float, rectangle)) for rectangle in payload.get("rectangles", [])]

