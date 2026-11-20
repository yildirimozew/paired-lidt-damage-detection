"""Locked preprocessing for paired Mono8 surface images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

IMAGE_SIZE = 224
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


@dataclass(frozen=True)
class PreprocessingResult:
    tensor: torch.Tensor
    adaptive_scale: float
    original_height: int
    original_width: int
    resize_scale: float
    padded: bool
    annotation_pixels: int


def load_mono8(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def annotation_mask(
    shape: tuple[int, int], rectangles: Iterable[Iterable[float]] | None
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if not rectangles:
        return mask
    height, width = shape
    for rectangle in rectangles:
        x0, y0, x1, y1 = map(float, rectangle)
        left = max(0, min(width, int(np.floor(x0 * width))))
        right = max(0, min(width, int(np.ceil(x1 * width))))
        top = max(0, min(height, int(np.floor(y0 * height))))
        bottom = max(0, min(height, int(np.ceil(y1 * height))))
        mask[top:bottom, left:right] = True
    return mask


def fill_from_nearest_valid(image: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    if not invalid.any():
        return image.astype(np.float32, copy=True)
    if invalid.all():
        raise ValueError("Annotation mask covers the complete image")
    nearest = ndimage.distance_transform_edt(
        invalid, return_distances=False, return_indices=True
    )
    filled = image.astype(np.float32, copy=True)
    filled[invalid] = image[tuple(axis[invalid] for axis in nearest)]
    return filled


def _fit_canvas(image: np.ndarray, invalid: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape
    scale = min(1.0, IMAGE_SIZE / height, IMAGE_SIZE / width)
    if scale < 1.0:
        target = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = np.asarray(
            Image.fromarray(image, mode="F").resize(target, Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        invalid = np.asarray(
            Image.fromarray(invalid.astype(np.uint8) * 255).resize(
                target, Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        ) > 0
    out = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    protected = np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    top = (IMAGE_SIZE - image.shape[0]) // 2
    left = (IMAGE_SIZE - image.shape[1]) // 2
    out[top : top + image.shape[0], left : left + image.shape[1]] = image
    protected[top : top + image.shape[0], left : left + image.shape[1]] = invalid
    return out, protected, float(scale)


def preprocess_pair(
    before: str | Path | np.ndarray,
    after: str | Path | np.ndarray,
    *,
    annotation_rectangles: Iterable[Iterable[float]] | None = None,
    adaptive_percentile: float = 99.0,
    adaptive_floor: float = 16.0,
) -> PreprocessingResult:
    before_array = load_mono8(before) if isinstance(before, (str, Path)) else np.asarray(before)
    after_array = load_mono8(after) if isinstance(after, (str, Path)) else np.asarray(after)
    before_array = before_array.astype(np.float32)
    after_array = after_array.astype(np.float32)
    if before_array.ndim != 2 or after_array.ndim != 2:
        raise ValueError("Before and After must be two-dimensional grayscale images")
    if before_array.shape != after_array.shape:
        raise ValueError(f"Pair dimensions differ: {before_array.shape} and {after_array.shape}")
    if not np.isfinite(before_array).all() or not np.isfinite(after_array).all():
        raise ValueError("Input contains non-finite values")

    invalid = annotation_mask(before_array.shape, annotation_rectangles)
    before_filled = fill_from_nearest_valid(before_array, invalid)
    after_filled = fill_from_nearest_valid(after_array, invalid)
    before_canvas, protected_before, scale = _fit_canvas(before_filled, invalid)
    after_canvas, protected_after, _ = _fit_canvas(after_filled, invalid)
    protected = protected_before | protected_after
    difference = after_canvas - before_canvas
    valid_values = np.abs(difference[~protected])
    if valid_values.size == 0:
        raise ValueError("No valid image pixels remain after preprocessing")
    contrast = max(float(np.percentile(valid_values, adaptive_percentile)), adaptive_floor)
    signed = np.clip(difference / contrast, -1.0, 1.0)
    channels = np.stack(
        [np.clip(signed, 0.0, 1.0), np.clip(-signed, 0.0, 1.0), np.abs(signed)]
    ).astype(np.float32)
    if not np.allclose(channels[2], channels[0] + channels[1], atol=1e-6):
        raise AssertionError("Positive, negative, and absolute channel identity failed")
    normalized = (channels - IMAGENET_MEAN) / IMAGENET_STD
    height, width = before_array.shape
    return PreprocessingResult(
        tensor=torch.from_numpy(normalized.copy()),
        adaptive_scale=contrast,
        original_height=int(height),
        original_width=int(width),
        resize_scale=scale,
        padded=height != IMAGE_SIZE or width != IMAGE_SIZE,
        annotation_pixels=int(invalid.sum()),
    )

