#!/usr/bin/env python3
"""Mask-based compositing primitives for staged, training-free UFI edits."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    size = radius * 2 + 1
    image = Image.fromarray((mask.astype(bool) * 255).astype(np.uint8), mode="L")
    return np.asarray(image.filter(ImageFilter.MaxFilter(size)), dtype=np.uint8) > 0


def union_masks(*masks: np.ndarray) -> np.ndarray:
    if not masks:
        raise ValueError("at least one mask is required")
    result = np.zeros_like(masks[0], dtype=bool)
    for mask in masks:
        if mask.shape != result.shape:
            raise ValueError("all masks must have the same shape")
        result |= mask.astype(bool)
    return result


def composite_region(
    base: np.ndarray,
    edited: np.ndarray,
    mask: np.ndarray,
    feather_px: float = 3.0,
) -> np.ndarray:
    """Keep an edited model result only inside a planned region."""
    if base.shape != edited.shape:
        raise ValueError("base and edited images must have the same shape")
    if mask.shape != base.shape[:2]:
        raise ValueError("mask must match the image height and width")

    mask_image = Image.fromarray((mask.astype(bool) * 255).astype(np.uint8), mode="L")
    if feather_px > 0:
        mask_image = mask_image.filter(ImageFilter.GaussianBlur(float(feather_px)))
    alpha = np.asarray(mask_image, dtype=np.float32)[..., None] / 255.0
    result = base.astype(np.float32) * (1.0 - alpha) + edited.astype(np.float32) * alpha
    return np.clip(result, 0, 255).astype(np.uint8)

