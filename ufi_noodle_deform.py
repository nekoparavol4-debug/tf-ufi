#!/usr/bin/env python3
"""Anchor-preserving deformation for the flexible food component.

The utensil motion is rigid.  This module only produces a deterministic
source-to-target flow for the selected food pixels; a diffusion model may
repair the resulting seam later, but it cannot choose the motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class FoodDeformation:
    flow: np.ndarray
    source_mask: np.ndarray
    target_mask: np.ndarray
    contact_mask: np.ndarray
    anchor_mask: np.ndarray
    confidence: float


def _nearest_mask_point(mask: np.ndarray, point: tuple[float, float]) -> tuple[int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    distance = (xs - point[0]) ** 2 + (ys - point[1]) ** 2
    index = int(np.argmin(distance))
    return int(xs[index]), int(ys[index])


def _warp_mask(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros_like(mask, dtype=bool)
    tx = np.rint(xs + flow[ys, xs, 0]).astype(np.int32)
    ty = np.rint(ys + flow[ys, xs, 1]).astype(np.int32)
    valid = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
    target = np.zeros_like(mask, dtype=bool)
    target[ty[valid], tx[valid]] = True
    return target


def build_food_deformation(
    food_mask: np.ndarray,
    source_tip: tuple[float, float],
    translation: tuple[float, float],
    contact_radius: int = 28,
    anchor_radius: int = 8,
) -> FoodDeformation:
    """Build a smooth flow with full motion at contact and zero at an anchor.

    The anchor is selected on the food side opposite the requested motion.
    This is deliberately conservative: an empty or weakly connected food
    mask returns zero confidence and should be rejected by the caller.
    """
    source_mask = food_mask.astype(bool)
    height, width = source_mask.shape
    flow = np.zeros((height, width, 2), dtype=np.float32)
    contact_point = _nearest_mask_point(source_mask, source_tip)
    if contact_point is None:
        empty = np.zeros_like(source_mask)
        return FoodDeformation(flow, empty, empty, empty, empty, 0.0)

    delta = np.asarray(translation, dtype=np.float32)
    magnitude = float(np.linalg.norm(delta))
    if magnitude < 1e-6:
        empty = np.zeros_like(source_mask)
        return FoodDeformation(flow, source_mask, source_mask.copy(), empty, empty, 0.0)

    ys, xs = np.where(source_mask)
    cx, cy = contact_point
    distance_contact = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    contact = source_mask.copy()
    contact &= ((np.indices(source_mask.shape)[1] - cx) ** 2 + (np.indices(source_mask.shape)[0] - cy) ** 2) <= contact_radius**2

    # Select an anchor in the direction opposite to the planned lift.
    opposite = -delta / magnitude
    anchor_score = (xs - cx) * opposite[0] + (ys - cy) * opposite[1]
    anchor_x = int(xs[int(np.argmax(anchor_score))])
    anchor_y = int(ys[int(np.argmax(anchor_score))])
    distance_anchor = np.sqrt((xs - anchor_x) ** 2 + (ys - anchor_y) ** 2)
    anchor = source_mask.copy()
    anchor &= ((np.indices(source_mask.shape)[1] - anchor_x) ** 2 + (np.indices(source_mask.shape)[0] - anchor_y) ** 2) <= anchor_radius**2

    weights = distance_anchor / np.maximum(distance_anchor + distance_contact, 1e-6)
    weights = np.clip(weights, 0.0, 1.0).astype(np.float32)
    flow[ys, xs] = weights[:, None] * delta[None, :]
    flow[anchor] = 0.0
    target_mask = _warp_mask(source_mask, flow)
    confidence = float(min(1.0, len(xs) / 500.0) * (1.0 if np.any(contact) and np.any(anchor) else 0.25))
    return FoodDeformation(flow, source_mask, target_mask, contact, anchor, confidence)


def warp_food_layer(
    image: np.ndarray,
    deformation: FoodDeformation,
) -> np.ndarray:
    """Splat the selected food pixels along the deterministic flow."""
    if image.ndim != 3 or image.shape[:2] != deformation.source_mask.shape:
        raise ValueError("image and deformation masks must have compatible shapes")
    result = image.copy()
    source = deformation.source_mask
    if not np.any(source):
        return result

    blurred = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(10)))
    result[source] = blurred[source]
    ys, xs = np.where(source)
    tx = np.rint(xs + deformation.flow[ys, xs, 0]).astype(np.int32)
    ty = np.rint(ys + deformation.flow[ys, xs, 1]).astype(np.int32)
    height, width = source.shape
    valid = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
    result[ty[valid], tx[valid]] = image[ys[valid], xs[valid]]
    return result
