#!/usr/bin/env python3
"""Mask-based verifier for training-free utensil--food editing.

This first version deliberately accepts explicit masks.  It is useful for
testing the verification logic before adding GroundingDINO/SAM inference.
Supported primitive: chopstick-style contact with a food target region.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_mask(path: str, threshold: int = 32) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return arr >= threshold


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    # Pillow's MaxFilter is sufficient and avoids requiring scipy/skimage.
    size = radius * 2 + 1
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    return np.asarray(img.filter(ImageFilterMax(size)), dtype=np.uint8) > 0


class ImageFilterMax:
    """Small adapter kept local so the module has no scipy dependency."""

    def __new__(cls, size: int):
        from PIL import ImageFilter
        return ImageFilter.MaxFilter(size)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def normalized_change(source: np.ndarray, result: np.ndarray, mask: np.ndarray) -> float:
    """Mean RGB change in [0, 1], normalized by the full RGB range."""
    if not np.any(mask):
        return 0.0
    delta = np.abs(result - source).mean(axis=2)
    return float(delta[mask].mean() / 255.0)


def make_overlay(
    result_path: str,
    contact: np.ndarray,
    food: np.ndarray,
    effect: np.ndarray,
    output_path: str,
) -> None:
    """Draw contact=red, food=green, effect=blue for quick visual QA."""
    image = Image.open(result_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    px = np.asarray(overlay).copy()
    px[contact] = (255, 40, 40, 135)
    px[food] = (40, 220, 70, 105)
    px[effect] = (40, 100, 255, 100)
    Image.fromarray(px, mode="RGBA").save(output_path)
    Image.alpha_composite(image, Image.fromarray(px, mode="RGBA")).convert("RGB").save(
        output_path
    )


def verify_chopstick_masks(
    source: np.ndarray,
    result: np.ndarray,
    contact: np.ndarray,
    food: np.ndarray,
    effect: np.ndarray,
    edit_region: np.ndarray,
    contact_radius: int = 8,
    min_contact_overlap: float = 0.08,
    min_effect_change: float = 0.015,
    max_background_change: float = 0.035,
) -> dict:
    """Verify a planned contact/effect mask against source/result images.

    This does not claim 3-D physical truth. It checks visual consistency with
    the supplied interaction plan and returns failure categories for repair.
    """
    if source.shape != result.shape:
        raise ValueError("source and result must have the same dimensions")
    if not (contact.shape == food.shape == effect.shape == edit_region.shape == source.shape[:2]):
        raise ValueError("all masks must have the same HxW shape as the images")

    contact_neighborhood = dilate(contact, contact_radius)
    contact_overlap = safe_ratio(
        np.count_nonzero(contact_neighborhood & food),
        np.count_nonzero(contact_neighborhood),
    )
    effect_change = normalized_change(source, result, effect)
    background_change = normalized_change(source, result, ~edit_region)
    edit_change = normalized_change(source, result, edit_region)

    failures: list[str] = []
    if contact_overlap < min_contact_overlap:
        failures.append("contact_not_overlapping_food")
    if effect_change < min_effect_change:
        failures.append("food_effect_not_visible")
    if background_change > max_background_change:
        failures.append("background_drift")

    score_contact = min(contact_overlap / max(min_contact_overlap, 1e-8), 1.0)
    score_effect = min(effect_change / max(min_effect_change, 1e-8), 1.0)
    score_background = max(0.0, 1.0 - background_change / max(max_background_change, 1e-8))
    score = 0.45 * score_contact + 0.35 * score_effect + 0.20 * score_background

    return {
        "success": not failures,
        "failure_type": failures[0] if failures else None,
        "failures": failures,
        "score": round(float(score), 4),
        "metrics": {
            "contact_overlap": round(float(contact_overlap), 4),
            "effect_change": round(float(effect_change), 4),
            "edit_change": round(float(edit_change), 4),
            "background_change": round(float(background_change), 4),
            "contact_bbox": bbox(contact),
            "food_bbox": bbox(food),
            "effect_bbox": bbox(effect),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--contact-mask", required=True)
    parser.add_argument("--food-mask", required=True)
    parser.add_argument("--effect-mask", required=True)
    parser.add_argument("--edit-mask", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--overlay-out")
    args = parser.parse_args()

    source = load_rgb(args.source)
    result = load_rgb(args.result)
    contact = load_mask(args.contact_mask)
    food = load_mask(args.food_mask)
    effect = load_mask(args.effect_mask)
    edit = load_mask(args.edit_mask)

    report = verify_chopstick_masks(source, result, contact, food, effect, edit)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.overlay_out:
        make_overlay(args.result, contact, food, effect, args.overlay_out)


if __name__ == "__main__":
    main()
