#!/usr/bin/env python3
"""Mask-based verifier for training-free utensil-food interaction editing.

The verifier is deliberately model-agnostic. It can be used as a hard gate and
best-of-N ranker after any frozen diffusion backend has produced an image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ufi_plan import InteractionPlan, VerificationThresholds


def load_mask(path: str, threshold: int = 32) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return arr >= threshold


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = radius * 2 + 1
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    return np.asarray(image.filter(ImageFilter.MaxFilter(size)), dtype=np.uint8) > 0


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


def minimum_distance_px(source_mask: np.ndarray, target_mask: np.ndarray) -> Optional[float]:
    """Return the exact foreground-to-foreground distance without SciPy."""
    source_points = np.argwhere(source_mask)
    target_points = np.argwhere(target_mask)
    if len(source_points) == 0 or len(target_points) == 0:
        return None

    # Chunk the pairwise calculation so large masks do not create one huge array.
    best = np.inf
    target_points = target_points.astype(np.float32)
    for chunk in np.array_split(source_points.astype(np.float32), max(1, len(source_points) // 2048)):
        distances = chunk[:, None, :] - target_points[None, :, :]
        best = min(best, float(np.sqrt((distances * distances).sum(axis=2)).min()))
    return best


def _mask_metrics(
    contact: np.ndarray,
    food: np.ndarray,
    endpoint_a: Optional[np.ndarray],
    endpoint_b: Optional[np.ndarray],
    radius: int,
) -> Dict[str, object]:
    contact_neighborhood = dilate(contact, radius)
    intersection = contact_neighborhood & food
    result: Dict[str, object] = {
        "contact_overlap": safe_ratio(np.count_nonzero(intersection), np.count_nonzero(contact_neighborhood)),
        "food_reached_ratio": safe_ratio(np.count_nonzero(intersection), np.count_nonzero(food)),
        "contact_bbox": bbox(contact),
        "food_bbox": bbox(food),
    }

    endpoints = [mask for mask in (endpoint_a, endpoint_b) if mask is not None]
    if endpoints:
        distances = [minimum_distance_px(mask, food) for mask in endpoints]
        valid_distances = [value for value in distances if value is not None]
        result["endpoint_distances_px"] = distances
        result["endpoint_distance_px"] = max(valid_distances) if valid_distances else None
        result["endpoint_count"] = len(endpoints)
        result["endpoint_food_overlap"] = [
            safe_ratio(np.count_nonzero(dilate(mask, radius) & food), np.count_nonzero(dilate(mask, radius)))
            for mask in endpoints
        ]
    if endpoint_a is not None and endpoint_b is not None:
        result["endpoint_pair_distance_px"] = minimum_distance_px(endpoint_a, endpoint_b)
    return result


def verify_interaction_plan(
    source: np.ndarray,
    result: np.ndarray,
    masks: Dict[str, np.ndarray],
    thresholds: VerificationThresholds,
) -> dict:
    """Verify one generated result against an explicit interaction plan.

    This checks visual consistency with a plan; it does not claim 3-D physical
    truth. A future VLM/detector can add semantic evidence to the same report.
    """
    if source.shape != result.shape:
        raise ValueError("source and result must have the same dimensions")
    expected_shape = source.shape[:2]
    if any(mask.shape != expected_shape for mask in masks.values()):
        raise ValueError("all masks must have the same HxW shape as the images")

    required = ("contact", "food", "effect", "edit")
    missing = [name for name in required if name not in masks]
    if missing:
        raise ValueError(f"missing required masks: {', '.join(missing)}")

    contact = masks["contact"]
    food = masks["food"]
    effect = masks["effect"]
    edit_region = masks["edit"]
    utensil = masks.get("utensil")
    endpoint_a = masks.get("endpoint_a")
    endpoint_b = masks.get("endpoint_b")

    failures: list[str] = []
    if not np.any(contact):
        failures.append("contact_mask_empty")
    if not np.any(food):
        failures.append("food_mask_empty")
    if not np.any(effect):
        failures.append("effect_mask_empty")
    if not np.any(edit_region):
        failures.append("edit_mask_empty")

    metrics = _mask_metrics(contact, food, endpoint_a, endpoint_b, thresholds.contact_radius)
    contact_overlap = float(metrics["contact_overlap"])
    effect_change = normalized_change(source, result, effect)
    utensil_change = normalized_change(source, result, utensil) if utensil is not None else None
    background_change = normalized_change(source, result, ~edit_region)
    edit_change = normalized_change(source, result, edit_region)
    metrics.update(
        {
            "effect_change": round(effect_change, 4),
            "edit_change": round(edit_change, 4),
            "background_change": round(background_change, 4),
            "effect_bbox": bbox(effect),
            "edit_bbox": bbox(edit_region),
        }
    )

    if contact_overlap < thresholds.contact_overlap_min:
        failures.append("contact_not_overlapping_food")
    if effect_change < thresholds.effect_change_min:
        failures.append("food_effect_not_visible")
    if utensil_change is not None and utensil_change < thresholds.utensil_change_min:
        failures.append("utensil_action_not_visible")
    if background_change > thresholds.background_change_max:
        failures.append("background_drift")

    endpoint_distance = metrics.get("endpoint_distance_px")
    normalized_endpoint_limit = thresholds.endpoint_distance_max * float(np.hypot(*expected_shape))
    if endpoint_distance is not None:
        metrics["endpoint_distance_normalized"] = round(float(endpoint_distance) / max(float(np.hypot(*expected_shape)), 1.0), 4)
        if float(endpoint_distance) > normalized_endpoint_limit:
            failures.append("endpoint_not_reaching_food")

    contact_score = min(contact_overlap / max(thresholds.contact_overlap_min, 1e-8), 1.0)
    effect_score = min(effect_change / max(thresholds.effect_change_min, 1e-8), 1.0)
    background_score = max(0.0, 1.0 - background_change / max(thresholds.background_change_max, 1e-8))
    score = 0.40 * contact_score + 0.30 * effect_score + 0.20 * background_score
    if utensil_change is not None:
        utensil_score = min(utensil_change / max(thresholds.utensil_change_min, 1e-8), 1.0)
        score = 0.30 * contact_score + 0.25 * effect_score + 0.20 * background_score + 0.25 * utensil_score
        metrics["utensil_score"] = round(float(utensil_score), 4)
    if endpoint_distance is not None:
        endpoint_score = max(0.0, 1.0 - float(endpoint_distance) / max(normalized_endpoint_limit, 1e-8))
        score = 0.30 * contact_score + 0.25 * effect_score + 0.20 * background_score + 0.25 * endpoint_score
        metrics["endpoint_score"] = round(float(endpoint_score), 4)

    metrics["score_components"] = {
        "contact": round(float(contact_score), 4),
        "effect": round(float(effect_score), 4),
        "background": round(float(background_score), 4),
    }
    if utensil_change is not None:
        metrics["utensil_change"] = round(utensil_change, 4)
        metrics["score_components"]["utensil"] = round(float(utensil_score), 4)
    return {
        "success": not failures,
        "failure_type": failures[0] if failures else None,
        "failures": failures,
        "score": round(float(score), 4),
        "metrics": metrics,
    }


def make_overlay(
    result_path: str,
    masks: Dict[str, np.ndarray],
    output_path: str,
) -> None:
    """Draw contact=red, food=green, effect=blue and endpoints=yellow."""
    image = Image.open(result_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    px = np.asarray(overlay).copy()
    colors = {
        "contact": (255, 40, 40, 135),
        "food": (40, 220, 70, 105),
        "effect": (40, 100, 255, 100),
        "endpoint_a": (255, 220, 20, 165),
        "endpoint_b": (255, 130, 20, 165),
    }
    for name, color in colors.items():
        if name in masks:
            px[masks[name]] = color
    Image.alpha_composite(image, Image.fromarray(px, mode="RGBA")).convert("RGB").save(output_path)


def _plan_from_args(args: argparse.Namespace) -> InteractionPlan:
    if args.plan:
        plan = InteractionPlan.from_json(args.plan)
        plan.validate_files()
        return plan

    required_args = (args.source, args.result, args.contact_mask, args.food_mask, args.effect_mask, args.edit_mask)
    if any(value is None for value in required_args):
        raise SystemExit("either --plan or all legacy source/result/mask arguments are required")
    return InteractionPlan(
        source=args.source,
        result=args.result,
        masks={
            "contact": args.contact_mask,
            "food": args.food_mask,
            "effect": args.effect_mask,
            "edit": args.edit_mask,
            **({"utensil": args.utensil_mask} if args.utensil_mask else {}),
            **({"endpoint_a": args.endpoint_a} if args.endpoint_a else {}),
            **({"endpoint_b": args.endpoint_b} if args.endpoint_b else {}),
        },
        thresholds=VerificationThresholds(
            contact_overlap_min=args.min_contact_overlap,
            effect_change_min=args.min_effect_change,
            utensil_change_min=args.min_utensil_change,
            background_change_max=args.max_background_change,
            endpoint_distance_max=args.max_endpoint_distance,
            contact_radius=args.contact_radius,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify one training-free utensil-food edit.")
    parser.add_argument("--plan", help="JSON InteractionPlan; paths are relative to the plan")
    parser.add_argument("--source")
    parser.add_argument("--result")
    parser.add_argument("--contact-mask")
    parser.add_argument("--food-mask")
    parser.add_argument("--effect-mask")
    parser.add_argument("--edit-mask")
    parser.add_argument("--utensil-mask")
    parser.add_argument("--endpoint-a")
    parser.add_argument("--endpoint-b")
    parser.add_argument("--min-contact-overlap", type=float, default=0.08)
    parser.add_argument("--min-effect-change", type=float, default=0.015)
    parser.add_argument("--min-utensil-change", type=float, default=0.01)
    parser.add_argument("--max-background-change", type=float, default=0.035)
    parser.add_argument("--max-endpoint-distance", type=float, default=0.12)
    parser.add_argument("--contact-radius", type=int, default=8)
    parser.add_argument("--json-out")
    parser.add_argument("--overlay-out")
    args = parser.parse_args()

    plan = _plan_from_args(args)
    source = load_rgb(plan.source)
    result = load_rgb(plan.result)
    masks = {name: load_mask(path) for name, path in plan.masks.items()}
    report = verify_interaction_plan(source, result, masks, plan.thresholds)
    report["plan"] = {
        "utensil": plan.utensil,
        "action": plan.action,
        "food": plan.food,
        "source": plan.source,
        "result": plan.result,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.overlay_out:
        make_overlay(plan.result, masks, args.overlay_out)


if __name__ == "__main__":
    main()
