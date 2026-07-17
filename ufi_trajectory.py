#!/usr/bin/env python3
"""Geometry-first motion planning for training-free utensil-food edits.

The MVP assumes a visible utensil mask, no visible hand, and a 2-D translation.
Diffusion is used later for source-hole and contact repair; it does not decide
the rigid motion itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageFilter

from ufi_compositing import dilate_mask, union_masks
from ufi_noodle_deform import FoodDeformation, warp_food_layer


Point = Tuple[float, float]


@dataclass(frozen=True)
class MotionPlan:
    source_tip: Point
    target_tip: Point
    translation: Point
    source_object_mask: np.ndarray
    target_object_mask: np.ndarray
    source_hole_mask: np.ndarray
    trajectory_mask: np.ndarray
    carried_food_mask: np.ndarray
    carried_food_target_mask: np.ndarray
    hanging_corridor_mask: np.ndarray
    repair_mask: np.ndarray
    preserve_mask: np.ndarray
    confidence: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "source_tip": list(self.source_tip),
            "target_tip": list(self.target_tip),
            "translation": list(self.translation),
            "source_bbox": _bbox(self.source_object_mask),
            "target_bbox": _bbox(self.target_object_mask),
            "trajectory_bbox": _bbox(self.trajectory_mask),
            "carried_food_bbox": _bbox(self.carried_food_mask),
            "hanging_corridor_bbox": _bbox(self.hanging_corridor_mask),
            "repair_bbox": _bbox(self.repair_mask),
            "confidence": self.confidence,
        }


def _bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _axis_endpoints(mask: np.ndarray, tip_side: str = "min_x") -> Tuple[Point, Point]:
    points = np.argwhere(mask.astype(bool))
    if len(points) < 2:
        raise ValueError("utensil mask must contain at least two foreground pixels")
    xy = points[:, ::-1].astype(np.float32)
    centered = xy - xy.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    projection = centered @ axis
    low = xy[np.argmin(projection)]
    high = xy[np.argmax(projection)]
    if tip_side == "max_x" and low[0] < high[0]:
        low, high = high, low
    elif tip_side == "min_x" and low[0] > high[0]:
        low, high = high, low
    return (float(low[0]), float(low[1])), (float(high[0]), float(high[1]))


def shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate a mask without wraparound."""
    height, width = mask.shape
    output = np.zeros_like(mask, dtype=bool)
    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx) if dx >= 0 else width
    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy) if dy >= 0 else height
    if src_x0 >= src_x1 or src_y0 >= src_y1:
        return output
    dst_x0, dst_y0 = src_x0 + dx, src_y0 + dy
    dst_x1, dst_y1 = src_x1 + dx, src_y1 + dy
    output[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return output


def _shift_image_layer(image: np.ndarray, mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = mask.shape
    output = image.copy()
    target = shift_mask(mask, dx, dy)
    fill = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(12)))
    output[mask] = fill[mask]
    ys, xs = np.where(mask)
    valid = (xs + dx >= 0) & (xs + dx < width) & (ys + dy >= 0) & (ys + dy < height)
    output[ys[valid] + dy, xs[valid] + dx] = image[ys[valid], xs[valid]]
    return output


def _paste_resized_patch(
    output: np.ndarray,
    source_image: np.ndarray,
    source_mask: np.ndarray,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Stretch a selected food patch into a target corridor as a deterministic prior."""
    source_box = _bbox(source_mask)
    target_box = _bbox(target_mask)
    if source_box is None or target_box is None:
        return output
    sx0, sy0, sx1, sy1 = source_box
    tx0, ty0, tx1, ty1 = target_box
    if sx1 <= sx0 or sy1 <= sy0 or tx1 <= tx0 or ty1 <= ty0:
        return output

    patch = Image.fromarray(source_image[sy0:sy1, sx0:sx1])
    alpha = Image.fromarray(source_mask[sy0:sy1, sx0:sx1].astype(np.uint8) * 255)
    size = (tx1 - tx0, ty1 - ty0)
    patch = patch.resize(size, Image.Resampling.BICUBIC)
    alpha = alpha.resize(size, Image.Resampling.BICUBIC)
    patch_array = np.asarray(patch)
    alpha_array = np.asarray(alpha, dtype=np.float32) / 255.0
    target = output[ty0:ty1, tx0:tx1].astype(np.float32)
    weight = alpha_array[..., None]
    output[ty0:ty1, tx0:tx1] = np.clip(
        target * (1.0 - weight) + patch_array * weight,
        0,
        255,
    ).astype(np.uint8)
    return output


def apply_motion_layers(
    image: np.ndarray,
    source_object_mask: np.ndarray,
    carried_food_mask: np.ndarray,
    translation: Point,
    hanging_food_target_mask: np.ndarray | None = None,
    food_deformation: FoodDeformation | None = None,
) -> np.ndarray:
    """Move food with an anchor flow, then place the utensil on top."""
    dx, dy = int(round(translation[0])), int(round(translation[1]))
    if food_deformation is not None:
        result = warp_food_layer(image, food_deformation)
    else:
        result = _shift_image_layer(image, carried_food_mask, dx, dy)
    if hanging_food_target_mask is not None and food_deformation is None:
        result = _paste_resized_patch(
            result,
            image,
            carried_food_mask,
            hanging_food_target_mask,
        )
    return _shift_image_layer(result, source_object_mask, dx, dy)


def _swept_mask(mask: np.ndarray, dx: int, dy: int, samples: int = 16) -> np.ndarray:
    shifts = []
    for index in range(samples + 1):
        ratio = index / max(samples, 1)
        shifts.append(shift_mask(mask, int(round(dx * ratio)), int(round(dy * ratio))))
    return union_masks(*shifts)


def _corridor_mask(start: Point, end: Point, shape: Tuple[int, int], width: int) -> np.ndarray:
    """Create a soft-edged planning corridor between the lifted tip and food anchor."""
    height, image_width = shape
    canvas = Image.new("L", (image_width, height), 0)
    from PIL import ImageDraw

    draw = ImageDraw.Draw(canvas)
    draw.line(
        [(int(round(start[0])), int(round(start[1]))), (int(round(end[0])), int(round(end[1])))],
        fill=255,
        width=max(1, int(width)),
    )
    return np.asarray(canvas, dtype=np.uint8) > 0


def select_carried_food(food_mask: np.ndarray, source_tip: Point, radius: int = 28) -> np.ndarray:
    ys, xs = np.indices(food_mask.shape)
    distance_sq = (xs - source_tip[0]) ** 2 + (ys - source_tip[1]) ** 2
    return food_mask.astype(bool) & (distance_sq <= radius * radius)


def plan_translation(
    utensil_mask: np.ndarray,
    food_mask: np.ndarray,
    translation: Point = (0.0, -60.0),
    tip_side: str = "min_x",
    carried_radius: int = 28,
    trajectory_radius: int = 8,
    repair_radius: int = 14,
    hanging_width: int = 24,
) -> MotionPlan:
    source_tip, _ = _axis_endpoints(utensil_mask, tip_side=tip_side)
    target_tip = (source_tip[0] + translation[0], source_tip[1] + translation[1])
    dx, dy = int(round(translation[0])), int(round(translation[1]))
    target_object = shift_mask(utensil_mask, dx, dy)
    carried = select_carried_food(food_mask, source_tip, radius=carried_radius)
    carried_target = shift_mask(carried, dx, dy)
    if np.any(carried):
        carried_points = np.argwhere(carried)
        anchor_y, anchor_x = carried_points.mean(axis=0)
        food_anchor = (float(anchor_x), float(anchor_y))
    else:
        food_anchor = source_tip
    hanging_corridor = _corridor_mask(
        target_tip,
        food_anchor,
        food_mask.shape,
        hanging_width,
    )
    source_hole = utensil_mask.astype(bool) | carried
    trajectory = dilate_mask(_swept_mask(utensil_mask, dx, dy), trajectory_radius)
    repair = dilate_mask(
        union_masks(source_hole, carried_target, hanging_corridor),
        repair_radius,
    )
    repair &= ~dilate_mask(target_object, max(1, repair_radius // 2))
    preserve = ~dilate_mask(repair | target_object, 3)
    confidence = 1.0 if np.any(carried) and np.any(target_object) else 0.0
    return MotionPlan(
        source_tip=source_tip,
        target_tip=target_tip,
        translation=translation,
        source_object_mask=utensil_mask.astype(bool),
        target_object_mask=target_object,
        source_hole_mask=source_hole,
        trajectory_mask=trajectory,
        carried_food_mask=carried,
        carried_food_target_mask=carried_target,
        hanging_corridor_mask=hanging_corridor,
        repair_mask=repair,
        preserve_mask=preserve,
        confidence=confidence,
    )


def validate_motion_plan(plan: MotionPlan, min_displacement: float = 20.0) -> Dict[str, object]:
    delta = np.asarray(plan.translation, dtype=np.float32)
    displacement = float(np.linalg.norm(delta))
    direction_ok = bool(delta[1] < 0 and displacement >= min_displacement)
    elongated = _elongated_component_count(plan.source_object_mask)
    component_count = _component_count(plan.source_object_mask)
    mask_geometry_ok = bool(component_count > 0 and elongated == component_count)
    passed = bool(
        plan.confidence > 0
        and displacement >= min_displacement
        and direction_ok
        and np.any(plan.carried_food_target_mask)
        and np.any(plan.trajectory_mask)
        and mask_geometry_ok
    )
    return {
        "passed": passed,
        "displacement": round(displacement, 3),
        "direction_ok": direction_ok,
        "carried_food_pixels": int(np.count_nonzero(plan.carried_food_mask)),
        "trajectory_pixels": int(np.count_nonzero(plan.trajectory_mask)),
        "confidence": plan.confidence,
        "source_component_count": component_count,
        "elongated_component_count": elongated,
        "mask_geometry_ok": mask_geometry_ok,
    }


def _component_count(mask: np.ndarray) -> int:
    """Count 8-connected components without adding a scipy dependency."""
    mask = mask.astype(bool)
    height, width = mask.shape
    visited = np.zeros_like(mask)
    count = 0
    for y, x in zip(*np.where(mask)):
        if visited[y, x]:
            continue
        count += 1
        stack = [(int(y), int(x))]
        visited[y, x] = True
        while stack:
            cy, cx = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not dx and not dy:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
    return count


def _elongated_component_count(mask: np.ndarray, min_ratio: float = 4.0) -> int:
    mask = mask.astype(bool)
    height, width = mask.shape
    visited = np.zeros_like(mask)
    elongated = 0
    for y, x in zip(*np.where(mask)):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = True
        points = []
        while stack:
            cy, cx = stack.pop()
            points.append((cx, cy))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not dx and not dy:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(points) < 8:
            continue
        values = np.asarray(points, dtype=np.float32)
        values -= values.mean(axis=0, keepdims=True)
        singular = np.linalg.svd(values, compute_uv=False)
        ratio = float(singular[0] / max(float(singular[1]), 1e-6))
        if ratio >= min_ratio:
            elongated += 1
    return elongated
