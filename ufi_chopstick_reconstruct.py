#!/usr/bin/env python3
"""Reconstruct two thin chopstick instances from fragmented masks.

This module is intentionally image-first and diffusion-free.  It separates
pixels observed by the segmenter from pixels inferred inside a validated thin
rigid tube.  Inferred pixels are useful for topology and planning, but are not
treated as trustworthy texture during hard projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw


Point = tuple[float, float]


@dataclass(frozen=True)
class Fragment:
    fragment_id: int
    pixels: np.ndarray
    centroid: Point
    direction: np.ndarray
    endpoints: tuple[Point, Point]
    major_length: float
    minor_width: float
    elongation: float


@dataclass(frozen=True)
class ChopstickInstance:
    observed_mask: np.ndarray
    inferred_mask: np.ndarray
    instance_mask: np.ndarray
    centerline: np.ndarray
    source_tip: Point
    tail: Point
    width: float
    length: float
    coverage: float
    residual: float
    confidence: float
    fragment_ids: tuple[int, ...]


@dataclass(frozen=True)
class ChopstickReconstruction:
    status: str
    instance_1: ChopstickInstance | None
    instance_2: ChopstickInstance | None
    fragments: tuple[Fragment, ...]
    pair_confidence: float
    rejection_reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def instance_mask_1(self) -> np.ndarray | None:
        return None if self.instance_1 is None else self.instance_1.instance_mask

    @property
    def instance_mask_2(self) -> np.ndarray | None:
        return None if self.instance_2 is None else self.instance_2.instance_mask

    def to_dict(self) -> dict[str, object]:
        def serialize(instance: ChopstickInstance | None):
            if instance is None:
                return None
            return {
                "centerline": instance.centerline.tolist(),
                "source_tip": list(instance.source_tip),
                "tail": list(instance.tail),
                "width": round(instance.width, 3),
                "length": round(instance.length, 3),
                "coverage": round(instance.coverage, 3),
                "residual": round(instance.residual, 3),
                "confidence": round(instance.confidence, 3),
                "fragment_ids": list(instance.fragment_ids),
            }

        return {
            "status": self.status,
            "pair_confidence": round(self.pair_confidence, 3),
            "rejection_reasons": list(self.rejection_reasons),
            "instance_1": serialize(self.instance_1),
            "instance_2": serialize(self.instance_2),
            "fragments": [
                {
                    "id": f.fragment_id,
                    "centroid": list(f.centroid),
                    "major_length": round(f.major_length, 3),
                    "minor_width": round(f.minor_width, 3),
                    "elongation": round(f.elongation, 3),
                }
                for f in self.fragments
            ],
        }


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = mask.astype(bool)
    height, width = mask.shape
    visited = np.zeros_like(mask)
    components: list[np.ndarray] = []
    for y, x in zip(*np.where(mask)):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = True
        points: list[tuple[int, int]] = []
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
        components.append(np.asarray(points, dtype=np.float32))
    return components


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    center = points.mean(axis=0)
    centered = points - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0].astype(np.float32)
    if direction[0] < 0:
        direction = -direction
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float32)
    projection = centered @ direction
    lateral = centered @ normal
    major_length = float(projection.max() - projection.min())
    minor_width = float(max(1.0, lateral.max() - lateral.min()))
    residual = float(np.median(np.abs(lateral)))
    return center, direction, float(projection.min()), float(projection.max()), minor_width, residual


def _make_tube_mask(shape: tuple[int, int], center: np.ndarray, direction: np.ndarray, t0: float, t1: float, radius: float) -> np.ndarray:
    height, width = shape
    yy, xx = np.indices(shape, dtype=np.float32)
    points = np.stack([xx - center[0], yy - center[1]], axis=-1)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float32)
    lateral = np.abs(points @ normal)
    projection = points @ direction
    return (lateral <= max(1.0, radius)) & (projection >= t0) & (projection <= t1)


def _interval_coverage(fragments: Iterable[Fragment], center: np.ndarray, direction: np.ndarray) -> float:
    intervals = []
    for fragment in fragments:
        values = (fragment.pixels - center) @ direction
        intervals.append((float(values.min()), float(values.max())))
    if not intervals:
        return 0.0
    intervals.sort()
    merged: list[list[float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    observed = sum(end - start for start, end in merged)
    total = max(intervals[-1][1] - intervals[0][0], 1.0)
    return float(np.clip(observed / total, 0.0, 1.0))


def _extract_fragments(raw_mask: np.ndarray, min_area: int = 8) -> list[Fragment]:
    fragments: list[Fragment] = []
    for fragment_id, points in enumerate(_connected_components(raw_mask)):
        if len(points) < min_area:
            continue
        center, direction, t0, t1, minor_width, residual = _fit_line(points)
        major_length = max(1.0, t1 - t0)
        normal = np.asarray([-direction[1], direction[0]], dtype=np.float32)
        endpoints = (
            tuple((center + direction * t0).tolist()),
            tuple((center + direction * t1).tolist()),
        )
        fragments.append(
            Fragment(
                fragment_id=fragment_id,
                pixels=points,
                centroid=(float(center[0]), float(center[1])),
                direction=direction,
                endpoints=endpoints,
                major_length=major_length,
                minor_width=minor_width,
                elongation=major_length / max(minor_width, 1.0),
            )
        )
    return fragments


def _cluster_by_normal(fragments: list[Fragment], axis: np.ndarray) -> tuple[list[Fragment], list[Fragment]]:
    normal = np.asarray([-axis[1], axis[0]], dtype=np.float32)
    values = np.asarray([np.dot(np.asarray(f.centroid), normal) for f in fragments], dtype=np.float32)
    if len(fragments) < 2:
        return [], []
    centers = np.asarray([values.min(), values.max()], dtype=np.float32)
    labels = np.zeros(len(values), dtype=np.int32)
    for _ in range(12):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        if np.all(labels == 0) or np.all(labels == 1):
            order = np.argsort(values)
            labels[order[len(order) // 2:]] = 1
            labels[order[:len(order) // 2]] = 0
            break
        centers = np.asarray([values[labels == i].mean() for i in (0, 1)], dtype=np.float32)
    return [f for f, label in zip(fragments, labels) if label == 0], [f for f, label in zip(fragments, labels) if label == 1]


def _make_instance(
    fragments: list[Fragment],
    shape: tuple[int, int],
    noodle_mask: np.ndarray | None,
) -> ChopstickInstance | None:
    if not fragments:
        return None
    points = np.concatenate([f.pixels for f in fragments], axis=0)
    center, direction, t0, t1, width, residual = _fit_line(points)
    length = max(1.0, t1 - t0)
    coverage = _interval_coverage(fragments, center, direction)
    aspect = length / max(width, 1.0)
    tube_radius = max(1.0, width / 2.0)
    tube = _make_tube_mask(shape, center, direction, t0, t1, tube_radius)
    observed = np.zeros(shape, dtype=bool)
    for fragment in fragments:
        xy = fragment.pixels.astype(np.int32)
        observed[xy[:, 1], xy[:, 0]] = True
    inferred = tube & ~observed
    endpoints = [center + direction * t0, center + direction * t1]

    def endpoint_distance(endpoint: np.ndarray) -> float:
        if noodle_mask is None or not np.any(noodle_mask):
            return float(endpoint[1])
        ys, xs = np.where(noodle_mask)
        return float(np.min((xs - endpoint[0]) ** 2 + (ys - endpoint[1]) ** 2))

    tip_index = int(np.argmin([endpoint_distance(endpoint) for endpoint in endpoints]))
    tip = endpoints[tip_index]
    tail = endpoints[1 - tip_index]
    confidence = float(
        np.clip(0.45 * min(1.0, aspect / 10.0) + 0.35 * coverage + 0.20 * np.exp(-residual / max(width, 1.0)), 0.0, 1.0)
    )
    return ChopstickInstance(
        observed_mask=observed,
        inferred_mask=inferred,
        instance_mask=tube,
        centerline=np.stack([tip, tail]).astype(np.float32),
        source_tip=(float(tip[0]), float(tip[1])),
        tail=(float(tail[0]), float(tail[1])),
        width=width,
        length=length,
        coverage=coverage,
        residual=residual,
        confidence=confidence,
        fragment_ids=tuple(f.fragment_id for f in fragments),
    )


def reconstruct_chopsticks(
    image: np.ndarray | None,
    raw_chopstick_mask: np.ndarray,
    noodle_mask: np.ndarray | None = None,
    bowl_mask: np.ndarray | None = None,
    min_area: int = 8,
    min_aspect: float = 6.0,
) -> ChopstickReconstruction:
    """Recover two instances and fail closed when the geometry is ambiguous."""
    del image, bowl_mask  # Reserved for the later pipe-level appearance refiner.
    shape = raw_chopstick_mask.shape
    fragments = _extract_fragments(raw_chopstick_mask, min_area=min_area)
    reasons: list[str] = []
    if len(fragments) < 2:
        return ChopstickReconstruction("INVALID", None, None, tuple(fragments), 0.0, ("fewer_than_two_fragments",))

    axis_values = []
    for fragment in fragments:
        direction = fragment.direction.copy()
        if direction[0] < 0:
            direction = -direction
        axis_values.append(direction)
    axis = np.sum(np.asarray(axis_values), axis=0)
    axis /= max(float(np.linalg.norm(axis)), 1e-6)
    group_1, group_2 = _cluster_by_normal(fragments, axis)
    instance_1 = _make_instance(group_1, shape, noodle_mask)
    instance_2 = _make_instance(group_2, shape, noodle_mask)
    if instance_1 is None or instance_2 is None:
        return ChopstickReconstruction("INVALID", instance_1, instance_2, tuple(fragments), 0.0, ("two_instance_fit_failed",))

    for index, instance in enumerate((instance_1, instance_2), start=1):
        if instance.length / max(instance.width, 1.0) < min_aspect:
            reasons.append(f"instance_{index}_not_elongated")
        if instance.coverage < 0.15:
            reasons.append(f"instance_{index}_coverage_too_low")
        if instance.residual > max(instance.width * 1.5, 3.0):
            reasons.append(f"instance_{index}_line_residual_too_high")

    angle = float(np.degrees(np.arccos(np.clip(np.dot(axis_values[0], axis_values[-1]), -1.0, 1.0))))
    length_ratio = instance_1.length / max(instance_2.length, 1e-6)
    if angle > 20.0:
        reasons.append("pair_direction_inconsistent")
    if not 0.45 <= length_ratio <= 2.2:
        reasons.append("pair_length_ratio_implausible")

    pair_confidence = float(instance_1.confidence * instance_2.confidence * (1.0 if not reasons else 0.5))
    if reasons and any("not_elongated" in reason or "fit_failed" in reason for reason in reasons):
        status = "INVALID"
    elif reasons or pair_confidence < 0.45:
        status = "REPAIRABLE"
    else:
        status = "VALID"
    return ChopstickReconstruction(status, instance_1, instance_2, tuple(fragments), pair_confidence, tuple(reasons))


def save_reconstruction_diagnostics(
    reconstruction: ChopstickReconstruction,
    output_dir: str | Path,
    image: np.ndarray | None = None,
    raw_mask: np.ndarray | None = None,
) -> None:
    """Save a compact overlay and metrics JSON for every reconstruction attempt."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "quality_metrics.json").write_text(json.dumps(reconstruction.to_dict(), indent=2) + "\n", encoding="utf-8")
    if image is None:
        canvas = np.zeros((*reconstruction.fragments[0].pixels.max(axis=0)[::-1].astype(int) + 5, 3), dtype=np.uint8) if reconstruction.fragments else np.zeros((32, 32, 3), dtype=np.uint8)
    else:
        canvas = image.copy()
    overlay = Image.fromarray(canvas.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(overlay)
    if raw_mask is not None:
        for y, x in zip(*np.where(raw_mask)):
            draw.point((int(x), int(y)), fill=(255, 80, 80))
    for color, instance in (((80, 220, 80), reconstruction.instance_1), ((80, 140, 255), reconstruction.instance_2)):
        if instance is None:
            continue
        points = [tuple(map(float, p)) for p in instance.centerline]
        draw.line(points, fill=color, width=2)
        draw.ellipse((points[0][0] - 3, points[0][1] - 3, points[0][0] + 3, points[0][1] + 3), fill=(255, 255, 0))
    overlay.save(output / "reconstruction_overlay.png")

