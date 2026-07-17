#!/usr/bin/env python3
"""Hard projection for geometry-first UFI editing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ufi_compositing import dilate_mask, union_masks


@dataclass(frozen=True)
class ProjectionMasks:
    object_core_mask: np.ndarray
    repair_mask: np.ndarray
    preserve_mask: np.ndarray


def make_projection_masks(
    shape: tuple[int, int],
    object_core_mask: np.ndarray,
    repair_mask: np.ndarray,
    preserve_margin: int = 3,
) -> ProjectionMasks:
    if object_core_mask.shape != shape or repair_mask.shape != shape:
        raise ValueError("projection masks must match the image shape")
    core = object_core_mask.astype(bool)
    repair = repair_mask.astype(bool) & ~core
    preserve = ~dilate_mask(union_masks(core, repair), preserve_margin)
    return ProjectionMasks(core, repair, preserve)


def hard_project(
    candidate: np.ndarray,
    original: np.ndarray,
    geometry: np.ndarray,
    masks: ProjectionMasks,
) -> np.ndarray:
    """Keep only local repair pixels from a generated candidate.

    Priority is geometry core, then protected original pixels, then the
    explicitly opened repair region.  Outside the repair region the result is
    deterministic, independent of the diffusion seed.
    """
    if candidate.shape != original.shape or geometry.shape != original.shape:
        raise ValueError("candidate, original, and geometry must have equal shapes")
    output = original.copy()
    output[masks.repair_mask] = candidate[masks.repair_mask]
    output[masks.preserve_mask] = original[masks.preserve_mask]
    output[masks.object_core_mask] = geometry[masks.object_core_mask]
    return output


def changed_pixels_outside_repair(
    original: np.ndarray,
    output: np.ndarray,
    repair_mask: np.ndarray,
) -> int:
    changed = np.any(original != output, axis=2)
    return int(np.count_nonzero(changed & ~repair_mask.astype(bool)))

