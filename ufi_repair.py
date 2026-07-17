#!/usr/bin/env python3
"""Training-free post-processing repairs for verified edit candidates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ufi_contact_verifier import load_mask


def restore_outside_edit(
    source: np.ndarray,
    candidate: np.ndarray,
    edit_mask: np.ndarray,
    feather_px: float = 0.0,
) -> np.ndarray:
    """Restore source pixels outside the edit region with an optional soft edge."""
    if source.shape != candidate.shape:
        raise ValueError("source and candidate must have the same shape")
    if edit_mask.shape != source.shape[:2]:
        raise ValueError("edit_mask must match the image height and width")

    if feather_px <= 0:
        alpha = edit_mask.astype(np.float32)
    else:
        mask_image = Image.fromarray((edit_mask.astype(np.uint8) * 255), mode="L")
        blurred = mask_image.filter(ImageFilter.GaussianBlur(radius=float(feather_px)))
        alpha = np.asarray(blurred, dtype=np.float32) / 255.0
    alpha = alpha[..., None]
    repaired = source.astype(np.float32) * (1.0 - alpha) + candidate.astype(np.float32) * alpha
    return np.clip(repaired, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore the source outside a UFI edit mask.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--edit-mask", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feather", type=float, default=0.0)
    args = parser.parse_args()

    source = np.asarray(Image.open(args.source).convert("RGB"))
    candidate = np.asarray(Image.open(args.candidate).convert("RGB"))
    edit_mask = load_mask(args.edit_mask)
    repaired = restore_outside_edit(source, candidate, edit_mask, args.feather)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(repaired, mode="RGB").save(output)


if __name__ == "__main__":
    main()

