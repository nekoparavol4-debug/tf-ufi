#!/usr/bin/env python3
"""Run geometry-first, training-free UFI editing with frozen ChordEdit repair."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image

from ufi_compositing import composite_region, dilate_mask, union_masks
from ufi_contact_verifier import load_mask
from ufi_chopstick_reconstruct import reconstruct_chopsticks, save_reconstruction_diagnostics
from ufi_noodle_deform import build_food_deformation
from ufi_plan import InteractionPlan
from ufi_projection import hard_project, make_projection_masks
from ufi_trajectory import apply_motion_layers, plan_translation, validate_motion_plan


def load_pipeline(source_root: Path, model_root: Path, device: str, dtype_name: str):
    dtype = getattr(torch, dtype_name)
    sys.path.insert(0, str(source_root))
    from pipeline_chord import ChordEditPipeline

    components = {
        "unet_path": str(model_root / "unet"),
        "scheduler_path": str(model_root / "scheduler"),
        "text_encoder_path": str(model_root / "text_encoder"),
        "tokenizer_path": str(model_root / "tokenizer"),
        "vae_path": str(model_root / "vae"),
    }
    pipe = ChordEditPipeline.from_local_sd_weights(
        components,
        device=device,
        torch_dtype=dtype,
        compute_dtype=dtype,
        image_size=512,
        use_center_crop=False,
        use_safety_checker=False,
    )
    for module in (pipe.unet, pipe.vae, pipe.text_encoder):
        module.eval()
    return pipe


def run_stage(pipe, image: Image.Image, source_prompt: str, target_prompt: str, seed: int, steps: int):
    config: Dict[str, Any] = {
        "noise_samples": 1,
        "n_steps": steps,
        "t_start": 0.90,
        "t_end": 0.30,
        "t_delta": 0.15,
        "step_scale": 1.0,
        "cleanup": True,
    }
    with torch.no_grad():
        output = pipe(
            image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            edit_config=config,
            seed=seed,
        )
    return output.images[0] if isinstance(output.images, list) else output.images


def run_staged(
    plan: InteractionPlan,
    pipe,
    output_dir: Path,
    seed: int,
    steps: int,
    feather_px: float,
    lift_px: float,
    tip_side: str,
    carried_radius: int,
) -> Dict[str, str]:
    source = np.asarray(Image.open(plan.source).convert("RGB"))
    contact = load_mask(plan.masks["contact"])
    food = load_mask(plan.masks["food"])
    effect = load_mask(plan.masks["effect"])
    utensil = load_mask(plan.masks["utensil"])

    source_prompt = plan.source_prompt or "A top-down photo of a bowl of ramen with chopsticks."
    food_prompt = (
        "Edit only the ramen noodles: make a small bundle naturally gather where the chopsticks "
        "will interact. Preserve the bowl, broth, vegetables, lighting, and background."
    )
    joint_prompt = (
        "Repair only the source hole and target contact seam. Keep the already-positioned chopsticks "
        "rigid and unchanged: do not move, bend, duplicate, or redraw them. Make a few connected noodles "
        "visibly pass between the tips and form a substantial continuous hanging bundle descending toward "
        "the bowl, like noodles being lifted from ramen. Keep the bundle narrow near the tips, let several "
        "long strands curve naturally downward into the broth, add natural occlusion and a small contact "
        "shadow, and preserve everything else."
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    base = Image.fromarray(source)

    reconstruction = reconstruct_chopsticks(source, utensil, food)
    save_reconstruction_diagnostics(
        reconstruction,
        output_dir / "chopstick_reconstruction",
        image=source,
        raw_mask=utensil,
    )
    if reconstruction.status == "INVALID":
        raise ValueError(
            "chopstick reconstruction failed before motion planning: "
            + json.dumps(reconstruction.to_dict(), ensure_ascii=False)
        )

    raw_food = run_stage(pipe, base, source_prompt, food_prompt, seed, steps)
    stage_food = composite_region(source, np.asarray(raw_food.convert("RGB")), dilate_mask(effect, 4), feather_px)

    motion = plan_translation(
        utensil,
        food,
        translation=(0.0, -float(lift_px)),
        tip_side=tip_side,
        carried_radius=carried_radius,
    )
    motion_report = validate_motion_plan(motion)
    if not motion_report["passed"]:
        raise ValueError(f"motion plan failed preflight: {motion_report}")

    deformation = build_food_deformation(
        food_mask=food,
        source_tip=motion.source_tip,
        translation=motion.translation,
        contact_radius=carried_radius,
    )
    if deformation.confidence <= 0:
        raise ValueError("food deformation failed: no contact and anchor pair")

    stage_motion = apply_motion_layers(
        stage_food,
        motion.source_object_mask,
        motion.carried_food_mask,
        motion.translation,
        food_deformation=deformation,
    )
    target_core = union_masks(
        motion.target_object_mask,
        deformation.target_mask,
    )
    repair_mask = dilate_mask(
        union_masks(
            motion.source_hole_mask,
            deformation.target_mask,
            motion.hanging_corridor_mask,
            contact,
        ),
        10,
    ) & ~dilate_mask(target_core, 2)
    raw_joint = run_stage(pipe, Image.fromarray(stage_motion), source_prompt, joint_prompt, seed + 1, steps)
    repaired = composite_region(stage_motion, np.asarray(raw_joint.convert("RGB")), repair_mask, feather_px)
    projection = make_projection_masks(source.shape[:2], target_core, repair_mask, preserve_margin=3)
    final = hard_project(repaired, source, stage_motion, projection)

    paths = {
        "stage_food": str(output_dir / "stage_1_food.png"),
        "stage_motion": str(output_dir / "stage_2_geometric_motion.png"),
        "stage_joint_raw": str(output_dir / "stage_3_contact_repair_raw.png"),
        "result": str(output_dir / "result.png"),
    }
    Image.fromarray(stage_food).save(paths["stage_food"])
    Image.fromarray(stage_motion).save(paths["stage_motion"])
    raw_joint.save(paths["stage_joint_raw"])
    Image.fromarray(final).save(paths["result"])
    (output_dir / "stages.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "steps": steps,
                "paths": paths,
                "motion_plan": motion.to_dict(),
                "motion_validation": motion_report,
                "chopstick_reconstruction": reconstruction.to_dict(),
                "food_deformation": {
                    "contact_pixels": int(np.count_nonzero(deformation.contact_mask)),
                    "anchor_pixels": int(np.count_nonzero(deformation.anchor_mask)),
                    "target_pixels": int(np.count_nonzero(deformation.target_mask)),
                    "confidence": deformation.confidence,
                },
                "note": "stage 2 is deterministic geometry; diffusion is used only for contact repair",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run staged frozen UFI editing.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--feather", type=float, default=3.0)
    parser.add_argument("--lift-px", type=float, default=60.0)
    parser.add_argument("--tip-side", choices=["min_x", "max_x"], default="min_x")
    parser.add_argument("--carried-radius", type=int, default=60)
    parser.add_argument("--source-root", default=os.environ.get("CHORDEDIT_SOURCE", ""))
    parser.add_argument("--model-root", default=os.environ.get("CHORDEDIT_MODEL_ROOT", ""))
    parser.add_argument("--device", default=os.environ.get("CHORDEDIT_DEVICE", "cuda"))
    parser.add_argument("--dtype", default=os.environ.get("CHORDEDIT_DTYPE", "float16"))
    args = parser.parse_args()

    plan = InteractionPlan.from_json(args.plan)
    plan.validate_files()
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    paths = run_staged(
        plan,
        load_pipeline(Path(args.source_root), Path(args.model_root), device, args.dtype),
        Path(args.output_dir),
        args.seed,
        args.steps,
        args.feather,
        args.lift_px,
        args.tip_side,
        args.carried_radius,
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
