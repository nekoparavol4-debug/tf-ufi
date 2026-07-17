#!/usr/bin/env python3
"""Frozen ChordEdit/SD-Turbo adapter for the UFI candidate runner."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from PIL import Image

from ufi_backend import CandidateRequest


class ChordEditBackend:
    name = "ChordEdit-SD-Turbo-frozen"

    def __init__(self) -> None:
        source_root = Path(
            os.environ.get(
                "CHORDEDIT_SOURCE",
                "/home/yanai-lab/guo-z/ufi_paper_repro/official_sources_clean/ChordEdit-Reproduction",
            )
        )
        model_root = Path(
            os.environ.get(
                "CHORDEDIT_MODEL_ROOT",
                "/host/space0/guo-z/chordedit_repro/models/sd-turbo-fp16-prepared",
            )
        )
        device = os.environ.get("CHORDEDIT_DEVICE", "cuda")
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        dtype = getattr(torch, os.environ.get("CHORDEDIT_DTYPE", "float16"))

        sys.path.insert(0, str(source_root))
        from pipeline_chord import ChordEditPipeline

        component_paths: Dict[str, str] = {
            "unet_path": str(model_root / "unet"),
            "scheduler_path": str(model_root / "scheduler"),
            "text_encoder_path": str(model_root / "text_encoder"),
            "tokenizer_path": str(model_root / "tokenizer"),
            "vae_path": str(model_root / "vae"),
        }
        self._pipe = ChordEditPipeline.from_local_sd_weights(
            component_paths,
            device=device,
            torch_dtype=dtype,
            compute_dtype=dtype,
            image_size=512,
            use_center_crop=False,
            use_safety_checker=False,
        )
        for module in (self._pipe.unet, self._pipe.vae, self._pipe.text_encoder):
            module.eval()

        self._edit_config: Dict[str, Any] = {
            "noise_samples": int(os.environ.get("CHORDEDIT_NOISE_SAMPLES", "1")),
            "n_steps": int(os.environ.get("CHORDEDIT_N_STEPS", "1")),
            "t_start": float(os.environ.get("CHORDEDIT_T_START", "0.90")),
            "t_end": float(os.environ.get("CHORDEDIT_T_END", "0.30")),
            "t_delta": float(os.environ.get("CHORDEDIT_T_DELTA", "0.15")),
            "step_scale": float(os.environ.get("CHORDEDIT_STEP_SCALE", "1.0")),
            "cleanup": True,
        }

    def generate(self, request: CandidateRequest) -> Path:
        source_prompt = request.plan.source_prompt or (
            f"A photo of {request.plan.food} with {request.plan.utensil}."
        )
        target_prompt = request.plan.target_prompt or (
            f"Make the {request.plan.utensil} {request.plan.action} the {request.plan.food}."
        )
        source = Image.open(request.plan.source).convert("RGB")
        with torch.no_grad():
            output = self._pipe(
                source,
                source_prompt=source_prompt,
                target_prompt=target_prompt,
                edit_config=self._edit_config,
                seed=request.seed,
            )
        image = output.images[0] if isinstance(output.images, list) else output.images
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(request.output_path)
        return request.output_path


def create_backend() -> ChordEditBackend:
    return ChordEditBackend()

