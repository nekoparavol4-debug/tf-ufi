from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ufi_backend import CandidateRequest
from ufi_candidate_runner import run_candidates
from ufi_plan import InteractionPlan


class FakeFrozenBackend:
    name = "fake-frozen-backend"

    def generate(self, request: CandidateRequest) -> Path:
        source = np.asarray(Image.open(request.plan.source).convert("RGB"))
        result = source.copy()
        result[28:40, 28:40] = 170
        Image.fromarray(result).save(request.output_path)
        return request.output_path


class UfiCandidateRunnerTests(unittest.TestCase):
    def test_runner_verifies_and_ranks_frozen_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shape = (64, 64)
            source = np.zeros((*shape, 3), dtype=np.uint8) + 80
            Image.fromarray(source).save(root / "source.png")
            masks = {
                "contact": np.zeros(shape, dtype=np.uint8),
                "food": np.zeros(shape, dtype=np.uint8),
                "effect": np.zeros(shape, dtype=np.uint8),
                "edit": np.zeros(shape, dtype=np.uint8),
            }
            masks["contact"][30:34, 30:34] = 255
            masks["food"][28:40, 28:40] = 255
            masks["effect"][28:40, 28:40] = 255
            masks["edit"][25:43, 25:43] = 255
            for name, mask in masks.items():
                Image.fromarray(mask).save(root / f"{name}.png")
            plan = InteractionPlan.from_dict(
                {
                    "source": str(root / "source.png"),
                    "result": str(root / "candidate.png"),
                    "masks": {name: str(root / f"{name}.png") for name in masks},
                }
            )
            result = run_candidates(plan, FakeFrozenBackend(), [1, 2], root / "outputs")
            self.assertEqual(len(result["candidates"]), 2)
            self.assertTrue(result["best"]["success"])


if __name__ == "__main__":
    unittest.main()

