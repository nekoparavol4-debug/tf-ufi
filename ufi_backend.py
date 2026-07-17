#!/usr/bin/env python3
"""Backend contract for frozen training-free UFI generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ufi_plan import InteractionPlan


@dataclass(frozen=True)
class CandidateRequest:
    plan: InteractionPlan
    seed: int
    output_path: Path
    candidate_index: int


class FrozenEditBackend(Protocol):
    """A model adapter must not update model parameters during generate()."""

    name: str

    def generate(self, request: CandidateRequest) -> Path:
        """Generate one candidate and return its image path."""
        ...

