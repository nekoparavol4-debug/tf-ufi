#!/usr/bin/env python3
"""Shared input contract for training-free utensil-food interaction checks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class VerificationThresholds:
    contact_overlap_min: float = 0.08
    effect_change_min: float = 0.015
    utensil_change_min: float = 0.01
    background_change_max: float = 0.035
    endpoint_distance_max: float = 0.12
    contact_radius: int = 8


@dataclass
class InteractionPlan:
    """Paths and semantic metadata shared by generators and the verifier.

    Paths are resolved relative to the JSON plan file. The masks are intentionally
    explicit in v1 so that model quality and verification quality can be debugged
    independently before adding detector/segmenter dependencies.
    """

    source: str
    result: str
    masks: Dict[str, str]
    utensil: str = ""
    action: str = ""
    food: str = ""
    source_prompt: str = ""
    target_prompt: str = ""
    thresholds: VerificationThresholds = field(default_factory=VerificationThresholds)
    metadata: Dict[str, Any] = field(default_factory=dict)

    REQUIRED_MASKS = ("contact", "food", "effect", "edit")
    OPTIONAL_MASKS = ("utensil", "endpoint_a", "endpoint_b", "preserve", "shadow")

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "InteractionPlan":
        thresholds = VerificationThresholds(**payload.get("thresholds", {}))
        masks = dict(payload.get("masks", {}))
        missing = [name for name in cls.REQUIRED_MASKS if not masks.get(name)]
        if missing:
            raise ValueError(f"plan is missing required masks: {', '.join(missing)}")
        return cls(
            source=str(payload["source"]),
            result=str(payload["result"]),
            masks=masks,
            utensil=str(payload.get("utensil", "")),
            action=str(payload.get("action", "")),
            food=str(payload.get("food", "")),
            source_prompt=str(payload.get("source_prompt", "")),
            target_prompt=str(payload.get("target_prompt", "")),
            thresholds=thresholds,
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "InteractionPlan":
        plan_path = Path(path).resolve()
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        plan = cls.from_dict(payload)
        return plan.resolve_relative_to(plan_path.parent)

    def resolve_relative_to(self, directory: str | Path) -> "InteractionPlan":
        base = Path(directory).resolve()

        def resolve(value: str) -> str:
            path = Path(value)
            return str(path if path.is_absolute() else (base / path).resolve())

        return InteractionPlan(
            source=resolve(self.source),
            result=resolve(self.result),
            masks={name: resolve(path) for name, path in self.masks.items()},
            utensil=self.utensil,
            action=self.action,
            food=self.food,
            source_prompt=self.source_prompt,
            target_prompt=self.target_prompt,
            thresholds=self.thresholds,
            metadata=self.metadata,
        )

    def validate_files(self) -> None:
        paths = {"source": self.source, "result": self.result, **self.masks}
        missing = [f"{name}={path}" for name, path in paths.items() if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError("missing plan files:\n" + "\n".join(missing))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
