#!/usr/bin/env python3
"""Training-free candidate routing around the model-agnostic UFI verifier."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List


@dataclass(frozen=True)
class RepairAction:
    name: str
    reason: str
    priority: int


REPAIR_RULES: Dict[str, tuple[RepairAction, ...]] = {
    "contact_not_overlapping_food": (
        RepairAction("replan_contact_region", "Move or enlarge the functional-end contact neighborhood.", 0),
        RepairAction("enable_spatial_constraint", "Apply BoxDiff-style token/latent spatial guidance.", 1),
    ),
    "endpoint_not_reaching_food": (
        RepairAction("align_functional_endpoints", "Bring both utensil endpoints into the food interaction zone.", 0),
        RepairAction("preserve_utensil_body", "Keep the utensil shaft fixed while editing only the endpoint crop.", 1),
    ),
    "food_effect_not_visible": (
        RepairAction("expand_effect_region", "Allow the expected food deformation, occlusion and shadow to change.", 0),
        RepairAction("add_transition_prompt", "Add a PhysicEdit-style middle-state and final-state description.", 1),
        RepairAction("run_local_semantic_repair", "Use a ChordEdit-style source-target transport on the food crop.", 2),
    ),
    "utensil_action_not_visible": (
        RepairAction("increase_motion_constraint", "Require visible utensil displacement or endpoint motion.", 0),
        RepairAction("replan_functional_endpoint", "Move the utensil mask toward the intended food-contact tip.", 1),
        RepairAction("preserve_food_region", "Keep the food appearance stable while editing the utensil motion crop.", 2),
    ),
    "background_drift": (
        RepairAction("strengthen_background_memory", "Reuse KV-Edit background tokens and source trajectory.", 0),
        RepairAction("reduce_edit_region", "Shrink the editable region and restore the reference outside it.", 1),
    ),
    "contact_mask_empty": (
        RepairAction("request_contact_mask", "The plan has no functional-end contact mask.", 0),
    ),
    "food_mask_empty": (
        RepairAction("request_food_mask", "The plan has no target food mask.", 0),
    ),
    "effect_mask_empty": (
        RepairAction("request_effect_mask", "The plan has no expected action-effect region.", 0),
    ),
    "edit_mask_empty": (
        RepairAction("request_edit_mask", "The plan has no editable region for background protection.", 0),
    ),
}


def repair_actions_for_report(report: Dict[str, Any]) -> List[RepairAction]:
    """Return deterministic repair actions ordered by priority and failure order."""
    actions: List[RepairAction] = []
    seen = set()
    for failure in report.get("failures", []):
        for action in REPAIR_RULES.get(failure, ()):
            if action.name not in seen:
                actions.append(action)
                seen.add(action.name)
    return sorted(actions, key=lambda action: action.priority)


def rank_reports(reports: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank candidates with hard success first, then score and failure count."""
    indexed = list(enumerate(reports))
    ranked = sorted(
        indexed,
        key=lambda item: (
            bool(item[1].get("success", False)),
            float(item[1].get("score", 0.0)),
            -len(item[1].get("failures", [])),
        ),
        reverse=True,
    )
    output = []
    for rank, (index, report) in enumerate(ranked, start=1):
        item = dict(report)
        item["candidate_index"] = index
        item["rank"] = rank
        item["repair_actions"] = [asdict(action) for action in repair_actions_for_report(report)]
        output.append(item)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Route TF-UFI verifier failures to repair actions.")
    parser.add_argument("--reports", required=True, help="JSON file containing a list of verifier reports")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    reports = json.loads(Path(args.reports).read_text(encoding="utf-8"))
    if not isinstance(reports, list):
        raise SystemExit("--reports must contain a JSON list")
    ranked = rank_reports(reports)
    payload = {"best": ranked[0] if ranked else None, "candidates": ranked}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
