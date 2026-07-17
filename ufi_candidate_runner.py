#!/usr/bin/env python3
"""Run a frozen backend for several seeds, verify every candidate and rank it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

from ufi_backend import CandidateRequest, FrozenEditBackend
from ufi_contact_verifier import load_mask, load_rgb, verify_interaction_plan
from ufi_controller import rank_reports
from ufi_plan import InteractionPlan


def verify_candidate(plan: InteractionPlan, output_path: Path) -> Dict[str, Any]:
    source = load_rgb(plan.source)
    result = load_rgb(str(output_path))
    masks = {name: load_mask(path) for name, path in plan.masks.items()}
    report = verify_interaction_plan(source, result, masks, plan.thresholds)
    report["result"] = str(output_path)
    report["plan"] = {
        "utensil": plan.utensil,
        "action": plan.action,
        "food": plan.food,
    }
    return report


def run_candidates(
    plan: InteractionPlan,
    backend: FrozenEditBackend,
    seeds: List[int],
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for candidate_index, seed in enumerate(seeds):
        output_path = output_dir / f"candidate_{candidate_index:03d}_seed_{seed}.png"
        request = CandidateRequest(
            plan=plan,
            seed=seed,
            output_path=output_path,
            candidate_index=candidate_index,
        )
        generated_path = Path(backend.generate(request))
        report = verify_candidate(plan, generated_path)
        report["candidate_index"] = candidate_index
        report["seed"] = seed
        report["backend"] = backend.name
        reports.append(report)
    ranked = rank_reports(reports)
    return {"backend": backend.name, "seeds": seeds, "candidates": ranked, "best": ranked[0] if ranked else None}


def load_backend(spec: str) -> FrozenEditBackend:
    """Load ``module:factory`` without forcing model-specific dependencies here."""
    module_name, separator, factory_name = spec.partition(":")
    if not separator:
        raise ValueError("--backend must use module:factory syntax")
    module = __import__(module_name, fromlist=[factory_name])
    factory: Callable[[], FrozenEditBackend] = getattr(module, factory_name)
    return factory()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify frozen UFI candidates.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--backend", required=True, help="Python module:factory implementing FrozenEditBackend")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--json-out")
    args = parser.parse_args()

    plan = InteractionPlan.from_json(args.plan)
    plan.validate_files()
    result = run_candidates(plan, load_backend(args.backend), args.seeds, Path(args.output_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

