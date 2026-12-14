"""Measure task-template retrieval differences on identical numerical probes.

Every task is evaluated at the same target lift and area interval.  Only the
profile-defined tolerance, objective preference, and thickness constraints
change.  This avoids attributing numerical-condition differences to the task
label itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_v5_requirement_library_compatibility import _read_library
from scripts.design_v5_1_expanded_support_protocol import _farthest_rows
from src.optimization.task_aware_retrieval import find_naca2412, rank_candidates_q_aligned
from src.optimization.task_profiles import V5_TASK_NAMES, get_v5_task_profile


AUDIT_VERSION = "v5.1-shared-numerical-probe-separability-v1"


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def _load_probe_candidates(path: Path) -> list[dict[str, object]]:
    grouped: dict[tuple[float, float, float], dict[str, Mapping[str, str]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                round(float(row["target_cl"]), 12),
                round(float(row["area_min_ratio"]), 12),
                round(float(row["area_max_ratio"]), 12),
            )
            grouped[key][str(row["task"])] = row
    candidates: list[dict[str, object]] = []
    for (target_cl, area_min, area_max), task_rows in grouped.items():
        if set(task_rows) != set(V5_TASK_NAMES):
            continue
        if not all(str(row["complete_top_k"]).strip().lower() == "true" for row in task_rows.values()):
            continue
        candidates.append(
            {
                "target_cl": target_cl,
                "area_min_ratio": area_min,
                "area_max_ratio": area_max,
                "area_center_ratio": 0.5 * (area_min + area_max),
            }
        )
    return candidates


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--compatibility-grid", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--probe-count", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    library_path = Path(args.library).expanduser().resolve()
    grid_path = Path(args.compatibility_grid).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates, loading = _read_library(library_path)
    baseline = find_naca2412(candidates)
    possible = _load_probe_candidates(grid_path)
    if len(possible) < args.probe_count:
        raise RuntimeError(
            f"only {len(possible)} shared complete-Top-{args.top_k} probes were available"
        )
    probes = _farthest_rows(possible, args.probe_count)

    condition_rows: list[dict[str, object]] = []
    top_sets: dict[tuple[int, str], set[str]] = {}
    for probe_index, probe in enumerate(probes, start=1):
        for task in V5_TASK_NAMES:
            profile = get_v5_task_profile(task)
            requirement = {
                "task": task,
                "target_cl": float(probe["target_cl"]),
                "maximum_cl_error_rel": float(profile.maximum_cl_error_rel),
                "ld_weight": float(profile.default_ld_weight),
                "area_weight": float(1.0 - profile.default_ld_weight),
                "area_min_ratio": float(probe["area_min_ratio"]),
                "area_max_ratio": float(probe["area_max_ratio"]),
                "minimum_thickness_ratio": profile.minimum_thickness_ratio,
                "maximum_thickness_ratio": profile.maximum_thickness_ratio,
            }
            ranking = rank_candidates_q_aligned(
                candidates, requirement, baseline_area=baseline.area
            )
            feasible = [score for score in ranking if score.selection_tier >= 3]
            top = feasible[: args.top_k]
            if len(top) != args.top_k:
                raise AssertionError("a selected shared probe lacked a complete Top-K pool")
            names = {score.candidate.naca for score in top}
            top_sets[(probe_index, task)] = names
            condition_rows.append(
                {
                    "probe_index": probe_index,
                    "task": task,
                    "target_cl": probe["target_cl"],
                    "area_min_ratio": probe["area_min_ratio"],
                    "area_max_ratio": probe["area_max_ratio"],
                    "ld_weight": profile.default_ld_weight,
                    "maximum_cl_error_rel": profile.maximum_cl_error_rel,
                    "minimum_thickness_ratio": profile.minimum_thickness_ratio,
                    "maximum_thickness_ratio": profile.maximum_thickness_ratio,
                    "feasible_count": len(feasible),
                    "top5": "|".join(score.candidate.naca for score in top),
                    "top5_families": "|".join(score.candidate.family for score in top),
                    "top5_mean_Q": float(np.mean([score.design_score for score in top])),
                }
            )

    pair_rows: list[dict[str, object]] = []
    for left_index, left in enumerate(V5_TASK_NAMES):
        for right in V5_TASK_NAMES[left_index + 1 :]:
            overlaps = [
                _jaccard(top_sets[(probe, left)], top_sets[(probe, right)])
                for probe in range(1, args.probe_count + 1)
            ]
            exact = [value == 1.0 for value in overlaps]
            pair_rows.append(
                {
                    "left_task": left,
                    "right_task": right,
                    "mean_top5_jaccard": float(np.mean(overlaps)),
                    "median_top5_jaccard": float(np.median(overlaps)),
                    "maximum_top5_jaccard": float(np.max(overlaps)),
                    "exact_top5_match_rate": float(np.mean(exact)),
                }
            )
    lookup = {
        frozenset((str(row["left_task"]), str(row["right_task"]))): row
        for row in pair_rows
    }
    critical = {
        "cargo_vs_structural": lookup[frozenset(("cargo", "structural"))],
        "cruise_vs_high_lift": lookup[frozenset(("cruise", "high_lift"))],
    }
    gates = {
        "shared_probe_count_at_least_12": len(probes) >= 12,
        "cargo_structural_not_always_identical": critical["cargo_vs_structural"]["exact_top5_match_rate"] < 1.0,
        "cruise_high_lift_not_always_identical": critical["cruise_vs_high_lift"]["exact_top5_match_rate"] < 1.0,
    }
    _write_csv(output_dir / "shared_probe_top5.csv", condition_rows)
    _write_csv(output_dir / "shared_probe_pairwise_overlap.csv", pair_rows)
    summary = {
        "audit_version": AUDIT_VERSION,
        "library": str(library_path),
        "compatibility_grid": str(grid_path),
        "candidate_loading": loading,
        "available_shared_probe_cells": len(possible),
        "selected_shared_probe_count": len(probes),
        "top_k": args.top_k,
        "critical_pairs": critical,
        "gates": gates,
        "profile_separability_passed": all(gates.values()),
        "interpretation": (
            "All profiles are compared at identical target lift and area intervals; observed differences arise only from profile-defined tolerances, continuous preferences, and thickness bounds."
        ),
    }
    with (output_dir / "shared_probe_separability_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
