"""Map V5 requirement-space compatibility for a frozen airfoil library.

This is a preflight diagnostic rather than a protocol generator.  It scans a
regular target-CL/area-centre grid while retaining each V5 profile's declared
weights, lift tolerance, and thickness gates.  No condition is added to the
formal training or evaluation protocol by this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.task_aware_retrieval import (
    RetrievalCandidate,
    find_naca2412,
    rank_candidates_q_aligned,
)
from src.optimization.task_profiles import (
    V5_TASK_NAMES,
    V5TaskRequirement,
    build_v5_evaluation_requirements,
    build_v5_training_requirements,
    get_v5_task_profile,
)


AUDIT_VERSION = "v5-requirement-library-compatibility-v1.1-formal-ncrit9"
TRUE_STRINGS = {"1", "true", "t", "yes", "y"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _truth(value: object) -> bool:
    return str(value).strip().lower() in TRUE_STRINGS


def _canonical_family(row: Mapping[str, object]) -> str:
    family = str(row.get("family", "") or "").strip().lower()
    library_source = str(row.get("library_source", "") or "").strip().lower()
    source_kind = str(row.get("source_kind", "") or "").strip().lower()
    if family:
        return family
    if library_source == "naca4" or source_kind == "naca4_grid":
        return "naca4"
    return "unknown"


def _read_library(path: Path) -> tuple[list[RetrievalCandidate], dict[str, int]]:
    """Load the formal Ncrit=9 library without treating sensitivity failures as formal failures."""

    counts = {
        "total": 0,
        "geometry_invalid": 0,
        "not_formally_selected": 0,
        "formal_ncrit9_invalid": 0,
        "sensitivity_incomplete": 0,
        "malformed": 0,
        "loaded": 0,
    }
    candidates: list[RetrievalCandidate] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            counts["total"] += 1
            row = dict(raw)
            family = _canonical_family(row)
            row["family"] = family
            if not _truth(row.get("geometry_valid")):
                counts["geometry_invalid"] += 1
                continue
            if family == "naca4":
                formal_valid = _truth(row.get("aero_valid"))
            else:
                if not _truth(row.get("formal_candidate_selected")):
                    counts["not_formally_selected"] += 1
                    continue
                formal_valid = _truth(row.get("source_ncrit9_valid")) and _truth(
                    row.get("fitted_ncrit9_valid")
                )
            if not formal_valid:
                counts["formal_ncrit9_invalid"] += 1
                continue
            if not _truth(row.get("aero_valid")):
                counts["sensitivity_incomplete"] += 1
            try:
                candidates.append(RetrievalCandidate.from_row(row))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                counts["malformed"] += 1
    counts["loaded"] = len(candidates)
    if not candidates:
        raise ValueError(f"no formally usable Ncrit=9 candidates in {path}")
    names = [candidate.naca for candidate in candidates]
    if len(names) != len(set(names)):
        raise ValueError("library candidate identifiers are not unique")
    return candidates, counts


def _inclusive_grid(lower: float, upper: float, step: float) -> list[float]:
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("grid limits must be finite")
    if step <= 0.0 or upper < lower:
        raise ValueError("grid step must be positive and upper must exceed lower")
    count = int(math.floor((upper - lower) / step + 1.0e-10))
    values = [float(lower + index * step) for index in range(count + 1)]
    if values[-1] < upper - 1.0e-10:
        values.append(float(upper))
    return [float(round(value, 12)) for value in values]


def _outside_steps(value: float, lower: float, upper: float, step: float) -> float:
    if lower <= value <= upper:
        return 0.0
    gap = lower - value if value < lower else value - upper
    return float(gap / step)


def _mean_score(scores: Sequence[object]) -> float | None:
    if not scores:
        return None
    return float(np.mean([float(score.design_score) for score in scores]))


def _current_envelopes(baseline_cl: float) -> dict[str, dict[str, float]]:
    records = [
        *build_v5_training_requirements(baseline_cl),
        *build_v5_evaluation_requirements(baseline_cl),
    ]
    grouped: dict[str, list[V5TaskRequirement]] = defaultdict(list)
    for item in records:
        grouped[item.task].append(item)
    output: dict[str, dict[str, float]] = {}
    for task, items in grouped.items():
        centres = [0.5 * (item.area_min_ratio + item.area_max_ratio) for item in items]
        output[task] = {
            "target_cl_min": float(min(item.target_cl for item in items)),
            "target_cl_max": float(max(item.target_cl for item in items)),
            "area_center_min": float(min(centres)),
            "area_center_max": float(max(centres)),
            "area_min_ratio": float(min(item.area_min_ratio for item in items)),
            "area_max_ratio": float(max(item.area_max_ratio for item in items)),
        }
    return output


def _requirement(
    *,
    task: str,
    target_cl: float,
    area_center: float,
    area_width: float,
    baseline_cl: float,
) -> V5TaskRequirement:
    profile = get_v5_task_profile(task)
    item = V5TaskRequirement(
        condition_id=(
            f"{task}_compat_cl{target_cl:.3f}_"
            f"a{area_center - area_width / 2.0:.3f}_"
            f"{area_center + area_width / 2.0:.3f}"
        ),
        task=task,
        split="compatibility_preflight",
        target_cl_scale=float(target_cl / baseline_cl),
        target_cl=float(target_cl),
        maximum_cl_error_rel=float(profile.maximum_cl_error_rel),
        ld_weight=float(profile.default_ld_weight),
        area_weight=float(profile.default_area_weight),
        area_min_ratio=float(area_center - area_width / 2.0),
        area_max_ratio=float(area_center + area_width / 2.0),
        minimum_thickness_ratio=profile.minimum_thickness_ratio,
        maximum_thickness_ratio=profile.maximum_thickness_ratio,
    )
    item.validate()
    return item


def _scan(
    *,
    candidates,
    baseline_cl: float,
    baseline_area: float,
    cl_values: Sequence[float],
    area_centres: Sequence[float],
    area_width: float,
    cl_step: float,
    area_step: float,
    top_k: int,
) -> list[dict[str, object]]:
    current = _current_envelopes(baseline_cl)
    rows: list[dict[str, object]] = []
    for task in V5_TASK_NAMES:
        envelope = current[task]
        for target_cl in cl_values:
            for area_center in area_centres:
                item = _requirement(
                    task=task,
                    target_cl=target_cl,
                    area_center=area_center,
                    area_width=area_width,
                    baseline_cl=baseline_cl,
                )
                ranking = rank_candidates_q_aligned(
                    candidates,
                    item.as_dict(),
                    baseline_area=baseline_area,
                )
                feasible = [score for score in ranking if score.selection_tier >= 3]
                naca_feasible = [
                    score for score in feasible if score.candidate.family == "naca4"
                ]
                expanded_feasible = [
                    score for score in feasible if score.candidate.family != "naca4"
                ]
                top = feasible[:top_k]
                naca_top = naca_feasible[:top_k]
                expanded_top = [
                    score for score in top if score.candidate.family != "naca4"
                ]
                feasible_counts = Counter(
                    score.candidate.family for score in expanded_feasible
                )
                top_counts = Counter(score.candidate.family for score in expanded_top)
                cl_distance = _outside_steps(
                    target_cl,
                    envelope["target_cl_min"],
                    envelope["target_cl_max"],
                    cl_step,
                )
                area_distance = _outside_steps(
                    area_center,
                    envelope["area_center_min"],
                    envelope["area_center_max"],
                    area_step,
                )
                combined_mean = _mean_score(top)
                naca_mean = _mean_score(naca_top)
                rows.append(
                    {
                        "task": task,
                        "target_cl": target_cl,
                        "target_cl_scale": target_cl / baseline_cl,
                        "maximum_cl_error_rel": item.maximum_cl_error_rel,
                        "ld_weight": item.ld_weight,
                        "area_weight": item.area_weight,
                        "area_center_ratio": area_center,
                        "area_min_ratio": item.area_min_ratio,
                        "area_max_ratio": item.area_max_ratio,
                        "minimum_thickness_ratio": (
                            ""
                            if item.minimum_thickness_ratio is None
                            else item.minimum_thickness_ratio
                        ),
                        "maximum_thickness_ratio": (
                            ""
                            if item.maximum_thickness_ratio is None
                            else item.maximum_thickness_ratio
                        ),
                        "inside_current_envelope": cl_distance == 0.0
                        and area_distance == 0.0,
                        "current_envelope_distance_steps": math.hypot(
                            cl_distance, area_distance
                        ),
                        "total_feasible_count": len(feasible),
                        "naca4_feasible_count": len(naca_feasible),
                        "expanded_feasible_count": len(expanded_feasible),
                        "drela_ag_feasible_count": feasible_counts["drela_ag"],
                        "eppler_sailplane_feasible_count": feasible_counts[
                            "eppler_sailplane"
                        ],
                        "complete_top_k": len(top) == top_k,
                        "combined_top_k": "|".join(
                            score.candidate.naca for score in top
                        ),
                        "combined_top_k_families": "|".join(
                            score.candidate.family for score in top
                        ),
                        "expanded_top_k_count": len(expanded_top),
                        "expanded_top_k": "|".join(
                            score.candidate.naca for score in expanded_top
                        ),
                        "drela_ag_top_k_count": top_counts["drela_ag"],
                        "eppler_sailplane_top_k_count": top_counts[
                            "eppler_sailplane"
                        ],
                        "rank1": "" if not top else top[0].candidate.naca,
                        "rank1_family": "" if not top else top[0].candidate.family,
                        "combined_top_k_mean_Q": (
                            "" if combined_mean is None else combined_mean
                        ),
                        "naca4_top_k_mean_Q": "" if naca_mean is None else naca_mean,
                        "top_k_mean_Q_gain_over_naca4": (
                            ""
                            if combined_mean is None or naca_mean is None
                            else combined_mean - naca_mean
                        ),
                    }
                )
    return rows


def _nearest_rows(
    rows: Sequence[Mapping[str, object]], *, per_task_family: int = 5
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for task in V5_TASK_NAMES:
        task_rows = [row for row in rows if row["task"] == task]
        for family in ("drela_ag", "eppler_sailplane"):
            field = f"{family}_top_k_count"
            eligible = [
                row
                for row in task_rows
                if bool(row["complete_top_k"]) and int(row[field]) > 0
            ]
            eligible.sort(
                key=lambda row: (
                    float(row["current_envelope_distance_steps"]),
                    -int(row[field]),
                    -int(row[f"{family}_feasible_count"]),
                    float(row["target_cl"]),
                    float(row["area_center_ratio"]),
                )
            )
            for rank, row in enumerate(eligible[:per_task_family], start=1):
                output.append(
                    {
                        "task": task,
                        "family": family,
                        "proximity_rank": rank,
                        **dict(row),
                    }
                )
    return output


def _summarize(
    rows: Sequence[Mapping[str, object]],
    nearest: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    summary: dict[str, object] = {}
    for task in V5_TASK_NAMES:
        task_rows = [row for row in rows if row["task"] == task]
        family_summary: dict[str, object] = {}
        for family in ("drela_ag", "eppler_sailplane"):
            feasible_field = f"{family}_feasible_count"
            top_field = f"{family}_top_k_count"
            recommendations = [
                row
                for row in nearest
                if row["task"] == task and row["family"] == family
            ]
            closest = None
            if recommendations:
                row = recommendations[0]
                closest = {
                    "target_cl": float(row["target_cl"]),
                    "area_min_ratio": float(row["area_min_ratio"]),
                    "area_max_ratio": float(row["area_max_ratio"]),
                    "distance_from_current_envelope_steps": float(
                        row["current_envelope_distance_steps"]
                    ),
                    "family_feasible_count": int(row[feasible_field]),
                    "family_top5_count": int(row[top_field]),
                    "combined_top5": str(row["combined_top_k"]),
                }
            family_summary[family] = {
                "cells_with_any_feasible_candidate": sum(
                    int(row[feasible_field]) > 0 for row in task_rows
                ),
                "cells_with_family_entry_in_combined_top5": sum(
                    int(row[top_field]) > 0 for row in task_rows
                ),
                "closest_complete_top5_cell": closest,
            }
        summary[task] = {
            "cells_scanned": len(task_rows),
            "cells_with_complete_top5": sum(
                bool(row["complete_top_k"]) for row in task_rows
            ),
            "cells_with_any_expanded_feasible_candidate": sum(
                int(row["expanded_feasible_count"]) > 0 for row in task_rows
            ),
            "cells_with_expanded_entry_in_combined_top5": sum(
                int(row["expanded_top_k_count"]) > 0 for row in task_rows
            ),
            "families": family_summary,
        }
    return summary


def _write_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    materialized = list(rows)
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cl-min", type=float, default=0.55)
    parser.add_argument("--cl-max", type=float, default=1.40)
    parser.add_argument("--cl-step", type=float, default=0.025)
    parser.add_argument("--area-center-min", type=float, default=0.35)
    parser.add_argument("--area-center-max", type=float, default=1.50)
    parser.add_argument("--area-step", type=float, default=0.025)
    parser.add_argument("--area-width", type=float, default=0.04)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--recommendations-per-task-family", type=int, default=5)
    args = parser.parse_args()

    if args.area_width <= 0.0 or args.top_k <= 0:
        raise ValueError("area width and top-k must be positive")
    library = Path(args.library).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates, load_counts = _read_library(library)
    baseline = find_naca2412(candidates)
    cl_values = _inclusive_grid(args.cl_min, args.cl_max, args.cl_step)
    area_centres = _inclusive_grid(
        args.area_center_min, args.area_center_max, args.area_step
    )
    rows = _scan(
        candidates=candidates,
        baseline_cl=float(baseline.cl),
        baseline_area=float(baseline.area),
        cl_values=cl_values,
        area_centres=area_centres,
        area_width=float(args.area_width),
        cl_step=float(args.cl_step),
        area_step=float(args.area_step),
        top_k=int(args.top_k),
    )
    nearest = _nearest_rows(
        rows, per_task_family=int(args.recommendations_per_task_family)
    )
    grid_path = output_dir / "requirement_library_compatibility_grid.csv"
    nearest_path = output_dir / "nearest_expanded_top5_cells.csv"
    _write_csv(grid_path, rows)
    _write_csv(nearest_path, nearest)
    payload = {
        "audit_version": AUDIT_VERSION,
        "library": str(library),
        "library_sha256": _sha256(library),
        "candidate_loading": load_counts,
        "candidate_counts_by_family": dict(
            sorted(Counter(candidate.family for candidate in candidates).items())
        ),
        "baseline": {
            "airfoil": baseline.naca,
            "cl": float(baseline.cl),
            "area": float(baseline.area),
        },
        "scan": {
            "tasks": list(V5_TASK_NAMES),
            "cl_min": args.cl_min,
            "cl_max": args.cl_max,
            "cl_step": args.cl_step,
            "area_center_min": args.area_center_min,
            "area_center_max": args.area_center_max,
            "area_step": args.area_step,
            "area_width": args.area_width,
            "top_k": args.top_k,
            "grid_cells_per_task": len(cl_values) * len(area_centres),
            "total_grid_rows": len(rows),
        },
        "current_protocol_envelopes": _current_envelopes(float(baseline.cl)),
        "task_summary": _summarize(rows, nearest),
        "outputs": {
            "grid": str(grid_path),
            "nearest_expanded_top5_cells": str(nearest_path),
        },
        "interpretation_boundary": (
            "This preflight maps numerical compatibility at the fixed V5 "
            "operating condition. Nearest cells are diagnostics, not "
            "engineering requirements, protocol amendments, or authorization "
            "to widen the policy domain or train a policy."
        ),
    }
    summary_path = output_dir / "requirement_library_compatibility_summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
