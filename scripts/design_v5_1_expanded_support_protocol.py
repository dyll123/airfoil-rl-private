"""Design and audit a candidate V5.1 common/expanded-support protocol.

The compatibility grid is used only as a pre-training feasibility screen.
Common-support conditions retain a complete NACA4 Top-5 pool.  Expanded-
support conditions require at least five feasible candidates from the named
real-family-derived subset.  The two support classes are kept explicit because
the current library contains no cells with five feasible NACA4 and five
feasible expanded-family candidates simultaneously.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_v5_requirement_library_compatibility import _read_library
from src.optimization.task_aware_retrieval import (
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


DESIGN_VERSION = "task-aware-airfoil-v5.1-common-expanded-support-candidate-v1"
SPECIAL_SUPPORT = {
    "glider": {
        "family": "drela_ag",
        "target_cl_bounds": (0.65, 0.75),
        "area_center_bounds": (0.575, 0.675),
    },
    "cargo": {
        "family": "eppler_sailplane",
        "target_cl_bounds": (0.85, 1.05),
        "area_center_bounds": (1.225, 1.300),
    },
    "high_lift": {
        "family": "eppler_sailplane",
        "target_cl_bounds": (0.975, 1.15),
        "area_center_bounds": (1.250, 1.400),
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_grid(task: str) -> tuple[float, ...]:
    default = get_v5_task_profile(task).default_ld_weight
    return tuple(
        sorted(
            {
                round(max(0.10, default - 0.20), 12),
                round(default, 12),
                round(min(0.90, default + 0.20), 12),
            }
        )
    )


def _farthest_rows(
    rows: Sequence[Mapping[str, object]], count: int
) -> list[Mapping[str, object]]:
    if count <= 0 or len(rows) < count:
        raise ValueError("farthest-row selection requires at least count rows")
    ordered = sorted(
        rows,
        key=lambda row: (
            float(row["target_cl"]),
            float(row["area_center_ratio"]),
        ),
    )
    matrix = np.asarray(
        [
            [float(row["target_cl"]), float(row["area_center_ratio"])]
            for row in ordered
        ],
        dtype=float,
    )
    span = np.ptp(matrix, axis=0)
    span[span <= 1.0e-12] = 1.0
    scaled = (matrix - np.min(matrix, axis=0)) / span
    center = np.mean(scaled, axis=0)
    first = int(np.argmax(np.linalg.norm(scaled - center[None, :], axis=1)))
    selected = [first]
    minimum_distance = np.linalg.norm(scaled - scaled[first], axis=1)
    while len(selected) < count:
        minimum_distance[selected] = -1.0
        next_index = int(np.argmax(minimum_distance))
        selected.append(next_index)
        minimum_distance = np.minimum(
            minimum_distance,
            np.linalg.norm(scaled - scaled[next_index], axis=1),
        )
    return [ordered[index] for index in selected]


def _base_cells(requirements: Sequence[V5TaskRequirement]) -> list[dict[str, object]]:
    unique: dict[tuple[float, float, float], dict[str, object]] = {}
    for item in requirements:
        key = (
            round(float(item.target_cl), 12),
            round(float(item.area_min_ratio), 12),
            round(float(item.area_max_ratio), 12),
        )
        unique.setdefault(
            key,
            {
                "target_cl": float(item.target_cl),
                "area_center_ratio": float(
                    0.5 * (item.area_min_ratio + item.area_max_ratio)
                ),
                "area_min_ratio": float(item.area_min_ratio),
                "area_max_ratio": float(item.area_max_ratio),
                "source_item": item,
            },
        )
    return list(unique.values())


def _expanded_cells(
    rows: Sequence[Mapping[str, object]], *, task: str
) -> list[Mapping[str, object]]:
    design = SPECIAL_SUPPORT[task]
    family = str(design["family"])
    cl_low, cl_high = design["target_cl_bounds"]
    area_low, area_high = design["area_center_bounds"]
    feasible_field = f"{family}_feasible_count"
    selected = [
        row
        for row in rows
        if row["task"] == task
        and cl_low <= float(row["target_cl"]) <= cl_high
        and area_low <= float(row["area_center_ratio"]) <= area_high
        and str(row["complete_top_k"]).strip().lower() == "true"
        and int(row[feasible_field]) >= 5
    ]
    if len(selected) < 14:
        raise RuntimeError(
            f"{task} has only {len(selected)} eligible expanded-support cells"
        )
    return selected


def _make_item(
    *,
    task: str,
    support: str,
    phase: str,
    index: int,
    target_cl: float,
    area_min: float,
    area_max: float,
    ld_weight: float,
    baseline_cl: float,
) -> V5TaskRequirement:
    profile = get_v5_task_profile(task)
    item = V5TaskRequirement(
        condition_id=(
            f"{task}_{phase}_{support}_{index:03d}_cl{target_cl:.3f}_"
            f"a{area_min:.3f}_{area_max:.3f}_w{ld_weight:.3f}"
        ),
        task=task,
        split=f"{phase}_{support}",
        target_cl_scale=float(target_cl / baseline_cl),
        target_cl=float(target_cl),
        maximum_cl_error_rel=float(profile.maximum_cl_error_rel),
        ld_weight=float(ld_weight),
        area_weight=float(1.0 - ld_weight),
        area_min_ratio=float(area_min),
        area_max_ratio=float(area_max),
        minimum_thickness_ratio=profile.minimum_thickness_ratio,
        maximum_thickness_ratio=profile.maximum_thickness_ratio,
    )
    item.validate()
    return item


def _special_requirements(
    *,
    task: str,
    baseline_cl: float,
    current_training: Sequence[V5TaskRequirement],
    current_evaluation: Sequence[V5TaskRequirement],
    compatibility_rows: Sequence[Mapping[str, object]],
) -> tuple[list[V5TaskRequirement], list[V5TaskRequirement], list[dict[str, object]]]:
    common_training = _farthest_rows(_base_cells(current_training), 7)
    common_evaluation = _farthest_rows(_base_cells(current_evaluation), 6)
    expanded = _farthest_rows(_expanded_cells(compatibility_rows, task=task), 14)
    expanded_training = expanded[:8]
    expanded_evaluation = expanded[8:]
    weights = _weight_grid(task)
    training: list[V5TaskRequirement] = []
    evaluation: list[V5TaskRequirement] = []
    design_rows: list[dict[str, object]] = []

    train_cells = [
        *(dict(row, support="common") for row in common_training),
        *(dict(row, support="expanded") for row in expanded_training),
    ]
    train_index = 0
    for cell_index, cell in enumerate(train_cells, start=1):
        design_rows.append(
            {
                "task": task,
                "phase": "train",
                "support": cell["support"],
                "cell_index": cell_index,
                "target_cl": float(cell["target_cl"]),
                "area_min_ratio": float(cell["area_min_ratio"]),
                "area_max_ratio": float(cell["area_max_ratio"]),
            }
        )
        for weight in weights:
            train_index += 1
            training.append(
                _make_item(
                    task=task,
                    support=str(cell["support"]),
                    phase="train",
                    index=train_index,
                    target_cl=float(cell["target_cl"]),
                    area_min=float(cell["area_min_ratio"]),
                    area_max=float(cell["area_max_ratio"]),
                    ld_weight=weight,
                    baseline_cl=baseline_cl,
                )
            )

    evaluation_cells = [
        *(dict(row, support="common") for row in common_evaluation),
        *(dict(row, support="expanded") for row in expanded_evaluation),
    ]
    for index, cell in enumerate(evaluation_cells, start=1):
        weight = weights[(index - 1) % len(weights)]
        design_rows.append(
            {
                "task": task,
                "phase": "evaluation",
                "support": cell["support"],
                "cell_index": index,
                "target_cl": float(cell["target_cl"]),
                "area_min_ratio": float(cell["area_min_ratio"]),
                "area_max_ratio": float(cell["area_max_ratio"]),
            }
        )
        evaluation.append(
            _make_item(
                task=task,
                support=str(cell["support"]),
                phase="evaluation",
                index=index,
                target_cl=float(cell["target_cl"]),
                area_min=float(cell["area_min_ratio"]),
                area_max=float(cell["area_max_ratio"]),
                ld_weight=weight,
                baseline_cl=baseline_cl,
            )
        )
    return training, evaluation, design_rows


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


def _audit(
    requirements: Sequence[V5TaskRequirement], *, candidates, baseline_area: float
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in requirements:
        ranking = rank_candidates_q_aligned(
            candidates, item.as_dict(), baseline_area=baseline_area
        )
        feasible = [score for score in ranking if score.selection_tier >= 3]
        top = feasible[:5]
        counts = Counter(score.candidate.family for score in feasible)
        top_counts = Counter(score.candidate.family for score in top)
        support = "expanded" if "_expanded" in item.split else "common"
        relevant_family = SPECIAL_SUPPORT.get(item.task, {}).get("family", "")
        rows.append(
            {
                "condition_id": item.condition_id,
                "task": item.task,
                "phase": "train" if item.split.startswith("train") else "evaluation",
                "support": support,
                "target_cl": item.target_cl,
                "area_min_ratio": item.area_min_ratio,
                "area_max_ratio": item.area_max_ratio,
                "ld_weight": item.ld_weight,
                "total_feasible_count": len(feasible),
                "naca4_feasible_count": counts["naca4"],
                "drela_ag_feasible_count": counts["drela_ag"],
                "eppler_sailplane_feasible_count": counts["eppler_sailplane"],
                "complete_top5": len(top) == 5,
                "top5": "|".join(score.candidate.naca for score in top),
                "top5_families": "|".join(score.candidate.family for score in top),
                "relevant_expanded_family": relevant_family,
                "relevant_family_feasible_count": (
                    0 if not relevant_family else counts[str(relevant_family)]
                ),
                "relevant_family_top5_count": (
                    0 if not relevant_family else top_counts[str(relevant_family)]
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compatibility-grid", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    grid_path = Path(args.compatibility_grid).expanduser().resolve()
    library_path = Path(args.library).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with grid_path.open("r", encoding="utf-8-sig", newline="") as handle:
        compatibility_rows = list(csv.DictReader(handle))
    candidates, loading = _read_library(library_path)
    baseline = find_naca2412(candidates)
    current_training = build_v5_training_requirements(baseline.cl)
    current_evaluation = build_v5_evaluation_requirements(baseline.cl)
    training: list[V5TaskRequirement] = []
    evaluation: list[V5TaskRequirement] = []
    design_rows: list[dict[str, object]] = []

    for task in V5_TASK_NAMES:
        task_training = [item for item in current_training if item.task == task]
        task_evaluation = [item for item in current_evaluation if item.task == task]
        if task in SPECIAL_SUPPORT:
            new_training, new_evaluation, selected = _special_requirements(
                task=task,
                baseline_cl=baseline.cl,
                current_training=task_training,
                current_evaluation=task_evaluation,
                compatibility_rows=compatibility_rows,
            )
            training.extend(new_training)
            evaluation.extend(new_evaluation)
            design_rows.extend(selected)
        else:
            training.extend(
                replace(item, split="train_common") for item in task_training
            )
            evaluation.extend(
                replace(item, split=f"evaluation_common_{item.split}")
                for item in task_evaluation
            )

    if len(training) != 240 or len(evaluation) != 72:
        raise AssertionError(
            f"candidate protocol must contain 240/72 conditions, got "
            f"{len(training)}/{len(evaluation)}"
        )
    numeric_train = {
        (
            item.task,
            round(item.target_cl, 12),
            round(item.area_min_ratio, 12),
            round(item.area_max_ratio, 12),
            round(item.ld_weight, 12),
        )
        for item in training
    }
    numeric_eval = {
        (
            item.task,
            round(item.target_cl, 12),
            round(item.area_min_ratio, 12),
            round(item.area_max_ratio, 12),
            round(item.ld_weight, 12),
        )
        for item in evaluation
    }
    overlap = numeric_train & numeric_eval
    if overlap:
        raise AssertionError(f"training/evaluation overlap contains {len(overlap)} cells")

    audit_rows = _audit(
        [*training, *evaluation],
        candidates=candidates,
        baseline_area=baseline.area,
    )
    all_complete = all(bool(row["complete_top5"]) for row in audit_rows)
    common_naca_complete = all(
        int(row["naca4_feasible_count"]) >= 5
        for row in audit_rows
        if row["support"] == "common"
    )
    expanded_family_complete = all(
        int(row["relevant_family_feasible_count"]) >= 5
        for row in audit_rows
        if row["support"] == "expanded"
    )
    requirement_rows = [
        {"phase": "training", **item.as_dict()} for item in training
    ] + [{"phase": "evaluation", **item.as_dict()} for item in evaluation]
    _write_csv(output_dir / "candidate_requirements.csv", requirement_rows)
    _write_csv(output_dir / "candidate_condition_cells.csv", design_rows)
    _write_csv(output_dir / "candidate_retrieval_audit.csv", audit_rows)

    counts_by_task_phase_support: Counter[str] = Counter()
    for row in audit_rows:
        counts_by_task_phase_support[
            f"{row['task']}__{row['phase']}__{row['support']}"
        ] += 1
    payload = {
        "design_version": DESIGN_VERSION,
        "state": "candidate_preflight",
        "inputs": {
            "compatibility_grid": str(grid_path),
            "compatibility_grid_sha256": _sha256(grid_path),
            "library": str(library_path),
            "library_sha256": _sha256(library_path),
        },
        "candidate_loading": loading,
        "counts": {
            "training": len(training),
            "evaluation": len(evaluation),
            "by_task_phase_support": dict(sorted(counts_by_task_phase_support.items())),
        },
        "special_support_design": SPECIAL_SUPPORT,
        "gates": {
            "all_conditions_complete_top5": all_complete,
            "common_conditions_have_five_naca4": common_naca_complete,
            "expanded_conditions_have_five_relevant_family": expanded_family_complete,
            "training_evaluation_numeric_overlap": len(overlap),
        },
        "ready_for_parameter_domain_preflight": bool(
            all_complete and common_naca_complete and expanded_family_complete and not overlap
        ),
        "comparison_boundary": (
            "Common-support conditions retain the NACA4 comparison. Expanded-support "
            "conditions quantify coverage extension and are not interpreted as a "
            "same-support NACA4-versus-expanded ranking comparison."
        ),
        "formal_status": (
            "No training or evaluation result may be reported from this candidate "
            "protocol until the policy support-domain audit passes and a new protocol "
            "hash is frozen before training."
        ),
        "training_requirements": [item.as_dict() for item in training],
        "evaluation_requirements": [item.as_dict() for item in evaluation],
    }
    summary_path = output_dir / "candidate_protocol_v5_1.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: payload[key] for key in (
                "design_version",
                "state",
                "counts",
                "gates",
                "ready_for_parameter_domain_preflight",
                "comparison_boundary",
            )},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
