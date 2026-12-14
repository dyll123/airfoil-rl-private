"""Rank a small synthetic CST library offline. No solver or experiment files needed."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from scripts.pilot_naca4_area_first_selector import fit_naca4, params_to_coords, polygon_area
from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase, rank_candidates_q_aligned
from src.optimization.task_profiles import V5_TASK_PROFILES


def synthetic_library(path: Path) -> float:
    """Use fitted shapes and invented coefficients to exercise ranking only."""
    reference = polygon_area(params_to_coords(fit_naca4(.02, .4, .12)[0]))
    rows = []
    for i in range(30):
        family = ("demo-a", "demo-b", "demo-c")[i % 3]
        thickness = .123 + .001 * (i % 5)
        params, _ = fit_naca4(.056 + i * .0007, .4, thickness)
        area = polygon_area(params_to_coords(params))
        cl = .791 + .001 * (i % 5)
        ld = 75.0 + (7 * i) % 31
        rows.append(dict(
            naca=f"demo-{i:02d}", family=family, params=json.dumps(params.tolist()),
            t=thickness, area=area, area_ratio_to_naca2412=area / reference,
            cl=cl, cd=cl / ld, ld=ld, aero_valid=True, geometry_valid=True,
        ))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return reference


def demo_requirement(task: str, target_cl: float) -> dict:
    profile = V5_TASK_PROFILES[task]
    return dict(
        task=task, target_cl=target_cl, maximum_cl_error_rel=profile.maximum_cl_error_rel,
        ld_weight=profile.default_ld_weight, area_weight=profile.default_area_weight,
        minimum_thickness_ratio=profile.minimum_thickness_ratio,
        maximum_thickness_ratio=profile.maximum_thickness_ratio,
        area_min_ratio=.99, area_max_ratio=1.06,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(V5_TASK_PROFILES), default="cruise")
    parser.add_argument("--target-cl", type=float, default=.80)
    args = parser.parse_args()
    if not 0 < args.target_cl < float("inf"):
        parser.error("--target-cl must be finite and positive")
    requirement = demo_requirement(args.task, args.target_cl)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic.csv"
        area = synthetic_library(path)
        database = TaskAwareRetrievalDatabase(path, require_current_bounds=False)
        ranking = rank_candidates_q_aligned(database.candidates, requirement, baseline_area=area)
    eligible = [item for item in ranking if item.selection_tier >= 3]
    print(f"Synthetic data only | {args.task} | CL target {args.target_cl:g}")
    print(f"Feasible candidates: {len(eligible)}/{len(ranking)}")
    for rank, item in enumerate(eligible[:5], 1):
        print(f"{rank}. {item.candidate.naca}  CL {item.candidate.cl:.3f}  Q {item.design_score:.3f}")


if __name__ == "__main__":
    main()
