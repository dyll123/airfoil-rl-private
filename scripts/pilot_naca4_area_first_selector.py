"""Continuous NACA 4-parameter database and area-first warm-start selector.

The default analytical surrogate is useful for a quick coverage pilot. Use
``--solver xfoil`` for a formal server-side database; surrogate fallback is
then disabled and individual XFOIL failures are retained in the database.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.aerodynamics.aero_coefficients import AeroSolver


CST_ORDER = 6
N_WEIGHTS = CST_ORDER + 1
POINTS_PER_SIDE = 121
AREA_REWARD_LOW = 30.0
AREA_REWARD_HIGH = 50.0
AREA_REWARD_OUTSIDE_MAX = 25.0
AREA_GATE_MIN = 0.05
AREA_SCORE_SCALE = 1.0
LD_LOG_Q05 = 3.90
LD_LOG_Q95 = 4.80
CL_RECOVERABLE_TIGHT = 0.05
CL_RECOVERABLE_LOOSE = 0.10


def class_function(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - np.clip(x, 0.0, 1.0))


def bernstein_basis(x: np.ndarray) -> np.ndarray:
    basis = []
    for index in range(N_WEIGHTS):
        coeff = math.comb(CST_ORDER, index)
        basis.append(coeff * x**index * (1.0 - x) ** (CST_ORDER - index))
    return np.asarray(basis, dtype=float)


def fit_surface_cst(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    matrix = class_function(x)[:, None] * bernstein_basis(x).T
    weights, *_ = np.linalg.lstsq(matrix, y, rcond=None)
    return weights.astype(float)


def cst_surface(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    return class_function(x) * (np.asarray(weights, dtype=float) @ bernstein_basis(x))


def naca4_surfaces(m: float, p: float, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta = np.linspace(0.0, np.pi, POINTS_PER_SIDE)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.maximum(x, 1e-8))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if m > 0.0 and 0.0 < p < 1.0:
        forward = x < p
        aft = ~forward
        yc[forward] = m / p**2 * (2.0 * p * x[forward] - x[forward] ** 2)
        dyc_dx[forward] = 2.0 * m / p**2 * (p - x[forward])
        yc[aft] = m / (1.0 - p) ** 2 * (
            (1.0 - 2.0 * p) + 2.0 * p * x[aft] - x[aft] ** 2
        )
        dyc_dx[aft] = 2.0 * m / (1.0 - p) ** 2 * (p - x[aft])
    theta = np.arctan(dyc_dx)
    upper = yc + yt * np.cos(theta)
    lower = yc - yt * np.cos(theta)
    return x, upper, lower


def fit_naca4(m: float, p: float, t: float) -> tuple[np.ndarray, dict[str, float]]:
    x, upper, lower = naca4_surfaces(m, p, t)
    upper_weights = fit_surface_cst(x, upper)
    lower_weights = fit_surface_cst(x, lower)
    params = np.concatenate([upper_weights, lower_weights]).astype(float)
    upper_fit = cst_surface(upper_weights, x)
    lower_fit = cst_surface(lower_weights, x)
    errors = np.concatenate([upper_fit - upper, lower_fit - lower])
    thickness = upper_fit - lower_fit
    metrics = {
        "fit_rmse": float(np.sqrt(np.mean(errors**2))),
        "fit_max_abs": float(np.max(np.abs(errors))),
        "min_fitted_thickness": float(np.min(thickness[1:-1])),
    }
    return params, metrics


def params_to_coords(params: np.ndarray) -> np.ndarray:
    beta = np.linspace(0.0, np.pi, POINTS_PER_SIDE)
    x = 0.5 * (1.0 - np.cos(beta))
    upper = cst_surface(params[:N_WEIGHTS], x)
    lower = cst_surface(params[N_WEIGHTS:], x)
    return np.column_stack(
        [
            np.concatenate([x[::-1], x[1:]]),
            np.concatenate([upper[::-1], lower[1:]]),
        ]
    )


def polygon_area(coords: np.ndarray) -> float:
    arr = np.asarray(coords, dtype=float)
    x = np.r_[arr[:, 0], arr[0, 0]]
    y = np.r_[arr[:, 1], arr[0, 1]]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])))


def ld_quality(ld_value: float) -> float:
    if not np.isfinite(ld_value) or ld_value <= 0.0:
        return 0.0
    value = (np.log1p(ld_value) - LD_LOG_Q05) / (LD_LOG_Q95 - LD_LOG_Q05)
    return float(np.clip(value, 0.0, 1.0))


def area_components(area: float, area_min: float, area_max: float) -> dict[str, float | bool]:
    interval = max(area_max - area_min, 1e-8)
    half_width = max(0.5 * interval, 1e-8)
    center = 0.5 * (area_min + area_max)
    constraint_coordinate = (area - center) / half_width
    distance_outside = max(0.0, abs(constraint_coordinate) - 1.0)
    feasible = bool(abs(constraint_coordinate) <= 1.0 + 1e-12)
    gate = AREA_GATE_MIN + (1.0 - AREA_GATE_MIN) * np.exp(
        -((distance_outside / AREA_SCORE_SCALE) ** 2)
    )
    position = float(np.clip((area - area_min) / interval, 0.0, 1.0))
    if feasible:
        q_area = AREA_REWARD_LOW + (AREA_REWARD_HIGH - AREA_REWARD_LOW) * position
    else:
        q_area = AREA_REWARD_OUTSIDE_MAX * gate
    quality = float(
        np.clip(
            (q_area - AREA_REWARD_LOW) / (AREA_REWARD_HIGH - AREA_REWARD_LOW),
            0.0,
            1.0,
        )
    )
    return {
        "area_feasible": feasible,
        "area_position": position,
        "area_distance_outside": float(distance_outside),
        "gate_area": float(gate),
        "q_area": float(q_area),
        "area_quality": quality,
    }


def naca_label(
    camber_percent: float,
    position_percent: float,
    thickness_percent: float,
) -> str:
    camber_is_digit = abs(camber_percent - round(camber_percent)) <= 1e-12
    position_digit = position_percent / 10.0
    position_is_digit = abs(position_digit - round(position_digit)) <= 1e-12
    thickness_is_integer = abs(thickness_percent - round(thickness_percent)) <= 1e-12
    if camber_is_digit and position_is_digit and thickness_is_integer:
        return (
            f"{int(round(camber_percent))}{int(round(position_digit))}"
            f"{int(round(thickness_percent)):02d}"
        )
    return (
        f"NACA4_m{camber_percent:04.2f}_p{position_percent:05.2f}"
        f"_t{thickness_percent:05.2f}"
    )


def naca_grid(
    camber_values_percent: list[float],
    position_values_percent: list[float],
    thickness_min_percent: float,
    thickness_max_percent: float,
    thickness_step_percent: float,
) -> Iterable[tuple[str, float, float, float]]:
    thickness_values = np.arange(
        thickness_min_percent,
        thickness_max_percent + 0.5 * thickness_step_percent,
        thickness_step_percent,
    )
    if any(abs(value) <= 1e-12 for value in camber_values_percent):
        for thickness_percent in thickness_values:
            yield (
                naca_label(0.0, 0.0, float(thickness_percent)),
                0.0,
                0.0,
                float(thickness_percent) / 100.0,
            )
    camber_values = sorted(
        {
            float(value)
            for value in camber_values_percent
            if abs(float(value)) > 1e-12
        }
    )
    for camber_percent in camber_values:
        for position_percent in position_values_percent:
            for thickness_percent in thickness_values:
                yield (
                    naca_label(
                        float(camber_percent),
                        float(position_percent),
                        float(thickness_percent),
                    ),
                    float(camber_percent) / 100.0,
                    float(position_percent) / 100.0,
                    float(thickness_percent) / 100.0,
                )


def selection_tier(area_feasible: bool, cl_error_abs: float) -> int:
    if area_feasible and cl_error_abs <= CL_RECOVERABLE_TIGHT:
        return 3
    if area_feasible and cl_error_abs <= CL_RECOVERABLE_LOOSE:
        return 2
    if area_feasible:
        return 1
    return 0


def rank_candidates(
    database: list[dict],
    *,
    target_cl: float,
    area_min: float,
    area_max: float,
    compatible_only: bool,
) -> list[dict]:
    ranked = []
    for raw in database:
        if not bool(raw.get("geometry_valid", False)) or not bool(
            raw.get("aero_valid", False)
        ):
            continue
        if compatible_only and not bool(raw["within_current_param_bounds"]):
            continue
        row = dict(raw)
        area_data = area_components(float(row["area"]), area_min, area_max)
        cl_error_abs = abs((float(row["cl"]) - target_cl) / max(abs(target_cl), 1e-8))
        tier = selection_tier(bool(area_data["area_feasible"]), cl_error_abs)
        row.update(area_data)
        row["target_cl"] = float(target_cl)
        row["cl_error_abs"] = float(cl_error_abs)
        row["selection_tier"] = int(tier)
        row["selection_key"] = [
            int(tier),
            float(row["q_area"]),
            -float(cl_error_abs),
            float(row["ld_quality"]),
        ]
        ranked.append(row)
    ranked.sort(
        key=lambda row: (
            int(row["selection_tier"]),
            float(row["q_area"]),
            -float(row["cl_error_abs"]),
            float(row["ld_quality"]),
            str(row["naca"]),
        ),
        reverse=True,
    )
    return ranked


def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(json_safe(row))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results/naca4_area_first_pilot",
        help="Directory for the exploratory database and selector report.",
    )
    parser.add_argument(
        "--thickness-step-percent",
        type=float,
        default=2.0,
        help="NACA thickness grid step in percent chord; use 0.25 for a dense continuous-family pilot.",
    )
    parser.add_argument("--thickness-min-percent", type=float, default=8.0)
    parser.add_argument("--thickness-max-percent", type=float, default=24.0)
    parser.add_argument(
        "--camber-values-percent",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        help="Maximum-camber values in percent chord; floating-point values are allowed.",
    )
    parser.add_argument(
        "--position-values-percent",
        type=float,
        nargs="+",
        default=[20.0, 30.0, 40.0, 50.0, 60.0],
        help="Maximum-camber locations in percent chord; floating-point values are allowed.",
    )
    parser.add_argument(
        "--solver",
        choices=("surrogate", "xfoil"),
        default="surrogate",
        help="Use xfoil for formal data; surrogate is for coverage testing only.",
    )
    parser.add_argument("--alpha", type=float, default=4.0)
    parser.add_argument("--reynolds", type=float, default=1.0e6)
    parser.add_argument("--mach", type=float, default=0.0)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from naca4_database_progress.jsonl in the output directory.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.thickness_step_percent) or args.thickness_step_percent <= 0.0:
        raise ValueError("--thickness-step-percent must be finite and positive")
    if args.thickness_max_percent < args.thickness_min_percent:
        raise ValueError("--thickness-max-percent must be >= --thickness-min-percent")
    if not args.camber_values_percent or any(
        value < 0.0 or value > 9.0 for value in args.camber_values_percent
    ):
        raise ValueError(
            "--camber-values-percent must contain values from 0 through 9"
        )
    if not args.position_values_percent or any(
        value <= 0.0 or value >= 100.0 for value in args.position_values_percent
    ):
        raise ValueError(
            "--position-values-percent must contain values strictly between 0 and 100"
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "naca4_database_progress.jsonl"
    if progress_path.exists() and not args.resume:
        raise FileExistsError(
            f"{progress_path} already exists; use --resume or choose a new --output-dir"
        )

    formal_xfoil = args.solver == "xfoil"
    solver = AeroSolver(
        preferred_solver=str(args.solver),
        allow_surrogate=not formal_xfoil,
    )
    if formal_xfoil and not bool(solver.solvers.get("xfoil", False)):
        raise RuntimeError(
            "XFOIL was requested but the 'xfoil' executable is unavailable on PATH"
        )
    baseline_params, baseline_fit = fit_naca4(0.02, 0.4, 0.12)
    baseline_coords = params_to_coords(baseline_params)
    baseline_aero = solver.analyze_coords(
        baseline_coords,
        alpha=float(args.alpha),
        reynolds=float(args.reynolds),
        mach=float(args.mach),
    )
    baseline_area = polygon_area(baseline_coords)

    param_low = baseline_params - 0.08
    param_high = baseline_params + 0.08
    param_low[N_WEIGHTS - 1] = max(param_low[N_WEIGHTS - 1], -0.01)
    param_high[-1] = min(param_high[-1], 0.01)

    database = []
    if args.resume and progress_path.exists():
        with progress_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    database.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL progress record at line {line_number}"
                    ) from exc
    processed_naca = {str(row["naca"]) for row in database}
    grid = list(
        naca_grid(
            list(args.camber_values_percent),
            list(args.position_values_percent),
            float(args.thickness_min_percent),
            float(args.thickness_max_percent),
            float(args.thickness_step_percent),
        )
    )
    for candidate_index, (naca, m, p, t) in enumerate(grid, start=1):
        if naca in processed_naca:
            continue
        params, fit_metrics = fit_naca4(m, p, t)
        coords = params_to_coords(params)
        try:
            aero = solver.analyze_coords(
                coords,
                alpha=float(args.alpha),
                reynolds=float(args.reynolds),
                mach=float(args.mach),
            )
            aero_valid = bool(
                aero.converged
                and np.isfinite(aero.cl)
                and np.isfinite(aero.cd)
                and np.isfinite(aero.ld)
                and aero.cd > 0.0
            )
            aero_failure_reason = ""
        except Exception as exc:
            aero = None
            aero_valid = False
            aero_failure_reason = f"{type(exc).__name__}: {exc}"
        clipped = np.clip(params, param_low, param_high)
        row = {
                "naca": naca,
                "m": float(m),
                "p": float(p),
                "t": float(t),
                "params": json.dumps(params.tolist(), separators=(",", ":")),
                "area": polygon_area(coords),
                "area_ratio_to_naca2412": polygon_area(coords) / baseline_area,
                "cl": float(aero.cl) if aero is not None else float("nan"),
                "cd": float(aero.cd) if aero is not None else float("nan"),
                "ld": float(aero.ld) if aero is not None else float("nan"),
                "ld_quality": ld_quality(float(aero.ld)) if aero is not None else 0.0,
                "aero_source": str(aero.source) if aero is not None else "failed",
                "aero_valid": bool(aero_valid),
                "aero_failure_reason": str(aero_failure_reason),
                "within_current_param_bounds": bool(
                    np.all(params >= param_low - 1e-12)
                    and np.all(params <= param_high + 1e-12)
                ),
                "clip_l2": float(np.linalg.norm(params - clipped)),
                "fit_rmse": float(fit_metrics["fit_rmse"]),
                "fit_max_abs": float(fit_metrics["fit_max_abs"]),
                "min_fitted_thickness": float(fit_metrics["min_fitted_thickness"]),
                "geometry_valid": bool(fit_metrics["min_fitted_thickness"] >= -1e-8),
            }
        database.append(row)
        processed_naca.add(str(naca))
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(json_safe(row), ensure_ascii=False) + "\n")
        if args.progress_every > 0 and (
            candidate_index % int(args.progress_every) == 0
            or candidate_index == len(grid)
        ):
            valid_so_far = sum(bool(row["aero_valid"]) for row in database)
            print(
                f"Evaluated {candidate_index}/{len(grid)} candidates; "
                f"aerodynamically valid={valid_so_far}",
                flush=True,
            )

    selectable_database = [
        row
        for row in database
        if bool(row["geometry_valid"]) and bool(row["aero_valid"])
    ]
    baseline_row = next(row for row in selectable_database if row["naca"] == "2412")
    conditions = []
    for cl_scale in (0.92, 1.00, 1.08):
        for area_min_ratio, area_max_ratio in (
            (1.00, 1.02),
            (1.01, 1.03),
            (1.02, 1.04),
        ):
            conditions.append(
                {
                    "condition_id": (
                        f"cl{cl_scale:.2f}_area{area_min_ratio:.2f}_{area_max_ratio:.2f}"
                    ),
                    "cl_scale": float(cl_scale),
                    "target_cl": float(baseline_aero.cl * cl_scale),
                    "area_min_ratio": float(area_min_ratio),
                    "area_max_ratio": float(area_max_ratio),
                    "area_min": float(baseline_area * area_min_ratio),
                    "area_max": float(baseline_area * area_max_ratio),
                }
            )

    selection_rows = []
    condition_summaries = []
    for condition in conditions:
        baseline_area_data = area_components(
            float(baseline_row["area"]),
            float(condition["area_min"]),
            float(condition["area_max"]),
        )
        baseline_cl_error = abs(
            (float(baseline_row["cl"]) - float(condition["target_cl"]))
            / max(abs(float(condition["target_cl"])), 1e-8)
        )
        scopes = (("all_valid", False), ("current_bounds", True))
        scope_summaries = {}
        for scope_name, compatible_only in scopes:
            ranked = rank_candidates(
                selectable_database,
                target_cl=float(condition["target_cl"]),
                area_min=float(condition["area_min"]),
                area_max=float(condition["area_max"]),
                compatible_only=compatible_only,
            )
            top_rows = ranked[:5]
            for rank, row in enumerate(top_rows, start=1):
                selection_rows.append(
                    {
                        **condition,
                        "scope": scope_name,
                        "rank": int(rank),
                        **row,
                    }
                )
            best = top_rows[0] if top_rows else None
            scope_summaries[scope_name] = {
                "candidate_count": len(ranked),
                "selected": None
                if best is None
                else {
                    key: json_safe(best[key])
                    for key in (
                        "naca",
                        "selection_tier",
                        "q_area",
                        "area_quality",
                        "area_position",
                        "area_ratio_to_naca2412",
                        "cl",
                        "cl_error_abs",
                        "ld",
                        "ld_quality",
                        "within_current_param_bounds",
                        "clip_l2",
                    )
                },
                "top5": [row["naca"] for row in top_rows],
            }
        condition_summaries.append(
            {
                **condition,
                "baseline_naca2412": {
                    "q_area": float(baseline_area_data["q_area"]),
                    "area_quality": float(baseline_area_data["area_quality"]),
                    "area_position": float(baseline_area_data["area_position"]),
                    "cl_error_abs": float(baseline_cl_error),
                    "ld": float(baseline_row["ld"]),
                    "ld_quality": float(baseline_row["ld_quality"]),
                },
                "selection": scope_summaries,
            }
        )

    compatible_count = sum(
        bool(row["within_current_param_bounds"]) for row in selectable_database
    )
    failed_count = sum(not bool(row["aero_valid"]) for row in database)
    summary = {
        "protocol": (
            "formal-xfoil-area-first-v1"
            if formal_xfoil
            else "exploratory-surrogate-area-first-v1"
        ),
        "warning": (
            ""
            if formal_xfoil
            else (
                "Exploratory selector validation only. Aerodynamics use the "
                "analytical surrogate."
            )
        ),
        "operating_condition": {
            "alpha": float(args.alpha),
            "reynolds": float(args.reynolds),
            "mach": float(args.mach),
            "solver": str(args.solver),
        },
        "database": {
            "candidate_count": len(database),
            "selectable_candidate_count": len(selectable_database),
            "aero_failure_count": int(failed_count),
            "current_bounds_compatible_count": int(compatible_count),
            "current_bounds_compatible_fraction": float(
                compatible_count / max(len(selectable_database), 1)
            ),
            "naca_grid": {
                "camber_values_percent": list(args.camber_values_percent),
                "position_values_percent": list(args.position_values_percent),
                "thickness_min_percent": float(args.thickness_min_percent),
                "thickness_max_percent": float(args.thickness_max_percent),
                "thickness_step_percent": float(args.thickness_step_percent),
            },
            "aero_source": str(args.solver),
        },
        "baseline_naca2412": {
            "area": float(baseline_area),
            "cl": float(baseline_aero.cl),
            "cd": float(baseline_aero.cd),
            "ld": float(baseline_aero.ld),
            "fit": baseline_fit,
        },
        "selector": {
            "priority": [
                "area-and-tight-CL tier",
                "area-and-loose-CL tier",
                "area-feasible tier",
                "q_area descending",
                "CL error ascending",
                "L/D quality descending",
            ],
            "tight_cl_error": CL_RECOVERABLE_TIGHT,
            "loose_cl_error": CL_RECOVERABLE_LOOSE,
        },
        "conditions": condition_summaries,
    }

    database_fields = [
        "naca",
        "m",
        "p",
        "t",
        "area",
        "area_ratio_to_naca2412",
        "cl",
        "cd",
        "ld",
        "ld_quality",
        "aero_source",
        "aero_valid",
        "aero_failure_reason",
        "within_current_param_bounds",
        "clip_l2",
        "fit_rmse",
        "fit_max_abs",
        "min_fitted_thickness",
        "geometry_valid",
        "params",
    ]
    selection_fields = [
        "condition_id",
        "cl_scale",
        "target_cl",
        "area_min_ratio",
        "area_max_ratio",
        "scope",
        "rank",
        "naca",
        "selection_tier",
        "q_area",
        "area_quality",
        "area_position",
        "area_ratio_to_naca2412",
        "cl",
        "cl_error_abs",
        "ld",
        "ld_quality",
        "within_current_param_bounds",
        "clip_l2",
    ]
    write_csv(output_dir / "naca4_database.csv", database, database_fields)
    write_csv(output_dir / "area_first_top5.csv", selection_rows, selection_fields)
    with (output_dir / "pilot_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(json_safe(summary), handle, ensure_ascii=False, indent=2)

    print(
        f"Generated candidates: {len(database)}; "
        f"selectable={len(selectable_database)}; aero failures={failed_count}"
    )
    print(
        "Compatible with current NACA2412-centred bounds: "
        f"{compatible_count}/{len(selectable_database)} "
        f"({100.0 * compatible_count / max(len(selectable_database), 1):.1f}%)"
    )
    print(
        f"Baseline NACA2412: area={baseline_area:.6f}, "
        f"Cl={baseline_aero.cl:.4f}, L/D={baseline_aero.ld:.2f}"
    )
    for item in condition_summaries:
        selected_all = item["selection"]["all_valid"]["selected"]
        selected_compatible = item["selection"]["current_bounds"]["selected"]
        baseline_data = item["baseline_naca2412"]
        print(
            f"{item['condition_id']}: baseline qA={baseline_data['q_area']:.2f}; "
            f"all={selected_all['naca']} qA={selected_all['q_area']:.2f}, "
            f"Clerr={100.0 * selected_all['cl_error_abs']:.1f}%; "
            f"bounded={selected_compatible['naca']} "
            f"qA={selected_compatible['q_area']:.2f}, "
            f"Clerr={100.0 * selected_compatible['cl_error_abs']:.1f}%"
        )
    print(f"Wrote pilot outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
