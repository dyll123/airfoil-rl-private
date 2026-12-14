"""Shared deterministic evaluation helpers for the continuous benchmark."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from src.optimization.continuous_benchmark import finite_float


def resolve_checkpoint(models_root: str | Path, seed: int, timestep: int) -> Path:
    """Resolve one formal training checkpoint without silently choosing among files."""

    checkpoint_dir = Path(models_root) / f"seed_{int(seed)}" / "checkpoints"
    exact = checkpoint_dir / f"ppo_airfoil_conditional_film_{int(timestep)}_steps.zip"
    if exact.exists():
        return exact.resolve()
    matches = sorted(checkpoint_dir.glob(f"*_{int(timestep)}_steps.zip"))
    if len(matches) == 1:
        return matches[0].resolve()
    if not matches:
        raise FileNotFoundError(f"No {timestep}-step checkpoint found under {checkpoint_dir}")
    raise RuntimeError(f"Ambiguous {timestep}-step checkpoint under {checkpoint_dir}: {matches}")


def engineering_success(design: Mapping[str, Any] | None, *, q_area_floor: float = 49.0) -> bool:
    if not isinstance(design, Mapping):
        return False
    ld = finite_float(design.get("ld_mean"))
    cl_error = finite_float(design.get("cl_error_rel"))
    q_area = finite_float(design.get("q_area"))
    aero_valid = bool(design.get("aero_valid", math.isfinite(ld)))
    return bool(
        aero_valid
        and math.isfinite(ld)
        and math.isfinite(cl_error)
        and abs(cl_error) <= 0.02
        and math.isfinite(q_area)
        and q_area >= float(q_area_floor)
    )


def select_policy_design(result: Mapping[str, Any], *, q_area_floor: float = 49.0) -> tuple[Dict[str, Any], bool]:
    """Select by the formal design score, never by best-of-N rollout performance."""

    trajectory = [dict(row) for row in result.get("trajectory", []) if isinstance(row, Mapping)]
    successful = [row for row in trajectory if engineering_success(row, q_area_floor=q_area_floor)]
    candidates = successful or trajectory
    if not candidates:
        fallback = result.get("reported_best_design") or result.get("final_design") or {}
        design = dict(fallback) if isinstance(fallback, Mapping) else {}
        return design, engineering_success(design, q_area_floor=q_area_floor)
    design = max(
        candidates,
        key=lambda row: (
            finite_float(row.get("reward"), -float("inf")),
            finite_float(row.get("ld_mean"), -float("inf")),
            finite_float(row.get("q_area"), -float("inf")),
            -int(row.get("step", 10**9)),
        ),
    )
    return dict(design), bool(successful)


def policy_result_row(
    *,
    condition_row: Mapping[str, Any],
    training_seed: int,
    checkpoint_timestep: int,
    checkpoint_path: str | Path,
    result: Mapping[str, Any],
    solver_calls: int,
    environment_initialization_calls: int = 0,
    q_area_floor: float = 49.0,
) -> Dict[str, Any]:
    design, success = select_policy_design(result, q_area_floor=q_area_floor)
    trajectory = list(result.get("trajectory") or [])
    invalid_steps = sum(
        1
        for row in trajectory
        if isinstance(row, Mapping)
        and not bool(row.get("aero_valid", math.isfinite(finite_float(row.get("ld_mean")))))
    )
    return {
        "condition_id": condition_row["condition_id"],
        "source_condition_id": condition_row.get("source_condition_id", ""),
        "split": condition_row["split"],
        "regime": condition_row["regime"],
        "extrapolated_variables": condition_row.get("extrapolated_variables", ""),
        "cl_scale": float(condition_row["cl_scale"]),
        "target_cl": float(condition_row["target_cl"]),
        "ld_ratio": float(condition_row["ld_ratio"]),
        "area_weight": float(condition_row["area"]),
        "area_min_ratio": float(condition_row["area_min_ratio"]),
        "area_max_ratio": float(condition_row["area_max_ratio"]),
        "training_seed": int(training_seed),
        "checkpoint_timestep": int(checkpoint_timestep),
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "deterministic": True,
        "random_start": False,
        "rollout_steps": int(len(trajectory)),
        "environment_initialization_aero_calls": int(environment_initialization_calls),
        "aero_solver_calls": int(solver_calls),
        "invalid_aero_steps": int(invalid_steps),
        "engineering_success": bool(success),
        "selection_protocol": "max_design_score_within_single_deterministic_rollout",
        "selected_step": int(design.get("step", 0)) if design else None,
        "design_score": finite_float(design.get("reward"), finite_float(design.get("reward_unclipped"))),
        "cl": finite_float(design.get("cl_cruise")),
        "cd": finite_float(design.get("cd_cruise")),
        "ld": finite_float(design.get("ld_mean")),
        "cl_error_rel": finite_float(design.get("cl_error_rel")),
        "q_area": finite_float(design.get("q_area")),
        "area_value": finite_float(design.get("area")),
        "params": design.get("params"),
        "episode_reward": finite_float(result.get("episode_reward")),
    }


def checkpoint_summary(rows: Sequence[Mapping[str, Any]], timestep: int) -> Dict[str, Any]:
    success = np.asarray([bool(row.get("engineering_success", False)) for row in rows], dtype=float)
    design_scores = np.asarray([finite_float(row.get("design_score")) for row in rows], dtype=float)
    design_scores = design_scores[np.isfinite(design_scores)]
    return {
        "checkpoint_timestep": int(timestep),
        "n_rollouts": int(len(rows)),
        "engineering_success_rate": float(np.mean(success)) if success.size else 0.0,
        "median_design_score": float(np.median(design_scores)) if design_scores.size else -float("inf"),
        "q05_design_score": float(np.quantile(design_scores, 0.05)) if design_scores.size else -float("inf"),
        "total_aero_solver_calls": int(sum(int(row.get("aero_solver_calls", 0)) for row in rows)),
        "total_environment_initialization_aero_calls": int(
            sum(int(row.get("environment_initialization_aero_calls", 0)) for row in rows)
        ),
        "total_invalid_aero_steps": int(sum(int(row.get("invalid_aero_steps", 0)) for row in rows)),
    }


def checkpoint_rank(summary: Mapping[str, Any]) -> tuple[float, float, float, int]:
    """Higher is better; final component implements the earliest-step tie break."""

    return (
        finite_float(summary.get("engineering_success_rate"), -float("inf")),
        finite_float(summary.get("median_design_score"), -float("inf")),
        finite_float(summary.get("q05_design_score"), -float("inf")),
        -int(summary.get("checkpoint_timestep", 10**18)),
    )
