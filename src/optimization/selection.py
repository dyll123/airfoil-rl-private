"""Task-feasibility-first selection for reporting and policy inference."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


DEFAULT_Q_AREA_SELECTION_FLOOR = 49.0
DESIGN_FIELDS: Sequence[str] = (
    "best_selection_design",
    "reported_best_design",
    "best_feasible_design",
    "best_reward_design",
    "final_objectives",
    "final_design",
)


def safe_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def selection_sort_key(metrics: Mapping | None) -> tuple[float, ...]:
    """Return the exact lexicographic selector key declared by the protocol."""

    if not isinstance(metrics, Mapping):
        return (-1.0, -1.0, -1.0, -float("inf"), -float("inf"))
    rank = metrics.get("selection_rank")
    if isinstance(rank, Sequence) and not isinstance(rank, (str, bytes)):
        values = tuple(safe_float(value, -float("inf")) for value in rank)
        if len(values) == 5:
            return values
    return (
        float(bool(metrics.get("selection_task_feasible", False))),
        float(bool(metrics.get("selection_engineering_feasible", False))),
        float(bool(metrics.get("selection_aero_valid", False))),
        -safe_float(metrics.get("selection_constraint_violation"), float("inf")),
        safe_float(metrics.get("selection_weighted_score"), -float("inf")),
    )


def constrained_ld_selection_components(
    design: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> dict:
    """Return a rank that preserves the requested L/D-area preference."""
    if not isinstance(design, Mapping) or not design:
        return {
            "selection_score": -float("inf"),
            "selection_stage": "missing_design",
            "selection_metric": "task_then_strict_feasibility_violation_and_score",
            "selection_q_area_floor": float(q_area_floor),
            "selection_area_ready": False,
        }

    ld = safe_float(design.get("ld_mean"), -float("inf"))
    q_area = safe_float(design.get("q_area"), -float("inf"))
    reward = safe_float(
        design.get("design_score"),
        safe_float(design.get("reward"), safe_float(design.get("reward_unclipped"), -float("inf"))),
    )
    cl_error_abs = abs(safe_float(design.get("cl_error_rel"), float("inf")))
    gate_cl = safe_float(design.get("gate_cl"), safe_float(design.get("gate_total"), 0.0))
    feasible_cl = bool(design.get("is_feasible_gate", False)) and math.isfinite(cl_error_abs)
    maximum_cl_error_rel = safe_float(
        design.get(
            "maximum_cl_error_rel",
            (design.get("condition") or {}).get("maximum_cl_error_rel")
            if isinstance(design.get("condition"), Mapping)
            else float("nan"),
        ),
        0.02,
    )
    task_feasible_cl = bool(
        math.isfinite(cl_error_abs)
        and cl_error_abs <= float(maximum_cl_error_rel) + 1e-12
    )
    if "is_area_feasible" in design:
        feasible_area = bool(design.get("is_area_feasible"))
    else:
        feasible_area = math.isfinite(q_area) and q_area >= 30.0
    minimum_thickness = safe_float(
        design.get(
            "minimum_thickness_ratio",
            (design.get("condition") or {}).get("minimum_thickness_ratio")
            if isinstance(design.get("condition"), Mapping)
            else 0.0,
        ),
        0.0,
    )
    maximum_allowed_thickness = safe_float(
        design.get(
            "maximum_allowed_thickness_ratio",
            (design.get("condition") or {}).get("maximum_thickness_ratio")
            if isinstance(design.get("condition"), Mapping)
            else 0.0,
        ),
        0.0,
    )
    maximum_thickness = safe_float(
        design.get("maximum_thickness_ratio"), float("nan")
    )
    thickness_required = minimum_thickness > 0.0 or maximum_allowed_thickness > 0.0
    feasible_thickness = bool(
        not thickness_required
        or (
            math.isfinite(maximum_thickness)
            and (
                minimum_thickness <= 0.0
                or maximum_thickness >= minimum_thickness - 1e-12
            )
            and (
                maximum_allowed_thickness <= 0.0
                or maximum_thickness <= maximum_allowed_thickness + 1e-12
            )
        )
    )
    aero_valid = bool(design.get("aero_valid", True))
    engineering_feasible = bool(
        aero_valid and feasible_cl and feasible_area and feasible_thickness
    )
    task_feasible = bool(
        aero_valid and task_feasible_cl and feasible_area and feasible_thickness
    )
    area_ready = math.isfinite(q_area) and q_area >= float(q_area_floor)
    ld_term = ld if math.isfinite(ld) else -100.0
    q_term = q_area if math.isfinite(q_area) else -100.0
    cl_penalty = cl_error_abs if math.isfinite(cl_error_abs) else 10.0

    weighted_score = reward if math.isfinite(reward) else -100.0
    cl_violation = max(0.0, cl_error_abs / max(maximum_cl_error_rel, 1e-12) - 1.0)
    area_violation = max(0.0, safe_float(design.get("area_distance_outside"), 0.0))
    if thickness_required and math.isfinite(maximum_thickness):
        low_violation = (
            0.0
            if minimum_thickness <= 0.0
            else max(0.0, (minimum_thickness - maximum_thickness) / minimum_thickness)
        )
        high_violation = (
            0.0
            if maximum_allowed_thickness <= 0.0
            else max(
                0.0,
                (maximum_thickness - maximum_allowed_thickness)
                / maximum_allowed_thickness,
            )
        )
        thickness_violation = float(low_violation + high_violation)
    else:
        thickness_violation = 1.0 if thickness_required else 0.0
    total_violation = float(cl_violation + area_violation + thickness_violation)

    rank = (
        float(task_feasible),
        float(engineering_feasible),
        float(aero_valid),
        0.0 if task_feasible else -float(total_violation),
        float(weighted_score),
    )
    # This scalar is retained for compact tables only. All candidate choices use
    # selection_rank through selection_sort_key, never the scalar approximation.
    if task_feasible:
        score = 2_000_000.0 + (500_000.0 if engineering_feasible else 0.0) + weighted_score
        stage = "task_feasible_strict" if engineering_feasible else "task_feasible"
    elif aero_valid:
        score = (
            1_000_000.0
            - min(total_violation, 999.0) * 1_000.0
            + 1e-6 * weighted_score
        )
        stage = "task_constraint_recovery"
    else:
        score = -2_000_000.0 + weighted_score
        stage = "invalid_aerodynamics"

    return {
        "selection_score": float(score),
        "selection_stage": stage,
        "selection_rank": list(rank),
        "selection_metric": "task_then_strict_feasibility_violation_and_score",
        "selection_q_area_floor": float(q_area_floor),
        "selection_area_ready": bool(area_ready),
        "selection_feasible_cl": bool(feasible_cl),
        "selection_feasible_area": bool(feasible_area),
        "selection_feasible_thickness": bool(feasible_thickness),
        "selection_task_feasible_cl": bool(task_feasible_cl),
        "selection_task_feasible": bool(task_feasible),
        "selection_engineering_feasible": bool(engineering_feasible),
        "selection_aero_valid": bool(aero_valid),
        "selection_constraint_violation": float(total_violation),
        "selection_minimum_thickness_ratio": float(minimum_thickness),
        "selection_maximum_allowed_thickness_ratio": float(maximum_allowed_thickness),
        "selection_maximum_thickness_ratio": float(maximum_thickness),
        "selection_weighted_score": float(weighted_score),
        "selection_ld_mean": float(ld_term),
        "selection_q_area": float(q_term),
        "selection_cl_error_abs": float(cl_penalty),
    }


def iter_design_candidates_from_result(result: Mapping | None, *, include_rollouts: bool = True) -> Iterable[tuple[dict, str]]:
    if not isinstance(result, Mapping):
        return
    for field in DESIGN_FIELDS:
        design = result.get(field)
        if isinstance(design, dict) and design:
            yield design, field
    if include_rollouts:
        for idx, rollout in enumerate(result.get("evaluation_rollouts") or []):
            if not isinstance(rollout, Mapping):
                continue
            for design, source in iter_design_candidates_from_result(rollout, include_rollouts=False):
                yield design, f"evaluation_rollouts[{idx}].{source}"


def best_design_from_result(
    result: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> tuple[dict, str, dict]:
    candidates = []
    for design, source in iter_design_candidates_from_result(result):
        metrics = constrained_ld_selection_components(design, q_area_floor=q_area_floor)
        candidates.append((selection_sort_key(metrics), design, source, metrics))
    if not candidates:
        metrics = constrained_ld_selection_components(None, q_area_floor=q_area_floor)
        return {}, "", metrics
    _, design, source, metrics = max(
        candidates,
        key=lambda item: (
            item[0],
            safe_float(item[1].get("ld_mean"), -float("inf")),
            safe_float(item[1].get("q_area"), -float("inf")),
        ),
    )
    return dict(design), str(source), dict(metrics)


def result_selection_components(
    result: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> dict:
    design, source, metrics = best_design_from_result(result, q_area_floor=q_area_floor)
    out = dict(metrics)
    out["selection_design_source"] = source
    out["selection_design_ld_mean"] = safe_float(design.get("ld_mean"), -float("inf"))
    out["selection_design_q_area"] = safe_float(design.get("q_area"), -float("inf"))
    return out


def result_selection_score(
    result: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> float:
    return safe_float(
        result_selection_components(result, q_area_floor=q_area_floor).get("selection_score"),
        -float("inf"),
    )
