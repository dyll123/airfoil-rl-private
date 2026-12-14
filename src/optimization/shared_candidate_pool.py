"""Deterministic shared-candidate selection for preference-conditioned policies.

The candidate generator and the preference selector are intentionally
separated.  A fixed candidate pool is generated once for a physical
requirement (target Cl and target area), then every requested preference is
answered from that same pool.  This prevents hidden best-of-N changes between
weights and makes the online aerodynamic budget auditable.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Sequence


SCHEMA_VERSION = "shared-candidate-pool-selector-v1"
PROPOSAL_LD_WEIGHTS = (0.10, 0.30, 0.50, 0.70, 0.90)
ENGINEERING_CL_TOLERANCE_REL = 0.02
DEFAULT_MAX_EPISODE_STEPS = 40


def _finite(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _truth(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def candidate_identity(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return a target-weight-independent identity used for deterministic ties."""

    params = candidate.get("params") or []
    if isinstance(params, str):
        return ("source", str(candidate.get("candidate_id", params)))
    if params:
        return ("params", *(round(float(value), 10) for value in params))
    return (
        "source",
        int(_finite(candidate.get("training_seed"), -1)),
        round(_finite(candidate.get("source_ld_weight"), -1.0), 12),
        str(candidate.get("condition_id", "")),
        str(candidate.get("candidate_id", "")),
    )


def normalized_constraint_violation(candidate: Mapping[str, Any]) -> float:
    """Return a dimensionless violation used only when no feasible design exists."""

    explicit = _finite(candidate.get("constraint_violation_total"))
    if math.isfinite(explicit):
        return max(0.0, explicit)
    cl_error = abs(_finite(candidate.get("cl_error_rel"), float("inf")))
    area_error = abs(
        _finite(candidate.get("area_target_error_normalized"), float("inf"))
    )
    cl_excess = max(0.0, cl_error / ENGINEERING_CL_TOLERANCE_REL - 1.0)
    area_excess = max(0.0, area_error - 1.0)
    return cl_excess + area_excess


def _qualities(candidate: Mapping[str, Any]) -> tuple[float, float]:
    ld_quality = _finite(candidate.get("ld_quality"))
    area_quality = _finite(candidate.get("area_quality"))
    if not (math.isfinite(ld_quality) and math.isfinite(area_quality)):
        raise ValueError("Every selectable candidate must have finite normalized qualities")
    if not (-1e-12 <= ld_quality <= 1.0 + 1e-12):
        raise ValueError(f"ld_quality is outside [0,1]: {ld_quality}")
    if not (-1e-12 <= area_quality <= 1.0 + 1e-12):
        raise ValueError(f"area_quality is outside [0,1]: {area_quality}")
    return min(1.0, max(0.0, ld_quality)), min(1.0, max(0.0, area_quality))


def deduplicate_candidates(candidates: Iterable[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    """Deduplicate geometries before Pareto filtering without changing the budget."""

    unique: dict[tuple[Any, ...], Dict[str, Any]] = {}
    for source in candidates:
        candidate = dict(source)
        identity = candidate_identity(candidate)
        previous = unique.get(identity)
        if previous is None:
            unique[identity] = candidate
            continue
        candidate_rank = (
            normalized_constraint_violation(candidate),
            -sum(_qualities(candidate)),
            str(candidate.get("candidate_id", "")),
        )
        previous_rank = (
            normalized_constraint_violation(previous),
            -sum(_qualities(previous)),
            str(previous.get("candidate_id", "")),
        )
        if candidate_rank < previous_rank:
            unique[identity] = candidate
    return [unique[key] for key in sorted(unique, key=repr)]


def pareto_front(candidates: Sequence[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    """Return the non-dominated front when both normalized qualities are maximized."""

    materialized = [dict(candidate) for candidate in candidates]
    front: list[Dict[str, Any]] = []
    for index, candidate in enumerate(materialized):
        ld_quality, area_quality = _qualities(candidate)
        dominated = False
        for other_index, other in enumerate(materialized):
            if other_index == index:
                continue
            other_ld, other_area = _qualities(other)
            if (
                other_ld >= ld_quality - 1e-12
                and other_area >= area_quality - 1e-12
                and (other_ld > ld_quality + 1e-12 or other_area > area_quality + 1e-12)
            ):
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return sorted(front, key=lambda candidate: repr(candidate_identity(candidate)))


def prepare_candidate_pool(candidates: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Freeze the eligible pool before any target preference is considered."""

    raw = [dict(candidate) for candidate in candidates]
    unique = deduplicate_candidates(raw)
    finite_aero = []
    for candidate in unique:
        try:
            _qualities(candidate)
        except ValueError:
            continue
        if _truth(candidate.get("aero_valid", False)):
            finite_aero.append(candidate)
    feasible = [
        candidate
        for candidate in finite_aero
        if _truth(candidate.get("engineering_feasible", False))
    ]
    if feasible:
        eligible = feasible
        eligibility = "engineering_feasible"
        minimum_violation = 0.0
    elif finite_aero:
        minimum_violation = min(normalized_constraint_violation(candidate) for candidate in finite_aero)
        eligible = [
            candidate
            for candidate in finite_aero
            if math.isclose(
                normalized_constraint_violation(candidate),
                minimum_violation,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ]
        eligibility = "minimum_constraint_violation_fallback"
    else:
        raise ValueError("The shared pool has no aerodynamic candidate with finite qualities")
    front = pareto_front(eligible)
    return {
        "raw_candidate_count": len(raw),
        "unique_candidate_count": len(unique),
        "finite_aero_candidate_count": len(finite_aero),
        "engineering_feasible_candidate_count": len(feasible),
        "eligibility_rule_used": eligibility,
        "minimum_constraint_violation": float(minimum_violation),
        "eligible_candidates": eligible,
        "pareto_candidates": front,
    }


def select_candidate(
    prepared_pool: Mapping[str, Any], target_ld_weight: float
) -> Dict[str, Any]:
    """Select one candidate by normalized weighted sum with a fixed tie-break."""

    weight = float(target_ld_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"target_ld_weight must be in [0,1], got {weight}")
    candidates = list(prepared_pool.get("pareto_candidates") or [])
    if not candidates:
        raise ValueError("The prepared shared pool has no Pareto candidate")

    def rank(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        ld_quality, area_quality = _qualities(candidate)
        score = weight * ld_quality + (1.0 - weight) * area_quality
        return (-score, repr(candidate_identity(candidate)))

    selected = min(candidates, key=rank)
    ld_quality, area_quality = _qualities(selected)
    output = dict(selected)
    output.update(
        {
            "target_ld_weight": weight,
            "target_area_weight": 1.0 - weight,
            "shared_pool_selection_score": weight * ld_quality + (1.0 - weight) * area_quality,
            "shared_pool_eligibility_rule": prepared_pool["eligibility_rule_used"],
            "shared_pool_raw_candidate_count": int(prepared_pool["raw_candidate_count"]),
            "shared_pool_unique_candidate_count": int(prepared_pool["unique_candidate_count"]),
            "shared_pool_pareto_candidate_count": len(candidates),
            "shared_pool_selector_schema": SCHEMA_VERSION,
        }
    )
    return output


def select_for_weights(
    candidates: Iterable[Mapping[str, Any]], target_ld_weights: Sequence[float]
) -> Dict[str, Any]:
    prepared = prepare_candidate_pool(candidates)
    selections = [select_candidate(prepared, weight) for weight in target_ld_weights]
    return {"prepared_pool": prepared, "selections": selections}


def monotonicity_report(selections: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ordered = sorted(selections, key=lambda row: float(row["target_ld_weight"]))
    ld_values = [_qualities(row)[0] for row in ordered]
    area_values = [_qualities(row)[1] for row in ordered]
    ld_nondecreasing = all(
        right >= left - 1e-12 for left, right in zip(ld_values, ld_values[1:])
    )
    area_nonincreasing = all(
        right <= left + 1e-12 for left, right in zip(area_values, area_values[1:])
    )
    return {
        "ld_quality_nondecreasing": ld_nondecreasing,
        "area_quality_nonincreasing": area_nonincreasing,
        "both_monotonic": ld_nondecreasing and area_nonincreasing,
        "ld_strict_endpoint_response": bool(ld_values and ld_values[-1] > ld_values[0] + 1e-9),
        "area_strict_endpoint_response": bool(
            area_values and area_values[0] > area_values[-1] + 1e-9
        ),
        "distinct_selected_candidates": len(
            {candidate_identity(row) for row in ordered}
        ),
    }


def shared_pool_budget(
    *,
    base_requirement_count: int,
    model_seed_count: int = 3,
    proposal_weight_count: int = len(PROPOSAL_LD_WEIGHTS),
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    environment_initialization_aero_calls: int | None = None,
) -> Dict[str, int]:
    """Return the predeclared worst-case online aerodynamic budget."""

    pools = int(base_requirement_count)
    seeds = int(model_seed_count)
    proposals = int(proposal_weight_count)
    max_steps = int(max_episode_steps)
    if min(pools, seeds, proposals, max_steps) <= 0:
        raise ValueError("All shared-pool budget dimensions must be positive")
    initialization = seeds if environment_initialization_aero_calls is None else int(
        environment_initialization_aero_calls
    )
    rollouts_per_pool = seeds * proposals
    rollout_count = pools * rollouts_per_pool
    calls_per_rollout = 1 + max_steps  # one reset evaluation plus at most max_steps actions
    return {
        "base_requirement_count": pools,
        "model_seed_count": seeds,
        "proposal_weight_count": proposals,
        "rollouts_per_pool": rollouts_per_pool,
        "rollout_count": rollout_count,
        "eligible_designs_per_pool_max": rollouts_per_pool,
        "max_episode_steps": max_steps,
        "max_aero_solver_calls_per_rollout": calls_per_rollout,
        "environment_initialization_aero_calls": initialization,
        "maximum_online_aero_solver_calls": rollout_count * calls_per_rollout + initialization,
    }


__all__ = [
    "DEFAULT_MAX_EPISODE_STEPS",
    "ENGINEERING_CL_TOLERANCE_REL",
    "PROPOSAL_LD_WEIGHTS",
    "SCHEMA_VERSION",
    "candidate_identity",
    "deduplicate_candidates",
    "monotonicity_report",
    "normalized_constraint_violation",
    "pareto_front",
    "prepare_candidate_pool",
    "select_candidate",
    "select_for_weights",
    "shared_pool_budget",
]
