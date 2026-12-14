"""Shared V5 requirement score used by retrieval and policy refinement.

The functions in this module are deliberately independent of Gym and the
database implementation.  A cached database candidate and an online policy
state therefore receive the same feasibility tests and the same scalar score
when their aerodynamic and geometric attributes are identical.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class RequirementScoreConfig:
    reward_high: float = 50.0
    quality_floor: float = 0.50
    cl_gate_min: float = 0.05
    cl_gate_power: float = 2.0
    gamma_cl: float = 1.0
    area_gate_min: float = 0.05
    area_score_scale: float = 1.0
    thickness_gate_min: float = 0.05
    thickness_gate_scale: float = 0.02

    def validate(self) -> None:
        if not np.isfinite(self.reward_high) or self.reward_high <= 0.0:
            raise ValueError("reward_high must be finite and positive")
        if not 0.0 <= self.quality_floor <= 1.0:
            raise ValueError("quality_floor must lie in [0, 1]")
        for name in ("cl_gate_min", "area_gate_min", "thickness_gate_min"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        for name in ("cl_gate_power", "gamma_cl", "area_score_scale", "thickness_gate_scale"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

    def as_dict(self) -> dict[str, float]:
        self.validate()
        return {key: float(value) for key, value in asdict(self).items()}


def _normalised_weights(ld_weight: float, area_weight: float) -> tuple[float, float]:
    values = np.asarray([ld_weight, area_weight], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("objective weights must be finite and non-negative")
    total = float(np.sum(values))
    if total <= 0.0:
        raise ValueError("at least one objective weight must be positive")
    return float(values[0] / total), float(values[1] / total)


def requirement_score_components(
    *,
    cl: float,
    ld_quality: float,
    area: float,
    maximum_thickness_ratio: float,
    target_cl: float,
    maximum_cl_error_rel: float,
    ld_weight: float,
    area_weight: float,
    area_min: float,
    area_max: float,
    minimum_thickness_ratio: float | None = None,
    maximum_allowed_thickness_ratio: float | None = None,
    aero_valid: bool = True,
    config: RequirementScoreConfig | None = None,
) -> dict[str, Any]:
    """Return the common V5 score, gates, feasibility and ordering tier."""

    cfg = config or RequirementScoreConfig()
    cfg.validate()
    eps = 1.0e-12
    if not np.isfinite(target_cl) or abs(float(target_cl)) <= eps:
        raise ValueError("target_cl must be finite and non-zero")
    if not np.isfinite(maximum_cl_error_rel) or not 0.0 < maximum_cl_error_rel <= 1.0:
        raise ValueError("maximum_cl_error_rel must lie in (0, 1]")
    if not np.isfinite(area_min) or not np.isfinite(area_max) or area_max <= area_min:
        raise ValueError("area_max must be greater than area_min")
    if minimum_thickness_ratio is not None and (
        not np.isfinite(minimum_thickness_ratio) or minimum_thickness_ratio <= 0.0
    ):
        raise ValueError("minimum_thickness_ratio must be positive when active")
    if maximum_allowed_thickness_ratio is not None and (
        not np.isfinite(maximum_allowed_thickness_ratio)
        or maximum_allowed_thickness_ratio <= 0.0
    ):
        raise ValueError("maximum_allowed_thickness_ratio must be positive when active")
    if (
        minimum_thickness_ratio is not None
        and maximum_allowed_thickness_ratio is not None
        and maximum_allowed_thickness_ratio <= minimum_thickness_ratio
    ):
        raise ValueError("maximum thickness must exceed minimum thickness")

    w_ld, w_area = _normalised_weights(ld_weight, area_weight)
    valid = bool(
        aero_valid
        and np.isfinite(cl)
        and np.isfinite(ld_quality)
        and np.isfinite(area)
        and np.isfinite(maximum_thickness_ratio)
    )
    if not valid:
        return {
            "aero_valid": False,
            "selection_tier": -1,
            "task_feasible": False,
            "cl_feasible": False,
            "area_feasible": False,
            "thickness_feasible": False,
            "cl_error_abs": float("inf"),
            "cl_violation_normalized": float("inf"),
            "area_position": 0.0,
            "area_distance_outside": float("inf"),
            "thickness_violation_normalized": float("inf"),
            "normalized_violation": float("inf"),
            "cl_quality": 0.0,
            "area_quality": 0.0,
            "thickness_quality": 0.0,
            "gate_cl": 0.0,
            "gate_area": 0.0,
            "gate_thickness": 0.0,
            "gate_total": 0.0,
            "scalarized_quality": 0.0,
            "design_score": -float(cfg.reward_high),
        }

    cl_error_abs = float(abs(float(cl) - float(target_cl)) / abs(float(target_cl)))
    cl_violation_normalized = float(
        max(0.0, cl_error_abs / float(maximum_cl_error_rel) - 1.0)
    )
    gate_cl = float(
        cfg.cl_gate_min
        + (1.0 - cfg.cl_gate_min)
        * np.exp(-cfg.gamma_cl * cl_violation_normalized**cfg.cl_gate_power)
    )
    cl_feasible = bool(cl_violation_normalized <= eps)
    cl_quality = float(
        np.exp(-((cl_error_abs / float(maximum_cl_error_rel)) ** 2))
    )

    interval = float(area_max - area_min)
    half_width = max(0.5 * interval, eps)
    area_center = 0.5 * (float(area_min) + float(area_max))
    area_error_normalized = float((float(area) - area_center) / half_width)
    area_distance_outside = float(max(0.0, abs(area_error_normalized) - 1.0))
    area_feasible = bool(area_distance_outside <= eps)
    gate_area = float(
        cfg.area_gate_min
        + (1.0 - cfg.area_gate_min)
        * np.exp(-((area_distance_outside / cfg.area_score_scale) ** 2))
    )
    area_position = float(np.clip((float(area) - float(area_min)) / interval, 0.0, 1.0))
    area_quality = area_position if area_feasible else 0.0

    thickness = float(maximum_thickness_ratio)
    thickness_low_violation = (
        0.0
        if minimum_thickness_ratio is None
        else max(0.0, float(minimum_thickness_ratio) - thickness)
    )
    thickness_high_violation = (
        0.0
        if maximum_allowed_thickness_ratio is None
        else max(0.0, thickness - float(maximum_allowed_thickness_ratio))
    )
    thickness_violation = float(thickness_low_violation + thickness_high_violation)
    active_reference = max(
        float(minimum_thickness_ratio or 0.0),
        float(maximum_allowed_thickness_ratio or 0.0),
        cfg.thickness_gate_scale,
    )
    thickness_violation_normalized = float(thickness_violation / active_reference)
    thickness_feasible = bool(thickness_violation <= eps)
    gate_thickness = float(
        cfg.thickness_gate_min
        + (1.0 - cfg.thickness_gate_min)
        * np.exp(-((thickness_violation / cfg.thickness_gate_scale) ** 2))
    )
    if minimum_thickness_ratio is None and maximum_allowed_thickness_ratio is None:
        thickness_quality = 1.0
    elif minimum_thickness_ratio is not None and maximum_allowed_thickness_ratio is not None:
        center = 0.5 * (
            float(minimum_thickness_ratio) + float(maximum_allowed_thickness_ratio)
        )
        half_span = max(
            0.5
            * (
                float(maximum_allowed_thickness_ratio)
                - float(minimum_thickness_ratio)
            ),
            eps,
        )
        thickness_quality = float(
            np.exp(-(((thickness - center) / half_span) ** 2))
        )
    else:
        thickness_quality = float(gate_thickness)

    scalarized_quality = float(
        np.clip(w_ld * float(np.clip(ld_quality, 0.0, 1.0)) + w_area * area_quality, 0.0, 1.0)
    )
    gate_total = float(gate_cl * gate_area * gate_thickness)
    base_quality = float(
        cfg.quality_floor + (1.0 - cfg.quality_floor) * scalarized_quality
    )
    design_score = float(cfg.reward_high * gate_total * base_quality)
    task_feasible = bool(cl_feasible and area_feasible and thickness_feasible)
    if task_feasible:
        tier = 3
    elif area_feasible and thickness_feasible and cl_error_abs <= min(
        2.0 * float(maximum_cl_error_rel), 0.20
    ):
        tier = 2
    elif area_feasible and thickness_feasible:
        tier = 1
    else:
        tier = 0
    normalized_violation = float(
        cl_violation_normalized
        + area_distance_outside
        + thickness_violation_normalized
    )
    return {
        "aero_valid": True,
        "selection_tier": int(tier),
        "task_feasible": task_feasible,
        "cl_feasible": cl_feasible,
        "area_feasible": area_feasible,
        "thickness_feasible": thickness_feasible,
        "cl_error_abs": cl_error_abs,
        "cl_violation_normalized": cl_violation_normalized,
        "area_position": area_position,
        "area_distance_outside": area_distance_outside,
        "thickness_violation_normalized": thickness_violation_normalized,
        "normalized_violation": normalized_violation,
        "cl_quality": cl_quality,
        "area_quality": area_quality,
        "thickness_quality": thickness_quality,
        "gate_cl": gate_cl,
        "gate_area": gate_area,
        "gate_thickness": gate_thickness,
        "gate_total": gate_total,
        "scalarized_quality": scalarized_quality,
        "design_score": design_score,
    }


def requirement_score_sort_key(values: Mapping[str, Any], *, stable_id: str = "") -> tuple:
    """Ascending Python sort key for feasibility-first V5 ranking."""

    tier = int(values.get("selection_tier", -1))
    violation = float(values.get("normalized_violation", float("inf")))
    score = float(values.get("design_score", -float("inf")))
    return (-tier, 0.0 if tier >= 3 else violation, -score, str(stable_id))
