"""Deterministic baselines for the V5 language-compilation benchmark."""

from __future__ import annotations

import re

import numpy as np

from src.optimization.task_profiles import V5_TASK_NAMES, get_v5_task_profile

from .v5 import V5CompiledSpecification, V5RequirementDomain


def fixed_default_specification(domain: V5RequirementDomain) -> V5CompiledSpecification:
    """Ignore request semantics and return one global, valid specification."""

    return V5CompiledSpecification(
        task_profile="general",
        target_cl=domain.baseline_cl,
        maximum_cl_error_rel=get_v5_task_profile("general").maximum_cl_error_rel,
        area_min=1.00 * domain.baseline_area,
        area_max=1.04 * domain.baseline_area,
        reference_area=domain.baseline_area,
        ld_weight=0.50,
        area_weight=0.50,
        minimum_thickness_ratio=None,
        maximum_thickness_ratio=None,
        relaxation_priority=(),
    )


def literal_parser_specification(
    request: str, domain: V5RequirementDomain
) -> V5CompiledSpecification:
    """Extract explicit values only; use global defaults for omitted fields."""

    base = fixed_default_specification(domain)
    text = str(request)
    lowered = text.casefold().replace("-", "_")
    profile = next((name for name in V5_TASK_NAMES if name in lowered), "general")

    def first(pattern: str) -> float | None:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        return None if match is None else float(match.group(1))

    target = first(r"(?:C[_ ]?L|lift coefficient|升力系数)\s*(?:=|为|is|of)?\s*([0-9]*\.?[0-9]+)")
    ld_weight = first(r"(?:w[_ ]?(?:LD|L/D)|L/D weight|升阻比权重)\s*(?:=|为|is|of)?\s*([0-9]*\.?[0-9]+)")
    area_weight = first(r"(?:w[_ ]?A|area weight|面积权重)\s*(?:=|为|is|of)?\s*([0-9]*\.?[0-9]+)")
    area_match = re.search(
        r"(?:A/c\^?2|area|面积)[^0-9]{0,12}([0-9]*\.?[0-9]+)\s*(?:to|[-,，至到])\s*([0-9]*\.?[0-9]+)",
        text,
        flags=re.IGNORECASE,
    )
    if ld_weight is None and area_weight is not None:
        ld_weight = 1.0 - area_weight
    if area_weight is None and ld_weight is not None:
        area_weight = 1.0 - ld_weight
    if ld_weight is None or area_weight is None or not np.isclose(ld_weight + area_weight, 1.0):
        ld_weight, area_weight = base.ld_weight, base.area_weight
    return V5CompiledSpecification(
        task_profile=profile,
        target_cl=base.target_cl if target is None else target,
        maximum_cl_error_rel=base.maximum_cl_error_rel,
        area_min=base.area_min if area_match is None else float(area_match.group(1)),
        area_max=base.area_max if area_match is None else float(area_match.group(2)),
        reference_area=domain.baseline_area,
        ld_weight=float(ld_weight),
        area_weight=float(area_weight),
        minimum_thickness_ratio=None,
        maximum_thickness_ratio=None,
        relaxation_priority=(),
    )


def random_valid_specification(
    domain: V5RequirementDomain, rng: np.random.Generator
) -> V5CompiledSpecification:
    """Sample one schema-valid specification independently of request text."""

    task = str(rng.choice(V5_TASK_NAMES))
    profile = get_v5_task_profile(task)
    ld_weight = float(rng.uniform(domain.ld_weight_min, domain.ld_weight_max))
    lower_ratio = float(rng.uniform(domain.area_ratio_min, domain.area_ratio_max - 0.02))
    upper_ratio = float(rng.uniform(lower_ratio + 0.01, domain.area_ratio_max))
    return V5CompiledSpecification(
        task_profile=task,
        target_cl=float(
            domain.baseline_cl
            * rng.uniform(domain.target_cl_scale_min, domain.target_cl_scale_max)
        ),
        maximum_cl_error_rel=float(profile.maximum_cl_error_rel),
        area_min=lower_ratio * domain.baseline_area,
        area_max=upper_ratio * domain.baseline_area,
        reference_area=domain.baseline_area,
        ld_weight=ld_weight,
        area_weight=1.0 - ld_weight,
        minimum_thickness_ratio=profile.minimum_thickness_ratio,
        maximum_thickness_ratio=profile.maximum_thickness_ratio,
        relaxation_priority=(),
    )

