"""Six-profile requirement compiler for the candidate V5 protocol.

The language model selects and parameterises an explicit design
specification.  All numerical support checks, default completion, confirmation
gating and infeasibility repair remain deterministic and auditable.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

from src.optimization.task_profiles import (
    V5_TASK_NAMES,
    V5_TASK_PROFILES,
    V5TaskRequirement,
    canonical_v5_task_name,
    get_v5_task_profile,
)

from .deepseek import DeepSeekExtractor
from .schema import SchemaValidationError, parse_json_object


V5_REQUIREMENT_SCHEMA_VERSION = "requirement-extraction-v5-six-profile"
V5_RELAXABLE_FIELDS = (
    "maximum_cl_error_rel",
    "area_interval",
    "minimum_thickness_ratio",
    "maximum_thickness_ratio",
)

V5_REQUIREMENT_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "urn:airfoil:requirement-extraction-v5-six-profile",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "task_profile",
        "profile_resolution",
        "profile_candidates",
        "profile_evidence",
        "target_cl",
        "area_min",
        "area_max",
        "requested_ld_weight",
        "requested_area_weight",
        "maximum_cl_error_rel",
        "minimum_thickness_ratio",
        "maximum_thickness_ratio",
        "relaxation_priority",
        "requested_operating_conditions",
        "missing_fields",
        "conflicting_fields",
        "unsupported_fields",
    ],
    "properties": {
        "schema_version": {"const": V5_REQUIREMENT_SCHEMA_VERSION},
        "task_profile": {"enum": [*V5_TASK_NAMES, None]},
        "profile_resolution": {
            "enum": ["explicit", "inferred", "ambiguous", "missing"]
        },
        "profile_candidates": {
            "type": "array",
            "items": {"enum": list(V5_TASK_NAMES)},
            "uniqueItems": True,
        },
        "profile_evidence": {"type": "array", "items": {"type": "string"}},
        "target_cl": {"type": ["number", "null"]},
        "area_min": {"type": ["number", "null"]},
        "area_max": {"type": ["number", "null"]},
        "requested_ld_weight": {"type": ["number", "null"]},
        "requested_area_weight": {"type": ["number", "null"]},
        "maximum_cl_error_rel": {"type": ["number", "null"]},
        "minimum_thickness_ratio": {"type": ["number", "null"]},
        "maximum_thickness_ratio": {"type": ["number", "null"]},
        "relaxation_priority": {
            "type": "array",
            "items": {"enum": list(V5_RELAXABLE_FIELDS)},
            "uniqueItems": True,
        },
        "requested_operating_conditions": {
            "type": "object",
            "additionalProperties": False,
            "required": ["alpha_deg", "reynolds", "mach"],
            "properties": {
                "alpha_deg": {"type": ["number", "null"]},
                "reynolds": {"type": ["number", "null"]},
                "mach": {"type": ["number", "null"]},
            },
        },
        "missing_fields": {"type": "array", "items": {"type": "string"}},
        "conflicting_fields": {"type": "array", "items": {"type": "string"}},
        "unsupported_fields": {"type": "array", "items": {"type": "string"}},
    },
}

V5_SYSTEM_PROMPT = """You compile an airfoil design request into JSON only.
Choose exactly one closed-set task profile when the evidence is sufficient:
glider, cargo, cruise, general, high_lift, or structural.  Preserve every
explicit numerical value.  Explicit objective weights and constraints take
priority over profile defaults.  A mismatch between the wording and complete,
valid numerical requirements is not itself a conflict; use the numerical
requirements to resolve the closest profile.  Use ambiguous plus two or more
profile_candidates when the wording genuinely supports multiple profiles and
the numerical fields do not resolve them.  Never invent a numerical value:
return null for an unstated value.  relaxation_priority records which soft
requirements the request permits to be relaxed first if the verified library
contains too few feasible candidates.  Fixed supported operating conditions
are alpha=4 degrees, Re=1e6, and Mach=0; merely omitting them is not an error.
Return one object matching the supplied schema and no prose."""


@dataclass(frozen=True)
class V5RequirementDomain:
    baseline_cl: float
    baseline_area: float
    target_cl_scale_min: float = 0.88
    target_cl_scale_max: float = 1.20
    area_ratio_min: float = 0.96
    area_ratio_max: float = 1.10
    ld_weight_min: float = 0.10
    ld_weight_max: float = 0.90
    thickness_ratio_min: float = 0.08
    thickness_ratio_max: float = 0.24
    alpha_deg: float = 4.0
    reynolds: float = 1.0e6
    mach: float = 0.0

    def validate(self) -> None:
        if not math.isfinite(self.baseline_cl) or self.baseline_cl <= 0.0:
            raise ValueError("baseline_cl must be finite and positive")
        if not math.isfinite(self.baseline_area) or self.baseline_area <= 0.0:
            raise ValueError("baseline_area must be finite and positive")


@dataclass(frozen=True)
class V5CompiledSpecification:
    task_profile: str
    target_cl: float
    maximum_cl_error_rel: float
    area_min: float
    area_max: float
    reference_area: float
    ld_weight: float
    area_weight: float
    minimum_thickness_ratio: float | None
    maximum_thickness_ratio: float | None
    relaxation_priority: tuple[str, ...]
    alpha_deg: float = 4.0
    reynolds: float = 1.0e6
    mach: float = 0.0

    @property
    def area_min_ratio(self) -> float:
        return float(self.area_min / self.reference_area)

    @property
    def area_max_ratio(self) -> float:
        return float(self.area_max / self.reference_area)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["area_min_ratio"] = self.area_min_ratio
        data["area_max_ratio"] = self.area_max_ratio
        data["condition_encoding_version"] = "v5"
        return data

    def to_task_requirement(
        self, *, condition_id: str, baseline_cl: float, split: str = "request"
    ) -> V5TaskRequirement:
        item = V5TaskRequirement(
            condition_id=str(condition_id),
            task=self.task_profile,
            split=str(split),
            target_cl_scale=float(self.target_cl / baseline_cl),
            target_cl=float(self.target_cl),
            maximum_cl_error_rel=float(self.maximum_cl_error_rel),
            ld_weight=float(self.ld_weight),
            area_weight=float(self.area_weight),
            area_min_ratio=self.area_min_ratio,
            area_max_ratio=self.area_max_ratio,
            minimum_thickness_ratio=self.minimum_thickness_ratio,
            maximum_thickness_ratio=self.maximum_thickness_ratio,
        )
        item.validate()
        return item


def validate_v5_extraction_mapping(value: Mapping[str, Any]) -> None:
    errors: list[str] = []
    required = set(V5_REQUIREMENT_JSON_SCHEMA["required"])
    allowed = set(V5_REQUIREMENT_JSON_SCHEMA["properties"])
    for name in sorted(required - set(value)):
        errors.append(f"missing schema field: {name}")
    for name in sorted(set(value) - allowed):
        errors.append(f"unexpected schema field: {name}")
    if value.get("schema_version") != V5_REQUIREMENT_SCHEMA_VERSION:
        errors.append(f"schema_version must equal {V5_REQUIREMENT_SCHEMA_VERSION!r}")
    profile = value.get("task_profile")
    if profile not in {*V5_TASK_NAMES, None}:
        errors.append("task_profile is outside the six-profile closed set")
    if value.get("profile_resolution") not in {
        "explicit",
        "inferred",
        "ambiguous",
        "missing",
    }:
        errors.append("invalid profile_resolution")
    candidates = value.get("profile_candidates")
    if not isinstance(candidates, list) or any(x not in V5_TASK_NAMES for x in candidates):
        errors.append("profile_candidates must contain only V5 profiles")
    elif len(candidates) != len(set(candidates)):
        errors.append("profile_candidates must contain unique values")
    for name in (
        "target_cl",
        "area_min",
        "area_max",
        "requested_ld_weight",
        "requested_area_weight",
        "maximum_cl_error_rel",
        "minimum_thickness_ratio",
        "maximum_thickness_ratio",
    ):
        item = value.get(name)
        if item is not None and (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
        ):
            errors.append(f"{name} must be a finite number or null")
    priority = value.get("relaxation_priority")
    if not isinstance(priority, list) or any(x not in V5_RELAXABLE_FIELDS for x in priority):
        errors.append("relaxation_priority contains an unsupported field")
    for name in ("profile_evidence", "missing_fields", "conflicting_fields", "unsupported_fields"):
        item = value.get(name)
        if not isinstance(item, list) or any(not isinstance(x, str) for x in item):
            errors.append(f"{name} must be an array of strings")
    operating = value.get("requested_operating_conditions")
    if not isinstance(operating, Mapping) or set(operating) != {"alpha_deg", "reynolds", "mach"}:
        errors.append("requested_operating_conditions must contain alpha_deg, reynolds, and mach")
    elif any(
        x is not None
        and (isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)))
        for x in operating.values()
    ):
        errors.append("operating conditions must be finite numbers or null")
    if errors:
        raise SchemaValidationError(tuple(errors))


def _numeric_profile(mapping: Mapping[str, Any], candidates: Sequence[str]) -> str:
    names = [canonical_v5_task_name(x) for x in candidates] or list(V5_TASK_NAMES)
    requested_ld = mapping.get("requested_ld_weight")
    min_t = mapping.get("minimum_thickness_ratio")
    max_t = mapping.get("maximum_thickness_ratio")
    target_cl = mapping.get("target_cl")

    def distance(name: str) -> tuple[float, int]:
        profile = get_v5_task_profile(name)
        terms: list[float] = []
        if requested_ld is not None:
            terms.append(((float(requested_ld) - profile.default_ld_weight) / 0.8) ** 2)
        if min_t is not None:
            terms.append(0.0 if profile.minimum_thickness_ratio is not None else 1.0)
        if max_t is not None:
            terms.append(0.0 if profile.maximum_thickness_ratio is not None else 1.0)
        if target_cl is not None and name == "high_lift":
            terms.append(-0.25)
        return sum(terms), list(V5_TASK_NAMES).index(name)

    return min(names, key=distance)


def compile_v5_mapping(
    mapping: Mapping[str, Any], domain: V5RequirementDomain
) -> dict[str, Any]:
    """Compile a schema-valid extraction and apply the deterministic gate."""

    domain.validate()
    validate_v5_extraction_mapping(mapping)
    if mapping.get("unsupported_fields"):
        return {"execution_status": "rejected", "issues": list(mapping["unsupported_fields"])}

    operating = dict(mapping["requested_operating_conditions"])
    expected = {
        "alpha_deg": domain.alpha_deg,
        "reynolds": domain.reynolds,
        "mach": domain.mach,
    }
    mismatches = [
        name
        for name, value in operating.items()
        if value is not None
        and not math.isclose(float(value), expected[name], rel_tol=0.0, abs_tol=1e-8)
    ]
    if mismatches:
        return {"execution_status": "rejected", "issues": [f"unsupported_{x}" for x in mismatches]}

    candidates = list(mapping.get("profile_candidates") or [])
    profile_value = mapping.get("task_profile")
    resolution = str(mapping.get("profile_resolution"))
    explicit_numeric = any(
        mapping.get(name) is not None
        for name in (
            "target_cl",
            "requested_ld_weight",
            "requested_area_weight",
            "minimum_thickness_ratio",
            "maximum_thickness_ratio",
        )
    )
    if (
        profile_value is not None
        and "task_profile" not in mapping.get("conflicting_fields", [])
    ):
        profile_name = canonical_v5_task_name(str(profile_value))
    elif resolution == "ambiguous" and not explicit_numeric and len(candidates) >= 2:
        return {
            "execution_status": "clarification",
            "issues": ["ambiguous_task_profile"],
            "profile_candidates": candidates,
        }
    else:
        profile_name = _numeric_profile(mapping, candidates)
    profile = get_v5_task_profile(profile_name)

    filled: list[str] = []
    target_cl = mapping.get("target_cl")
    if target_cl is None:
        target_cl = domain.baseline_cl * profile.training_cl_scales[len(profile.training_cl_scales) // 2]
        filled.append("target_cl")
    lower = mapping.get("area_min")
    upper = mapping.get("area_max")
    default_width = 0.02 * domain.baseline_area
    if lower is None and upper is None:
        lower = profile.default_area_pair[0] * domain.baseline_area
        upper = profile.default_area_pair[1] * domain.baseline_area
        filled.extend(("area_min", "area_max"))
    elif lower is None:
        lower = float(upper) - default_width
        filled.append("area_min")
    elif upper is None:
        upper = float(lower) + default_width
        filled.append("area_max")

    requested_ld = mapping.get("requested_ld_weight")
    requested_area = mapping.get("requested_area_weight")
    if requested_ld is None and requested_area is None:
        ld_weight = profile.default_ld_weight
        area_weight = 1.0 - ld_weight
        filled.extend(("requested_ld_weight", "requested_area_weight"))
    elif requested_ld is None:
        area_weight = float(requested_area)
        ld_weight = 1.0 - area_weight
        filled.append("requested_ld_weight")
    elif requested_area is None:
        ld_weight = float(requested_ld)
        area_weight = 1.0 - ld_weight
        filled.append("requested_area_weight")
    else:
        ld_weight = float(requested_ld)
        area_weight = float(requested_area)
    tolerance = mapping.get("maximum_cl_error_rel")
    if tolerance is None:
        tolerance = profile.maximum_cl_error_rel
        filled.append("maximum_cl_error_rel")
    minimum = mapping.get("minimum_thickness_ratio")
    maximum = mapping.get("maximum_thickness_ratio")
    if minimum is None and profile.minimum_thickness_ratio is not None:
        minimum = profile.minimum_thickness_ratio
        filled.append("minimum_thickness_ratio")
    if maximum is None and profile.maximum_thickness_ratio is not None:
        maximum = profile.maximum_thickness_ratio
        filled.append("maximum_thickness_ratio")

    values = [target_cl, lower, upper, ld_weight, area_weight, tolerance]
    if not all(math.isfinite(float(x)) for x in values):
        return {"execution_status": "rejected", "issues": ["non_finite_requirement"]}
    if float(target_cl) <= 0 or float(lower) <= 0 or float(upper) <= float(lower):
        return {"execution_status": "rejected", "issues": ["invalid_requirement_interval"]}
    if not math.isclose(ld_weight + area_weight, 1.0, abs_tol=1e-9):
        return {"execution_status": "clarification", "issues": ["objective_weights_must_sum_to_one"]}
    if not domain.ld_weight_min <= ld_weight <= domain.ld_weight_max:
        return {"execution_status": "rejected", "issues": ["unsupported_objective_weight"]}
    cl_scale = float(target_cl) / domain.baseline_cl
    area_ratios = (float(lower) / domain.baseline_area, float(upper) / domain.baseline_area)
    if not domain.target_cl_scale_min <= cl_scale <= domain.target_cl_scale_max:
        return {"execution_status": "rejected", "issues": ["unsupported_target_cl"]}
    if area_ratios[0] < domain.area_ratio_min or area_ratios[1] > domain.area_ratio_max:
        return {"execution_status": "rejected", "issues": ["unsupported_area_interval"]}
    if not 0.0 < float(tolerance) <= 0.20:
        return {"execution_status": "rejected", "issues": ["unsupported_lift_tolerance"]}
    if minimum is not None and not domain.thickness_ratio_min <= float(minimum) <= domain.thickness_ratio_max:
        return {"execution_status": "rejected", "issues": ["unsupported_minimum_thickness"]}
    if maximum is not None and not domain.thickness_ratio_min <= float(maximum) <= domain.thickness_ratio_max:
        return {"execution_status": "rejected", "issues": ["unsupported_maximum_thickness"]}
    if minimum is not None and maximum is not None and float(maximum) <= float(minimum):
        return {"execution_status": "rejected", "issues": ["invalid_thickness_interval"]}

    priority = tuple(mapping.get("relaxation_priority") or V5_RELAXABLE_FIELDS)
    specification = V5CompiledSpecification(
        task_profile=profile_name,
        target_cl=float(target_cl),
        maximum_cl_error_rel=float(tolerance),
        area_min=float(lower),
        area_max=float(upper),
        reference_area=float(domain.baseline_area),
        ld_weight=float(ld_weight),
        area_weight=float(area_weight),
        minimum_thickness_ratio=None if minimum is None else float(minimum),
        maximum_thickness_ratio=None if maximum is None else float(maximum),
        relaxation_priority=priority,
    )
    return {
        "execution_status": "clarification" if filled else "ready",
        "issues": ["confirmation_required_for_template_completion"] if filled else [],
        "filled_fields": filled,
        "proposed_specification": specification.as_dict(),
        "specification": None if filled else specification,
    }


def propose_v5_infeasibility_repair(
    specification: V5CompiledSpecification,
    *,
    minimum_pool_size: int = 5,
) -> dict[str, Any]:
    """Propose one bounded relaxation; execution still requires confirmation."""

    field = next(iter(specification.relaxation_priority), "maximum_cl_error_rel")
    proposal = specification
    if field == "maximum_cl_error_rel":
        proposal = replace(proposal, maximum_cl_error_rel=min(0.20, proposal.maximum_cl_error_rel + 0.02))
    elif field == "area_interval":
        delta = 0.01 * proposal.reference_area
        proposal = replace(proposal, area_min=proposal.area_min - delta, area_max=proposal.area_max + delta)
    elif field == "minimum_thickness_ratio" and proposal.minimum_thickness_ratio is not None:
        proposal = replace(proposal, minimum_thickness_ratio=max(0.08, proposal.minimum_thickness_ratio - 0.01))
    elif field == "maximum_thickness_ratio" and proposal.maximum_thickness_ratio is not None:
        proposal = replace(proposal, maximum_thickness_ratio=min(0.24, proposal.maximum_thickness_ratio + 0.01))
    return {
        "execution_status": "clarification",
        "issues": [f"verified_pool_below_{int(minimum_pool_size)}"],
        "relaxed_field": field,
        "proposed_specification": proposal.as_dict(),
        "requires_confirmation": True,
    }


class V5RequirementCompiler:
    """DeepSeek-backed semantic compiler with deterministic local validation."""

    def __init__(self, domain: V5RequirementDomain, extractor: DeepSeekExtractor | None = None):
        self.domain = domain
        self.extractor = extractor or DeepSeekExtractor(
            system_prompt=V5_SYSTEM_PROMPT,
            example_request=None,
            example_output=None,
        )

    def compile(self, request: str, *, max_attempts: int = 2) -> dict[str, Any]:
        feedback: list[str] = []
        for attempt in range(1, max_attempts + 1):
            response = self.extractor.extract(
                request,
                schema=V5_REQUIREMENT_JSON_SCHEMA,
                attempt=attempt,
                feedback=feedback,
            )
            try:
                mapping, repairs = parse_json_object(response.content)
                outcome = compile_v5_mapping(mapping, self.domain)
                outcome.update(
                    {
                        "request": str(request),
                        "attempts": attempt,
                        "repairs": list(repairs),
                        "extractor_metadata": dict(response.metadata),
                        "schema_hash": hashlib.sha256(
                            json.dumps(V5_REQUIREMENT_JSON_SCHEMA, sort_keys=True).encode("utf-8")
                        ).hexdigest(),
                    }
                )
                return outcome
            except SchemaValidationError as exc:
                feedback = list(exc.errors)
        return {
            "request": str(request),
            "execution_status": None,
            "attempts": max_attempts,
            "compiler_error": "; ".join(feedback),
        }
