"""Strict structured-output schema and dependency-free validation helpers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping


REQUIREMENT_SCHEMA_VERSION = "requirement-extraction-v4"
TASK_PROFILE_VALUES = ("glider", "cargo", "cruise", "general")
PROFILE_RESOLUTION_VALUES = ("explicit", "inferred", "ambiguous", "missing")

REQUIREMENT_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "urn:airfoil:requirement-extraction-v4",
    "title": "Airfoil requirement extraction",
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
        "minimum_thickness_ratio",
        "requested_operating_conditions",
        "missing_fields",
        "conflicting_fields",
        "unsupported_fields",
    ],
    "properties": {
        "schema_version": {"const": REQUIREMENT_SCHEMA_VERSION},
        "task_profile": {"enum": [*TASK_PROFILE_VALUES, None]},
        "profile_resolution": {
            "type": "string",
            "enum": list(PROFILE_RESOLUTION_VALUES),
        },
        "profile_candidates": {
            "type": "array",
            "items": {"type": "string", "enum": list(TASK_PROFILE_VALUES)},
            "uniqueItems": True,
        },
        "profile_evidence": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
        "target_cl": {"type": ["number", "null"]},
        "area_min": {
            "type": ["number", "null"],
            "description": "Unit-chord sectional area A/c^2 lower bound",
        },
        "area_max": {
            "type": ["number", "null"],
            "description": "Unit-chord sectional area A/c^2 upper bound",
        },
        "requested_ld_weight": {"type": ["number", "null"]},
        "requested_area_weight": {"type": ["number", "null"]},
        "minimum_thickness_ratio": {"type": ["number", "null"]},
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
        "missing_fields": {
            "type": "array",
            "items": {"type": "string"},
        },
        "conflicting_fields": {
            "type": "array",
            "items": {"type": "string"},
        },
        "unsupported_fields": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
}


@dataclass(frozen=True)
class SchemaValidationError(ValueError):
    errors: tuple[str, ...]

    def __str__(self) -> str:
        return "; ".join(self.errors)


def schema_hash() -> str:
    payload = json.dumps(
        REQUIREMENT_JSON_SCHEMA,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_json_object(
    value: Mapping[str, Any] | str,
    *,
    allow_code_fence_repair: bool = True,
) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """Parse a JSON object, allowing only an auditable code-fence repair."""

    if isinstance(value, Mapping):
        return dict(value), ()
    if not isinstance(value, str):
        raise SchemaValidationError(("extractor output must be a mapping or JSON string",))

    text = value.strip()
    repairs: list[str] = []
    if allow_code_fence_repair and text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
        if match is not None:
            text = match.group(1)
            repairs.append("stripped_json_code_fence")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError((f"invalid JSON: {exc.msg}",)) from exc
    if not isinstance(parsed, Mapping):
        raise SchemaValidationError(("top-level JSON value must be an object",))
    return dict(parsed), tuple(repairs)


def validate_extraction_mapping(value: Mapping[str, Any]) -> None:
    """Validate the frozen extraction schema without a runtime dependency."""

    errors: list[str] = []
    required = set(REQUIREMENT_JSON_SCHEMA["required"])
    allowed = set(REQUIREMENT_JSON_SCHEMA["properties"])
    present = set(value)
    for name in sorted(required - present):
        errors.append(f"missing schema field: {name}")
    for name in sorted(present - allowed):
        errors.append(f"unexpected schema field: {name}")

    if value.get("schema_version") != REQUIREMENT_SCHEMA_VERSION:
        errors.append(
            f"schema_version must equal {REQUIREMENT_SCHEMA_VERSION!r}"
        )

    task_profile = value.get("task_profile")
    if task_profile not in {*TASK_PROFILE_VALUES, None}:
        errors.append(
            "task_profile must be one of glider, cargo, cruise, general, or null"
        )

    profile_resolution = value.get("profile_resolution")
    if profile_resolution not in PROFILE_RESOLUTION_VALUES:
        errors.append(
            "profile_resolution must be explicit, inferred, ambiguous, or missing"
        )

    profile_candidates = value.get("profile_candidates")
    if not isinstance(profile_candidates, list):
        errors.append("profile_candidates must be an array")
    else:
        if any(item not in TASK_PROFILE_VALUES for item in profile_candidates):
            errors.append("profile_candidates contains an unsupported profile")
        if len(profile_candidates) != len(set(profile_candidates)):
            errors.append("profile_candidates must contain unique values")

    profile_evidence = value.get("profile_evidence")
    if not isinstance(profile_evidence, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in profile_evidence
    ):
        errors.append("profile_evidence must be an array of non-empty strings")

    numeric_fields = (
        "target_cl",
        "area_min",
        "area_max",
        "requested_ld_weight",
        "requested_area_weight",
        "minimum_thickness_ratio",
    )
    for name in numeric_fields:
        if not _is_finite_number_or_none(value.get(name)):
            errors.append(f"{name} must be a finite number or null")

    conditions = value.get("requested_operating_conditions")
    if not isinstance(conditions, Mapping):
        errors.append("requested_operating_conditions must be an object")
    else:
        required_conditions = {"alpha_deg", "reynolds", "mach"}
        condition_keys = set(conditions)
        for name in sorted(required_conditions - condition_keys):
            errors.append(f"missing operating-condition field: {name}")
        for name in sorted(condition_keys - required_conditions):
            errors.append(f"unexpected operating-condition field: {name}")
        for name in sorted(required_conditions):
            if not _is_finite_number_or_none(conditions.get(name)):
                errors.append(f"{name} must be a finite number or null")

    for name in ("missing_fields", "conflicting_fields", "unsupported_fields"):
        item = value.get(name)
        if not isinstance(item, list) or any(
            not isinstance(entry, str) for entry in item
        ):
            errors.append(f"{name} must be an array of strings")

    if errors:
        raise SchemaValidationError(tuple(errors))


def _is_finite_number_or_none(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))
