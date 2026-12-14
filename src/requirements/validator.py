"""Deterministic engineering validation for extracted requirements."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

from src.optimization.task_profiles import (
    EXPANDED_CARGO_LOW_AREA_EVALUATION_PAIR,
    EXPANDED_EVALUATION_SPECS,
    EXPANDED_TRAIN_AREA_PAIRS,
    EXPANDED_TRAIN_CL_SCALES,
    TASK_NAMES,
    canonical_task_name,
    get_task_profile,
)

from .models import (
    CompilerIssue,
    ExecutableRequirement,
    ExecutionStatus,
    RawRequirementExtraction,
)


@dataclass(frozen=True)
class SupportedRequirementDomain:
    """Frozen numerical and operating-condition support of the deployed system."""

    baseline_cl: float
    baseline_area: float
    target_cl_min: float
    target_cl_max: float
    area_bounds_by_profile: dict[str, tuple[float, float]]
    ld_weight_min: float = 0.10
    ld_weight_max: float = 0.90
    alpha_deg: float = 4.0
    reynolds: float = 1.0e6
    mach: float = 0.0
    absolute_tolerance: float = 1.0e-9

    @classmethod
    def from_frozen_expanded_protocol(
        cls, baseline_cl: float, baseline_area: float
    ) -> "SupportedRequirementDomain":
        """Build support bounds from the protocol constants used by experiments."""

        baseline = float(baseline_cl)
        if not math.isfinite(baseline) or baseline <= 0.0:
            raise ValueError("baseline_cl must be finite and positive")
        reference_area = float(baseline_area)
        if not math.isfinite(reference_area) or reference_area <= 0.0:
            raise ValueError("baseline_area must be finite and positive")
        cl_scales = [float(value) for value in EXPANDED_TRAIN_CL_SCALES]
        cl_scales.extend(float(spec[1]) for spec in EXPANDED_EVALUATION_SPECS)

        all_area_pairs = [tuple(map(float, pair)) for pair in EXPANDED_TRAIN_AREA_PAIRS]
        all_area_pairs.extend(
            tuple(map(float, spec[2])) for spec in EXPANDED_EVALUATION_SPECS
        )
        noncargo_min = min(pair[0] for pair in all_area_pairs)
        global_max = max(pair[1] for pair in all_area_pairs)
        cargo_min = min(
            min(pair[0] for pair in EXPANDED_TRAIN_AREA_PAIRS),
            float(EXPANDED_CARGO_LOW_AREA_EVALUATION_PAIR[0]),
        )
        return cls(
            baseline_cl=baseline,
            baseline_area=reference_area,
            target_cl_min=baseline * min(cl_scales),
            target_cl_max=baseline * max(cl_scales),
            area_bounds_by_profile={
                "glider": (noncargo_min, global_max),
                "cargo": (cargo_min, global_max),
                "cruise": (noncargo_min, global_max),
                "general": (noncargo_min, global_max),
            },
        )

    def validate(self) -> None:
        if not math.isfinite(self.baseline_area) or self.baseline_area <= 0.0:
            raise ValueError("baseline_area must be finite and positive")
        if self.target_cl_max <= self.target_cl_min:
            raise ValueError("target_cl_max must exceed target_cl_min")
        for profile in ("glider", "cargo", "cruise", "general"):
            if profile not in self.area_bounds_by_profile:
                raise ValueError(f"missing area support for profile {profile!r}")
            lower, upper = self.area_bounds_by_profile[profile]
            if lower <= 0.0 or upper <= lower:
                raise ValueError(f"invalid area support for profile {profile!r}")
        if not 0.0 <= self.ld_weight_min < self.ld_weight_max <= 1.0:
            raise ValueError("invalid continuous L/D-weight support")


@dataclass(frozen=True)
class ValidationOutcome:
    execution_status: ExecutionStatus
    executable_requirement: ExecutableRequirement | None
    issues: tuple[CompilerIssue, ...]


class DeterministicRequirementValidator:
    """Compute the final execution gate independently of the LLM provider."""

    def __init__(self, domain: SupportedRequirementDomain):
        domain.validate()
        self.domain = domain

    def validate(
        self,
        raw: RawRequirementExtraction,
        *,
        request_text: str | None = None,
    ) -> ValidationOutcome:
        issues: list[CompilerIssue] = []
        numerically_resolved_profile = self._numerically_resolved_profile(raw)
        for field_name in raw.missing_fields:
            if field_name == "task_profile" and numerically_resolved_profile is not None:
                continue
            _add_issue(
                issues,
                code="reported_missing_field",
                field=field_name,
                kind="clarification",
                message=f"The request is missing required information for {field_name}.",
                source="extraction",
            )
        for field_name in raw.conflicting_fields:
            if field_name == "task_profile" and numerically_resolved_profile is not None:
                continue
            _add_issue(
                issues,
                code="reported_conflicting_field",
                field=field_name,
                kind="clarification",
                message=f"The request contains conflicting information for {field_name}.",
                source="extraction",
            )
        for field_name in raw.unsupported_fields:
            _add_issue(
                issues,
                code="reported_unsupported_field",
                field=field_name,
                kind="rejected",
                message=f"The requested field {field_name} is outside system support.",
                source="extraction",
            )

        profile_name = self._validate_profile(
            raw,
            issues,
            request_text=request_text,
            numerically_resolved_profile=numerically_resolved_profile,
        )
        target_cl = self._validate_target_cl(raw, issues)
        area_values = self._validate_area(raw, profile_name, issues)
        weights = self._validate_weights(raw, profile_name, issues)
        thickness = self._validate_thickness(raw, profile_name, issues)
        maximum_cl_error_rel = (
            None
            if profile_name is None
            else float(get_task_profile(profile_name).maximum_cl_error_rel)
        )
        self._validate_operating_conditions(raw, issues)

        status = _status_from_issues(issues)
        executable: ExecutableRequirement | None = None
        if (
            status == "ready"
            and profile_name is not None
            and target_cl is not None
            and area_values is not None
            and weights is not None
            and maximum_cl_error_rel is not None
        ):
            executable = ExecutableRequirement(
                task_profile=profile_name,
                target_cl=target_cl,
                area_min=area_values[0],
                area_max=area_values[1],
                reference_area=float(self.domain.baseline_area),
                ld_weight=weights[0],
                area_weight=weights[1],
                minimum_thickness_ratio=thickness,
                maximum_cl_error_rel=maximum_cl_error_rel,
                alpha_deg=float(self.domain.alpha_deg),
                reynolds=float(self.domain.reynolds),
                mach=float(self.domain.mach),
            )
        return ValidationOutcome(
            execution_status=status,
            executable_requirement=executable,
            issues=tuple(issues),
        )

    def _validate_profile(
        self,
        raw: RawRequirementExtraction,
        issues: list[CompilerIssue],
        *,
        request_text: str | None,
        numerically_resolved_profile: str | None,
    ) -> str | None:
        resolution = raw.profile_resolution
        candidates = tuple(raw.profile_candidates)
        evidence = tuple(raw.profile_evidence)

        if request_text is not None:
            normalized_request = _normalize_profile_text(request_text)
            invalid_evidence = [
                item
                for item in evidence
                if _normalize_profile_text(item) not in normalized_request
            ]
            if invalid_evidence:
                _add_issue(
                    issues,
                    code="unverifiable_profile_evidence",
                    field="profile_evidence",
                    kind="clarification",
                    message=(
                        "Every profile-evidence span must be copied verbatim "
                        "from the design request."
                    ),
                    source="extraction",
                )

        if numerically_resolved_profile is not None:
            return numerically_resolved_profile

        if resolution == "ambiguous":
            if raw.task_profile is not None:
                _add_issue(
                    issues,
                    code="inconsistent_ambiguous_profile",
                    field="task_profile",
                    kind="clarification",
                    message="An ambiguous profile must not select a task_profile.",
                    source="extraction",
                )
            if len(candidates) < 2:
                _add_issue(
                    issues,
                    code="insufficient_ambiguous_candidates",
                    field="profile_candidates",
                    kind="clarification",
                    message="An ambiguous profile must report at least two candidates.",
                    source="extraction",
                )
            candidate_text = ", ".join(candidates) if candidates else "none"
            _add_issue(
                issues,
                code="ambiguous_task_profile",
                field="task_profile",
                kind="clarification",
                message=(
                    "The dominant task profile is ambiguous; reported "
                    f"candidates: {candidate_text}."
                ),
                source="extraction",
            )
            return None

        if resolution == "missing":
            if raw.task_profile is not None or candidates or evidence:
                _add_issue(
                    issues,
                    code="inconsistent_missing_profile",
                    field="task_profile,profile_candidates,profile_evidence",
                    kind="clarification",
                    message=(
                        "A missing profile must have a null task_profile and "
                        "empty candidates and evidence."
                    ),
                    source="extraction",
                )
            _add_issue(
                issues,
                code="missing_task_profile",
                field="task_profile",
                kind="clarification",
                message="The request contains no evidence for a supported task profile.",
            )
            return None

        if raw.task_profile is None or not raw.task_profile.strip():
            _add_issue(
                issues,
                code="missing_resolved_task_profile",
                field="task_profile",
                kind="clarification",
                message=(
                    f"A {resolution} profile resolution must select one task_profile."
                ),
                source="extraction",
            )
            return None
        try:
            profile_name = canonical_task_name(raw.task_profile)
        except ValueError:
            _add_issue(
                issues,
                code="unresolved_task_profile",
                field="task_profile",
                kind="clarification",
                message=f"The profile {raw.task_profile!r} cannot be routed unambiguously.",
            )
            return None
        if candidates != (profile_name,):
            _add_issue(
                issues,
                code="inconsistent_profile_candidates",
                field="profile_candidates",
                kind="clarification",
                message=(
                    "An explicit or inferred profile must report exactly the "
                    "selected canonical profile as its sole candidate."
                ),
                source="extraction",
            )
        if not evidence and resolution != "confirmed":
            _add_issue(
                issues,
                code="missing_profile_evidence",
                field="profile_evidence",
                kind="clarification",
                message=(
                    "An explicit or inferred profile requires verbatim evidence "
                    "from the design request."
                ),
                source="extraction",
            )
        return profile_name

    def _numerically_resolved_profile(
        self,
        raw: RawRequirementExtraction,
    ) -> str | None:
        """Resolve an omitted or ambiguous label from a complete weight pair."""

        if raw.profile_resolution not in {"ambiguous", "missing"}:
            return None
        if raw.unsupported_fields:
            return None
        if any(item != "task_profile" for item in raw.missing_fields):
            return None
        if any(item != "task_profile" for item in raw.conflicting_fields):
            return None
        required = (
            raw.target_cl,
            raw.area_min,
            raw.area_max,
            raw.requested_ld_weight,
            raw.requested_area_weight,
        )
        if any(value is None for value in required):
            return None
        values = tuple(float(value) for value in required)
        if not all(math.isfinite(value) for value in values):
            return None
        target_cl, area_min, area_max, ld_weight, area_weight = values
        tolerance = self.domain.absolute_tolerance
        if target_cl <= 0.0 or area_min <= 0.0 or area_max <= area_min:
            return None
        if ld_weight < 0.0 or area_weight < 0.0:
            return None
        if not math.isclose(ld_weight + area_weight, 1.0, abs_tol=tolerance):
            return None
        if not (
            self.domain.ld_weight_min - tolerance
            <= ld_weight
            <= self.domain.ld_weight_max + tolerance
        ):
            return None

        if raw.profile_resolution == "ambiguous":
            if raw.task_profile is not None or len(raw.profile_candidates) < 2:
                return None
            candidate_names: list[str] = []
            for candidate in raw.profile_candidates:
                try:
                    name = canonical_task_name(candidate)
                except ValueError:
                    return None
                if name not in candidate_names:
                    candidate_names.append(name)
            if len(candidate_names) < 2:
                return None
            candidate_names = list(TASK_NAMES)
        else:
            if (
                raw.task_profile is not None
                or raw.profile_candidates
                or raw.profile_evidence
            ):
                return None
            candidate_names = list(TASK_NAMES)

        def distance(name: str) -> tuple[float, int]:
            profile = get_task_profile(name)
            value = ((ld_weight - profile.ppo_ld_weight) / 0.8) ** 2
            if raw.minimum_thickness_ratio is not None:
                value += 0.0 if profile.minimum_thickness_ratio is not None else 1.0
            return value, list(TASK_NAMES).index(name)

        return min(candidate_names, key=distance)

    def _validate_target_cl(
        self,
        raw: RawRequirementExtraction,
        issues: list[CompilerIssue],
    ) -> float | None:
        if raw.target_cl is None:
            _add_issue(
                issues,
                code="missing_target_cl",
                field="target_cl",
                kind="clarification",
                message="The target lift coefficient is required.",
            )
            return None
        value = float(raw.target_cl)
        if value <= 0.0:
            _add_issue(
                issues,
                code="invalid_target_cl",
                field="target_cl",
                kind="rejected",
                message="The target lift coefficient must be positive.",
            )
            return None
        tolerance = self.domain.absolute_tolerance
        if not (
            self.domain.target_cl_min - tolerance
            <= value
            <= self.domain.target_cl_max + tolerance
        ):
            _add_issue(
                issues,
                code="unsupported_target_cl",
                field="target_cl",
                kind="rejected",
                message=(
                    f"target_cl={value:.8g} is outside the supported interval "
                    f"[{self.domain.target_cl_min:.8g}, "
                    f"{self.domain.target_cl_max:.8g}]."
                ),
            )
            return None
        return value

    def _validate_area(
        self,
        raw: RawRequirementExtraction,
        profile_name: str | None,
        issues: list[CompilerIssue],
    ) -> tuple[float, float] | None:
        if raw.area_min is None:
            _add_issue(
                issues,
                code="missing_area_min",
                field="area_min",
                kind="clarification",
                message="The lower unit-chord sectional-area bound A/c^2 is required.",
            )
        if raw.area_max is None:
            _add_issue(
                issues,
                code="missing_area_max",
                field="area_max",
                kind="clarification",
                message="The upper unit-chord sectional-area bound A/c^2 is required.",
            )
        if raw.area_min is None or raw.area_max is None:
            return None
        lower = float(raw.area_min)
        upper = float(raw.area_max)
        if lower <= 0.0 or upper <= 0.0 or upper <= lower:
            _add_issue(
                issues,
                code="invalid_area_interval",
                field="area_min,area_max",
                kind="rejected",
                message="The area interval A/c^2 must satisfy 0 < min < max.",
            )
            return None
        if profile_name is None:
            return lower, upper
        supported_lower_ratio, supported_upper_ratio = (
            self.domain.area_bounds_by_profile[profile_name]
        )
        supported_lower = supported_lower_ratio * self.domain.baseline_area
        supported_upper = supported_upper_ratio * self.domain.baseline_area
        tolerance = self.domain.absolute_tolerance
        if (
            lower < supported_lower - tolerance
            or upper > supported_upper + tolerance
        ):
            _add_issue(
                issues,
                code="unsupported_area_interval",
                field="area_min,area_max",
                kind="rejected",
                message=(
                    f"The area interval [{lower:.8g}, {upper:.8g}] is outside "
                    f"the supported {profile_name} A/c^2 interval "
                    f"[{supported_lower:.8g}, {supported_upper:.8g}]."
                ),
            )
            return None
        return lower, upper

    def _validate_weights(
        self,
        raw: RawRequirementExtraction,
        profile_name: str | None,
        issues: list[CompilerIssue],
    ) -> tuple[float, float] | None:
        if profile_name is None:
            return None
        profile = get_task_profile(profile_name)
        expected = (float(profile.ppo_ld_weight), float(profile.ppo_area_weight))
        ld_weight = raw.requested_ld_weight
        area_weight = raw.requested_area_weight
        if ld_weight is None and area_weight is None:
            return expected
        if (ld_weight is None) != (area_weight is None):
            _add_issue(
                issues,
                code="incomplete_preference_weights",
                field="requested_ld_weight,requested_area_weight",
                kind="clarification",
                message="Both preference weights must be provided together.",
            )
            return None
        assert ld_weight is not None and area_weight is not None
        ld_value = float(ld_weight)
        area_value = float(area_weight)
        tolerance = self.domain.absolute_tolerance
        if (
            ld_value < 0.0
            or area_value < 0.0
            or not math.isclose(ld_value + area_value, 1.0, abs_tol=tolerance)
        ):
            _add_issue(
                issues,
                code="invalid_preference_weights",
                field="requested_ld_weight,requested_area_weight",
                kind="clarification",
                message="Preference weights must be non-negative and sum to one.",
            )
            return None
        if not (
            self.domain.ld_weight_min - tolerance
            <= ld_value
            <= self.domain.ld_weight_max + tolerance
        ):
            _add_issue(
                issues,
                code="unsupported_preference_weight",
                field="requested_ld_weight,requested_area_weight",
                kind="rejected",
                message=(
                    "The requested L/D weight is outside the supported "
                    f"continuous interval [{self.domain.ld_weight_min:.3g}, "
                    f"{self.domain.ld_weight_max:.3g}]."
                ),
            )
            return None
        return ld_value, area_value

    def _validate_thickness(
        self,
        raw: RawRequirementExtraction,
        profile_name: str | None,
        issues: list[CompilerIssue],
    ) -> float | None:
        if profile_name is None:
            return None
        expected = get_task_profile(profile_name).minimum_thickness_ratio
        requested = raw.minimum_thickness_ratio
        tolerance = self.domain.absolute_tolerance
        if requested is None:
            return None if expected is None else float(expected)
        requested_value = float(requested)
        if requested_value <= 0.0:
            _add_issue(
                issues,
                code="invalid_thickness_requirement",
                field="minimum_thickness_ratio",
                kind="rejected",
                message="The minimum thickness ratio must be positive.",
            )
            return None
        if not math.isclose(requested_value, 0.12, abs_tol=tolerance):
            _add_issue(
                issues,
                code="unsupported_thickness_requirement",
                field="minimum_thickness_ratio",
                kind="rejected",
                message=(
                    "The current protocol supports an explicit "
                    "minimum thickness ratio of 0.12 or no lower bound."
                ),
            )
            return None
        return requested_value

    def _validate_operating_conditions(
        self,
        raw: RawRequirementExtraction,
        issues: list[CompilerIssue],
    ) -> None:
        requested = raw.requested_operating_conditions
        checks = (
            ("alpha_deg", requested.alpha_deg, self.domain.alpha_deg),
            ("reynolds", requested.reynolds, self.domain.reynolds),
            ("mach", requested.mach, self.domain.mach),
        )
        tolerance = self.domain.absolute_tolerance
        for field_name, value, expected in checks:
            if value is None:
                continue
            if not math.isclose(float(value), float(expected), abs_tol=tolerance):
                _add_issue(
                    issues,
                    code="unsupported_operating_condition",
                    field=field_name,
                    kind="rejected",
                    message=(
                        f"{field_name}={float(value):.8g} is unsupported; the "
                        f"frozen value is {float(expected):.8g}."
                    ),
                )


def _status_from_issues(issues: list[CompilerIssue]) -> ExecutionStatus:
    if any(issue.kind == "rejected" for issue in issues):
        return "rejected"
    if any(issue.kind == "clarification" for issue in issues):
        return "clarification"
    return "ready"


def _normalize_profile_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", "", text)


def _add_issue(
    issues: list[CompilerIssue],
    *,
    code: str,
    field: str,
    kind,
    message: str,
    source: str = "validator",
) -> None:
    candidate = CompilerIssue(
        code=str(code),
        field=str(field),
        kind=kind,
        message=str(message),
        source=str(source),
    )
    signature = (candidate.code, candidate.field, candidate.kind, candidate.message)
    if signature not in {
        (item.code, item.field, item.kind, item.message) for item in issues
    }:
        issues.append(candidate)
