"""Data models for validation-driven natural-language requirements.

The public execution status deliberately contains only the three manuscript
states: ``ready``, ``clarification``, and ``rejected``.  Infrastructure
failures are represented separately by ``CompilerResult.compiler_error`` so
that an unavailable model service is never misreported as a rejected user
request.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence


ExecutionStatus = Literal["ready", "clarification", "rejected"]
IssueKind = Literal["clarification", "rejected", "compiler_error"]
ProfileResolution = Literal[
    "explicit",
    "inferred",
    "ambiguous",
    "missing",
    "confirmed",
]


@dataclass(frozen=True)
class CompilerIssue:
    """One deterministic reason attached to a compiler result."""

    code: str
    field: str
    kind: IssueKind
    message: str
    source: str = "validator"

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class RequestedOperatingConditions:
    """Operating conditions explicitly mentioned by the user, if any."""

    alpha_deg: float | None = None
    reynolds: float | None = None
    mach: float | None = None

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None
    ) -> "RequestedOperatingConditions":
        value = value or {}
        return cls(
            alpha_deg=_optional_float(value.get("alpha_deg")),
            reynolds=_optional_float(value.get("reynolds")),
            mach=_optional_float(value.get("mach")),
        )


@dataclass(frozen=True)
class RawRequirementExtraction:
    """Schema-valid but not yet engineering-valid LLM output."""

    schema_version: str
    task_profile: str | None
    profile_resolution: ProfileResolution
    profile_candidates: tuple[str, ...]
    profile_evidence: tuple[str, ...]
    target_cl: float | None
    area_min: float | None
    area_max: float | None
    requested_ld_weight: float | None
    requested_area_weight: float | None
    minimum_thickness_ratio: float | None
    requested_operating_conditions: RequestedOperatingConditions
    missing_fields: tuple[str, ...] = ()
    conflicting_fields: tuple[str, ...] = ()
    unsupported_fields: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RawRequirementExtraction":
        return cls(
            schema_version=str(value["schema_version"]),
            task_profile=_optional_string(value.get("task_profile")),
            profile_resolution=str(value["profile_resolution"]),
            profile_candidates=_string_tuple(value.get("profile_candidates", ())),
            profile_evidence=_string_tuple(value.get("profile_evidence", ())),
            target_cl=_optional_float(value.get("target_cl")),
            area_min=_optional_float(value.get("area_min")),
            area_max=_optional_float(value.get("area_max")),
            requested_ld_weight=_optional_float(value.get("requested_ld_weight")),
            requested_area_weight=_optional_float(
                value.get("requested_area_weight")
            ),
            minimum_thickness_ratio=_optional_float(
                value.get("minimum_thickness_ratio")
            ),
            requested_operating_conditions=(
                RequestedOperatingConditions.from_mapping(
                    value.get("requested_operating_conditions")
                )
            ),
            missing_fields=_string_tuple(value.get("missing_fields", ())),
            conflicting_fields=_string_tuple(
                value.get("conflicting_fields", ())
            ),
            unsupported_fields=_string_tuple(
                value.get("unsupported_fields", ())
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutableRequirement:
    """Canonical requirement that is safe to pass to optimization code."""

    task_profile: str
    target_cl: float
    area_min: float
    area_max: float
    reference_area: float
    ld_weight: float
    area_weight: float
    minimum_thickness_ratio: float | None
    maximum_cl_error_rel: float
    alpha_deg: float = 4.0
    reynolds: float = 1.0e6
    mach: float = 0.0

    @property
    def area_min_ratio(self) -> float:
        """Internal lower area ratio used by retrieval and the PPO policy."""

        return float(self.area_min / self.reference_area)

    @property
    def area_max_ratio(self) -> float:
        """Internal upper area ratio used by retrieval and the PPO policy."""

        return float(self.area_max / self.reference_area)

    @property
    def profile_label(self) -> str:
        labels = {
            "glider": "glider-oriented",
            "cargo": "cargo-oriented",
            "cruise": "cruise-oriented",
            "general": "balanced-purpose",
        }
        return labels[self.task_profile]

    def condition_vector(
        self,
    ) -> tuple[float, float, float, float, float, float]:
        return (
            float(self.target_cl),
            float(self.area_min_ratio),
            float(self.area_max_ratio),
            float(self.ld_weight),
            float(self.area_weight),
            float(self.minimum_thickness_ratio or 0.0),
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["area_definition"] = "unit-chord sectional area A/c^2"
        data["area_min_ratio"] = self.area_min_ratio
        data["area_max_ratio"] = self.area_max_ratio
        data["area_normalization"] = {
            "internal_representation": "area_ratio_to_reference",
            "reference_airfoil": "NACA2412",
            "reference_area": float(self.reference_area),
        }
        data["profile_label"] = self.profile_label
        data["condition_vector"] = list(self.condition_vector())
        return data

    def to_task_requirement(
        self,
        *,
        condition_id: str,
        baseline_cl: float,
        split: str = "request",
    ):
        """Adapt the compiled request to the existing frozen task protocol."""

        from src.optimization.task_profiles import TaskRequirement

        baseline = float(baseline_cl)
        if baseline <= 0.0:
            raise ValueError("baseline_cl must be positive")
        requirement = TaskRequirement(
            condition_id=str(condition_id),
            task=self.task_profile,
            split=str(split),
            target_cl_scale=float(self.target_cl / baseline),
            target_cl=float(self.target_cl),
            ld_weight=float(self.ld_weight),
            area_weight=float(self.area_weight),
            area_min_ratio=float(self.area_min_ratio),
            area_max_ratio=float(self.area_max_ratio),
            minimum_thickness_ratio=self.minimum_thickness_ratio,
            maximum_cl_error_rel=float(self.maximum_cl_error_rel),
            alpha_deg=float(self.alpha_deg),
            reynolds=float(self.reynolds),
            mach=float(self.mach),
        )
        requirement.validate()
        return requirement


@dataclass(frozen=True)
class ExtractionResponse:
    """Provider-neutral result returned by a requirement extractor."""

    content: Mapping[str, Any] | str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletionProposal:
    """Deterministic task-template completion awaiting user confirmation."""

    proposal_id: str
    template_version: str
    option_kind: str
    task_profile: str
    target_cl: float
    area_min: float
    area_max: float
    reference_area: float
    ld_weight: float
    area_weight: float
    maximum_cl_error_rel: float
    minimum_thickness_ratio: float | None
    filled_fields: tuple[str, ...]
    value_sources: tuple[tuple[str, str], ...]
    requires_confirmation: bool = True

    @property
    def area_min_ratio(self) -> float:
        return float(self.area_min / self.reference_area)

    @property
    def area_max_ratio(self) -> float:
        return float(self.area_max / self.reference_area)

    def as_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "template_version": self.template_version,
            "option_kind": self.option_kind,
            "task_profile": self.task_profile,
            "target_cl": float(self.target_cl),
            "area_min": float(self.area_min),
            "area_max": float(self.area_max),
            "ld_weight": float(self.ld_weight),
            "area_weight": float(self.area_weight),
            "maximum_cl_error_rel": float(self.maximum_cl_error_rel),
            "minimum_thickness_ratio": self.minimum_thickness_ratio,
            "area_definition": "unit-chord sectional area A/c^2",
            "area_min_ratio": self.area_min_ratio,
            "area_max_ratio": self.area_max_ratio,
            "area_normalization": {
                "internal_representation": "area_ratio_to_reference",
                "reference_airfoil": "NACA2412",
                "reference_area": float(self.reference_area),
            },
            "filled_fields": list(self.filled_fields),
            "value_sources": dict(self.value_sources),
            "requires_confirmation": bool(self.requires_confirmation),
        }


@dataclass(frozen=True)
class CompilerResult:
    """Auditable output of the complete compiler pipeline."""

    request_text: str
    execution_status: ExecutionStatus | None
    raw_extraction: RawRequirementExtraction | None
    executable_requirement: ExecutableRequirement | None
    issues: tuple[CompilerIssue, ...]
    attempts: int
    original_raw_extraction: RawRequirementExtraction | None = None
    completion_options: tuple[CompletionProposal, ...] = ()
    applied_completion: CompletionProposal | None = None
    confirmed_proposal_id: str | None = None
    confirmation_message: str | None = None
    repairs: tuple[str, ...] = ()
    raw_outputs: tuple[Any, ...] = ()
    extractor_metadata: tuple[Mapping[str, Any], ...] = ()
    schema_hash: str = ""
    prompt_hash: str = ""
    compiler_error: str | None = None

    @property
    def is_executable(self) -> bool:
        return (
            self.execution_status == "ready"
            and self.executable_requirement is not None
            and self.compiler_error is None
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_text": self.request_text,
            "execution_status": self.execution_status,
            "raw_extraction": (
                None if self.raw_extraction is None else self.raw_extraction.as_dict()
            ),
            "original_raw_extraction": (
                None
                if self.original_raw_extraction is None
                else self.original_raw_extraction.as_dict()
            ),
            "executable_requirement": (
                None
                if self.executable_requirement is None
                else self.executable_requirement.as_dict()
            ),
            "issues": [issue.as_dict() for issue in self.issues],
            "completion_proposal": (
                self.completion_options[0].as_dict()
                if len(self.completion_options) == 1
                else None
            ),
            "completion_options": (
                [item.as_dict() for item in self.completion_options]
                if len(self.completion_options) > 1
                else []
            ),
            "applied_completion": (
                None
                if self.applied_completion is None
                else self.applied_completion.as_dict()
            ),
            "confirmed_proposal_id": self.confirmed_proposal_id,
            "confirmation_message": self.confirmation_message,
            "attempts": int(self.attempts),
            "repairs": list(self.repairs),
            "raw_outputs": list(self.raw_outputs),
            "extractor_metadata": [dict(item) for item in self.extractor_metadata],
            "schema_hash": self.schema_hash,
            "prompt_hash": self.prompt_hash,
            "compiler_error": self.compiler_error,
            "is_executable": self.is_executable,
        }


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_string(value: Any) -> str | None:
    return None if value is None else str(value).strip()


def _string_tuple(value: Sequence[Any]) -> tuple[str, ...]:
    return tuple(str(item).strip() for item in value if str(item).strip())
