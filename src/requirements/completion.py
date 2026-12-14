"""Deterministic, confirmation-gated completion of supported requirements."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Sequence

from src.optimization.task_profiles import (
    EXPANDED_TRAIN_AREA_PAIRS,
    EXPANDED_TRAIN_CL_SCALES,
    TASK_NAMES,
    canonical_task_name,
    get_task_profile,
)

from .models import CompilerIssue, CompletionProposal, RawRequirementExtraction
from .validator import SupportedRequirementDomain


@dataclass(frozen=True)
class TaskCompletionTemplate:
    task_profile: str
    target_cl_scale: float
    area_min_ratio: float
    area_max_ratio: float
    ld_weight: float
    minimum_thickness_ratio: float | None = None


TASK_COMPLETION_TEMPLATES: dict[str, TaskCompletionTemplate] = {
    "glider": TaskCompletionTemplate("glider", 1.00, 1.00, 1.02, 0.90),
    "cargo": TaskCompletionTemplate("cargo", 1.00, 1.06, 1.08, 0.10, 0.12),
    "cruise": TaskCompletionTemplate("cruise", 1.00, 1.02, 1.04, 0.70),
    "general": TaskCompletionTemplate("general", 1.00, 1.02, 1.04, 0.50),
}

DEFAULT_AREA_RATIO_INTERVAL_WIDTH = 0.02
COMPLETION_TEMPLATE_VERSION = "requirement-completion-v3-continuous-weight"


class RequirementCompletionEngine:
    """Propose only frozen, in-support values and never execute implicitly."""

    def __init__(self, domain: SupportedRequirementDomain):
        self.domain = domain
        self._validate_templates()

    def propose(
        self,
        raw: RawRequirementExtraction,
        *,
        request_text: str,
        issues: Sequence[CompilerIssue],
    ) -> tuple[CompletionProposal, ...]:
        if any(item.kind == "rejected" for item in issues):
            return ()
        allowed_clarification_codes = {
            "reported_missing_field",
            "missing_target_cl",
            "missing_area_min",
            "missing_area_max",
            "ambiguous_task_profile",
            "missing_task_profile",
            "reported_conflicting_field",
        }
        if any(
            item.kind == "clarification"
            and item.code not in allowed_clarification_codes
            for item in issues
        ):
            return ()
        if (
            any(item != "task_profile" for item in raw.conflicting_fields)
            or raw.unsupported_fields
        ):
            return ()

        profile_options: list[tuple[str, str, tuple[str, ...]]] = []
        if raw.profile_resolution in {"explicit", "inferred"}:
            if raw.task_profile is None:
                return ()
            try:
                profile_name = canonical_task_name(raw.task_profile)
            except ValueError:
                return ()
            if raw.profile_candidates != (profile_name,):
                return ()
            profile_options.append((profile_name, "task_template", (profile_name,)))
        elif raw.profile_resolution == "ambiguous":
            if raw.task_profile is not None or len(raw.profile_candidates) < 2:
                return ()
            candidate_names: list[str] = []
            for candidate in raw.profile_candidates:
                try:
                    profile_name = canonical_task_name(candidate)
                except ValueError:
                    return ()
                if profile_name not in candidate_names:
                    candidate_names.append(profile_name)
            profile_options.append(
                ("general", "continuous_profile_blend", tuple(candidate_names))
            )
            for profile_name in self._order_profiles_by_numeric_fit(
                raw, candidate_names
            ):
                profile_options.append(
                    (profile_name, "profile_candidate", (profile_name,))
                )
        elif raw.profile_resolution == "missing":
            if raw.task_profile is not None or raw.profile_candidates:
                return ()
            inferred_names = self._profiles_from_numerical_requirements(raw)
            if not inferred_names:
                profile_options.append(
                    ("general", "balanced_fallback", ("general",))
                )
            else:
                for profile_name in inferred_names:
                    profile_options.append(
                        (
                            profile_name,
                            "numerical_profile_confirmation",
                            (profile_name,),
                        )
                    )
        else:
            return ()

        proposals: list[CompletionProposal] = []
        for profile_name, option_kind, source_profiles in profile_options:
            proposal = self._build_proposal(
                raw,
                request_text=request_text,
                task_profile=profile_name,
                option_kind=option_kind,
                source_profiles=source_profiles,
            )
            if proposal is not None:
                proposals.append(proposal)
        return tuple(proposals)

    def apply(
        self,
        raw: RawRequirementExtraction,
        proposal: CompletionProposal,
    ) -> RawRequirementExtraction:
        """Apply a proposal only after the caller records explicit confirmation."""

        filled = set(proposal.filled_fields)
        missing_fields = tuple(
            item
            for item in raw.missing_fields
            if item not in filled
            and not (item == "task_profile" and "task_profile" in filled)
        )
        profile_was_selected = "task_profile" in filled
        return replace(
            raw,
            task_profile=proposal.task_profile,
            profile_resolution=("confirmed" if profile_was_selected else raw.profile_resolution),
            profile_candidates=(proposal.task_profile,),
            target_cl=float(proposal.target_cl),
            area_min=float(proposal.area_min),
            area_max=float(proposal.area_max),
            requested_ld_weight=float(proposal.ld_weight),
            requested_area_weight=float(proposal.area_weight),
            minimum_thickness_ratio=proposal.minimum_thickness_ratio,
            missing_fields=missing_fields,
            conflicting_fields=tuple(
                item for item in raw.conflicting_fields if item != "task_profile"
            ),
        )

    def confirmation_message(
        self,
        proposals: Sequence[CompletionProposal],
    ) -> str | None:
        if not proposals:
            return None
        if len(proposals) == 1:
            item = proposals[0]
            return (
                f"建议采用 {item.task_profile} 模板补全缺失条件："
                f"target_cl={item.target_cl:.6g}, "
                f"A/c^2=[{item.area_min:.5f}, {item.area_max:.5f}], "
                f"w_L/D={item.ld_weight:.3f}, w_A={item.area_weight:.3f}。"
                "确认后才允许执行优化。"
            )
        labels = ", ".join(
            (
                f"{item.task_profile} ({item.option_kind}; "
                f"w_L/D={item.ld_weight:.3f})"
            )
            for item in proposals
        )
        return f"任务信息存在歧义，请选择并确认一个补全方案：{labels}。"

    def _build_proposal(
        self,
        raw: RawRequirementExtraction,
        *,
        request_text: str,
        task_profile: str,
        option_kind: str,
        source_profiles: tuple[str, ...],
    ) -> CompletionProposal | None:
        templates = [TASK_COMPLETION_TEMPLATES[item] for item in source_profiles]
        template = self._blend_templates(templates, task_profile=task_profile)
        filled_fields: list[str] = []
        sources: dict[str, str] = {}

        if raw.task_profile != task_profile:
            filled_fields.append("task_profile")
            sources["task_profile"] = option_kind

        if raw.target_cl is None:
            target_cl = float(self.domain.baseline_cl * template.target_cl_scale)
            filled_fields.append("target_cl")
            sources["target_cl"] = f"{task_profile}_template"
        else:
            target_cl = float(raw.target_cl)

        lower = raw.area_min
        upper = raw.area_max
        if lower is None and upper is None:
            lower = float(template.area_min_ratio * self.domain.baseline_area)
            upper = float(template.area_max_ratio * self.domain.baseline_area)
            filled_fields.extend(("area_min", "area_max"))
            sources["area_min"] = f"{task_profile}_template"
            sources["area_max"] = f"{task_profile}_template"
        elif lower is None:
            upper = float(upper)
            lower = float(
                upper
                - DEFAULT_AREA_RATIO_INTERVAL_WIDTH * self.domain.baseline_area
            )
            filled_fields.append("area_min")
            sources["area_min"] = "fixed_internal_ratio_interval_width_0.02"
        elif upper is None:
            lower = float(lower)
            upper = float(
                lower
                + DEFAULT_AREA_RATIO_INTERVAL_WIDTH * self.domain.baseline_area
            )
            filled_fields.append("area_max")
            sources["area_max"] = "fixed_internal_ratio_interval_width_0.02"
        else:
            lower = float(lower)
            upper = float(upper)

        if raw.requested_ld_weight is None and raw.requested_area_weight is None:
            ld_weight = float(template.ld_weight)
            area_weight = float(1.0 - ld_weight)
            filled_fields.extend(("requested_ld_weight", "requested_area_weight"))
            source_label = (
                "continuous_profile_blend"
                if len(source_profiles) > 1
                else f"{source_profiles[0]}_template"
            )
            sources["requested_ld_weight"] = source_label
            sources["requested_area_weight"] = source_label
        elif (
            raw.requested_ld_weight is None
            or raw.requested_area_weight is None
        ):
            return None
        else:
            ld_weight = float(raw.requested_ld_weight)
            area_weight = float(raw.requested_area_weight)

        maximum_cl_error_rel = float(
            get_task_profile(task_profile).maximum_cl_error_rel
        )

        if raw.minimum_thickness_ratio is None:
            minimum_thickness_ratio = template.minimum_thickness_ratio
            if minimum_thickness_ratio is not None:
                filled_fields.append("minimum_thickness_ratio")
                sources["minimum_thickness_ratio"] = (
                    "continuous_profile_blend"
                    if len(source_profiles) > 1
                    else f"{source_profiles[0]}_template"
                )
        else:
            minimum_thickness_ratio = float(raw.minimum_thickness_ratio)

        if not filled_fields:
            return None
        if not self._values_are_supported(
            task_profile=task_profile,
            target_cl=target_cl,
            area_min=lower,
            area_max=upper,
            ld_weight=ld_weight,
            area_weight=area_weight,
            minimum_thickness_ratio=minimum_thickness_ratio,
        ):
            return None

        source_items = tuple(sorted(sources.items()))
        proposal_id = _proposal_id(
            request_text=request_text,
            option_kind=option_kind,
            task_profile=task_profile,
            target_cl=target_cl,
            area_min=lower,
            area_max=upper,
            ld_weight=ld_weight,
            area_weight=area_weight,
            minimum_thickness_ratio=minimum_thickness_ratio,
            reference_area=float(self.domain.baseline_area),
            filled_fields=tuple(filled_fields),
            value_sources=source_items,
        )
        return CompletionProposal(
            proposal_id=proposal_id,
            template_version=COMPLETION_TEMPLATE_VERSION,
            option_kind=option_kind,
            task_profile=task_profile,
            target_cl=target_cl,
            area_min=lower,
            area_max=upper,
            reference_area=float(self.domain.baseline_area),
            ld_weight=ld_weight,
            area_weight=area_weight,
            maximum_cl_error_rel=maximum_cl_error_rel,
            minimum_thickness_ratio=minimum_thickness_ratio,
            filled_fields=tuple(filled_fields),
            value_sources=source_items,
        )

    def _values_are_supported(
        self,
        *,
        task_profile: str,
        target_cl: float,
        area_min: float,
        area_max: float,
        ld_weight: float,
        area_weight: float,
        minimum_thickness_ratio: float | None,
    ) -> bool:
        values = (
            target_cl,
            area_min,
            area_max,
            ld_weight,
            area_weight,
        )
        if not all(math.isfinite(float(value)) for value in values):
            return False
        if target_cl <= 0.0 or area_min <= 0.0:
            return False
        if area_max <= area_min:
            return False
        if not math.isclose(ld_weight + area_weight, 1.0, abs_tol=1e-12):
            return False
        if not (
            self.domain.ld_weight_min <= ld_weight <= self.domain.ld_weight_max
        ):
            return False
        if minimum_thickness_ratio not in (None, 0.12):
            return False
        tolerance = self.domain.absolute_tolerance
        if not (
            self.domain.target_cl_min - tolerance
            <= target_cl
            <= self.domain.target_cl_max + tolerance
        ):
            return False
        supported_lower_ratio, supported_upper_ratio = (
            self.domain.area_bounds_by_profile[task_profile]
        )
        supported_lower = supported_lower_ratio * self.domain.baseline_area
        supported_upper = supported_upper_ratio * self.domain.baseline_area
        return (
            area_min >= supported_lower - tolerance
            and area_max <= supported_upper + tolerance
        )

    def _profiles_from_numerical_requirements(
        self,
        raw: RawRequirementExtraction,
    ) -> list[str]:
        if (
            raw.requested_ld_weight is None
            and raw.minimum_thickness_ratio is None
        ):
            return []
        return self._order_profiles_by_numeric_fit(raw, list(TASK_NAMES))[:1]

    def _order_profiles_by_numeric_fit(
        self,
        raw: RawRequirementExtraction,
        profiles: Sequence[str],
    ) -> list[str]:
        def distance(name: str) -> tuple[float, int]:
            profile = get_task_profile(name)
            terms: list[float] = []
            if raw.requested_ld_weight is not None:
                terms.append(
                    ((float(raw.requested_ld_weight) - profile.ppo_ld_weight) / 0.8)
                    ** 2
                )
            if raw.minimum_thickness_ratio is not None:
                expected = profile.minimum_thickness_ratio
                terms.append(0.0 if expected is not None else 1.0)
            return (sum(terms), list(TASK_NAMES).index(name))

        return sorted(
            (canonical_task_name(item) for item in profiles),
            key=distance,
        )

    @staticmethod
    def _blend_templates(
        templates: Sequence[TaskCompletionTemplate],
        *,
        task_profile: str,
    ) -> TaskCompletionTemplate:
        if not templates:
            raise ValueError("at least one completion template is required")
        count = float(len(templates))
        return TaskCompletionTemplate(
            task_profile=task_profile,
            target_cl_scale=sum(item.target_cl_scale for item in templates) / count,
            area_min_ratio=sum(item.area_min_ratio for item in templates) / count,
            area_max_ratio=sum(item.area_max_ratio for item in templates) / count,
            ld_weight=sum(item.ld_weight for item in templates) / count,
            minimum_thickness_ratio=(
                0.12
                if any(item.minimum_thickness_ratio is not None for item in templates)
                else None
            ),
        )

    def _validate_templates(self) -> None:
        train_scales = {round(float(item), 12) for item in EXPANDED_TRAIN_CL_SCALES}
        train_areas = {
            (round(float(item[0]), 12), round(float(item[1]), 12))
            for item in EXPANDED_TRAIN_AREA_PAIRS
        }
        for profile_name, template in TASK_COMPLETION_TEMPLATES.items():
            if canonical_task_name(profile_name) != template.task_profile:
                raise ValueError(f"invalid completion template {profile_name!r}")
            if round(template.target_cl_scale, 12) not in train_scales:
                raise ValueError(
                    f"completion CL scale is outside the training grid: {profile_name}"
                )
            area_pair = (
                round(template.area_min_ratio, 12),
                round(template.area_max_ratio, 12),
            )
            if area_pair not in train_areas:
                raise ValueError(
                    f"completion area pair is outside the training grid: {profile_name}"
                )


def _proposal_id(
    *,
    request_text: str,
    option_kind: str,
    task_profile: str,
    target_cl: float,
    area_min: float,
    area_max: float,
    ld_weight: float,
    area_weight: float,
    minimum_thickness_ratio: float | None,
    reference_area: float,
    filled_fields: tuple[str, ...],
    value_sources: tuple[tuple[str, str], ...],
) -> str:
    payload = {
        "template_version": COMPLETION_TEMPLATE_VERSION,
        "request_text": request_text,
        "option_kind": option_kind,
        "task_profile": task_profile,
        "target_cl": float(target_cl),
        "area_min": float(area_min),
        "area_max": float(area_max),
        "ld_weight": float(ld_weight),
        "area_weight": float(area_weight),
        "minimum_thickness_ratio": minimum_thickness_ratio,
        "reference_area": float(reference_area),
        "filled_fields": list(filled_fields),
        "value_sources": dict(value_sources),
    }
    digest = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"proposal-{digest[:16]}"
