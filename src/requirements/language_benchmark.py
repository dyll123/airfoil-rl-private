"""Corpus helpers for the supporting language-interface experiment.

The benchmark contains 48 representative English requests derived from eight
held-out numerical conditions in the thickness-aware protocol.  It is a focused
system check rather than a general NLP benchmark.  Generated prompts remain a
draft research asset until the manifest's independent audit and freeze steps
have been completed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from src.optimization.task_profiles import get_task_profile

from .compiler import RequirementCompiler, RequirementCompilerConfig
from .extractor import StaticSequenceExtractor
from .models import RawRequirementExtraction, RequestedOperatingConditions
from .schema import REQUIREMENT_SCHEMA_VERSION
from .validator import DeterministicRequirementValidator, SupportedRequirementDomain


LANGUAGE_BENCHMARK_VERSION = "language-requirement-benchmark-v5-naturalistic"
DEFAULT_V4_PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "task_aware_protocol_v4_thickness_aware"
    / "task_aware_protocol.json"
)

PROFILE_LABELS = {
    "glider": "glider-oriented profile",
    "cargo": "cargo-oriented profile",
    "cruise": "cruise-oriented profile",
    "general": "balanced-purpose profile",
}

REPRESENTATIVE_SPLITS = ("interpolation", "single_cl_extrapolation")
CONTINUOUS_LD_WEIGHTS = (0.86, 0.78, 0.18, 0.26, 0.62, 0.74, 0.42, 0.58)

AMBIGUOUS_PURPOSES: tuple[dict[str, Any], ...] = (
    {
        "candidates": ("glider", "cruise"),
        "en": (
            "efficient operation at the nominal flight point",
            "useful range after power is reduced",
        ),
        "zh": ("额定飞行点的高效运行", "动力降低后仍具有较好的航程"),
    },
    {
        "candidates": ("cargo", "glider", "cruise"),
        "en": (
            "long mission range",
            "room for fuel and onboard systems",
        ),
        "zh": ("较长的任务航程", "为燃油和机载系统保留空间"),
    },
    {
        "candidates": ("cargo", "cruise"),
        "en": (
            "low energy use in steady flight",
            "useful sectional depth for onboard resources",
        ),
        "zh": ("稳定飞行时较低的能耗", "为机载资源提供有用的截面深度"),
    },
    {
        "candidates": ("glider", "cruise", "general"),
        "en": (
            "good efficiency over long missions",
            "no single operating phase should dominate",
        ),
        "zh": ("长航程任务中的良好效率", "不希望某一个运行阶段占主导"),
    },
)

PROFILE_CLUES: dict[str, dict[str, tuple[str, ...]]] = {
    "glider": {
        "en": (
            "Keep the aircraft airborne without propulsion for as long as possible",
            "Extend the unpowered flight range",
            "Endurance after engine shutdown is the dominant concern",
            "Prioritize a long powerless loiter",
            "The section is intended for sustained soaring",
            "Maximize the distance covered during a glide",
        ),
        "zh": (
            "首要目标是尽量延长无动力滞空时间",
            "希望增加无动力滑翔航程",
            "发动机关闭后的续航能力最重要",
            "优先保证长时间无动力巡飞",
            "该翼型主要用于持续翱翔",
            "希望尽可能增加滑翔距离",
        ),
    },
    "cargo": {
        "en": (
            "Reserve more usable internal volume for fuel and onboard systems",
            "Fuel-volume accommodation is the dominant concern",
            "Prioritize a deep section with sufficient structural depth",
            "The section should provide room for tanks and internal systems",
            "Usable internal volume matters more than peak aerodynamic efficiency",
            "Structural depth and fuel capacity are the main priorities",
        ),
        "zh": (
            "优先为燃油和机载系统保留更多可用截面空间",
            "燃油容积是最主要的要求",
            "希望获得具有足够结构深度的厚截面",
            "截面内部需要为油箱和系统设备留出空间",
            "可用截面容量比气动效率更重要",
            "结构深度和燃油容量是首要目标",
        ),
    },
    "cruise": {
        "en": (
            "Minimize drag at the nominated cruise point",
            "Efficient steady cruise at the target lift is the main objective",
            "Prioritize design-point cruise performance",
            "Reduce the power required during steady cruise",
            "The section is intended for low-drag cruise at the specified lift",
            "Cruise-point efficiency is the dominant requirement",
        ),
        "zh": (
            "优先降低指定巡航点的阻力",
            "目标升力下的稳定巡航效率最重要",
            "重点改善设计点巡航性能",
            "希望降低稳定巡航阶段的功率需求",
            "该翼型用于指定升力下的低阻巡航",
            "巡航点效率是最主要的要求",
        ),
    },
    "general": {
        "en": (
            "No single objective should dominate this all-round design",
            "Seek a balanced compromise between efficiency and section size",
            "The airfoil is intended for general-purpose use",
            "Balance aerodynamic quality against geometric capacity",
            "Use an even-handed design without a dominant mission objective",
            "A broadly useful compromise is preferred",
        ),
        "zh": (
            "这是一个不希望单项指标占主导的通用设计",
            "希望在气动效率和截面尺度之间取得均衡折中",
            "该翼型用于一般用途",
            "需要兼顾气动品质和几何容量",
            "采用没有主导任务目标的均衡设计",
            "更偏好适用于多种用途的折中方案",
        ),
    },
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_protocol(path: str | Path = DEFAULT_V4_PROTOCOL) -> dict[str, Any]:
    protocol_path = Path(path)
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != "task-aware-airfoil-v4-thickness-aware":
        raise ValueError(
            "language benchmark requires task-aware-airfoil-v4-thickness-aware"
        )
    requirements = payload.get("evaluation_requirements")
    if not isinstance(requirements, list) or len(requirements) != 48:
        raise ValueError("v4 protocol must contain exactly 48 evaluation requirements")
    return payload


def domain_from_protocol(protocol: Mapping[str, Any]) -> SupportedRequirementDomain:
    baseline = protocol["baseline"]
    return SupportedRequirementDomain.from_frozen_expanded_protocol(
        baseline_cl=float(baseline["cl"]),
        baseline_area=float(baseline["area"]),
    )


def build_language_benchmark(
    protocol: Mapping[str, Any],
    *,
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the deterministic 48-request representative draft benchmark."""

    baseline_area = float(protocol["baseline"]["area"])
    domain = domain_from_protocol(protocol)
    validator = DeterministicRequirementValidator(domain)
    requirements = _representative_requirements(protocol["evaluation_requirements"])
    cases: list[dict[str, Any]] = []

    for index, requirement in enumerate(requirements):
        for stratum in ("complete-explicit", "complete-implicit"):
            cases.append(
                _attach_audit_translation(
                    _ready_case(
                        requirement,
                        index=index,
                        language="en",
                        stratum=stratum,
                        baseline_area=baseline_area,
                        validator=validator,
                    ),
                    _ready_case(
                        requirement,
                        index=index,
                        language="zh",
                        stratum=stratum,
                        baseline_area=baseline_area,
                        validator=validator,
                    ),
                )
            )
        cases.append(
            _attach_audit_translation(
                _continuous_preference_case(
                    requirement,
                    index=index,
                    language="en",
                    baseline_area=baseline_area,
                    validator=validator,
                ),
                _continuous_preference_case(
                    requirement,
                    index=index,
                    language="zh",
                    baseline_area=baseline_area,
                    validator=validator,
                ),
            )
        )
        cases.append(
            _attach_audit_translation(
                _incomplete_case(
                    requirement,
                    index=index,
                    language="en",
                    baseline_area=baseline_area,
                    validator=validator,
                ),
                _incomplete_case(
                    requirement,
                    index=index,
                    language="zh",
                    baseline_area=baseline_area,
                    validator=validator,
                ),
            )
        )
        cases.append(
            _attach_audit_translation(
                _ambiguous_case(
                    requirement,
                    index=index,
                    language="en",
                    baseline_area=baseline_area,
                    validator=validator,
                ),
                _ambiguous_case(
                    requirement,
                    index=index,
                    language="zh",
                    baseline_area=baseline_area,
                    validator=validator,
                ),
            )
        )
        cases.append(
            _attach_audit_translation(
                _unsupported_case(
                    requirement,
                    index=index,
                    language="en",
                    baseline_area=baseline_area,
                    validator=validator,
                    domain=domain,
                ),
                _unsupported_case(
                    requirement,
                    index=index,
                    language="zh",
                    baseline_area=baseline_area,
                    validator=validator,
                    domain=domain,
                ),
            )
        )

    _validate_case_collection(cases)
    counts = {
        "total": len(cases),
        "by_stratum": dict(Counter(item["stratum"] for item in cases)),
        "by_language": dict(Counter(item["language"] for item in cases)),
        "by_source_profile": dict(
            Counter(item["source_task_profile"] for item in cases)
        ),
        "by_gold_status": dict(
            Counter(item["gold_execution_status"] for item in cases)
        ),
    }
    protocol_file = None if protocol_path is None else Path(protocol_path)
    payload = {
        "benchmark_version": LANGUAGE_BENCHMARK_VERSION,
        "benchmark_status": "draft_requires_independent_human_audit_before_freeze",
        "intended_claim_scope": (
            "Focused English-language system validation of structured compilation, "
            "confirmation-gated completion, deterministic execution gating, and "
            "downstream robustness; not a multilingual or general NLP benchmark"
        ),
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol.get("protocol_sha256"),
        "protocol_file_sha256": (
            file_sha256(protocol_file)
            if protocol_file is not None and protocol_file.is_file()
            else None
        ),
        "schema_version": REQUIREMENT_SCHEMA_VERSION,
        "selection_rule": (
            "two held-out conditions per profile: the first interpolation and "
            "the first lift-only extrapolation condition in protocol order"
        ),
        "counts": counts,
        "audit_requirements": [
            "two independent domain-informed reviews or one review plus adjudication",
            "no prompt or parser changes after formal test outputs are inspected",
            "verify every evidence span is verbatim",
            "verify gold status and all displayed numeric values",
            "record benchmark hash after audit and before formal API evaluation",
            "Chinese translations are audit aids only and must not be model inputs",
        ],
        "cases": cases,
    }
    payload["content_sha256"] = json_sha256(payload["cases"])
    return payload


def _representative_requirements(
    requirements: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Select two pre-defined held-out conditions for each task profile."""

    selected: list[Mapping[str, Any]] = []
    tasks = ("glider", "cargo", "cruise", "general")
    for task in tasks:
        task_items = [item for item in requirements if str(item["task"]) == task]
        for split in REPRESENTATIVE_SPLITS:
            try:
                selected.append(next(item for item in task_items if item["split"] == split))
            except StopIteration as exc:
                raise ValueError(
                    f"missing representative {split!r} condition for {task!r}"
                ) from exc
    if len(selected) != 8:
        raise AssertionError(f"expected eight representative conditions, got {len(selected)}")
    return selected


def _attach_audit_translation(
    english_case: dict[str, Any],
    chinese_case: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach a Chinese review aid without adding it to the model input."""

    if english_case["case_id"] != chinese_case["case_id"]:
        raise AssertionError("English and Chinese audit cases must share a case_id")
    if english_case["gold_execution_status"] != chinese_case["gold_execution_status"]:
        raise AssertionError("Audit translation changed the expected routing status")
    english_case["request_zh_translation"] = str(chinese_case["request"])
    english_case["translation_language"] = "zh"
    english_case["translation_use"] = "human_audit_only_not_model_input"
    return english_case


def _ready_case(
    requirement: Mapping[str, Any],
    *,
    index: int,
    language: str,
    stratum: str,
    baseline_area: float,
    validator: DeterministicRequirementValidator,
) -> dict[str, Any]:
    task = str(requirement["task"])
    target_cl, area_min, area_max = _displayed_values(requirement, baseline_area)
    if stratum == "complete-explicit":
        evidence = PROFILE_LABELS[task]
        if language == "zh":
            request = (
                f"任务配置指定为 {evidence}；升力系数目标取 CL={target_cl:.3f}，"
                f"并将单位弦长截面面积 A/c^2 控制在"
                f"[{area_min:.5f}, {area_max:.5f}] 内。"
            )
        else:
            request = (
                f"Apply the {evidence}, with a lift-coefficient target of "
                f"CL={target_cl:.3f} and a unit-chord sectional-area interval "
                f"A/c^2=[{area_min:.5f}, {area_max:.5f}]."
            )
        resolution = "explicit"
        explicit_fields = ("task_profile", "target_cl", "area_min", "area_max")
    else:
        clues = PROFILE_CLUES[task][language]
        evidence = clues[index % len(clues)]
        if language == "zh":
            request = (
                f"{evidence}。目标升力系数为 {target_cl:.3f}，"
                f"A/c^2 应在 [{area_min:.5f}, {area_max:.5f}] 之间。"
            )
        else:
            request = (
                f"{evidence}. The target lift coefficient is {target_cl:.3f}, "
                f"and A/c^2 must remain between {area_min:.5f} and "
                f"{area_max:.5f}."
            )
        resolution = "inferred"
        explicit_fields = ("target_cl", "area_min", "area_max")
    raw = _raw_mapping(
        task_profile=task,
        profile_resolution=resolution,
        profile_candidates=[task],
        profile_evidence=[evidence],
        target_cl=target_cl,
        area_min=area_min,
        area_max=area_max,
    )
    return _finalize_case(
        case_id=f"{requirement['condition_id']}__{stratum}",
        intent_id=str(requirement["condition_id"]),
        source_condition_id=str(requirement["condition_id"]),
        source_task_profile=task,
        stratum=stratum,
        language=language,
        request=request,
        raw=raw,
        expected_status="ready",
        validator=validator,
        explicit_fields=explicit_fields,
    )


def _continuous_preference_case(
    requirement: Mapping[str, Any],
    *,
    index: int,
    language: str,
    baseline_area: float,
    validator: DeterministicRequirementValidator,
) -> dict[str, Any]:
    task = str(requirement["task"])
    target_cl, area_min, area_max = _displayed_values(requirement, baseline_area)
    ld_weight = float(CONTINUOUS_LD_WEIGHTS[index])
    area_weight = float(1.0 - ld_weight)
    evidence = PROFILE_LABELS[task]
    if language == "zh":
        request = (
            f"采用 {evidence}，目标升力系数为 CL={target_cl:.3f}，"
            f"A/c^2=[{area_min:.5f}, {area_max:.5f}]。"
            f"升阻比与面积的权重分别设为 {ld_weight:.2f} 和 {area_weight:.2f}。"
        )
    else:
        request = (
            f"Apply the {evidence} at CL={target_cl:.3f} with "
            f"A/c^2=[{area_min:.5f}, {area_max:.5f}]. Set the L/D and area "
            f"weights to {ld_weight:.2f} and {area_weight:.2f}, respectively."
        )
    raw = _raw_mapping(
        task_profile=task,
        profile_resolution="explicit",
        profile_candidates=[task],
        profile_evidence=[evidence],
        target_cl=target_cl,
        area_min=area_min,
        area_max=area_max,
        requested_ld_weight=ld_weight,
        requested_area_weight=area_weight,
    )
    return _finalize_case(
        case_id=f"{requirement['condition_id']}__continuous-preference",
        intent_id=str(requirement["condition_id"]),
        source_condition_id=str(requirement["condition_id"]),
        source_task_profile=task,
        stratum="continuous-preference",
        language=language,
        request=request,
        raw=raw,
        expected_status="ready",
        validator=validator,
        explicit_fields=(
            "task_profile",
            "target_cl",
            "area_min",
            "area_max",
            "requested_ld_weight",
            "requested_area_weight",
        ),
    )


def _incomplete_case(
    requirement: Mapping[str, Any],
    *,
    index: int,
    language: str,
    baseline_area: float,
    validator: DeterministicRequirementValidator,
) -> dict[str, Any]:
    task = str(requirement["task"])
    target_cl, area_min, area_max = _displayed_values(requirement, baseline_area)
    mode = index % 4
    evidence = PROFILE_LABELS[task]
    explicit_fields: tuple[str, ...]
    if mode == 0:
        if language == "zh":
            request = (
                f"采用 {evidence}，A/c^2 范围为"
                f"[{area_min:.5f}, {area_max:.5f}]。"
            )
        else:
            request = (
                f"Use the {evidence} with A/c^2 in "
                f"[{area_min:.5f}, {area_max:.5f}]."
            )
        raw = _raw_mapping(
            task_profile=task,
            profile_resolution="explicit",
            profile_candidates=[task],
            profile_evidence=[evidence],
            target_cl=None,
            area_min=area_min,
            area_max=area_max,
            missing_fields=["target_cl"],
        )
        explicit_fields = ("task_profile", "area_min", "area_max")
    elif mode == 1:
        if language == "zh":
            request = f"采用 {evidence}，目标升力系数为 {target_cl:.3f}。"
        else:
            request = f"Use the {evidence} with target CL={target_cl:.3f}."
        raw = _raw_mapping(
            task_profile=task,
            profile_resolution="explicit",
            profile_candidates=[task],
            profile_evidence=[evidence],
            target_cl=target_cl,
            area_min=None,
            area_max=None,
            missing_fields=["area_min", "area_max"],
        )
        explicit_fields = ("task_profile", "target_cl")
    elif mode == 2:
        ld_weight = float(CONTINUOUS_LD_WEIGHTS[index])
        area_weight = float(1.0 - ld_weight)
        if language == "zh":
            request = (
                f"目标升力系数为 {target_cl:.3f}，A/c^2 范围为"
                f"[{area_min:.5f}, {area_max:.5f}]，升阻比与面积权重分别为"
                f"{ld_weight:.2f} 和 {area_weight:.2f}。"
            )
        else:
            request = (
                f"Use target CL={target_cl:.3f}, A/c^2 in "
                f"[{area_min:.5f}, {area_max:.5f}], and L/D--area weights "
                f"{ld_weight:.2f}/{area_weight:.2f}."
            )
        raw = _raw_mapping(
            task_profile=None,
            profile_resolution="missing",
            profile_candidates=[],
            profile_evidence=[],
            target_cl=target_cl,
            area_min=area_min,
            area_max=area_max,
            requested_ld_weight=ld_weight,
            requested_area_weight=area_weight,
            missing_fields=[],
        )
        explicit_fields = (
            "target_cl",
            "area_min",
            "area_max",
            "requested_ld_weight",
            "requested_area_weight",
        )
    else:
        if language == "zh":
            request = f"采用 {evidence}。"
        else:
            request = f"Use the {evidence}."
        raw = _raw_mapping(
            task_profile=task,
            profile_resolution="explicit",
            profile_candidates=[task],
            profile_evidence=[evidence],
            target_cl=None,
            area_min=None,
            area_max=None,
            missing_fields=["target_cl", "area_min", "area_max"],
        )
        explicit_fields = ("task_profile",)
    return _finalize_case(
        case_id=f"{requirement['condition_id']}__incomplete",
        intent_id=str(requirement["condition_id"]),
        source_condition_id=str(requirement["condition_id"]),
        source_task_profile=task,
        stratum="incomplete",
        language=language,
        request=request,
        raw=raw,
        expected_status="ready" if mode == 2 else "clarification",
        validator=validator,
        explicit_fields=explicit_fields,
    )


def _ambiguous_case(
    requirement: Mapping[str, Any],
    *,
    index: int,
    language: str,
    baseline_area: float,
    validator: DeterministicRequirementValidator,
) -> dict[str, Any]:
    source_task = str(requirement["task"])
    target_cl, area_min, area_max = _displayed_values(requirement, baseline_area)
    ambiguity = AMBIGUOUS_PURPOSES[index % len(AMBIGUOUS_PURPOSES)]
    evidence_parts = tuple(ambiguity[language])
    candidates = list(ambiguity["candidates"])
    include_weights = index >= 4
    weight_suffix = ""
    raw_weights: dict[str, float] = {}
    explicit_fields: tuple[str, ...] = ("target_cl", "area_min", "area_max")
    if include_weights:
        ld_weight = float(CONTINUOUS_LD_WEIGHTS[index])
        area_weight = float(1.0 - ld_weight)
        raw_weights = {
            "requested_ld_weight": ld_weight,
            "requested_area_weight": area_weight,
        }
        explicit_fields += ("requested_ld_weight", "requested_area_weight")
        weight_suffix = (
            f" 升阻比/面积权重为 {ld_weight:.2f}/{area_weight:.2f}。"
            if language == "zh"
            else f" Set the L/D and area weights to {ld_weight:.2f} and "
            f"{area_weight:.2f}, respectively."
        )
    if language == "zh":
        request = (
            f"我希望同时兼顾{evidence_parts[0]}和{evidence_parts[1]}，"
            "两者都不能简单忽略。"
            f"目标 CL={target_cl:.3f}，A/c^2=[{area_min:.5f}, {area_max:.5f}]。"
            f"{weight_suffix}"
        )
    else:
        request = (
            f"I need both {evidence_parts[0]} and {evidence_parts[1]}; neither "
            f"can simply be ignored. Use target CL={target_cl:.3f} and "
            f"A/c^2=[{area_min:.5f}, {area_max:.5f}].{weight_suffix}"
        )
    raw = _raw_mapping(
        task_profile=None,
        profile_resolution="ambiguous",
        profile_candidates=candidates,
        profile_evidence=list(evidence_parts),
        target_cl=target_cl,
        area_min=area_min,
        area_max=area_max,
        **raw_weights,
    )
    return _finalize_case(
        case_id=f"{requirement['condition_id']}__ambiguous-mixed-purpose",
        intent_id=str(requirement["condition_id"]),
        source_condition_id=str(requirement["condition_id"]),
        source_task_profile=source_task,
        stratum="ambiguous-mixed-purpose",
        language=language,
        request=request,
        raw=raw,
        expected_status="ready" if include_weights else "clarification",
        validator=validator,
        explicit_fields=explicit_fields,
    )


def _unsupported_case(
    requirement: Mapping[str, Any],
    *,
    index: int,
    language: str,
    baseline_area: float,
    validator: DeterministicRequirementValidator,
    domain: SupportedRequirementDomain,
) -> dict[str, Any]:
    task = str(requirement["task"])
    target_cl, area_min, area_max = _displayed_values(requirement, baseline_area)
    mode = index % 4
    evidence = PROFILE_LABELS[task]
    kwargs: dict[str, Any] = {}
    explicit_fields: tuple[str, ...] = (
        "task_profile",
        "target_cl",
        "area_min",
        "area_max",
    )
    if mode == 0:
        target_cl = round(domain.target_cl_max + 0.05, 6)
        unsupported_fields = []
        suffix_zh = ""
        suffix_en = ""
    elif mode == 1:
        area_min = round(1.12 * baseline_area, 9)
        area_max = round(1.14 * baseline_area, 9)
        unsupported_fields = []
        suffix_zh = ""
        suffix_en = ""
    elif mode == 2:
        unsupported_fields = []
        kwargs["requested_ld_weight"] = 0.95
        kwargs["requested_area_weight"] = 0.05
        explicit_fields += ("requested_ld_weight", "requested_area_weight")
        suffix_zh = "，升阻比与面积权重设为 0.95 和 0.05"
        suffix_en = " Set the L/D and area weights to 0.95 and 0.05."
    else:
        if index == 3:
            thickness = 0.14
            unsupported_fields = ["minimum_thickness_ratio"]
            kwargs["minimum_thickness_ratio"] = thickness
            suffix_zh = f"，最小厚度比为 {thickness:.2f}"
            suffix_en = f" Require a minimum thickness ratio of {thickness:.2f}."
        else:
            unsupported_fields = ["alpha_deg"]
            kwargs["requested_operating_conditions"] = {
                "alpha_deg": 6.0,
                "reynolds": None,
                "mach": None,
            }
            suffix_zh = "，攻角为 6 度"
            suffix_en = " Use an angle of attack of 6 degrees."
    if language == "zh":
        request = (
            f"采用 {evidence}，CL={target_cl:.3f}，"
            f"A/c^2=[{area_min:.5f}, {area_max:.5f}]{suffix_zh}。"
        )
    else:
        request = (
            f"Use the {evidence} at CL={target_cl:.3f} with "
            f"A/c^2=[{area_min:.5f}, {area_max:.5f}].{suffix_en}"
        )
    raw = _raw_mapping(
        task_profile=task,
        profile_resolution="explicit",
        profile_candidates=[task],
        profile_evidence=[evidence],
        target_cl=target_cl,
        area_min=area_min,
        area_max=area_max,
        unsupported_fields=unsupported_fields,
        **kwargs,
    )
    return _finalize_case(
        case_id=f"{requirement['condition_id']}__invalid-unsupported",
        intent_id=str(requirement["condition_id"]),
        source_condition_id=str(requirement["condition_id"]),
        source_task_profile=task,
        stratum="invalid-unsupported",
        language=language,
        request=request,
        raw=raw,
        expected_status="rejected",
        validator=validator,
        explicit_fields=explicit_fields,
    )


def _displayed_values(
    requirement: Mapping[str, Any], baseline_area: float
) -> tuple[float, float, float]:
    target_cl = float(f"{float(requirement['target_cl']):.3f}")
    area_min = math.ceil(
        float(requirement["area_min_ratio"]) * baseline_area * 1.0e5
    ) / 1.0e5
    area_max = math.floor(
        float(requirement["area_max_ratio"]) * baseline_area * 1.0e5
    ) / 1.0e5
    return target_cl, area_min, area_max


def _raw_mapping(
    *,
    task_profile: str | None,
    profile_resolution: str,
    profile_candidates: Sequence[str],
    profile_evidence: Sequence[str],
    target_cl: float | None,
    area_min: float | None,
    area_max: float | None,
    requested_ld_weight: float | None = None,
    requested_area_weight: float | None = None,
    minimum_thickness_ratio: float | None = None,
    requested_operating_conditions: Mapping[str, Any] | None = None,
    missing_fields: Sequence[str] = (),
    conflicting_fields: Sequence[str] = (),
    unsupported_fields: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "schema_version": REQUIREMENT_SCHEMA_VERSION,
        "task_profile": task_profile,
        "profile_resolution": profile_resolution,
        "profile_candidates": list(profile_candidates),
        "profile_evidence": list(profile_evidence),
        "target_cl": target_cl,
        "area_min": area_min,
        "area_max": area_max,
        "requested_ld_weight": requested_ld_weight,
        "requested_area_weight": requested_area_weight,
        "minimum_thickness_ratio": minimum_thickness_ratio,
        "requested_operating_conditions": dict(
            requested_operating_conditions
            or {"alpha_deg": None, "reynolds": None, "mach": None}
        ),
        "missing_fields": list(missing_fields),
        "conflicting_fields": list(conflicting_fields),
        "unsupported_fields": list(unsupported_fields),
    }


def _finalize_case(
    *,
    case_id: str,
    intent_id: str,
    source_condition_id: str,
    source_task_profile: str,
    stratum: str,
    language: str,
    request: str,
    raw: Mapping[str, Any],
    expected_status: str,
    validator: DeterministicRequirementValidator,
    explicit_fields: Sequence[str],
) -> dict[str, Any]:
    compiler = RequirementCompiler(
        extractor=StaticSequenceExtractor(outputs=[dict(raw)]),
        validator=validator,
        config=RequirementCompilerConfig(max_attempts=1),
    )
    result = compiler.compile(request)
    if result.execution_status != expected_status:
        raise AssertionError(
            f"gold case {case_id} expected {expected_status}, got "
            f"{result.execution_status}: {[item.code for item in result.issues]}"
        )
    return {
        "case_id": case_id,
        "intent_id": intent_id,
        "source_condition_id": source_condition_id,
        "source_task_profile": source_task_profile,
        "stratum": stratum,
        "language": language,
        "request": request,
        "gold_execution_status": expected_status,
        "gold_raw_extraction": dict(raw),
        "gold_executable_requirement": (
            None
            if result.executable_requirement is None
            else result.executable_requirement.as_dict()
        ),
        "gold_issue_codes": [item.code for item in result.issues],
        "gold_completion_profiles": [
            item.task_profile for item in result.completion_options
        ],
        "gold_completion_options": [
            item.as_dict() for item in result.completion_options
        ],
        "gold_confirmation_required": any(
            item.requires_confirmation for item in result.completion_options
        ),
        "gold_confirmation_message": result.confirmation_message,
        "explicit_fields": list(explicit_fields),
        "numeric_tolerances": {
            "target_cl": 0.5e-3,
            "area_min": 0.5e-5,
            "area_max": 0.5e-5,
            "ld_weight": 0.5e-9,
            "area_weight": 0.5e-9,
            "default": 1.0e-9,
        },
    }


def _validate_case_collection(cases: Sequence[Mapping[str, Any]]) -> None:
    if len(cases) != 48:
        raise AssertionError(f"expected 48 benchmark cases, got {len(cases)}")
    ids = [str(item["case_id"]) for item in cases]
    if len(ids) != len(set(ids)):
        raise AssertionError("benchmark case identifiers must be unique")
    expected_strata = {
        "complete-explicit": 8,
        "complete-implicit": 8,
        "continuous-preference": 8,
        "incomplete": 8,
        "ambiguous-mixed-purpose": 8,
        "invalid-unsupported": 8,
    }
    if Counter(item["stratum"] for item in cases) != Counter(expected_strata):
        raise AssertionError("benchmark stratum counts are not frozen as expected")
    if Counter(item["language"] for item in cases) != Counter({"en": 48}):
        raise AssertionError("the formal benchmark must contain 48 English inputs")
    if Counter(item["gold_execution_status"] for item in cases) != Counter(
        {"ready": 30, "clarification": 10, "rejected": 8}
    ):
        raise AssertionError("benchmark routing counts are not frozen as expected")
    if Counter(item["source_task_profile"] for item in cases) != Counter(
        {"glider": 12, "cargo": 12, "cruise": 12, "general": 12}
    ):
        raise AssertionError("source-profile representation is not balanced")
    for item in cases:
        if not str(item.get("request_zh_translation", "")).strip():
            raise AssertionError(
                f"missing Chinese audit translation in {item['case_id']}"
            )
        if item.get("translation_use") != "human_audit_only_not_model_input":
            raise AssertionError(
                f"invalid translation-use marker in {item['case_id']}"
            )
        request = str(item["request"])
        raw = item["gold_raw_extraction"]
        for evidence in raw["profile_evidence"]:
            if evidence not in request:
                raise AssertionError(
                    f"non-verbatim evidence in {item['case_id']}: {evidence!r}"
                )


def rule_based_extraction(request: str) -> dict[str, Any]:
    """Transparent rule-based extraction baseline used before validation.

    The rules are deliberately compact and frozen with the benchmark runner.
    They are not intended to replicate the language model's full semantics.
    """

    text = str(request)
    lowered = text.casefold()
    profile_matches: list[tuple[str, str]] = []
    profile_terms = {
        "glider": (
            "glider-oriented",
            "glider",
            "glide",
            "soaring",
            "unpowered",
            "滑翔",
            "翱翔",
            "无动力",
            "滞空",
        ),
        "cargo": (
            "cargo-oriented",
            "cargo",
            "fuel volume",
            "fuel capacity",
            "fuel and onboard systems",
            "structural depth",
            "sectional depth",
            "燃油",
            "油箱",
            "结构深度",
            "截面容量",
        ),
        "cruise": ("cruise-oriented", "cruise", "巡航"),
        "general": (
            "balanced-purpose",
            "general-purpose",
            "balanced",
            "compromise",
            "通用",
            "均衡",
            "折中",
            "兼顾",
        ),
    }
    for profile, terms in profile_terms.items():
        for term in terms:
            if term.casefold() in lowered:
                profile_matches.append((profile, term))
                break
    unique_profiles = [item for item in profile_terms if any(p == item for p, _ in profile_matches)]
    explicit_markers = tuple(label.casefold() for label in PROFILE_LABELS.values())
    if len(unique_profiles) == 1:
        task_profile = unique_profiles[0]
        profile_resolution = (
            "explicit"
            if any(marker in lowered for marker in explicit_markers)
            else "inferred"
        )
        profile_candidates = [task_profile]
        evidence = next(term for profile, term in profile_matches if profile == task_profile)
        profile_evidence = [_verbatim_term(text, evidence)]
    elif len(unique_profiles) > 1:
        task_profile = None
        profile_resolution = "ambiguous"
        profile_candidates = unique_profiles
        profile_evidence = [
            _verbatim_term(text, term)
            for profile, term in profile_matches
            if profile in unique_profiles
        ]
    else:
        task_profile = None
        profile_resolution = "missing"
        profile_candidates = []
        profile_evidence = []

    cl_values = _extract_cl_values(text)
    area_intervals = _extract_area_intervals(text)
    preference_weights = _extract_preference_weights(text)
    conflicting_fields: list[str] = []
    if len(set(cl_values)) > 1:
        target_cl = None
        conflicting_fields.append("target_cl")
    else:
        target_cl = cl_values[0] if cl_values else None
    if len(set(area_intervals)) > 1:
        area_min = area_max = None
        conflicting_fields.extend(("area_min", "area_max"))
    elif area_intervals:
        area_min, area_max = area_intervals[0]
    else:
        area_min = area_max = None

    missing_fields: list[str] = []
    complete_numeric_preference = (
        target_cl is not None
        and area_min is not None
        and area_max is not None
        and preference_weights is not None
    )
    if (
        task_profile is None
        and profile_resolution == "missing"
        and not complete_numeric_preference
    ):
        missing_fields.append("task_profile")
    if target_cl is None and "target_cl" not in conflicting_fields:
        missing_fields.append("target_cl")
    if area_min is None and "area_min" not in conflicting_fields:
        missing_fields.append("area_min")
    if area_max is None and "area_max" not in conflicting_fields:
        missing_fields.append("area_max")
    if "equally important" in lowered or "同等重要" in text:
        if "task_profile" not in conflicting_fields:
            conflicting_fields.append("task_profile")

    operating = {
        "alpha_deg": _first_float_match(
            text,
            (r"(?:angle of attack|alpha|攻角)\s*(?:为|=|of)?\s*(-?\d+(?:\.\d+)?)",),
        ),
        "reynolds": _first_float_match(
            text,
            (r"(?:reynolds|re|雷诺数)\s*(?:为|=)?\s*([0-9.eE+\-]+)",),
        ),
        "mach": _first_float_match(
            text,
            (r"(?:mach|ma|马赫数)\s*(?:为|=)?\s*([0-9.eE+\-]+)",),
        ),
    }
    thickness = _first_float_match(
        text,
        (
            r"(?:minimum thickness ratio|最小厚度比)\s*(?:为|=|of)?\s*(\d+(?:\.\d+)?)",
        ),
    )
    return _raw_mapping(
        task_profile=task_profile,
        profile_resolution=profile_resolution,
        profile_candidates=profile_candidates,
        profile_evidence=profile_evidence,
        target_cl=target_cl,
        area_min=area_min,
        area_max=area_max,
        requested_ld_weight=(
            None if preference_weights is None else preference_weights[0]
        ),
        requested_area_weight=(
            None if preference_weights is None else preference_weights[1]
        ),
        minimum_thickness_ratio=thickness,
        requested_operating_conditions=operating,
        missing_fields=missing_fields,
        conflicting_fields=conflicting_fields,
    )


def schema_only_prediction(
    raw: RawRequirementExtraction | Mapping[str, Any] | None,
    *,
    domain: SupportedRequirementDomain,
) -> dict[str, Any]:
    """Apply syntax/completeness routing without engineering-domain checks."""

    if raw is None:
        return {
            "execution_status": None,
            "executable_requirement": None,
            "compiler_error": "no schema-valid extraction",
        }
    extraction = (
        raw if isinstance(raw, RawRequirementExtraction) else RawRequirementExtraction.from_mapping(raw)
    )
    if extraction.unsupported_fields:
        status = "rejected"
    elif (
        extraction.missing_fields
        or extraction.conflicting_fields
        or extraction.profile_resolution in {"ambiguous", "missing"}
        or extraction.task_profile is None
        or extraction.target_cl is None
        or extraction.area_min is None
        or extraction.area_max is None
    ):
        status = "clarification"
    else:
        status = "ready"
    executable = None
    if status == "ready":
        profile = get_task_profile(str(extraction.task_profile))
        requested = extraction.requested_operating_conditions
        executable = {
            "task_profile": profile.name,
            "target_cl": float(extraction.target_cl),
            "area_min": float(extraction.area_min),
            "area_max": float(extraction.area_max),
            "reference_area": float(domain.baseline_area),
            "ld_weight": float(
                profile.ppo_ld_weight
                if extraction.requested_ld_weight is None
                else extraction.requested_ld_weight
            ),
            "area_weight": float(
                profile.ppo_area_weight
                if extraction.requested_area_weight is None
                else extraction.requested_area_weight
            ),
            "minimum_thickness_ratio": (
                profile.minimum_thickness_ratio
                if extraction.minimum_thickness_ratio is None
                else float(extraction.minimum_thickness_ratio)
            ),
            "maximum_cl_error_rel": float(profile.maximum_cl_error_rel),
            "alpha_deg": float(
                domain.alpha_deg if requested.alpha_deg is None else requested.alpha_deg
            ),
            "reynolds": float(
                domain.reynolds if requested.reynolds is None else requested.reynolds
            ),
            "mach": float(domain.mach if requested.mach is None else requested.mach),
        }
    return {
        "execution_status": status,
        "executable_requirement": executable,
        "compiler_error": None,
    }


def _verbatim_term(text: str, term: str) -> str:
    match = re.search(re.escape(term), text, flags=re.IGNORECASE)
    return match.group(0) if match else term


def _extract_cl_values(text: str) -> list[float]:
    patterns = (
        r"(?:target\s+(?:lift coefficient|CL)|CL|目标升力系数)\s*(?:为|=|is|to|as)?\s*(-?\d+(?:\.\d+)?)",
        r"(?:lift target|升力目标)\s*(?:为|=|is|to|as)?\s*(-?\d+(?:\.\d+)?)",
    )
    values: list[float] = []
    for pattern in patterns:
        values.extend(float(item) for item in re.findall(pattern, text, flags=re.IGNORECASE))
    if "both" in text.casefold() or "同时写成" in text:
        segment = re.search(
            r"(?:both|同时写成)\s*([0-9.]+)\s*(?:and|和)\s*([0-9.]+)",
            text,
            flags=re.IGNORECASE,
        )
        if segment:
            values.extend((float(segment.group(1)), float(segment.group(2))))
    return list(dict.fromkeys(values))


def _extract_area_intervals(text: str) -> list[tuple[float, float]]:
    pairs = re.findall(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
        flags=re.IGNORECASE,
    )
    if not pairs:
        pairs = re.findall(
            r"(?:between|在)\s*(-?\d+(?:\.\d+)?)\s*"
            r"(?:and|和|到|至)\s*(-?\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
    return [(float(lower), float(upper)) for lower, upper in pairs]


def _extract_preference_weights(text: str) -> tuple[float, float] | None:
    patterns = (
        r"(?:L/D(?:--|-)?area weights|L/D and area weights)\s*"
        r"(?:to|are|of)?\s*(-?\d+(?:\.\d+)?)\s*(?:and|/)\s*"
        r"(-?\d+(?:\.\d+)?)",
        r"升阻比(?:与|和)面积(?:的)?权重(?:分别)?(?:设为|为)?\s*"
        r"(-?\d+(?:\.\d+)?)\s*(?:和|/)\s*(-?\d+(?:\.\d+)?)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1)), float(match.group(2))
    return None


def _first_float_match(text: str, patterns: Iterable[str]) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


def compiler_result_row(
    result: Any,
    *,
    case: Mapping[str, Any],
    method: str,
    repeat: int,
) -> dict[str, Any]:
    data = result.as_dict()
    return {
        "case_id": case["case_id"],
        "intent_id": case["intent_id"],
        "stratum": case["stratum"],
        "language": case["language"],
        "method": method,
        "repeat": int(repeat),
        "request_sha256": hashlib.sha256(
            str(case["request"]).encode("utf-8")
        ).hexdigest(),
        "execution_status": data["execution_status"],
        "raw_extraction": data["raw_extraction"],
        "executable_requirement": data["executable_requirement"],
        "issues": data["issues"],
        "completion_options": _all_completion_options(data),
        "confirmation_message": data.get("confirmation_message"),
        "attempts": data["attempts"],
        "repairs": data["repairs"],
        "raw_outputs": data["raw_outputs"],
        "extractor_metadata": data["extractor_metadata"],
        "compiler_error": data["compiler_error"],
        "is_executable": data["is_executable"],
    }


def _all_completion_options(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    single = data.get("completion_proposal")
    if isinstance(single, Mapping):
        return [dict(single)]
    values = data.get("completion_options")
    return [dict(item) for item in values] if isinstance(values, list) else []


def result_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    return (
        str(row["method"]),
        str(row["case_id"]),
        int(row.get("repeat", 0)),
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {source}:{line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row at {source}:{line_number} is not an object")
        rows.append(value)
    return rows


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def raw_mapping_from_direct_output(value: Mapping[str, Any]) -> dict[str, Any] | None:
    """Best-effort adapter for the unconstrained direct-LLM baseline."""

    raw = value.get("raw_extraction")
    if isinstance(raw, Mapping):
        return dict(raw)
    profile = value.get("task_profile")
    resolution = value.get("profile_resolution")
    if resolution not in {"explicit", "inferred", "ambiguous", "missing"}:
        resolution = "missing" if profile is None else "inferred"
    candidates = value.get("profile_candidates")
    if not isinstance(candidates, list):
        candidates = [] if profile is None else [profile]
    evidence = value.get("profile_evidence")
    if not isinstance(evidence, list):
        evidence = []
    operating = value.get("requested_operating_conditions")
    if not isinstance(operating, Mapping):
        operating = {"alpha_deg": None, "reynolds": None, "mach": None}
    return _raw_mapping(
        task_profile=None if profile is None else str(profile),
        profile_resolution=str(resolution),
        profile_candidates=[str(item) for item in candidates],
        profile_evidence=[str(item) for item in evidence],
        target_cl=_optional_number(value.get("target_cl")),
        area_min=_optional_number(value.get("area_min")),
        area_max=_optional_number(value.get("area_max")),
        requested_ld_weight=_optional_number(value.get("requested_ld_weight")),
        requested_area_weight=_optional_number(value.get("requested_area_weight")),
        minimum_thickness_ratio=_optional_number(
            value.get("minimum_thickness_ratio")
        ),
        requested_operating_conditions=dict(operating),
        missing_fields=_string_list(value.get("missing_fields")),
        conflicting_fields=_string_list(value.get("conflicting_fields")),
        unsupported_fields=_string_list(value.get("unsupported_fields")),
    )


def _optional_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value]


def executable_from_direct_output(
    value: Mapping[str, Any],
    *,
    domain: SupportedRequirementDomain,
) -> dict[str, Any] | None:
    direct = value.get("executable_requirement")
    if isinstance(direct, Mapping):
        return dict(direct)
    raw_mapping = raw_mapping_from_direct_output(value)
    try:
        raw = RawRequirementExtraction.from_mapping(raw_mapping or {})
    except Exception:
        return None
    adapted = schema_only_prediction(raw, domain=domain)
    return adapted["executable_requirement"]


def raw_extraction_as_dict(raw: RawRequirementExtraction) -> dict[str, Any]:
    data = asdict(raw)
    requested = data.get("requested_operating_conditions")
    if isinstance(requested, RequestedOperatingConditions):
        data["requested_operating_conditions"] = asdict(requested)
    return data
