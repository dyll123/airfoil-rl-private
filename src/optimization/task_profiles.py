"""Frozen task profiles and benchmark requirements for the warm-start paper.

The task label affects database feasibility and retrieval utility.  In the V4
protocol, its numerical minimum-thickness requirement is also exposed as a
continuous policy condition; the discrete label itself remains excluded.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Sequence


TASK_PROTOCOL_VERSION = "task-aware-airfoil-v1"
EXPANDED_TASK_PROTOCOL_VERSION = "task-aware-airfoil-v2-expanded"
CALIBRATED_EXPANDED_TASK_PROTOCOL_VERSION = "task-aware-airfoil-v3-calibrated"
THICKNESS_AWARE_EXPANDED_TASK_PROTOCOL_VERSION = (
    "task-aware-airfoil-v4-thickness-aware"
)
SIX_PROFILE_Q_ALIGNED_PROTOCOL_VERSION = (
    "task-aware-airfoil-v5-six-profile-q-aligned"
)
TASK_NAMES = ("glider", "cargo", "cruise", "general")
V5_TASK_NAMES = (
    "glider",
    "cargo",
    "cruise",
    "general",
    "high_lift",
    "structural",
)

# V1--V4 above remain immutable so that their archived outputs retain their
# original protocol hashes.  V5 is a separate experimental line.
SIX_PROFILE_Q_ALIGNED_PROTOCOL_VERSION = (
    "task-aware-airfoil-v5-six-profile-q-aligned"
)
V5_TASK_NAMES = (
    "glider",
    "cargo",
    "cruise",
    "general",
    "high_lift",
    "structural",
)

EXPANDED_TRAIN_CL_SCALES = (
    0.92,
    0.94,
    0.96,
    0.98,
    1.00,
    1.02,
    1.04,
    1.06,
    1.08,
)
EXPANDED_TRAIN_AREA_PAIRS = (
    (0.98, 1.00),
    (1.00, 1.02),
    (1.02, 1.04),
    (1.04, 1.06),
    (1.06, 1.08),
)
EXPANDED_EVALUATION_SPECS = (
    ("interpolation", 0.93, (0.99, 1.01)),
    ("interpolation", 0.97, (1.03, 1.05)),
    ("interpolation", 1.03, (0.99, 1.01)),
    ("interpolation", 1.07, (1.03, 1.05)),
    ("single_cl_extrapolation", 0.88, (1.02, 1.04)),
    ("single_cl_extrapolation", 1.12, (1.02, 1.04)),
    ("single_area_extrapolation", 1.00, (0.96, 0.98)),
    ("single_area_extrapolation", 1.00, (1.08, 1.10)),
    ("joint_extrapolation", 0.88, (0.96, 0.98)),
    ("joint_extrapolation", 0.88, (1.08, 1.10)),
    ("joint_extrapolation", 1.12, (0.96, 0.98)),
    ("joint_extrapolation", 1.12, (1.08, 1.10)),
)
EXPANDED_CARGO_LOW_AREA_EVALUATION_PAIR = (0.98, 1.00)


@dataclass(frozen=True)
class TaskProfile:
    name: str
    engineering_focus: str
    ppo_ld_weight: float
    ppo_area_weight: float
    retrieval_cl_weight: float
    retrieval_ld_weight: float
    retrieval_area_weight: float
    retrieval_thickness_weight: float
    maximum_cl_error_rel: float
    minimum_thickness_ratio: float | None = None

    def retrieval_weights(self) -> Dict[str, float]:
        raw = {
            "cl_alignment": float(self.retrieval_cl_weight),
            "ld_quality": float(self.retrieval_ld_weight),
            "area_upper": float(self.retrieval_area_weight),
            "thickness": float(self.retrieval_thickness_weight),
        }
        # Python 3.12+ uses a more accurate built-in sum for floats than 3.11,
        # which previously made the frozen JSON hash interpreter-dependent.
        # fsum plus decimal rounding gives the same protocol on both systems.
        total = math.fsum(raw.values())
        if total <= 0.0:
            raise ValueError(f"task {self.name!r} has non-positive retrieval weights")
        return {
            key: float(round(value / total, 12)) for key, value in raw.items()
        }

    def validate(self) -> None:
        if self.name not in TASK_NAMES:
            raise ValueError(f"unknown task profile: {self.name!r}")
        if self.ppo_ld_weight < 0.0 or self.ppo_area_weight < 0.0:
            raise ValueError("PPO weights must be non-negative")
        if self.ppo_ld_weight + self.ppo_area_weight <= 0.0:
            raise ValueError("at least one PPO weight must be positive")
        if not 0.0 < self.maximum_cl_error_rel <= 1.0:
            raise ValueError("maximum_cl_error_rel must lie in (0, 1]")
        if self.minimum_thickness_ratio is not None and not (
            0.0 < self.minimum_thickness_ratio < 1.0
        ):
            raise ValueError("minimum_thickness_ratio must lie in (0, 1)")
        self.retrieval_weights()


TASK_PROFILES: Dict[str, TaskProfile] = {
    "glider": TaskProfile(
        name="glider",
        engineering_focus="single-point low drag and high L/D with post-hoc angle-sweep robustness",
        ppo_ld_weight=0.90,
        ppo_area_weight=0.10,
        retrieval_cl_weight=0.25,
        retrieval_ld_weight=0.60,
        retrieval_area_weight=0.10,
        retrieval_thickness_weight=0.05,
        maximum_cl_error_rel=0.08,
    ),
    "cargo": TaskProfile(
        name="cargo",
        engineering_focus="two-dimensional geometric-capacity proxy using upper-area preference and thickness",
        ppo_ld_weight=0.10,
        ppo_area_weight=0.90,
        retrieval_cl_weight=0.15,
        retrieval_ld_weight=0.05,
        retrieval_area_weight=0.45,
        retrieval_thickness_weight=0.35,
        maximum_cl_error_rel=0.10,
        minimum_thickness_ratio=0.12,
    ),
    "cruise": TaskProfile(
        name="cruise",
        engineering_focus="target-Cl tracking and design-point cruise L/D",
        ppo_ld_weight=0.70,
        ppo_area_weight=0.30,
        retrieval_cl_weight=0.50,
        retrieval_ld_weight=0.35,
        retrieval_area_weight=0.13,
        retrieval_thickness_weight=0.02,
        maximum_cl_error_rel=0.05,
    ),
    "general": TaskProfile(
        name="general",
        engineering_focus="balanced performance over a deliberately broad numerical condition range",
        ppo_ld_weight=0.50,
        ppo_area_weight=0.50,
        retrieval_cl_weight=0.25,
        retrieval_ld_weight=0.35,
        retrieval_area_weight=0.30,
        retrieval_thickness_weight=0.10,
        maximum_cl_error_rel=0.075,
    ),
}

for _profile in TASK_PROFILES.values():
    _profile.validate()


def canonical_task_name(value: str) -> str:
    name = str(value).strip().lower().replace("-", "_")
    aliases = {
        "glider_oriented": "glider",
        "cargo_oriented": "cargo",
        "cruise_oriented": "cruise",
        "balanced": "general",
        "balanced_purpose": "general",
        "general_purpose": "general",
    }
    name = aliases.get(name, name)
    if name not in TASK_PROFILES:
        raise ValueError(
            f"task profile must be one of {', '.join(TASK_NAMES)}; received {value!r}"
        )
    return name


def get_task_profile(value: str) -> TaskProfile:
    return TASK_PROFILES[canonical_task_name(value)]


@dataclass(frozen=True)
class TaskRequirement:
    condition_id: str
    task: str
    split: str
    target_cl_scale: float
    target_cl: float
    ld_weight: float
    area_weight: float
    area_min_ratio: float
    area_max_ratio: float
    minimum_thickness_ratio: float | None
    maximum_cl_error_rel: float | None = None
    alpha_deg: float = 4.0
    reynolds: float = 1.0e6
    mach: float = 0.0

    def validate(self) -> None:
        profile = get_task_profile(self.task)
        if self.area_max_ratio <= self.area_min_ratio:
            raise ValueError(f"invalid area interval in {self.condition_id}")
        if self.target_cl <= 0.0:
            raise ValueError(f"target_cl must be positive in {self.condition_id}")
        if self.ld_weight < 0.0 or self.area_weight < 0.0:
            raise ValueError("objective weights must be non-negative")
        if not math.isclose(
            self.ld_weight + self.area_weight, 1.0, abs_tol=1e-12
        ):
            raise ValueError("objective weights must sum to one")
        maximum_cl_error_rel = (
            profile.maximum_cl_error_rel
            if self.maximum_cl_error_rel is None
            else float(self.maximum_cl_error_rel)
        )
        if not 0.0 < maximum_cl_error_rel <= 1.0:
            raise ValueError("maximum_cl_error_rel must lie in (0, 1]")

    def as_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["task"] = canonical_task_name(self.task)
        data["retrieval_weights"] = get_task_profile(self.task).retrieval_weights()
        data["maximum_cl_error_rel"] = float(
            get_task_profile(self.task).maximum_cl_error_rel
            if self.maximum_cl_error_rel is None
            else self.maximum_cl_error_rel
        )
        return data


def _requirement(
    *,
    baseline_cl: float,
    task: str,
    split: str,
    index: int,
    cl_scale: float,
    area_pair: Sequence[float],
    ld_weight: float | None = None,
    maximum_cl_error_rel: float | None = None,
    minimum_thickness_ratio: float | None = None,
) -> TaskRequirement:
    profile = get_task_profile(task)
    item = TaskRequirement(
        condition_id=(
            f"{task}_{split}_{index:02d}_cl{cl_scale:.3f}_"
            f"a{float(area_pair[0]):.3f}_{float(area_pair[1]):.3f}"
        ),
        task=task,
        split=split,
        target_cl_scale=float(cl_scale),
        target_cl=float(baseline_cl * cl_scale),
        ld_weight=float(
            profile.ppo_ld_weight if ld_weight is None else ld_weight
        ),
        area_weight=float(
            profile.ppo_area_weight if ld_weight is None else 1.0 - ld_weight
        ),
        area_min_ratio=float(area_pair[0]),
        area_max_ratio=float(area_pair[1]),
        minimum_thickness_ratio=(
            profile.minimum_thickness_ratio
            if minimum_thickness_ratio is None and task == "cargo"
            else minimum_thickness_ratio
        ),
        maximum_cl_error_rel=(
            profile.maximum_cl_error_rel
            if maximum_cl_error_rel is None
            else float(maximum_cl_error_rel)
        ),
    )
    item.validate()
    return item


def build_training_requirements(baseline_cl: float) -> List[TaskRequirement]:
    """Return the 108-condition seen-domain training protocol.

    Nine Cl levels x three area intervals x four task profiles are used.  The
    task label is not included in the PPO observation; it only routes database
    retrieval and determines the existing continuous L/D-area preference.
    """

    cl_scales = (0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04)
    area_pairs = ((1.00, 1.02), (1.01, 1.03), (1.02, 1.04))
    records: List[TaskRequirement] = []
    for task in TASK_NAMES:
        index = 0
        for cl_scale in cl_scales:
            for area_pair in area_pairs:
                index += 1
                records.append(
                    _requirement(
                        baseline_cl=baseline_cl,
                        task=task,
                        split="train",
                        index=index,
                        cl_scale=cl_scale,
                        area_pair=area_pair,
                    )
                )
    return records


def build_evaluation_requirements(baseline_cl: float) -> List[TaskRequirement]:
    """Return 48 frozen requirements: 12 for each engineering task.

    The interpolation cases avoid training grid values.  Single-variable and
    joint extrapolation cases explicitly leave the numerical training support.
    """

    specs = (
        ("interpolation", 0.975, (1.005, 1.025)),
        ("interpolation", 0.985, (1.015, 1.035)),
        ("interpolation", 1.015, (1.005, 1.025)),
        ("interpolation", 1.025, (1.015, 1.035)),
        ("single_cl_extrapolation", 0.94, (1.01, 1.03)),
        ("single_cl_extrapolation", 1.06, (1.01, 1.03)),
        ("single_area_extrapolation", 1.00, (0.99, 1.01)),
        ("single_area_extrapolation", 1.00, (1.03, 1.05)),
        ("joint_extrapolation", 0.94, (0.99, 1.01)),
        ("joint_extrapolation", 0.94, (1.03, 1.05)),
        ("joint_extrapolation", 1.06, (0.99, 1.01)),
        ("joint_extrapolation", 1.06, (1.03, 1.05)),
    )
    records: List[TaskRequirement] = []
    for task in TASK_NAMES:
        for index, (split, cl_scale, area_pair) in enumerate(specs, start=1):
            records.append(
                _requirement(
                    baseline_cl=baseline_cl,
                    task=task,
                    split=split,
                    index=index,
                    cl_scale=cl_scale,
                    area_pair=area_pair,
                )
            )
    return records


def build_expanded_training_requirements(
    baseline_cl: float,
) -> List[TaskRequirement]:
    """Return the 180-condition expanded-domain training protocol."""

    records: List[TaskRequirement] = []
    for task in TASK_NAMES:
        index = 0
        for cl_scale in EXPANDED_TRAIN_CL_SCALES:
            for area_pair in EXPANDED_TRAIN_AREA_PAIRS:
                index += 1
                records.append(
                    _requirement(
                        baseline_cl=baseline_cl,
                        task=task,
                        split="train",
                        index=index,
                        cl_scale=cl_scale,
                        area_pair=area_pair,
                    )
                )
    return records


def build_expanded_evaluation_requirements(
    baseline_cl: float,
) -> List[TaskRequirement]:
    """Return 48 expanded-domain interpolation and extrapolation cases."""

    records: List[TaskRequirement] = []
    for task in TASK_NAMES:
        for index, (split, cl_scale, source_area_pair) in enumerate(
            EXPANDED_EVALUATION_SPECS, start=1
        ):
            area_pair = source_area_pair
            if task == "cargo" and tuple(area_pair) == (0.96, 0.98):
                # The lower band is incompatible with cargo's frozen t/c >=
                # 0.12 capacity constraint in the current CST-compatible set.
                area_pair = EXPANDED_CARGO_LOW_AREA_EVALUATION_PAIR
            records.append(
                _requirement(
                    baseline_cl=baseline_cl,
                    task=task,
                    split=split,
                    index=index,
                    cl_scale=cl_scale,
                    area_pair=area_pair,
                )
            )
    return records


def records_as_dicts(records: Iterable[TaskRequirement]) -> List[Dict[str, object]]:
    return [record.as_dict() for record in records]


def canonical_json_sha256(value: Mapping[str, object]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_protocol(baseline_cl: float, baseline_area: float) -> Dict[str, object]:
    core: Dict[str, object] = {
        "protocol_version": TASK_PROTOCOL_VERSION,
        "task_label_role": (
            "retrieval feasibility, retrieval utility, and initial-state sampler only"
        ),
        "ppo_condition_role": (
            "continuous target Cl, L/D-area preference, and area interval; task label excluded"
        ),
        "baseline": {
            "naca": "NACA2412",
            "cl": float(baseline_cl),
            "area": float(baseline_area),
        },
        "operating_condition": {
            "alpha_deg": 4.0,
            "reynolds": 1.0e6,
            "mach": 0.0,
            "objective_scope": "single design point; angle sweep is post-hoc for glider",
        },
        "task_profiles": {
            name: {
                **asdict(profile),
                "normalized_retrieval_weights": profile.retrieval_weights(),
            }
            for name, profile in TASK_PROFILES.items()
        },
        "training_requirements": records_as_dicts(
            build_training_requirements(baseline_cl)
        ),
        "evaluation_requirements": records_as_dicts(
            build_evaluation_requirements(baseline_cl)
        ),
        "failure_accounting": (
            "invalid geometry, XFOIL non-convergence, retrieval failure, retry, and fallback remain in denominators"
        ),
    }
    return {**core, "protocol_sha256": canonical_json_sha256(core)}


def build_expanded_protocol(
    baseline_cl: float,
    baseline_area: float,
    *,
    pilot_validation: Mapping[str, object],
) -> Dict[str, object]:
    """Build protocol v2 after the retrieval and live-boundary pilot passes."""

    core: Dict[str, object] = {
        "protocol_version": EXPANDED_TASK_PROTOCOL_VERSION,
        "parent_protocol_version": TASK_PROTOCOL_VERSION,
        "task_label_role": (
            "retrieval feasibility, retrieval utility, and initial-state sampler only"
        ),
        "ppo_condition_role": (
            "continuous target Cl, L/D-area preference, and area interval; task label excluded"
        ),
        "baseline": {
            "naca": "NACA2412",
            "cl": float(baseline_cl),
            "area": float(baseline_area),
        },
        "operating_condition": {
            "alpha_deg": 4.0,
            "reynolds": 1.0e6,
            "mach": 0.0,
            "objective_scope": "single design point; angle sweep is post-hoc for glider",
        },
        "domain_expansion": {
            "training_cl_scales": list(EXPANDED_TRAIN_CL_SCALES),
            "training_area_intervals": [
                list(pair) for pair in EXPANDED_TRAIN_AREA_PAIRS
            ],
            "training_cl_scale_range": [0.92, 1.08],
            "training_area_union": [0.98, 1.08],
            "evaluation_cl_scale_range": [0.88, 1.12],
            "evaluation_area_union_non_cargo": [0.96, 1.10],
            "evaluation_area_union_cargo": [0.98, 1.10],
            "cargo_low_area_adjustment": (
                "0.96-0.98 is replaced by 0.98-1.00 because the former is "
                "incompatible with the frozen minimum thickness ratio 0.12"
            ),
        },
        "pre_freeze_validation": dict(pilot_validation),
        "task_profiles": {
            name: {
                **asdict(profile),
                "normalized_retrieval_weights": profile.retrieval_weights(),
            }
            for name, profile in TASK_PROFILES.items()
        },
        "training_requirements": records_as_dicts(
            build_expanded_training_requirements(baseline_cl)
        ),
        "evaluation_requirements": records_as_dicts(
            build_expanded_evaluation_requirements(baseline_cl)
        ),
        "failure_accounting": (
            "invalid geometry, XFOIL non-convergence, retrieval failure, retry, and fallback remain in denominators"
        ),
    }
    return {**core, "protocol_sha256": canonical_json_sha256(core)}


def build_calibrated_expanded_protocol(
    baseline_cl: float,
    baseline_area: float,
    *,
    pilot_validation: Mapping[str, object],
    ld_normalization: Mapping[str, object],
) -> Dict[str, object]:
    """Freeze V3: the V2 task domain plus independently calibrated L/D scale."""

    parent = build_expanded_protocol(
        baseline_cl=baseline_cl,
        baseline_area=baseline_area,
        pilot_validation=pilot_validation,
    )
    core = {
        key: value for key, value in parent.items() if key != "protocol_sha256"
    }
    core["protocol_version"] = CALIBRATED_EXPANDED_TASK_PROTOCOL_VERSION
    core["parent_protocol_version"] = EXPANDED_TASK_PROTOCOL_VERSION
    core["parent_protocol_sha256"] = str(parent["protocol_sha256"])
    core["ld_normalization"] = dict(ld_normalization)
    return {**core, "protocol_sha256": canonical_json_sha256(core)}


def build_thickness_aware_expanded_protocol(
    baseline_cl: float,
    baseline_area: float,
    *,
    pilot_validation: Mapping[str, object],
) -> Dict[str, object]:
    """Freeze V4: expanded requirements with policy-visible thickness control."""

    parent = build_expanded_protocol(
        baseline_cl=baseline_cl,
        baseline_area=baseline_area,
        pilot_validation=pilot_validation,
    )
    core = {
        key: value for key, value in parent.items() if key != "protocol_sha256"
    }
    core["protocol_version"] = THICKNESS_AWARE_EXPANDED_TASK_PROTOCOL_VERSION
    core["parent_protocol_version"] = EXPANDED_TASK_PROTOCOL_VERSION
    core["parent_protocol_sha256"] = str(parent["protocol_sha256"])
    core["task_label_role"] = (
        "retrieval feasibility, retrieval utility, and initial-state sampler; "
        "the discrete label is not supplied to PPO"
    )
    core["ppo_condition_role"] = (
        "continuous target Cl, L/D-area preference, area interval, and minimum "
        "thickness ratio; task label excluded"
    )
    core["thickness_aware_refinement"] = {
        "condition": "minimum_thickness_ratio; zero denotes no lower bound",
        "state": "current maximum thickness ratio",
        "training": "smooth thickness gate included in the design score",
        "reporting": (
            "hard task and strict feasibility both include the requested "
            "minimum thickness"
        ),
    }
    return {**core, "protocol_sha256": canonical_json_sha256(core)}


# ---------------------------------------------------------------------------
# V5 candidate protocol.  This is intentionally separate from the frozen V4
# objects above: no V4 hash or archived result is reinterpreted as V5 evidence.


@dataclass(frozen=True)
class V5TaskProfile:
    name: str
    engineering_focus: str
    default_ld_weight: float
    maximum_cl_error_rel: float
    default_area_pair: tuple[float, float]
    training_cl_scales: tuple[float, ...]
    minimum_thickness_ratio: float | None = None
    maximum_thickness_ratio: float | None = None

    @property
    def default_area_weight(self) -> float:
        return float(1.0 - self.default_ld_weight)

    def validate(self) -> None:
        if self.name not in V5_TASK_NAMES:
            raise ValueError(f"unknown V5 task profile: {self.name!r}")
        if not 0.10 <= self.default_ld_weight <= 0.90:
            raise ValueError("V5 default L/D weight must lie in [0.10, 0.90]")
        if not 0.0 < self.maximum_cl_error_rel <= 0.20:
            raise ValueError("V5 lift tolerance must lie in (0, 0.20]")
        if self.default_area_pair[1] <= self.default_area_pair[0]:
            raise ValueError("V5 default area interval is invalid")
        if not self.training_cl_scales or any(value <= 0.0 for value in self.training_cl_scales):
            raise ValueError("V5 training lift scales must be positive")
        if self.minimum_thickness_ratio is not None and not (
            0.0 < self.minimum_thickness_ratio < 1.0
        ):
            raise ValueError("V5 minimum thickness must lie in (0, 1)")
        if self.maximum_thickness_ratio is not None and not (
            0.0 < self.maximum_thickness_ratio < 1.0
        ):
            raise ValueError("V5 maximum thickness must lie in (0, 1)")
        if (
            self.minimum_thickness_ratio is not None
            and self.maximum_thickness_ratio is not None
            and self.maximum_thickness_ratio <= self.minimum_thickness_ratio
        ):
            raise ValueError("V5 maximum thickness must exceed minimum thickness")


V5_TASK_PROFILES: Dict[str, V5TaskProfile] = {
    "glider": V5TaskProfile(
        name="glider",
        engineering_focus="design-point L/D emphasis at the fixed operating condition",
        default_ld_weight=0.90,
        maximum_cl_error_rel=0.08,
        default_area_pair=(1.00, 1.04),
        training_cl_scales=(0.92, 0.96, 1.00, 1.04, 1.08),
    ),
    "cargo": V5TaskProfile(
        name="cargo",
        engineering_focus="upper-area preference with a minimum thickness requirement",
        default_ld_weight=0.10,
        maximum_cl_error_rel=0.10,
        default_area_pair=(1.04, 1.08),
        training_cl_scales=(0.92, 0.96, 1.00, 1.04, 1.08),
        minimum_thickness_ratio=0.12,
    ),
    "cruise": V5TaskProfile(
        name="cruise",
        engineering_focus="target-lift tracking and design-point cruise L/D",
        default_ld_weight=0.70,
        maximum_cl_error_rel=0.05,
        default_area_pair=(1.00, 1.04),
        training_cl_scales=(0.92, 0.96, 1.00, 1.04, 1.08),
    ),
    "general": V5TaskProfile(
        name="general",
        engineering_focus="balanced design-point aerodynamic and sectional-area quality",
        default_ld_weight=0.50,
        maximum_cl_error_rel=0.075,
        default_area_pair=(1.02, 1.06),
        training_cl_scales=(0.92, 0.96, 1.00, 1.04, 1.08),
    ),
    "high_lift": V5TaskProfile(
        name="high_lift",
        engineering_focus="high target lift with tighter design-point lift tracking",
        default_ld_weight=0.60,
        maximum_cl_error_rel=0.04,
        default_area_pair=(1.00, 1.04),
        training_cl_scales=(1.04, 1.06, 1.08, 1.10, 1.12),
    ),
    "structural": V5TaskProfile(
        name="structural",
        engineering_focus="bounded thickness with controlled design-point aerodynamic loss",
        default_ld_weight=0.60,
        maximum_cl_error_rel=0.06,
        default_area_pair=(1.00, 1.05),
        training_cl_scales=(0.92, 0.96, 1.00, 1.04, 1.08),
        minimum_thickness_ratio=0.12,
        maximum_thickness_ratio=0.14,
    ),
}

for _profile in V5_TASK_PROFILES.values():
    _profile.validate()


def canonical_v5_task_name(value: str) -> str:
    name = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "glider_oriented": "glider",
        "cargo_oriented": "cargo",
        "cruise_oriented": "cruise",
        "balanced": "general",
        "balanced_purpose": "general",
        "general_purpose": "general",
        "highlift": "high_lift",
        "high_lift_at_design_point": "high_lift",
        "structural_thickness": "structural",
        "thickness_constrained": "structural",
    }
    name = aliases.get(name, name)
    if name not in V5_TASK_PROFILES:
        raise ValueError(
            f"V5 task profile must be one of {', '.join(V5_TASK_NAMES)}; received {value!r}"
        )
    return name


def get_v5_task_profile(value: str) -> V5TaskProfile:
    return V5_TASK_PROFILES[canonical_v5_task_name(value)]


@dataclass(frozen=True)
class V5TaskRequirement:
    condition_id: str
    task: str
    split: str
    target_cl_scale: float
    target_cl: float
    maximum_cl_error_rel: float
    ld_weight: float
    area_weight: float
    area_min_ratio: float
    area_max_ratio: float
    minimum_thickness_ratio: float | None = None
    maximum_thickness_ratio: float | None = None
    alpha_deg: float = 4.0
    reynolds: float = 1.0e6
    mach: float = 0.0

    def validate(self) -> None:
        canonical_v5_task_name(self.task)
        if self.target_cl <= 0.0 or self.target_cl_scale <= 0.0:
            raise ValueError("V5 target lift values must be positive")
        if not 0.0 < self.maximum_cl_error_rel <= 0.20:
            raise ValueError("V5 maximum lift error must lie in (0, 0.20]")
        if self.area_max_ratio <= self.area_min_ratio:
            raise ValueError("V5 area interval is invalid")
        if not math.isclose(self.ld_weight + self.area_weight, 1.0, abs_tol=1e-12):
            raise ValueError("V5 objective weights must sum to one")
        if not 0.10 <= self.ld_weight <= 0.90:
            raise ValueError("V5 L/D weight must lie in [0.10, 0.90]")
        if self.minimum_thickness_ratio is not None and self.minimum_thickness_ratio <= 0.0:
            raise ValueError("V5 minimum thickness must be positive")
        if self.maximum_thickness_ratio is not None and self.maximum_thickness_ratio <= 0.0:
            raise ValueError("V5 maximum thickness must be positive")
        if (
            self.minimum_thickness_ratio is not None
            and self.maximum_thickness_ratio is not None
            and self.maximum_thickness_ratio <= self.minimum_thickness_ratio
        ):
            raise ValueError("V5 maximum thickness must exceed minimum thickness")
        if not math.isclose(self.alpha_deg, 4.0, abs_tol=1e-12):
            raise ValueError("V5 supports alpha=4 degrees only")
        if not math.isclose(self.reynolds, 1.0e6, rel_tol=0.0, abs_tol=1.0):
            raise ValueError("V5 supports Re=1e6 only")
        if not math.isclose(self.mach, 0.0, abs_tol=1e-12):
            raise ValueError("V5 supports Mach=0 only")

    def as_dict(self) -> Dict[str, object]:
        self.validate()
        data = asdict(self)
        data["task"] = canonical_v5_task_name(self.task)
        data["ranking"] = "feasibility-first lexicographic (tier, -violation, Q)"
        data["retrieval_score"] = "shared V5 design score Q"
        return data


V5_TRAIN_AREA_PAIRS = ((0.98, 1.02), (1.02, 1.06), (1.06, 1.10))
V5_EVALUATION_SPECS = (
    ("interpolation", 0.93, (0.99, 1.01), -0.10),
    ("interpolation", 0.97, (1.03, 1.05), 0.10),
    ("interpolation", 1.03, (0.99, 1.01), 0.00),
    ("interpolation", 1.07, (1.03, 1.05), -0.05),
    ("single_cl_extrapolation", 0.88, (1.02, 1.04), 0.05),
    ("single_cl_extrapolation", 1.12, (1.02, 1.04), -0.10),
    ("single_area_extrapolation", 1.00, (0.96, 0.98), 0.10),
    ("single_area_extrapolation", 1.00, (1.08, 1.10), 0.00),
    ("joint_extrapolation", 0.88, (0.96, 0.98), -0.05),
    ("joint_extrapolation", 0.88, (1.08, 1.10), 0.05),
    ("joint_extrapolation", 1.12, (0.96, 0.98), 0.10),
    ("joint_extrapolation", 1.12, (1.08, 1.10), -0.10),
)


def _v5_weight_grid(profile: V5TaskProfile) -> tuple[float, ...]:
    return tuple(
        sorted(
            {
                float(np_value)
                for np_value in (
                    max(0.10, profile.default_ld_weight - 0.20),
                    profile.default_ld_weight,
                    min(0.90, profile.default_ld_weight + 0.20),
                )
            }
        )
    )


def _v5_requirement(
    *,
    baseline_cl: float,
    task: str,
    split: str,
    index: int,
    cl_scale: float,
    area_pair: Sequence[float],
    ld_weight: float,
) -> V5TaskRequirement:
    profile = get_v5_task_profile(task)
    item = V5TaskRequirement(
        condition_id=(
            f"{profile.name}_{split}_{index:03d}_cl{cl_scale:.3f}_"
            f"a{float(area_pair[0]):.3f}_{float(area_pair[1]):.3f}_w{ld_weight:.3f}"
        ),
        task=profile.name,
        split=split,
        target_cl_scale=float(cl_scale),
        target_cl=float(baseline_cl * cl_scale),
        maximum_cl_error_rel=float(profile.maximum_cl_error_rel),
        ld_weight=float(ld_weight),
        area_weight=float(1.0 - ld_weight),
        area_min_ratio=float(area_pair[0]),
        area_max_ratio=float(area_pair[1]),
        minimum_thickness_ratio=profile.minimum_thickness_ratio,
        maximum_thickness_ratio=profile.maximum_thickness_ratio,
    )
    item.validate()
    return item


def build_v5_training_requirements(baseline_cl: float) -> List[V5TaskRequirement]:
    """Return a deterministic six-profile pool covering continuous preferences."""

    records: List[V5TaskRequirement] = []
    for task in V5_TASK_NAMES:
        profile = get_v5_task_profile(task)
        index = 0
        area_pairs = V5_TRAIN_AREA_PAIRS
        if task == "cargo":
            area_pairs = ((1.02, 1.06), (1.04, 1.08), (1.06, 1.10))
        elif task == "structural":
            area_pairs = ((1.00, 1.04), (1.02, 1.06), (1.04, 1.08))
        for cl_scale in profile.training_cl_scales:
            for area_pair in area_pairs:
                for ld_weight in _v5_weight_grid(profile):
                    index += 1
                    records.append(
                        _v5_requirement(
                            baseline_cl=baseline_cl,
                            task=task,
                            split="train",
                            index=index,
                            cl_scale=cl_scale,
                            area_pair=area_pair,
                            ld_weight=ld_weight,
                        )
                    )
    return records


def build_v5_evaluation_requirements(baseline_cl: float) -> List[V5TaskRequirement]:
    """Return 72 held-out conditions: 12 for each of six profiles."""

    records: List[V5TaskRequirement] = []
    for task in V5_TASK_NAMES:
        profile = get_v5_task_profile(task)
        for index, (split, common_scale, source_area, weight_offset) in enumerate(
            V5_EVALUATION_SPECS, start=1
        ):
            cl_scale = float(common_scale)
            if task == "high_lift":
                high_lift_scale_map = {
                    0.93: 1.05,
                    0.97: 1.07,
                    1.00: 1.08,
                    1.03: 1.09,
                    1.07: 1.11,
                    0.88: 1.02,
                    1.12: 1.18,
                }
                cl_scale = high_lift_scale_map[round(common_scale, 2)]
            elif task == "cruise" and math.isclose(common_scale, 1.12):
                # Retain lift extrapolation while keeping a complete verified
                # Top-5 pool in the current NACA4 fallback library.
                cl_scale = 1.10
            area_pair = tuple(float(value) for value in source_area)
            if task == "cargo" and area_pair == (0.96, 0.98):
                area_pair = (1.00, 1.02)
            elif task == "structural" and area_pair == (0.96, 0.98):
                area_pair = (0.98, 1.02)
            elif task == "high_lift" and area_pair == (1.08, 1.10):
                area_pair = (1.06, 1.10)
            ld_weight = float(
                np_clip(profile.default_ld_weight + weight_offset, 0.10, 0.90)
            )
            records.append(
                _v5_requirement(
                    baseline_cl=baseline_cl,
                    task=task,
                    split=split,
                    index=index,
                    cl_scale=cl_scale,
                    area_pair=area_pair,
                    ld_weight=ld_weight,
                )
            )
    if len(records) != 72:
        raise AssertionError(f"V5 evaluation protocol must contain 72 conditions, got {len(records)}")
    return records


def np_clip(value: float, lower: float, upper: float) -> float:
    """Small dependency-free clipping helper for protocol construction."""

    return float(max(lower, min(upper, value)))


def build_v5_protocol(
    baseline_cl: float,
    baseline_area: float,
    *,
    pilot_validation: Mapping[str, object] | None = None,
    frozen: bool = False,
) -> Dict[str, object]:
    """Build the candidate or frozen V5 protocol without altering V4."""

    pilot = dict(pilot_validation or {})
    required_gates = (
        "profile_separability_passed",
        "cst_fidelity_passed",
        "ranking_consistency_passed",
        "ncrit_sensitivity_passed",
    )
    if frozen:
        missing = [name for name in required_gates if pilot.get(name) is not True]
        if missing:
            raise ValueError(
                "cannot freeze V5 before all pilot gates pass: " + ", ".join(missing)
            )
    from src.optimization.requirement_scoring import RequirementScoreConfig

    core: Dict[str, object] = {
        "protocol_version": SIX_PROFILE_Q_ALIGNED_PROTOCOL_VERSION,
        "protocol_state": "frozen" if frozen else "candidate_preflight",
        "legacy_result_compatibility": (
            "V1-V4 results retain their original meaning but are not V5 evidence"
        ),
        "task_names": list(V5_TASK_NAMES),
        "task_label_role": "closed-set template selection and default completion",
        "policy_condition": [
            "target_cl",
            "maximum_cl_error_rel",
            "ld_weight",
            "area_min_ratio",
            "area_max_ratio",
            "minimum_thickness_ratio",
            "maximum_thickness_ratio",
        ],
        "retrieval": {
            "candidate_scope": "family-blind by default",
            "ranking": "lexicographic feasibility tier, violation, and shared Q",
            "shared_score_config": RequirementScoreConfig().as_dict(),
            "family_routing_role": "ablation only unless independently supported",
        },
        "baseline": {
            "airfoil": "NACA2412",
            "cl": float(baseline_cl),
            "area": float(baseline_area),
        },
        "operating_condition": {
            "alpha_deg": 4.0,
            "reynolds": 1.0e6,
            "mach": 0.0,
            "scope": "fixed-angle geometric response comparison",
        },
        "training_seeds": [0, 1, 2],
        "task_profiles": {
            name: asdict(profile) for name, profile in V5_TASK_PROFILES.items()
        },
        "training_requirements": [
            item.as_dict() for item in build_v5_training_requirements(baseline_cl)
        ],
        "evaluation_requirements": [
            item.as_dict() for item in build_v5_evaluation_requirements(baseline_cl)
        ],
        "pilot_validation": pilot,
        "required_pilot_gates": list(required_gates),
        "database_cross_design": [
            "naca4_train__naca4_deploy",
            "naca4_train__expanded_deploy",
            "expanded_train__naca4_deploy",
            "expanded_train__expanded_deploy",
        ],
        "failure_accounting": (
            "all invalid geometries, solver failures, retrieval failures, retries, and fallbacks remain in denominators"
        ),
    }
    return {**core, "protocol_sha256": canonical_json_sha256(core)}
