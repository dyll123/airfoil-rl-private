"""Task-aware, feasibility-first ranking for the NACA4 warm-start database."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from src.optimization.ld_normalization import (
    DEFAULT_LD_LOG_Q05,
    DEFAULT_LD_LOG_Q95,
    normalized_ld_quality,
    validate_ld_log_anchors,
)
from src.optimization.task_profiles import get_task_profile, get_v5_task_profile
from src.optimization.requirement_scoring import (
    RequirementScoreConfig,
    requirement_score_components,
    requirement_score_sort_key,
)


TRUE_STRINGS = {"1", "true", "t", "yes", "y"}


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in TRUE_STRINGS


@dataclass(frozen=True)
class RetrievalCandidate:
    naca: str
    params: tuple[float, ...]
    area: float
    area_ratio_to_naca2412: float
    cl: float
    cd: float
    ld: float
    ld_quality: float
    nominal_thickness_ratio: float
    maximum_thickness_ratio: float = float("nan")
    family: str = "unknown"

    @classmethod
    def from_row(cls, row: Mapping[str, object], expected_params: int = 14):
        raw_params = row.get("params", [])
        if isinstance(raw_params, str):
            raw_params = json.loads(raw_params)
        params = np.asarray(raw_params, dtype=float).reshape(-1)
        if params.size != int(expected_params) or not np.all(np.isfinite(params)):
            raise ValueError("invalid CST parameter vector")
        values = {
            "area": float(row["area"]),
            "area_ratio_to_naca2412": float(row["area_ratio_to_naca2412"]),
            "cl": float(row["cl"]),
            "cd": float(row.get("cd", float("nan"))),
            "ld": float(row["ld"]),
            "ld_quality": float(row.get("ld_quality", 0.0)),
            "nominal_thickness_ratio": float(row.get("t", float("nan"))),
        }
        required_finite = (
            values["area"],
            values["area_ratio_to_naca2412"],
            values["cl"],
            values["ld"],
            values["ld_quality"],
        )
        if not all(np.isfinite(value) for value in required_finite):
            raise ValueError("candidate contains non-finite required metrics")
        fitted_thickness = row.get("maximum_thickness_ratio")
        if fitted_thickness in (None, ""):
            fitted_thickness = maximum_thickness_ratio_from_cst(params)
        return cls(
            naca=str(row["naca"]).strip(),
            params=tuple(float(value) for value in params),
            maximum_thickness_ratio=float(fitted_thickness),
            family=str(row.get("family", "naca4") or "unknown").strip().lower(),
            **values,
        )


def maximum_thickness_ratio_from_cst(
    params: Sequence[float], *, points_per_side: int = 121
) -> float:
    """Compute the maximum fitted-CST thickness used by the online environment."""

    values = np.asarray(params, dtype=float).reshape(-1)
    if values.size < 4 or values.size % 2 != 0 or not np.all(np.isfinite(values)):
        raise ValueError("CST parameters must be an even, finite vector")
    n_weights = values.size // 2
    order = n_weights - 1
    beta = np.linspace(0.0, np.pi, int(max(points_per_side, 21)))
    x = 0.5 * (1.0 - np.cos(beta))
    basis = np.asarray(
        [
            math.comb(order, i) * x**i * (1.0 - x) ** (order - i)
            for i in range(n_weights)
        ],
        dtype=float,
    )
    class_function = np.sqrt(np.clip(x, 0.0, 1.0)) * (
        1.0 - np.clip(x, 0.0, 1.0)
    )
    upper = class_function * np.dot(values[:n_weights], basis)
    lower = class_function * np.dot(values[n_weights:], basis)
    return float(np.max(upper - lower))


@dataclass(frozen=True)
class RetrievalScore:
    candidate: RetrievalCandidate
    mode: str
    task: str
    selection_tier: int
    task_feasible: bool
    area_feasible: bool
    thickness_feasible: bool
    cl_error_abs: float
    area_position: float
    area_violation: float
    cl_violation: float
    thickness_violation: float
    normalized_violation: float
    cl_quality: float
    area_quality: float
    thickness_quality: float
    task_utility: float
    design_score: float = float("nan")
    score_definition: str = "legacy profile-weighted retrieval utility"

    def as_dict(self, rank: int | None = None) -> Dict[str, object]:
        row: Dict[str, object] = {
            "mode": self.mode,
            "task": self.task,
            "naca": self.candidate.naca,
            "family": self.candidate.family,
            "selection_tier": int(self.selection_tier),
            "task_feasible": bool(self.task_feasible),
            "area_feasible": bool(self.area_feasible),
            "thickness_feasible": bool(self.thickness_feasible),
            "cl_error_abs": float(self.cl_error_abs),
            "area_position": float(self.area_position),
            "area_violation": float(self.area_violation),
            "cl_violation": float(self.cl_violation),
            "thickness_violation": float(self.thickness_violation),
            "normalized_violation": float(self.normalized_violation),
            "cl_quality": float(self.cl_quality),
            "area_quality": float(self.area_quality),
            "thickness_quality": float(self.thickness_quality),
            "task_utility": float(self.task_utility),
            "design_score": float(self.design_score),
            "score_definition": str(self.score_definition),
            "area": float(self.candidate.area),
            "area_ratio_to_naca2412": float(
                self.candidate.area_ratio_to_naca2412
            ),
            "cl": float(self.candidate.cl),
            "cd": float(self.candidate.cd),
            "ld": float(self.candidate.ld),
            "ld_quality": float(self.candidate.ld_quality),
            "nominal_thickness_ratio": float(
                self.candidate.nominal_thickness_ratio
            ),
            "maximum_thickness_ratio": float(
                self.candidate.maximum_thickness_ratio
            ),
        }
        if rank is not None:
            row["rank"] = int(rank)
        return row


@dataclass(frozen=True)
class TaskAwareWarmStartSelection:
    ranked: RetrievalScore
    rank: int
    eligible_count: int
    sampled_pool_size: int
    ranking_mode: str = "task-aware"
    candidate_pool_scope: str = "top-k"
    task_utility_used_for_selection: bool = True

    @property
    def params(self) -> np.ndarray:
        return np.asarray(self.ranked.candidate.params, dtype=np.float32)

    def as_metadata(self) -> Dict[str, object]:
        metadata = self.ranked.as_dict(rank=self.rank)
        metadata.update(
            {
                "eligible_count": int(self.eligible_count),
                "sampled_pool_size": int(self.sampled_pool_size),
                "ranking_mode": str(self.ranking_mode),
                "candidate_pool_scope": str(self.candidate_pool_scope),
                "task_utility_used_for_selection": bool(
                    self.task_utility_used_for_selection
                ),
            }
        )
        return metadata


def load_candidates(
    path: str | Path,
    *,
    require_current_bounds: bool = True,
    expected_params: int = 14,
) -> tuple[List[RetrievalCandidate], Dict[str, int]]:
    source = Path(path).expanduser().resolve()
    counts = {
        "total": 0,
        "aero_invalid": 0,
        "geometry_invalid": 0,
        "bounds_incompatible": 0,
        "malformed": 0,
        "loaded": 0,
    }
    candidates: List[RetrievalCandidate] = []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            counts["total"] += 1
            if not _as_bool(row.get("aero_valid")):
                counts["aero_invalid"] += 1
                continue
            if not _as_bool(row.get("geometry_valid")):
                counts["geometry_invalid"] += 1
                continue
            if require_current_bounds and not _as_bool(
                row.get("within_current_param_bounds")
            ):
                counts["bounds_incompatible"] += 1
                continue
            try:
                candidates.append(
                    RetrievalCandidate.from_row(row, expected_params=expected_params)
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                counts["malformed"] += 1
    counts["loaded"] = len(candidates)
    if not candidates:
        raise ValueError(f"no usable retrieval candidates in {source}")
    return candidates, counts


def _candidate_components(
    candidate: RetrievalCandidate,
    requirement: Mapping[str, object],
    *,
    baseline_area: float,
) -> Dict[str, float | bool]:
    task = str(requirement["task"])
    profile = get_task_profile(task)
    target_cl = float(requirement["target_cl"])
    area_min = float(requirement["area_min_ratio"]) * float(baseline_area)
    area_max = float(requirement["area_max_ratio"]) * float(baseline_area)
    interval = max(area_max - area_min, 1e-12)
    area_position_raw = (candidate.area - area_min) / interval
    area_feasible = bool(-1e-12 <= area_position_raw <= 1.0 + 1e-12)
    area_position = float(np.clip(area_position_raw, 0.0, 1.0))
    area_violation = float(
        max(0.0, -area_position_raw, area_position_raw - 1.0)
    )
    cl_error = float(abs(candidate.cl - target_cl) / max(abs(target_cl), 1e-12))
    max_cl_error = float(profile.maximum_cl_error_rel)
    if not 0.0 < max_cl_error <= 1.0:
        raise ValueError("maximum_cl_error_rel must lie in (0, 1]")
    cl_violation = float(max(0.0, cl_error - max_cl_error) / max_cl_error)
    cl_quality = float(np.exp(-((cl_error / max_cl_error) ** 2)))

    minimum_thickness = requirement.get(
        "minimum_thickness_ratio", profile.minimum_thickness_ratio
    )
    thickness = float(candidate.nominal_thickness_ratio)
    if minimum_thickness is None:
        thickness_feasible = True
        thickness_violation = 0.0
    elif not np.isfinite(thickness):
        thickness_feasible = False
        thickness_violation = 1.0
    else:
        minimum_thickness = float(minimum_thickness)
        thickness_feasible = bool(thickness + 1e-12 >= minimum_thickness)
        thickness_violation = float(
            max(0.0, minimum_thickness - thickness)
            / max(minimum_thickness, 1e-12)
        )
    thickness_quality = (
        0.0
        if not np.isfinite(thickness)
        else float(np.clip((thickness - 0.08) / (0.24 - 0.08), 0.0, 1.0))
    )
    task_feasible = bool(
        area_feasible and cl_violation <= 1e-12 and thickness_feasible
    )
    normalized_violation = float(
        area_violation + cl_violation + thickness_violation
    )
    weights = profile.retrieval_weights()
    utility = float(
        weights["cl_alignment"] * cl_quality
        + weights["ld_quality"] * float(np.clip(candidate.ld_quality, 0.0, 1.0))
        + weights["area_upper"] * (area_position if area_feasible else 0.0)
        + weights["thickness"] * thickness_quality
    )
    return {
        "task_feasible": task_feasible,
        "area_feasible": area_feasible,
        "thickness_feasible": thickness_feasible,
        "cl_error_abs": cl_error,
        "area_position": area_position,
        "area_violation": area_violation,
        "cl_violation": cl_violation,
        "thickness_violation": thickness_violation,
        "normalized_violation": normalized_violation,
        "cl_quality": cl_quality,
        "area_quality": area_position if area_feasible else 0.0,
        "thickness_quality": thickness_quality,
        "task_utility": utility,
    }


def score_candidate(
    candidate: RetrievalCandidate,
    requirement: Mapping[str, object],
    *,
    baseline_area: float,
    mode: str,
) -> RetrievalScore:
    canonical_mode = str(mode).strip().lower().replace("_", "-")
    if canonical_mode not in {
        "fixed",
        "generic",
        "task-aware",
    }:
        raise ValueError("mode must be fixed, generic, or task-aware")
    values = _candidate_components(
        candidate,
        requirement,
        baseline_area=baseline_area,
    )
    cl_error = float(values["cl_error_abs"])
    area_feasible = bool(values["area_feasible"])
    thickness_feasible = bool(values["thickness_feasible"])
    task_feasible = bool(values["task_feasible"])
    if canonical_mode == "task-aware":
        maximum_cl_error_rel = float(
            get_task_profile(str(requirement["task"])).maximum_cl_error_rel
        )
        if task_feasible:
            tier = 3
        elif area_feasible and thickness_feasible and cl_error <= min(
            2.0 * maximum_cl_error_rel,
            0.20,
        ):
            tier = 2
        elif area_feasible and thickness_feasible:
            tier = 1
        else:
            tier = 0
    else:
        if area_feasible and cl_error <= 0.05:
            tier = 3
        elif area_feasible and cl_error <= 0.10:
            tier = 2
        elif area_feasible:
            tier = 1
        else:
            tier = 0
    return RetrievalScore(
        candidate=candidate,
        mode=canonical_mode,
        task=str(requirement["task"]),
        selection_tier=int(tier),
        **values,
    )


def rank_candidates(
    candidates: Iterable[RetrievalCandidate],
    requirement: Mapping[str, object],
    *,
    baseline_area: float,
    mode: str,
) -> List[RetrievalScore]:
    canonical_mode = str(mode).strip().lower().replace("_", "-")
    scored = [
        score_candidate(
            candidate,
            requirement,
            baseline_area=baseline_area,
            mode=canonical_mode,
        )
        for candidate in candidates
    ]
    if canonical_mode == "task-aware":
        scored.sort(
            key=lambda item: (
                not item.task_feasible,
                float(item.normalized_violation),
                -float(item.task_utility),
                float(item.cl_error_abs),
                -float(item.candidate.ld_quality),
                str(item.candidate.naca),
            )
        )
    elif canonical_mode in {"generic", "fixed"}:
        scored.sort(
            key=lambda item: (
                -int(item.selection_tier),
                -float(item.area_position if item.area_feasible else 0.0),
                float(item.cl_error_abs),
                -float(item.candidate.ld_quality),
                str(item.candidate.naca),
            )
        )
    else:
        raise ValueError("mode must be fixed, generic, or task-aware")
    return scored


def score_candidate_q_aligned(
    candidate: RetrievalCandidate,
    requirement: Mapping[str, object],
    *,
    baseline_area: float,
    score_config: RequirementScoreConfig | None = None,
) -> RetrievalScore:
    """Score one cached candidate with the exact V5 refinement score."""

    target_cl = float(requirement["target_cl"])
    area_min = float(requirement["area_min_ratio"]) * float(baseline_area)
    area_max = float(requirement["area_max_ratio"]) * float(baseline_area)
    values = requirement_score_components(
        cl=float(candidate.cl),
        ld_quality=float(candidate.ld_quality),
        area=float(candidate.area),
        maximum_thickness_ratio=float(candidate.maximum_thickness_ratio),
        target_cl=target_cl,
        maximum_cl_error_rel=float(requirement["maximum_cl_error_rel"]),
        ld_weight=float(requirement["ld_weight"]),
        area_weight=float(requirement["area_weight"]),
        area_min=area_min,
        area_max=area_max,
        minimum_thickness_ratio=(
            None
            if requirement.get("minimum_thickness_ratio") in (None, 0, 0.0)
            else float(requirement["minimum_thickness_ratio"])
        ),
        maximum_allowed_thickness_ratio=(
            None
            if requirement.get("maximum_thickness_ratio") in (None, 0, 0.0)
            else float(requirement["maximum_thickness_ratio"])
        ),
        aero_valid=True,
        config=score_config,
    )
    return RetrievalScore(
        candidate=candidate,
        mode="q-aligned",
        task=str(requirement["task"]),
        selection_tier=int(values["selection_tier"]),
        task_feasible=bool(values["task_feasible"]),
        area_feasible=bool(values["area_feasible"]),
        thickness_feasible=bool(values["thickness_feasible"]),
        cl_error_abs=float(values["cl_error_abs"]),
        area_position=float(values["area_position"]),
        area_violation=float(values["area_distance_outside"]),
        cl_violation=float(values["cl_violation_normalized"]),
        thickness_violation=float(values["thickness_violation_normalized"]),
        normalized_violation=float(values["normalized_violation"]),
        cl_quality=float(values["cl_quality"]),
        area_quality=float(values["area_quality"]),
        thickness_quality=float(values["thickness_quality"]),
        task_utility=float(values["design_score"]),
        design_score=float(values["design_score"]),
        score_definition="shared V5 design score Q",
    )


def rank_candidates_q_aligned(
    candidates: Iterable[RetrievalCandidate],
    requirement: Mapping[str, object],
    *,
    baseline_area: float,
    score_config: RequirementScoreConfig | None = None,
) -> List[RetrievalScore]:
    """Rank candidates by feasibility tier, violation and the shared V5 Q."""

    scored = [
        score_candidate_q_aligned(
            candidate,
            requirement,
            baseline_area=baseline_area,
            score_config=score_config,
        )
        for candidate in candidates
    ]
    scored.sort(
        key=lambda item: requirement_score_sort_key(
            {
                "selection_tier": item.selection_tier,
                "normalized_violation": item.normalized_violation,
                "design_score": item.design_score,
            },
            stable_id=item.candidate.naca,
        )
    )
    return scored


def find_naca2412(candidates: Sequence[RetrievalCandidate]) -> RetrievalCandidate:
    normalized = {"2412", "naca2412", "naca 2412"}
    for candidate in candidates:
        if candidate.naca.strip().lower().replace("-", "") in normalized:
            return candidate
    raise ValueError("NACA2412 is not present in the loaded candidate set")


class TaskAwareRetrievalDatabase:
    """Environment-facing task-aware database with the legacy sample interface."""

    def __init__(
        self,
        path: str | Path,
        *,
        expected_params: int = 14,
        require_current_bounds: bool = True,
        param_low: Optional[Sequence[float]] = None,
        param_high: Optional[Sequence[float]] = None,
        bounds_tolerance: float = 1e-6,
        ld_log_q05: float = DEFAULT_LD_LOG_Q05,
        ld_log_q95: float = DEFAULT_LD_LOG_Q95,
        score_config: RequirementScoreConfig | Mapping[str, object] | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.ld_log_q05, self.ld_log_q95 = validate_ld_log_anchors(
            ld_log_q05, ld_log_q95
        )
        if score_config is None:
            self.score_config = RequirementScoreConfig()
        elif isinstance(score_config, RequirementScoreConfig):
            self.score_config = score_config
        else:
            allowed = RequirementScoreConfig.__dataclass_fields__
            self.score_config = RequirementScoreConfig(
                **{
                    key: float(value)
                    for key, value in score_config.items()
                    if key in allowed
                }
            )
        self.score_config.validate()
        loaded, counts = load_candidates(
            self.path,
            require_current_bounds=require_current_bounds,
            expected_params=expected_params,
        )
        low = None if param_low is None else np.asarray(param_low, dtype=float)
        high = None if param_high is None else np.asarray(param_high, dtype=float)
        if (low is None) != (high is None):
            raise ValueError("param_low and param_high must be provided together")
        rejected_environment = 0
        if low is not None and high is not None:
            if low.size != expected_params or high.size != expected_params:
                raise ValueError("environment bounds do not match CST dimension")
            tolerance = max(float(bounds_tolerance), 0.0)
            compatible = []
            for candidate in loaded:
                params = np.asarray(candidate.params, dtype=float)
                if np.all(params >= low - tolerance) and np.all(
                    params <= high + tolerance
                ):
                    compatible.append(candidate)
                else:
                    rejected_environment += 1
            loaded = compatible
        if not loaded:
            raise ValueError("task-aware database has no environment-compatible candidates")
        # Do not reuse the database's historical ld_quality column.  The
        # runtime reward scale is an experiment-level choice, so retrieval must
        # recompute its L/D term under the same frozen anchors as the policy.
        self.candidates = [
            replace(
                candidate,
                ld_quality=normalized_ld_quality(
                    candidate.ld,
                    ld_log_q05=self.ld_log_q05,
                    ld_log_q95=self.ld_log_q95,
                ),
            )
            for candidate in loaded
        ]
        self.require_current_bounds = bool(require_current_bounds)
        self.load_counts = dict(counts)
        self.load_counts["environment_bounds_incompatible"] = int(
            rejected_environment
        )
        self.load_counts["loaded"] = len(self.candidates)
        digest = hashlib.sha256()
        with self.path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        self.sha256 = digest.hexdigest()

    def rank(
        self,
        *,
        task_profile: str,
        target_cl: float,
        area_min: float,
        area_max: float,
        baseline_area: float,
        ranking_mode: str = "task-aware",
        ld_weight: float | None = None,
        area_weight: float | None = None,
        maximum_cl_error_rel: float | None = None,
        minimum_thickness_ratio: float | None = None,
        maximum_thickness_ratio: float | None = None,
        allowed_families: Sequence[str] | None = None,
    ) -> List[RetrievalScore]:
        if baseline_area <= 0.0:
            raise ValueError("baseline_area must be positive")
        canonical_mode = str(ranking_mode).strip().lower().replace("_", "-")
        profile = (
            get_v5_task_profile(task_profile)
            if canonical_mode == "q-aligned"
            else get_task_profile(task_profile)
        )
        requirement = {
            "task": profile.name,
            "target_cl": float(target_cl),
            "area_min_ratio": float(area_min) / float(baseline_area),
            "area_max_ratio": float(area_max) / float(baseline_area),
            "minimum_thickness_ratio": (
                profile.minimum_thickness_ratio
                if minimum_thickness_ratio is None
                else float(minimum_thickness_ratio)
            ),
        }
        if canonical_mode == "q-aligned":
            if ld_weight is None or area_weight is None or maximum_cl_error_rel is None:
                raise ValueError(
                    "q-aligned retrieval requires objective weights and maximum_cl_error_rel"
                )
            requirement.update(
                {
                    "ld_weight": float(ld_weight),
                    "area_weight": float(area_weight),
                    "maximum_cl_error_rel": float(maximum_cl_error_rel),
                    "maximum_thickness_ratio": maximum_thickness_ratio,
                }
            )
            selected_candidates = self.candidates
            if allowed_families:
                accepted = {str(value).strip().lower() for value in allowed_families}
                selected_candidates = [
                    candidate
                    for candidate in self.candidates
                    if candidate.family in accepted
                ]
                if not selected_candidates:
                    raise RuntimeError("No candidates remain after family routing")
            return rank_candidates_q_aligned(
                selected_candidates,
                requirement,
                baseline_area=float(baseline_area),
                score_config=self.score_config,
            )
        return rank_candidates(
            self.candidates,
            requirement,
            baseline_area=float(baseline_area),
            mode="task-aware",
        )

    def sample(
        self,
        *,
        rng: np.random.Generator,
        top_k: int,
        min_tier: int = 3,
        sampling_mode: str = "uniform",
        excluded_naca: Optional[Sequence[str]] = None,
        **rank_kwargs,
    ) -> TaskAwareWarmStartSelection:
        if int(top_k) <= 0:
            raise ValueError("top_k must be positive")
        if int(min_tier) not in (1, 2, 3):
            raise ValueError("min_tier must be one of 1, 2, or 3")
        mode = str(sampling_mode).strip().lower().replace("_", "-")
        if mode not in {"uniform", "ranked"}:
            raise ValueError("sampling_mode must be 'uniform' or 'ranked'")
        ranking = self.rank(**rank_kwargs)
        eligible = [
            item for item in ranking if int(item.selection_tier) >= int(min_tier)
        ]
        if not eligible:
            raise RuntimeError(
                "No compatible task-aware NACA4 warm start satisfies "
                f"selection_tier >= {int(min_tier)} for task="
                f"{rank_kwargs.get('task_profile')!r}"
            )
        pool_size = min(int(top_k), len(eligible))
        top_pool = eligible[:pool_size]
        excluded = {str(value) for value in (excluded_naca or [])}
        available = [
            (rank, item)
            for rank, item in enumerate(top_pool, start=1)
            if item.candidate.naca not in excluded
        ]
        if not available:
            raise RuntimeError(
                "No untried task-aware NACA4 candidate remains in the Top-K pool"
            )
        index = 0 if mode == "ranked" else int(rng.integers(0, len(available)))
        selected_rank, selected = available[index]
        return TaskAwareWarmStartSelection(
            ranked=selected,
            rank=int(selected_rank),
            eligible_count=len(eligible),
            sampled_pool_size=pool_size,
            ranking_mode=str(rank_kwargs.get("ranking_mode", "task-aware")),
        )

    def sample_random_feasible(
        self,
        *,
        rng: np.random.Generator,
        min_tier: int = 3,
        excluded_naca: Optional[Sequence[str]] = None,
        **rank_kwargs,
    ) -> TaskAwareWarmStartSelection:
        """Uniformly sample from every feasible candidate for the requirement.

        Task profiles are used only to determine feasibility (selection tier).
        The task utility and its induced ordering do not affect selection
        probability.  Repeated calls with ``excluded_naca`` therefore implement
        uniform sampling without replacement during reset-time retries.
        """

        if int(min_tier) not in (1, 2, 3):
            raise ValueError("min_tier must be one of 1, 2, or 3")
        ranking = self.rank(**rank_kwargs)
        eligible = [
            item for item in ranking if int(item.selection_tier) >= int(min_tier)
        ]
        if not eligible:
            raise RuntimeError(
                "No compatible random-feasible NACA4 warm start satisfies "
                f"selection_tier >= {int(min_tier)} for task="
                f"{rank_kwargs.get('task_profile')!r}"
            )
        excluded = {str(value) for value in (excluded_naca or [])}
        available = [
            (rank, item)
            for rank, item in enumerate(eligible, start=1)
            if item.candidate.naca not in excluded
        ]
        if not available:
            raise RuntimeError(
                "No untried random-feasible NACA4 candidate remains in the "
                "complete eligible pool"
            )
        index = int(rng.integers(0, len(available)))
        selected_rank, selected = available[index]
        return TaskAwareWarmStartSelection(
            ranked=selected,
            rank=int(selected_rank),
            eligible_count=len(eligible),
            sampled_pool_size=len(eligible),
            ranking_mode="random-feasible",
            candidate_pool_scope="all-eligible",
            task_utility_used_for_selection=False,
        )

    def summary(self) -> Dict[str, object]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "compatible_candidates": len(self.candidates),
            "require_current_bounds": self.require_current_bounds,
            "load_counts": dict(self.load_counts),
            "ranking_mode": "task-aware",
            "ld_normalization": {
                "ld_log_q05": float(self.ld_log_q05),
                "ld_log_q95": float(self.ld_log_q95),
                "ld_quality_definition": "clip((log1p(L/D)-q05)/(q95-q05), 0, 1)",
            },
            "q_aligned_score_config": self.score_config.as_dict(),
        }
