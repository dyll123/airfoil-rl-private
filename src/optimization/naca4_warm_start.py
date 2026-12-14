"""Condition-aware NACA4 warm-start database utilities.

The loader is intentionally independent of Gymnasium and the aerodynamic
solver so that database validation and ranking can be tested cheaply.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.optimization.ld_normalization import (
    DEFAULT_LD_LOG_Q05,
    DEFAULT_LD_LOG_Q95,
    normalized_ld_quality,
    validate_ld_log_anchors,
)

TRUE_STRINGS = {"1", "true", "t", "yes", "y"}


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in TRUE_STRINGS


def _parse_params(value: object, expected_size: int) -> np.ndarray:
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = value
    params = np.asarray(parsed, dtype=np.float32).reshape(-1)
    if params.size != int(expected_size):
        raise ValueError(
            f"expected {expected_size} CST parameters, received {params.size}"
        )
    if not np.all(np.isfinite(params)):
        raise ValueError("CST parameters contain non-finite values")
    return params


@dataclass(frozen=True)
class NACA4WarmStartCandidate:
    naca: str
    params: tuple[float, ...]
    area: float
    area_ratio_to_naca2412: float
    cl: float
    ld: float
    ld_quality: float

    def params_array(self) -> np.ndarray:
        return np.asarray(self.params, dtype=np.float32)


@dataclass(frozen=True)
class RankedWarmStart:
    candidate: NACA4WarmStartCandidate
    selection_tier: int
    q_area: float
    area_position: float
    area_feasible: bool
    cl_error_abs: float

    def as_metadata(self, rank: int) -> Dict[str, object]:
        return {
            "naca": self.candidate.naca,
            "rank": int(rank),
            "selection_tier": int(self.selection_tier),
            "q_area": float(self.q_area),
            "area_position": float(self.area_position),
            "area_feasible": bool(self.area_feasible),
            "cl_error_abs": float(self.cl_error_abs),
            "database_area": float(self.candidate.area),
            "area_ratio_to_naca2412": float(
                self.candidate.area_ratio_to_naca2412
            ),
            "database_cl": float(self.candidate.cl),
            "database_ld": float(self.candidate.ld),
            "database_ld_quality": float(self.candidate.ld_quality),
        }


@dataclass(frozen=True)
class WarmStartSelection:
    ranked: RankedWarmStart
    rank: int
    eligible_count: int
    sampled_pool_size: int

    @property
    def params(self) -> np.ndarray:
        return self.ranked.candidate.params_array()

    def as_metadata(self) -> Dict[str, object]:
        metadata = self.ranked.as_metadata(self.rank)
        metadata.update(
            {
                "eligible_count": int(self.eligible_count),
                "sampled_pool_size": int(self.sampled_pool_size),
            }
        )
        return metadata


class NACA4WarmStartDatabase:
    """Load, validate, rank, and sample compatible NACA4 CST starts."""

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
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"NACA4 warm-start database not found: {self.path}"
            )

        self.expected_params = int(expected_params)
        self.require_current_bounds = bool(require_current_bounds)
        self.ld_log_q05, self.ld_log_q95 = validate_ld_log_anchors(
            ld_log_q05, ld_log_q95
        )
        self.bounds_tolerance = float(max(bounds_tolerance, 0.0))
        self.param_low = (
            None
            if param_low is None
            else np.asarray(param_low, dtype=np.float32).reshape(-1)
        )
        self.param_high = (
            None
            if param_high is None
            else np.asarray(param_high, dtype=np.float32).reshape(-1)
        )
        if (self.param_low is None) != (self.param_high is None):
            raise ValueError("param_low and param_high must be provided together")
        if self.param_low is not None:
            if (
                self.param_low.size != self.expected_params
                or self.param_high is None
                or self.param_high.size != self.expected_params
            ):
                raise ValueError(
                    "parameter bounds do not match the expected CST dimension"
                )

        self.total_rows = 0
        self.rejection_counts: Dict[str, int] = {
            "aero_invalid": 0,
            "geometry_invalid": 0,
            "database_bounds_incompatible": 0,
            "environment_bounds_incompatible": 0,
            "malformed": 0,
        }
        self.candidates = [
            replace(
                candidate,
                ld_quality=normalized_ld_quality(
                    candidate.ld,
                    ld_log_q05=self.ld_log_q05,
                    ld_log_q95=self.ld_log_q95,
                ),
            )
            for candidate in self._load()
        ]
        if not self.candidates:
            raise ValueError(
                "NACA4 warm-start database contains no valid compatible candidates"
            )
        self.sha256 = self._sha256()
        self._ranking_cache: Dict[tuple, List[RankedWarmStart]] = {}

    def _sha256(self) -> str:
        digest = hashlib.sha256()
        with self.path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _within_environment_bounds(self, params: np.ndarray) -> bool:
        if self.param_low is None or self.param_high is None:
            return True
        tol = self.bounds_tolerance
        return bool(
            np.all(params >= self.param_low - tol)
            and np.all(params <= self.param_high + tol)
        )

    def _load(self) -> List[NACA4WarmStartCandidate]:
        candidates: List[NACA4WarmStartCandidate] = []
        with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                "naca",
                "params",
                "area",
                "area_ratio_to_naca2412",
                "cl",
                "ld",
                "aero_valid",
                "geometry_valid",
                "within_current_param_bounds",
            }
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    "NACA4 database is missing required columns: "
                    + ", ".join(sorted(missing))
                )

            for raw in reader:
                self.total_rows += 1
                if not _parse_bool(raw.get("aero_valid")):
                    self.rejection_counts["aero_invalid"] += 1
                    continue
                if not _parse_bool(raw.get("geometry_valid")):
                    self.rejection_counts["geometry_invalid"] += 1
                    continue
                if self.require_current_bounds and not _parse_bool(
                    raw.get("within_current_param_bounds")
                ):
                    self.rejection_counts["database_bounds_incompatible"] += 1
                    continue
                try:
                    params = _parse_params(
                        raw.get("params"), expected_size=self.expected_params
                    )
                    area = float(raw["area"])
                    area_ratio = float(raw["area_ratio_to_naca2412"])
                    cl = float(raw["cl"])
                    ld = float(raw["ld"])
                    ld_quality = float(raw.get("ld_quality", 0.0))
                    finite_values = (area, area_ratio, cl, ld, ld_quality)
                    if not all(np.isfinite(value) for value in finite_values):
                        raise ValueError("candidate metrics contain non-finite values")
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    self.rejection_counts["malformed"] += 1
                    continue
                if not self._within_environment_bounds(params):
                    self.rejection_counts["environment_bounds_incompatible"] += 1
                    continue
                candidates.append(
                    NACA4WarmStartCandidate(
                        naca=str(raw["naca"]).strip(),
                        params=tuple(float(value) for value in params),
                        area=float(area),
                        area_ratio_to_naca2412=float(area_ratio),
                        cl=float(cl),
                        ld=float(ld),
                        ld_quality=float(ld_quality),
                    )
                )
        return candidates

    @staticmethod
    def _selection_tier(
        area_feasible: bool,
        cl_error_abs: float,
        *,
        tight_cl_error: float,
        loose_cl_error: float,
    ) -> int:
        if area_feasible and cl_error_abs <= tight_cl_error:
            return 3
        if area_feasible and cl_error_abs <= loose_cl_error:
            return 2
        if area_feasible:
            return 1
        return 0

    def rank(
        self,
        *,
        target_cl: float,
        area_min: float,
        area_max: float,
        area_reward_low: float = 30.0,
        area_reward_high: float = 50.0,
        area_reward_outside_max: float = 25.0,
        area_reward_inside_gamma: float = 1.0,
        area_gate_min: float = 0.05,
        area_score_scale: float = 1.0,
        tight_cl_error: float = 0.05,
        loose_cl_error: float = 0.10,
    ) -> List[RankedWarmStart]:
        if not np.isfinite(target_cl) or abs(target_cl) <= 1e-12:
            raise ValueError("target_cl must be finite and non-zero")
        if not np.isfinite(area_min) or not np.isfinite(area_max):
            raise ValueError("area bounds must be finite")
        if area_max <= area_min:
            raise ValueError("area_max must be greater than area_min")
        if not 0.0 <= tight_cl_error <= loose_cl_error:
            raise ValueError(
                "CL thresholds must satisfy 0 <= tight_cl_error <= loose_cl_error"
            )

        cache_key = (
            round(float(target_cl), 10),
            round(float(area_min), 10),
            round(float(area_max), 10),
            round(float(area_reward_low), 8),
            round(float(area_reward_high), 8),
            round(float(area_reward_outside_max), 8),
            round(float(area_reward_inside_gamma), 8),
            round(float(area_gate_min), 8),
            round(float(area_score_scale), 8),
            round(float(tight_cl_error), 8),
            round(float(loose_cl_error), 8),
        )
        cached = self._ranking_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        interval = max(float(area_max - area_min), 1e-12)
        center = 0.5 * float(area_min + area_max)
        half_width = max(0.5 * interval, 1e-12)
        ranked: List[RankedWarmStart] = []
        for candidate in self.candidates:
            target_coordinate = (candidate.area - center) / half_width
            distance_outside = max(0.0, abs(target_coordinate) - 1.0)
            area_feasible = bool(abs(target_coordinate) <= 1.0 + 1e-12)
            area_position = float(
                np.clip((candidate.area - area_min) / interval, 0.0, 1.0)
            )
            if area_feasible:
                q_area = float(
                    area_reward_low
                    + (area_reward_high - area_reward_low)
                    * area_position ** max(float(area_reward_inside_gamma), 1e-12)
                )
            else:
                gate = float(
                    area_gate_min
                    + (1.0 - area_gate_min)
                    * np.exp(
                        -(
                            distance_outside
                            / max(float(area_score_scale), 1e-12)
                        )
                        ** 2
                    )
                )
                q_area = float(area_reward_outside_max * gate)
            cl_error_abs = float(
                abs((candidate.cl - target_cl) / max(abs(target_cl), 1e-12))
            )
            tier = self._selection_tier(
                area_feasible,
                cl_error_abs,
                tight_cl_error=float(tight_cl_error),
                loose_cl_error=float(loose_cl_error),
            )
            ranked.append(
                RankedWarmStart(
                    candidate=candidate,
                    selection_tier=int(tier),
                    q_area=float(q_area),
                    area_position=float(area_position),
                    area_feasible=bool(area_feasible),
                    cl_error_abs=float(cl_error_abs),
                )
            )

        ranked.sort(
            key=lambda item: (
                int(item.selection_tier),
                float(item.q_area),
                -float(item.cl_error_abs),
                float(item.candidate.ld_quality),
                str(item.candidate.naca),
            ),
            reverse=True,
        )
        self._ranking_cache[cache_key] = list(ranked)
        return ranked

    def sample(
        self,
        *,
        rng: np.random.Generator,
        top_k: int,
        min_tier: int = 3,
        sampling_mode: str = "uniform",
        excluded_naca: Optional[Sequence[str]] = None,
        **rank_kwargs,
    ) -> WarmStartSelection:
        if int(top_k) <= 0:
            raise ValueError("top_k must be positive")
        if int(min_tier) not in (1, 2, 3):
            raise ValueError("min_tier must be one of 1, 2, or 3")
        mode = str(sampling_mode).strip().lower().replace("_", "-")
        if mode not in {"uniform", "ranked"}:
            raise ValueError("sampling_mode must be 'uniform' or 'ranked'")
        ranked = self.rank(**rank_kwargs)
        eligible = [
            candidate
            for candidate in ranked
            if int(candidate.selection_tier) >= int(min_tier)
        ]
        if not eligible:
            raise RuntimeError(
                "No compatible NACA4 warm start satisfies "
                f"selection_tier >= {int(min_tier)} for target_cl="
                f"{float(rank_kwargs['target_cl']):.6g}, "
                f"area=[{float(rank_kwargs['area_min']):.6g}, "
                f"{float(rank_kwargs['area_max']):.6g}]"
            )
        pool_size = min(int(top_k), len(eligible))
        top_pool = eligible[:pool_size]
        excluded = {str(name) for name in (excluded_naca or [])}
        available = [
            (rank, candidate)
            for rank, candidate in enumerate(top_pool, start=1)
            if str(candidate.candidate.naca) not in excluded
        ]
        if not available:
            raise RuntimeError(
                "No untried NACA4 candidate remains in the requested Top-K pool"
            )
        available_index = (
            0 if mode == "ranked" else int(rng.integers(0, len(available)))
        )
        selected_rank, selected = available[available_index]
        return WarmStartSelection(
            ranked=selected,
            rank=int(selected_rank),
            eligible_count=int(len(eligible)),
            sampled_pool_size=int(pool_size),
        )

    def summary(self) -> Dict[str, object]:
        return {
            "path": str(self.path),
            "sha256": str(self.sha256),
            "total_rows": int(self.total_rows),
            "compatible_candidates": int(len(self.candidates)),
            "require_current_bounds": bool(self.require_current_bounds),
            "rejection_counts": dict(self.rejection_counts),
            "ld_normalization": {
                "ld_log_q05": float(self.ld_log_q05),
                "ld_log_q95": float(self.ld_log_q95),
                "ld_quality_definition": "clip((log1p(L/D)-q05)/(q95-q05), 0, 1)",
            },
        }
