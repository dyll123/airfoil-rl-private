"""Frozen continuous-condition blind benchmark for the v7 policy.

This module is deliberately separate from ``continuous_benchmark.py``.  The
older module describes the legacy 18-condition/v2 protocol, whereas v7 was
trained on a 135-condition grid with a compact three-component condition
encoding: target-Cl scale, L/D preference, and target-area centre.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

import numpy as np

from src.optimization.continuous_benchmark import sha256_file, write_json_atomic


SCHEMA_VERSION = "v7-continuous-blind-benchmark-v1"

REGIME_INTERPOLATION = "interpolation"
REGIME_SINGLE = "single_variable_extrapolation"
REGIME_JOINT = "joint_extrapolation"
REGIMES = (REGIME_INTERPOLATION, REGIME_SINGLE, REGIME_JOINT)

ROW_KIND_COVERAGE = "continuous_coverage"
ROW_KIND_PREFERENCE = "paired_preference"
ROW_KINDS = (ROW_KIND_COVERAGE, ROW_KIND_PREFERENCE)

VARIABLES = ("cl_scale", "ld_weight", "area_target_ratio")
AREA_HALF_WIDTH_RATIO = 0.01

TRAINING_SUPPORT: Dict[str, Any] = {
    "cl_scale": {
        "levels": [0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04],
        "min": 0.96,
        "max": 1.04,
    },
    "ld_weight": {"levels": [0.10, 0.30, 0.50, 0.70, 0.90], "min": 0.10, "max": 0.90},
    "area_target_ratio": {"levels": [1.01, 1.02, 1.03], "min": 1.01, "max": 1.03},
}

# Near-domain extrapolation only.  In the environment's normalized condition
# coordinates these ranges extend to roughly +/-1.5, avoiding a severe shift.
EXTRAPOLATION_SUPPORT: Dict[str, Dict[str, Sequence[float]]] = {
    "cl_scale": {"low": (0.940, 0.955), "high": (1.045, 1.060)},
    "ld_weight": {"low": (0.020, 0.090), "high": (0.910, 0.980)},
    "area_target_ratio": {"low": (1.005, 1.009), "high": (1.031, 1.035)},
}

# One unseen continuous preference is sampled from each stratum for every
# paired group.  Training anchors have probability zero and are rejected if a
# floating-point coincidence occurs.
PREFERENCE_WEIGHT_STRATA: Sequence[Sequence[float]] = (
    (0.12, 0.24),
    (0.26, 0.42),
    (0.44, 0.56),
    (0.58, 0.74),
    (0.76, 0.88),
)

CONDITION_FIELDS = (
    "condition_id",
    "source_condition_id",
    "group_id",
    "row_kind",
    "split",
    "regime",
    "extrapolated_variables",
    "weight_rank",
    "cl_scale",
    "target_cl",
    "ld_weight",
    "area_weight",
    "area_target_ratio",
    "area_half_width_ratio",
    "area_min_ratio",
    "area_max_ratio",
    "sampling_method",
    "sampling_seed",
    "baseline_subset_rank",
)

NUMERIC_FIELDS = {
    "weight_rank",
    "cl_scale",
    "target_cl",
    "ld_weight",
    "area_weight",
    "area_target_ratio",
    "area_half_width_ratio",
    "area_min_ratio",
    "area_max_ratio",
    "sampling_seed",
    "baseline_subset_rank",
}


def _sobol_points(count: int, *, dimension: int, seed: int) -> np.ndarray:
    if count <= 0:
        return np.empty((0, dimension), dtype=float)
    try:
        from scipy.stats import qmc
    except ModuleNotFoundError as exc:  # pragma: no cover - user environment check
        raise RuntimeError("scipy is required to generate the frozen Sobol benchmark") from exc
    sampler = qmc.Sobol(d=dimension, scramble=True, seed=int(seed))
    power = max(1, int(math.ceil(math.log2(count))))
    return np.asarray(sampler.random_base2(power)[:count], dtype=float)


def _linear(unit: float, bounds: Sequence[float]) -> float:
    lower, upper = float(bounds[0]), float(bounds[1])
    return lower + float(unit) * (upper - lower)


def _inside(variable: str, unit: float) -> float:
    support = TRAINING_SUPPORT[variable]
    return _linear(unit, (support["min"], support["max"]))


def _outside(variable: str, unit: float, side: str) -> float:
    return _linear(unit, EXTRAPOLATION_SUPPORT[variable][side])


def _condition_row(
    *,
    condition_id: str,
    group_id: str,
    row_kind: str,
    regime: str,
    extrapolated_variables: Iterable[str],
    cl_scale: float,
    ld_weight: float,
    area_target_ratio: float,
    baseline_cl: float,
    sampling_seed: int,
    sampling_method: str = "scrambled_sobol",
    weight_rank: int | str = "",
) -> Dict[str, Any]:
    area_min_ratio = float(area_target_ratio - AREA_HALF_WIDTH_RATIO)
    area_max_ratio = float(area_target_ratio + AREA_HALF_WIDTH_RATIO)
    return {
        "condition_id": condition_id,
        "source_condition_id": "",
        "group_id": group_id,
        "row_kind": row_kind,
        "split": "test",
        "regime": regime,
        "extrapolated_variables": "+".join(extrapolated_variables),
        "weight_rank": weight_rank,
        "cl_scale": float(cl_scale),
        "target_cl": float(baseline_cl * cl_scale),
        "ld_weight": float(ld_weight),
        "area_weight": float(1.0 - ld_weight),
        "area_target_ratio": float(area_target_ratio),
        "area_half_width_ratio": float(AREA_HALF_WIDTH_RATIO),
        "area_min_ratio": area_min_ratio,
        "area_max_ratio": area_max_ratio,
        "sampling_method": str(sampling_method),
        "sampling_seed": int(sampling_seed),
        "baseline_subset_rank": "",
    }


def generate_coverage_rows(
    *,
    baseline_cl: float,
    sampling_seed: int,
    point_generator: Callable[..., np.ndarray] | None = None,
    sampling_method: str = "scrambled_sobol",
) -> List[Dict[str, Any]]:
    """Generate 45 independent continuous coverage conditions."""

    counts = {
        REGIME_INTERPOLATION: 21,
        REGIME_SINGLE: 12,
        REGIME_JOINT: 12,
    }
    rows: List[Dict[str, Any]] = []
    variable_pairs = (
        ("cl_scale", "ld_weight"),
        ("cl_scale", "area_target_ratio"),
        ("ld_weight", "area_target_ratio"),
    )
    side_pairs = (("low", "low"), ("high", "low"), ("low", "high"), ("high", "high"))
    prefixes = {
        REGIME_INTERPOLATION: "interp",
        REGIME_SINGLE: "single",
        REGIME_JOINT: "joint",
    }

    generate_points = point_generator or _sobol_points
    for regime_index, regime in enumerate(REGIMES):
        points = generate_points(
            counts[regime], dimension=len(VARIABLES), seed=int(sampling_seed + 101 + regime_index)
        )
        for index, point in enumerate(points):
            values = {variable: _inside(variable, point[offset]) for offset, variable in enumerate(VARIABLES)}
            extrapolated: List[str] = []
            if regime == REGIME_SINGLE:
                variable = VARIABLES[index % len(VARIABLES)]
                side = "low" if (index // len(VARIABLES)) % 2 == 0 else "high"
                values[variable] = _outside(variable, point[VARIABLES.index(variable)], side)
                extrapolated = [variable]
            elif regime == REGIME_JOINT:
                pair = variable_pairs[index % len(variable_pairs)]
                sides = side_pairs[(index // len(variable_pairs)) % len(side_pairs)]
                for offset, variable in enumerate(pair):
                    values[variable] = _outside(
                        variable, point[VARIABLES.index(variable)], sides[offset]
                    )
                extrapolated = list(pair)

            condition_id = f"test_cov_{prefixes[regime]}_{index + 1:03d}"
            rows.append(
                _condition_row(
                    condition_id=condition_id,
                    group_id=condition_id,
                    row_kind=ROW_KIND_COVERAGE,
                    regime=regime,
                    extrapolated_variables=extrapolated,
                    cl_scale=values["cl_scale"],
                    ld_weight=values["ld_weight"],
                    area_target_ratio=values["area_target_ratio"],
                    baseline_cl=baseline_cl,
                    sampling_seed=sampling_seed,
                    sampling_method=sampling_method,
                )
            )
    return rows


def generate_preference_rows(
    *,
    baseline_cl: float,
    sampling_seed: int,
    point_generator: Callable[..., np.ndarray] | None = None,
    sampling_method: str = "scrambled_sobol",
) -> List[Dict[str, Any]]:
    """Generate nine paired requirements with five unseen continuous weights each."""

    generate_points = point_generator or _sobol_points
    points = generate_points(9, dimension=7, seed=int(sampling_seed + 501))
    rows: List[Dict[str, Any]] = []
    regime_specs = (
        (REGIME_INTERPOLATION, ()),
        (REGIME_INTERPOLATION, ()),
        (REGIME_INTERPOLATION, ()),
        (REGIME_SINGLE, (("cl_scale", "low"),)),
        (REGIME_SINGLE, (("cl_scale", "high"),)),
        (REGIME_SINGLE, (("area_target_ratio", "high"),)),
        (REGIME_JOINT, (("cl_scale", "low"), ("area_target_ratio", "low"))),
        (REGIME_JOINT, (("cl_scale", "high"), ("area_target_ratio", "low"))),
        (REGIME_JOINT, (("cl_scale", "low"), ("area_target_ratio", "high"))),
    )
    regime_counts = {regime: 0 for regime in REGIMES}
    prefix = {
        REGIME_INTERPOLATION: "interp",
        REGIME_SINGLE: "single",
        REGIME_JOINT: "joint",
    }
    training_weight_levels = TRAINING_SUPPORT["ld_weight"]["levels"]

    for point, (regime, extrapolation_spec) in zip(points, regime_specs):
        regime_counts[regime] += 1
        group_id = f"pref_{prefix[regime]}_{regime_counts[regime]:02d}"
        cl_scale = _inside("cl_scale", point[0])
        area_target_ratio = _inside("area_target_ratio", point[1])
        extrapolated: List[str] = []
        for variable, side in extrapolation_spec:
            if variable == "cl_scale":
                cl_scale = _outside(variable, point[0], side)
            else:
                area_target_ratio = _outside(variable, point[1], side)
            extrapolated.append(variable)

        for rank, bounds in enumerate(PREFERENCE_WEIGHT_STRATA, start=1):
            ld_weight = _linear(point[rank + 1], bounds)
            if any(math.isclose(ld_weight, anchor, abs_tol=1e-10) for anchor in training_weight_levels):
                raise RuntimeError("Continuous preference weight coincided with a training anchor")
            rows.append(
                _condition_row(
                    condition_id=f"test_{group_id}_w{rank}",
                    group_id=group_id,
                    row_kind=ROW_KIND_PREFERENCE,
                    regime=regime,
                    extrapolated_variables=extrapolated,
                    cl_scale=cl_scale,
                    ld_weight=ld_weight,
                    area_target_ratio=area_target_ratio,
                    baseline_cl=baseline_cl,
                    sampling_seed=sampling_seed,
                    sampling_method=sampling_method,
                    weight_rank=rank,
                )
            )
    return rows


def generate_test_rows(
    *,
    baseline_cl: float,
    sampling_seed: int,
    point_generator: Callable[..., np.ndarray] | None = None,
    sampling_method: str = "scrambled_sobol",
) -> List[Dict[str, Any]]:
    rows = generate_coverage_rows(
        baseline_cl=baseline_cl,
        sampling_seed=sampling_seed,
        point_generator=point_generator,
        sampling_method=sampling_method,
    )
    rows.extend(
        generate_preference_rows(
            baseline_cl=baseline_cl,
            sampling_seed=sampling_seed,
            point_generator=point_generator,
            sampling_method=sampling_method,
        )
    )
    validate_condition_rows(rows, expected_split="test")
    return rows


def _normalized_vector(row: Mapping[str, Any]) -> np.ndarray:
    global_bounds = {
        "cl_scale": (0.940, 1.060),
        "ld_weight": (0.020, 0.980),
        "area_target_ratio": (1.005, 1.035),
    }
    return np.asarray(
        [
            (float(row[variable]) - bounds[0]) / (bounds[1] - bounds[0])
            for variable, bounds in global_bounds.items()
        ],
        dtype=float,
    )


def nearest_training_grid_distance(row: Mapping[str, Any]) -> float:
    """Return dimensionless distance to the nearest 135-grid condition."""

    spans = {
        variable: float(TRAINING_SUPPORT[variable]["max"] - TRAINING_SUPPORT[variable]["min"])
        for variable in VARIABLES
    }
    distances = []
    for cl_scale in TRAINING_SUPPORT["cl_scale"]["levels"]:
        for ld_weight in TRAINING_SUPPORT["ld_weight"]["levels"]:
            for area_target in TRAINING_SUPPORT["area_target_ratio"]["levels"]:
                grid = {
                    "cl_scale": float(cl_scale),
                    "ld_weight": float(ld_weight),
                    "area_target_ratio": float(area_target),
                }
                distances.append(
                    math.sqrt(
                        sum(
                            ((float(row[variable]) - grid[variable]) / spans[variable]) ** 2
                            for variable in VARIABLES
                        )
                    )
                )
    return min(distances)


def maximin_subset(rows: Sequence[Mapping[str, Any]], count: int) -> List[Dict[str, Any]]:
    if count <= 0:
        return []
    if count > len(rows):
        raise ValueError(f"Cannot select {count} rows from {len(rows)} candidates")
    ordered = sorted((dict(row) for row in rows), key=lambda row: str(row["condition_id"]))
    matrix = np.vstack([_normalized_vector(row) for row in ordered])
    centroid = np.mean(matrix, axis=0)
    first = min(
        range(len(ordered)),
        key=lambda index: (float(np.linalg.norm(matrix[index] - centroid)), ordered[index]["condition_id"]),
    )
    selected = [first]
    remaining = set(range(len(ordered))) - {first}
    while len(selected) < count:
        next_index = max(
            remaining,
            key=lambda index: (
                min(float(np.linalg.norm(matrix[index] - matrix[chosen])) for chosen in selected),
                str(ordered[index]["condition_id"]),
            ),
        )
        selected.append(next_index)
        remaining.remove(next_index)

    output: List[Dict[str, Any]] = []
    for rank, index in enumerate(selected, start=1):
        row = dict(ordered[index])
        row["source_condition_id"] = row["condition_id"]
        row["condition_id"] = f"baseline_{row['regime']}_{rank:02d}"
        row["split"] = "baseline_subset"
        row["baseline_subset_rank"] = rank
        output.append(row)
    return output


def build_baseline_subset(test_rows: Sequence[Mapping[str, Any]], per_regime: int = 4) -> List[Dict[str, Any]]:
    subset: List[Dict[str, Any]] = []
    for regime in REGIMES:
        subset.extend(maximin_subset([row for row in test_rows if row["regime"] == regime], per_regime))
    validate_condition_rows(subset, expected_split="baseline_subset")
    return subset


def write_condition_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONDITION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CONDITION_FIELDS})
    temporary.replace(path)


def read_condition_csv(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        for source in csv.DictReader(handle):
            row: Dict[str, Any] = dict(source)
            for field in NUMERIC_FIELDS:
                raw = row.get(field, "")
                if raw not in (None, ""):
                    row[field] = float(raw)
            rows.append(row)
    return rows


def _outside_training(variable: str, value: float) -> bool:
    support = TRAINING_SUPPORT[variable]
    return value < float(support["min"]) - 1e-12 or value > float(support["max"]) + 1e-12


def validate_condition_rows(
    rows: Sequence[Mapping[str, Any]], *, expected_split: str | None = None
) -> None:
    identifiers: set[str] = set()
    preference_groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        identifier = str(row.get("condition_id", ""))
        if not identifier or identifier in identifiers:
            raise ValueError(f"Missing or duplicate condition_id: {identifier!r}")
        identifiers.add(identifier)
        if expected_split is not None and row.get("split") != expected_split:
            raise ValueError(f"Condition {identifier} has the wrong split")
        if row.get("regime") not in REGIMES or row.get("row_kind") not in ROW_KINDS:
            raise ValueError(f"Unknown regime or row kind for {identifier}")

        ld_weight = float(row["ld_weight"])
        area_weight = float(row["area_weight"])
        if not math.isclose(ld_weight + area_weight, 1.0, abs_tol=1e-10):
            raise ValueError(f"Weights do not sum to one for {identifier}")
        centre = float(row["area_target_ratio"])
        if not math.isclose(float(row["area_min_ratio"]), centre - AREA_HALF_WIDTH_RATIO, abs_tol=1e-10):
            raise ValueError(f"Area lower bound is inconsistent for {identifier}")
        if not math.isclose(float(row["area_max_ratio"]), centre + AREA_HALF_WIDTH_RATIO, abs_tol=1e-10):
            raise ValueError(f"Area upper bound is inconsistent for {identifier}")

        recorded = {item for item in str(row.get("extrapolated_variables", "")).split("+") if item}
        actual = {variable for variable in VARIABLES if _outside_training(variable, float(row[variable]))}
        if recorded != actual:
            raise ValueError(
                f"Extrapolation label mismatch for {identifier}: recorded={recorded}, actual={actual}"
            )
        expected_count = {
            REGIME_INTERPOLATION: 0,
            REGIME_SINGLE: 1,
            REGIME_JOINT: 2,
        }[str(row["regime"])]
        if len(actual) != expected_count:
            raise ValueError(f"Regime label mismatch for {identifier}")
        if row["row_kind"] == ROW_KIND_PREFERENCE and row.get("split") == "test":
            preference_groups.setdefault(str(row["group_id"]), []).append(row)
        if row.get("split") == "test" and nearest_training_grid_distance(row) <= 1e-10:
            raise ValueError(f"Blind condition duplicates a 135-grid training condition: {identifier}")

    for group_id, members in preference_groups.items():
        if len(members) != len(PREFERENCE_WEIGHT_STRATA):
            raise ValueError(f"Preference group {group_id} does not have five weights")
        ordered = sorted(members, key=lambda row: int(float(row["weight_rank"])))
        weights = [float(row["ld_weight"]) for row in ordered]
        if not all(right > left for left, right in zip(weights, weights[1:])):
            raise ValueError(f"Preference weights are not strictly increasing for {group_id}")
        for rank, (weight, bounds) in enumerate(zip(weights, PREFERENCE_WEIGHT_STRATA), start=1):
            if not float(bounds[0]) <= weight <= float(bounds[1]):
                raise ValueError(f"Preference weight rank {rank} is outside its stratum for {group_id}")


def condition_kwargs(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "target_cl": float(row["target_cl"]),
        "ld_ratio": float(row["ld_weight"]),
        "area": float(row["area_weight"]),
        "area_min_ratio": float(row["area_min_ratio"]),
        "area_max_ratio": float(row["area_max_ratio"]),
        "name": str(row["condition_id"]),
    }


def load_protocol(path: str | Path, *, verify_hashes: bool = True) -> Dict[str, Any]:
    import json

    protocol_path = Path(path)
    with protocol_path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported v7 benchmark schema: {protocol.get('schema_version')!r}")
    if verify_hashes:
        for filename, expected in protocol.get("file_sha256", {}).items():
            candidate = protocol_path.parent / filename
            actual = sha256_file(candidate)
            if actual != expected:
                raise RuntimeError(
                    f"Frozen benchmark file was modified: {candidate}\nexpected {expected}\nactual   {actual}"
                )
    return protocol


__all__ = [
    "AREA_HALF_WIDTH_RATIO",
    "EXTRAPOLATION_SUPPORT",
    "REGIMES",
    "ROW_KIND_COVERAGE",
    "ROW_KIND_PREFERENCE",
    "SCHEMA_VERSION",
    "TRAINING_SUPPORT",
    "build_baseline_subset",
    "condition_kwargs",
    "generate_test_rows",
    "load_protocol",
    "nearest_training_grid_distance",
    "read_condition_csv",
    "sha256_file",
    "validate_condition_rows",
    "write_condition_csv",
    "write_json_atomic",
]
