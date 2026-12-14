"""Utilities for the frozen continuous-condition reviewer benchmark.

The benchmark deliberately lives outside the training loop.  It generates a
validation split, a blind test split, and a performance-independent baseline
subset.  CSV hashes stored in ``protocol.json`` make accidental or post-hoc
changes detectable before any model is evaluated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import numpy as np


SCHEMA_VERSION = "continuous-condition-benchmark-v1"
REGIME_INTERPOLATION = "interpolation"
REGIME_SINGLE = "single_variable_extrapolation"
REGIME_JOINT = "joint_extrapolation"
REGIMES = (REGIME_INTERPOLATION, REGIME_SINGLE, REGIME_JOINT)

VARIABLES = ("cl_scale", "ld_ratio", "area_center_ratio", "area_half_width_ratio")

TRAINING_SUPPORT: Dict[str, Any] = {
    "cl_scale": {"levels": [0.96, 1.00, 1.04], "min": 0.96, "max": 1.04},
    "ld_ratio": {"levels": [0.40, 0.60, 0.80], "min": 0.40, "max": 0.80},
    "area_center_ratio": {"levels": [1.005], "min": 1.005, "max": 1.005},
    "area_half_width_ratio": {"levels": [0.01, 0.03], "min": 0.01, "max": 0.03},
}

# Extrapolation ranges are close enough to the training box to remain useful
# engineering requirements, while being separated from it by a small gap.
EXTRAPOLATION_SUPPORT: Dict[str, Dict[str, Sequence[float]]] = {
    "cl_scale": {"low": (0.92, 0.955), "high": (1.045, 1.08)},
    "ld_ratio": {"low": (0.30, 0.395), "high": (0.805, 0.90)},
    "area_center_ratio": {"low": (0.995, 1.000), "high": (1.010, 1.015)},
    "area_half_width_ratio": {"low": (0.005, 0.009), "high": (0.031, 0.040)},
}

CONDITION_FIELDS = (
    "condition_id",
    "source_condition_id",
    "split",
    "regime",
    "extrapolated_variables",
    "cl_scale",
    "target_cl",
    "ld_ratio",
    "area",
    "area_center_ratio",
    "area_half_width_ratio",
    "area_min_ratio",
    "area_max_ratio",
    "sampling_method",
    "sampling_seed",
    "baseline_subset_rank",
)

NUMERIC_FIELDS = {
    "cl_scale",
    "target_cl",
    "ld_ratio",
    "area",
    "area_center_ratio",
    "area_half_width_ratio",
    "area_min_ratio",
    "area_max_ratio",
    "sampling_seed",
    "baseline_subset_rank",
}


def json_safe(value: Any) -> Any:
    """Recursively convert numpy values and non-finite floats for strict JSON."""

    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json_atomic(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_condition_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONDITION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CONDITION_FIELDS})
    os.replace(temporary, path)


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


def _in_domain_values(unit: Sequence[float]) -> Dict[str, float]:
    return {
        "cl_scale": _linear(unit[0], (0.96, 1.04)),
        "ld_ratio": _linear(unit[1], (0.40, 0.80)),
        "area_center_ratio": 1.005,
        "area_half_width_ratio": _linear(unit[3], (0.01, 0.03)),
    }


def _extrapolated_value(variable: str, unit: float, side: str) -> float:
    return _linear(unit, EXTRAPOLATION_SUPPORT[variable][side])


def _condition_row(
    *,
    condition_id: str,
    split: str,
    regime: str,
    values: Mapping[str, float],
    extrapolated_variables: Iterable[str],
    baseline_cl: float,
    sampling_seed: int,
) -> Dict[str, Any]:
    center = float(values["area_center_ratio"])
    half_width = float(values["area_half_width_ratio"])
    ld_ratio = float(values["ld_ratio"])
    return {
        "condition_id": condition_id,
        "source_condition_id": "",
        "split": split,
        "regime": regime,
        "extrapolated_variables": "+".join(extrapolated_variables),
        "cl_scale": float(values["cl_scale"]),
        "target_cl": float(baseline_cl * float(values["cl_scale"])),
        "ld_ratio": ld_ratio,
        "area": float(1.0 - ld_ratio),
        "area_center_ratio": center,
        "area_half_width_ratio": half_width,
        "area_min_ratio": float(center - half_width),
        "area_max_ratio": float(center + half_width),
        "sampling_method": "scrambled_sobol",
        "sampling_seed": int(sampling_seed),
        "baseline_subset_rank": "",
    }


def generate_regime_rows(
    *,
    count: int,
    split: str,
    regime: str,
    baseline_cl: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """Generate one support regime without consulting model performance."""

    if regime not in REGIMES:
        raise ValueError(f"Unknown regime: {regime}")
    points = _sobol_points(count, dimension=4, seed=seed)
    rows: List[Dict[str, Any]] = []
    variable_pairs = [
        ("cl_scale", "ld_ratio"),
        ("cl_scale", "area_center_ratio"),
        ("cl_scale", "area_half_width_ratio"),
        ("ld_ratio", "area_center_ratio"),
        ("ld_ratio", "area_half_width_ratio"),
        ("area_center_ratio", "area_half_width_ratio"),
    ]
    prefix = {
        REGIME_INTERPOLATION: "interp",
        REGIME_SINGLE: "single",
        REGIME_JOINT: "joint",
    }[regime]

    for index, unit in enumerate(points):
        values = _in_domain_values(unit)
        extrapolated: List[str] = []
        if regime == REGIME_SINGLE:
            variable = VARIABLES[index % len(VARIABLES)]
            side = "low" if (index // len(VARIABLES)) % 2 == 0 else "high"
            values[variable] = _extrapolated_value(variable, unit[index % 4], side)
            extrapolated = [variable]
        elif regime == REGIME_JOINT:
            pair = variable_pairs[index % len(variable_pairs)]
            # Interleave low/low, high/low, low/high, and high/high so even a
            # compact validation split covers both extrapolation directions.
            side_code = index % 4
            sides = ("high" if side_code & 1 else "low", "high" if side_code & 2 else "low")
            for offset, variable in enumerate(pair):
                values[variable] = _extrapolated_value(variable, unit[VARIABLES.index(variable)], sides[offset])
            extrapolated = list(pair)

        rows.append(
            _condition_row(
                condition_id=f"{split}_{prefix}_{index + 1:03d}",
                split=split,
                regime=regime,
                values=values,
                extrapolated_variables=extrapolated,
                baseline_cl=baseline_cl,
                sampling_seed=seed,
            )
        )
    return rows


def generate_condition_splits(
    *,
    baseline_cl: float,
    sampling_seed: int,
    validation_per_regime: int,
    test_interpolation: int,
    test_single: int,
    test_joint: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    validation: List[Dict[str, Any]] = []
    test: List[Dict[str, Any]] = []
    for offset, regime in enumerate(REGIMES):
        validation.extend(
            generate_regime_rows(
                count=validation_per_regime,
                split="validation",
                regime=regime,
                baseline_cl=baseline_cl,
                seed=int(sampling_seed + 101 + offset),
            )
        )
    test_counts = {
        REGIME_INTERPOLATION: int(test_interpolation),
        REGIME_SINGLE: int(test_single),
        REGIME_JOINT: int(test_joint),
    }
    for offset, regime in enumerate(REGIMES):
        test.extend(
            generate_regime_rows(
                count=test_counts[regime],
                split="test",
                regime=regime,
                baseline_cl=baseline_cl,
                seed=int(sampling_seed + 1001 + offset),
            )
        )
    return validation, test


def _normalized_condition_vector(row: Mapping[str, Any]) -> np.ndarray:
    global_bounds = {
        "cl_scale": (0.92, 1.08),
        "ld_ratio": (0.30, 0.90),
        "area_center_ratio": (0.995, 1.015),
        "area_half_width_ratio": (0.005, 0.040),
    }
    values = []
    for variable in VARIABLES:
        lower, upper = global_bounds[variable]
        values.append((float(row[variable]) - lower) / (upper - lower))
    return np.asarray(values, dtype=float)


def maximin_subset(rows: Sequence[Mapping[str, Any]], count: int) -> List[Dict[str, Any]]:
    """Select a deterministic space-filling subset using condition coordinates only."""

    if count <= 0:
        return []
    if count > len(rows):
        raise ValueError(f"Cannot select {count} conditions from only {len(rows)} rows")
    ordered = sorted((dict(row) for row in rows), key=lambda row: str(row["condition_id"]))
    matrix = np.vstack([_normalized_condition_vector(row) for row in ordered])
    centroid = np.mean(matrix, axis=0)
    distances_to_centroid = np.linalg.norm(matrix - centroid, axis=1)
    first = min(range(len(ordered)), key=lambda idx: (distances_to_centroid[idx], ordered[idx]["condition_id"]))
    selected = [first]
    remaining = set(range(len(ordered))) - {first}
    while len(selected) < count:
        next_index = max(
            remaining,
            key=lambda idx: (
                min(float(np.linalg.norm(matrix[idx] - matrix[chosen])) for chosen in selected),
                str(ordered[idx]["condition_id"]),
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
        row["baseline_subset_rank"] = int(rank)
        output.append(row)
    return output


def build_baseline_subset(test_rows: Sequence[Mapping[str, Any]], per_regime: int) -> List[Dict[str, Any]]:
    subset: List[Dict[str, Any]] = []
    for regime in REGIMES:
        candidates = [row for row in test_rows if row.get("regime") == regime]
        subset.extend(maximin_subset(candidates, per_regime))
    return subset


def validate_condition_rows(rows: Sequence[Mapping[str, Any]], *, expected_split: str | None = None) -> None:
    identifiers = set()
    for row in rows:
        identifier = str(row.get("condition_id", ""))
        if not identifier or identifier in identifiers:
            raise ValueError(f"Missing or duplicate condition_id: {identifier!r}")
        identifiers.add(identifier)
        if expected_split is not None and row.get("split") != expected_split:
            raise ValueError(f"Condition {identifier} has split={row.get('split')!r}, expected {expected_split!r}")
        ld_ratio = float(row["ld_ratio"])
        area_weight = float(row["area"])
        if not math.isclose(ld_ratio + area_weight, 1.0, abs_tol=1e-9):
            raise ValueError(f"Weights do not sum to one for {identifier}")
        if not float(row["area_min_ratio"]) < float(row["area_max_ratio"]):
            raise ValueError(f"Invalid area interval for {identifier}")
        extrapolated = [item for item in str(row.get("extrapolated_variables", "")).split("+") if item]
        regime = row.get("regime")
        actual_extrapolated = []
        for variable in VARIABLES:
            value = float(row[variable])
            support = TRAINING_SUPPORT[variable]
            lower, upper = float(support["min"]), float(support["max"])
            if math.isclose(lower, upper, abs_tol=1e-12):
                outside = not math.isclose(value, lower, abs_tol=1e-12)
            else:
                outside = value < lower - 1e-12 or value > upper + 1e-12
            if outside:
                actual_extrapolated.append(variable)
        if set(actual_extrapolated) != set(extrapolated):
            raise ValueError(
                f"Recorded extrapolated variables do not match coordinates for {identifier}: "
                f"recorded={extrapolated}, actual={actual_extrapolated}"
            )
        expected_count = 0 if regime == REGIME_INTERPOLATION else 1 if regime == REGIME_SINGLE else None
        if expected_count is not None and len(extrapolated) != expected_count:
            raise ValueError(f"Regime label mismatch for {identifier}")
        if regime == REGIME_JOINT and len(extrapolated) < 2:
            raise ValueError(f"Joint extrapolation must have at least two extrapolated variables: {identifier}")


def load_protocol(path: str | Path, *, verify_hashes: bool = True) -> Dict[str, Any]:
    protocol_path = Path(path)
    with protocol_path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported benchmark schema: {protocol.get('schema_version')!r}")
    if verify_hashes:
        for filename, expected in protocol.get("file_sha256", {}).items():
            candidate = protocol_path.parent / filename
            actual = sha256_file(candidate)
            if actual != expected:
                raise RuntimeError(
                    f"Frozen benchmark file was modified: {candidate}\nexpected {expected}\nactual   {actual}"
                )
    return protocol


def condition_kwargs(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "target_cl": float(row["target_cl"]),
        "ld_ratio": float(row["ld_ratio"]),
        "area": float(row["area"]),
        "area_min_ratio": float(row["area_min_ratio"]),
        "area_max_ratio": float(row["area_max_ratio"]),
        "name": str(row["condition_id"]),
    }


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def sample_statistics(values: Iterable[Any]) -> Dict[str, Any]:
    array = np.asarray([finite_float(value) for value in values], dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None, "q05": None}
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "q05": float(np.quantile(array, 0.05)),
    }
