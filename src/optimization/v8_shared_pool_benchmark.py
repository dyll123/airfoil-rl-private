"""Final blind benchmark for the frozen v8 shared-candidate selector.

The previous v7 continuous blind set is a development/diagnostic set.  This
module generates an independent Latin-hypercube final set and keeps complete
five-weight groups intact for the traditional-baseline subset.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from src.optimization.v7_continuous_benchmark import (
    REGIME_INTERPOLATION,
    REGIME_JOINT,
    REGIME_SINGLE,
    REGIMES,
    ROW_KIND_COVERAGE,
    ROW_KIND_PREFERENCE,
    generate_test_rows,
    validate_condition_rows,
)


SCHEMA_VERSION = "v8-shared-pool-final-blind-v1"
SAMPLING_METHOD = "scrambled_latin_hypercube"
GLOBAL_BOUNDS = {
    "cl_scale": (0.940, 1.060),
    "ld_weight": (0.020, 0.980),
    "area_target_ratio": (1.005, 1.035),
}


def latin_hypercube_points(count: int, *, dimension: int, seed: int) -> np.ndarray:
    """Generate a reproducible scrambled Latin hypercube without SciPy."""

    if count <= 0:
        return np.empty((0, dimension), dtype=float)
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    rng = np.random.default_rng(int(seed))
    points = np.empty((int(count), int(dimension)), dtype=float)
    for column in range(int(dimension)):
        permutation = rng.permutation(int(count))
        points[:, column] = (permutation + rng.random(int(count))) / float(count)
    return points


def _final_identifier(identifier: str) -> str:
    return f"final_{identifier[5:]}" if identifier.startswith("test_") else f"final_{identifier}"


def generate_final_test_rows(*, baseline_cl: float, sampling_seed: int) -> list[Dict[str, Any]]:
    rows = generate_test_rows(
        baseline_cl=float(baseline_cl),
        sampling_seed=int(sampling_seed),
        point_generator=latin_hypercube_points,
        sampling_method=SAMPLING_METHOD,
    )
    group_mapping = {
        str(group): _final_identifier(str(group)) for group in {row["group_id"] for row in rows}
    }
    for row in rows:
        row["condition_id"] = _final_identifier(str(row["condition_id"]))
        row["group_id"] = group_mapping[str(row["group_id"])]
    validate_condition_rows(rows, expected_split="test")
    if unique_base_requirement_count(rows) != 54:
        raise ValueError("The final 90-row benchmark must contain 54 shared candidate pools")
    return rows


def base_requirement_key(row: Mapping[str, Any]) -> tuple[float, float]:
    """A shared pool is fixed by target Cl scale and target-area centre."""

    return (
        round(float(row["cl_scale"]), 12),
        round(float(row["area_target_ratio"]), 12),
    )


def unique_base_requirement_count(rows: Sequence[Mapping[str, Any]]) -> int:
    return len({base_requirement_key(row) for row in rows})


def _base_vector(row: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            (float(row["cl_scale"]) - GLOBAL_BOUNDS["cl_scale"][0])
            / (GLOBAL_BOUNDS["cl_scale"][1] - GLOBAL_BOUNDS["cl_scale"][0]),
            (float(row["area_target_ratio"]) - GLOBAL_BOUNDS["area_target_ratio"][0])
            / (
                GLOBAL_BOUNDS["area_target_ratio"][1]
                - GLOBAL_BOUNDS["area_target_ratio"][0]
            ),
        ],
        dtype=float,
    )


def _maximin_group_ids(
    representatives: Sequence[Mapping[str, Any]], count: int
) -> list[str]:
    if count <= 0 or count > len(representatives):
        raise ValueError("Invalid number of preference groups requested")
    ordered = sorted(representatives, key=lambda row: str(row["group_id"]))
    matrix = np.vstack([_base_vector(row) for row in ordered])
    centroid = np.mean(matrix, axis=0)
    first = min(
        range(len(ordered)),
        key=lambda index: (
            float(np.linalg.norm(matrix[index] - centroid)),
            str(ordered[index]["group_id"]),
        ),
    )
    selected = [first]
    remaining = set(range(len(ordered))) - {first}
    while len(selected) < count:
        next_index = max(
            remaining,
            key=lambda index: (
                min(
                    float(np.linalg.norm(matrix[index] - matrix[chosen]))
                    for chosen in selected
                ),
                str(ordered[index]["group_id"]),
            ),
        )
        selected.append(next_index)
        remaining.remove(next_index)
    return [str(ordered[index]["group_id"]) for index in selected]


def build_grouped_baseline_subset(
    test_rows: Sequence[Mapping[str, Any]], *, groups_per_regime: int = 1
) -> list[Dict[str, Any]]:
    """Select complete five-weight groups without using performance values."""

    preference_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in test_rows:
        if row["row_kind"] == ROW_KIND_PREFERENCE:
            preference_groups[str(row["group_id"])].append(row)
    output: list[Dict[str, Any]] = []
    global_rank = 0
    regime_prefix = {
        REGIME_INTERPOLATION: "interp",
        REGIME_SINGLE: "single",
        REGIME_JOINT: "joint",
    }
    for regime in REGIMES:
        representatives = [
            sorted(members, key=lambda row: float(row["weight_rank"]))[0]
            for members in preference_groups.values()
            if members and members[0]["regime"] == regime
        ]
        selected_ids = _maximin_group_ids(representatives, int(groups_per_regime))
        for regime_rank, source_group_id in enumerate(selected_ids, start=1):
            members = sorted(
                preference_groups[source_group_id], key=lambda row: float(row["weight_rank"])
            )
            if len(members) != 5:
                raise ValueError(f"Preference group {source_group_id} is incomplete")
            baseline_group_id = f"baseline_{regime_prefix[regime]}_{regime_rank:02d}"
            for member in members:
                global_rank += 1
                row = dict(member)
                row["source_condition_id"] = row["condition_id"]
                row["condition_id"] = (
                    f"{baseline_group_id}_w{int(float(row['weight_rank']))}"
                )
                row["group_id"] = baseline_group_id
                row["split"] = "baseline_subset"
                row["baseline_subset_rank"] = global_rank
                output.append(row)
    validate_condition_rows(output, expected_split="baseline_subset")
    expected = len(REGIMES) * int(groups_per_regime) * 5
    if len(output) != expected:
        raise ValueError(f"Expected {expected} grouped baseline rows, found {len(output)}")
    return output


def _condition_vector(row: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            (float(row[variable]) - bounds[0]) / (bounds[1] - bounds[0])
            for variable, bounds in GLOBAL_BOUNDS.items()
        ],
        dtype=float,
    )


def minimum_reference_distance(
    rows: Sequence[Mapping[str, Any]], reference_rows: Sequence[Mapping[str, Any]]
) -> float:
    """Return the smallest normalized distance to a consumed diagnostic condition."""

    if not rows or not reference_rows:
        raise ValueError("Both final and reference rows are required")
    reference = np.vstack([_condition_vector(row) for row in reference_rows])
    minimum = float("inf")
    for row in rows:
        vector = _condition_vector(row)
        minimum = min(minimum, float(np.min(np.linalg.norm(reference - vector, axis=1))))
    return minimum


def validate_final_separation(
    rows: Sequence[Mapping[str, Any]], reference_rows: Sequence[Mapping[str, Any]]
) -> float:
    distance = minimum_reference_distance(rows, reference_rows)
    if not math.isfinite(distance) or distance <= 1e-10:
        raise ValueError("A final blind condition duplicates a consumed diagnostic condition")
    return distance


__all__ = [
    "GLOBAL_BOUNDS",
    "SAMPLING_METHOD",
    "SCHEMA_VERSION",
    "base_requirement_key",
    "build_grouped_baseline_subset",
    "generate_final_test_rows",
    "latin_hypercube_points",
    "minimum_reference_distance",
    "unique_base_requirement_count",
    "validate_final_separation",
]
