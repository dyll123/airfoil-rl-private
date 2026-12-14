"""Audit a local-trust-region CST support domain for the V5.1 library.

This script deliberately does not propose a larger NACA2412-centred box.  It
checks whether verified retrieved starts can be retained exactly and whether
small, start-centred CST perturbations remain geometrically admissible.  The
result is a pre-training gate; it does not perform aerodynamic evaluations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


AUDIT_VERSION = "v5.1-policy-support-domain-v1"
TRUE_VALUES = {"1", "true", "yes", "y", "t"}


def _truth(value: object) -> bool:
    return str(value).strip().lower() in TRUE_VALUES


def _family(row: Mapping[str, object]) -> str:
    value = str(row.get("family", "") or "").strip().lower()
    source = str(row.get("library_source", "") or "").strip().lower()
    return value or ("naca4" if source == "naca4" else "unknown")


def _params(row: Mapping[str, object]) -> np.ndarray:
    values = np.asarray(json.loads(str(row["params"])), dtype=float).reshape(-1)
    if values.size != 14 or not np.all(np.isfinite(values)):
        raise ValueError("expected a finite 14-dimensional CST vector")
    return values


def _load_library(path: Path) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    rows: list[dict[str, object]] = []
    lookup: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            if not _truth(raw.get("geometry_valid")):
                continue
            if str(raw.get("formal_candidate_selected", "")).strip() and not _truth(
                raw.get("formal_candidate_selected")
            ):
                continue
            values = _params(raw)
            name = str(raw["naca"]).strip()
            row: dict[str, object] = dict(raw)
            row["family"] = _family(raw)
            row["params_array"] = values
            rows.append(row)
            lookup[name] = values
    if not rows:
        raise RuntimeError("no geometrically valid formal candidates were loaded")
    return rows, lookup


def _load_anchor_names(path: Path) -> tuple[set[str], dict[str, set[str]]]:
    names: set[str] = set()
    by_support: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            support = str(row["support"]).strip().lower()
            for name in str(row.get("top5", "")).split("|"):
                name = name.strip()
                if name:
                    names.add(name)
                    by_support[support].add(name)
    if not names:
        raise RuntimeError("the retrieval audit did not contain any Top-5 anchors")
    return names, dict(by_support)


def cst_geometry_metrics(params: np.ndarray, points: int = 241) -> dict[str, float | bool]:
    values = np.asarray(params, dtype=float).reshape(-1)
    half = values.size // 2
    order = half - 1
    beta = np.linspace(0.0, math.pi, max(int(points), 41))
    x = 0.5 * (1.0 - np.cos(beta))
    basis = np.asarray(
        [
            math.comb(order, index) * x**index * (1.0 - x) ** (order - index)
            for index in range(half)
        ]
    )
    class_function = np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - x)
    upper = class_function * np.dot(values[:half], basis)
    lower = class_function * np.dot(values[half:], basis)
    thickness = upper - lower
    interior = thickness[1:-1]
    minimum = float(np.min(interior))
    maximum = float(np.max(thickness))
    area = float(np.trapezoid(thickness, x))
    valid = bool(
        np.all(np.isfinite(thickness))
        and minimum > 1.0e-6
        and maximum > 1.0e-3
        and area > 1.0e-4
    )
    return {
        "valid": valid,
        "minimum_interior_thickness": minimum,
        "maximum_thickness": maximum,
        "sectional_area": area,
    }


def _sample_local_validity(
    anchors: Iterable[tuple[str, str, np.ndarray]],
    *,
    margins: list[float],
    samples_per_anchor: int,
    seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    counts: dict[tuple[float, str], Counter] = defaultdict(Counter)
    for _, family, anchor in anchors:
        for margin in margins:
            for _ in range(samples_per_anchor):
                perturbation = rng.uniform(-margin, margin, size=anchor.size)
                valid = bool(cst_geometry_metrics(anchor + perturbation)["valid"])
                for group in (family, "all"):
                    counts[(margin, group)]["total"] += 1
                    counts[(margin, group)]["valid"] += int(valid)
    rows: list[dict[str, object]] = []
    for (margin, group), count in sorted(counts.items()):
        rows.append(
            {
                "local_margin": margin,
                "family": group,
                "valid": int(count["valid"]),
                "total": int(count["total"]),
                "valid_rate": float(count["valid"] / count["total"]),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--retrieval-audit", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--margins", default="0.01,0.02,0.04,0.06,0.08")
    parser.add_argument("--samples-per-anchor", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260909)
    args = parser.parse_args()

    library_path = Path(args.library).expanduser().resolve()
    retrieval_path = Path(args.retrieval_audit).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, lookup = _load_library(library_path)
    anchor_names, anchors_by_support = _load_anchor_names(retrieval_path)
    missing = sorted(anchor_names - set(lookup))
    if missing:
        raise RuntimeError(f"{len(missing)} Top-5 anchors were absent from the library")

    matrix = np.stack([np.asarray(row["params_array"], dtype=float) for row in rows])
    families = [str(row["family"]) for row in rows]
    anchor_rows = [
        (name, next(str(row["family"]) for row in rows if str(row["naca"]) == name), lookup[name])
        for name in sorted(anchor_names)
    ]
    baseline = lookup.get("2412")
    if baseline is None:
        raise RuntimeError("NACA2412 was not present in the supplied library")
    current_margin = 0.08
    current_inside = np.all(np.abs(matrix - baseline[None, :]) <= current_margin + 1e-12, axis=1)
    required_margin = float(np.max(np.abs(matrix - baseline[None, :])))
    log10_volume_increase = float(14.0 * math.log10(required_margin / current_margin))

    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    _, singular, vectors_t = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular**2 / max(matrix.shape[0] - 1, 1)
    explained = eigenvalues / max(float(np.sum(eigenvalues)), 1e-15)
    cumulative = np.cumsum(explained)
    pca99 = int(np.searchsorted(cumulative, 0.99) + 1)
    pca995 = int(np.searchsorted(cumulative, 0.995) + 1)
    effective_rank = float(np.sum(eigenvalues) ** 2 / np.sum(eigenvalues**2))

    margins = [float(value) for value in args.margins.split(",") if value.strip()]
    validity_rows = _sample_local_validity(
        anchor_rows,
        margins=margins,
        samples_per_anchor=args.samples_per_anchor,
        seed=args.seed,
    )
    grouped: dict[float, dict[str, float]] = defaultdict(dict)
    for row in validity_rows:
        grouped[float(row["local_margin"])][str(row["family"])] = float(row["valid_rate"])
    admissible = [
        margin
        for margin in margins
        if grouped[margin].get("all", 0.0) >= 0.90
        and all(
            grouped[margin].get(family, 0.0) >= 0.80
            for family in sorted(set(families))
        )
    ]
    recommended = max(admissible) if admissible else None
    exact_anchor_valid = all(bool(cst_geometry_metrics(item[2])["valid"]) for item in anchor_rows)

    _write_csv(output_dir / "local_geometry_validity.csv", validity_rows)
    summary = {
        "audit_version": AUDIT_VERSION,
        "library": str(library_path),
        "retrieval_audit": str(retrieval_path),
        "candidate_count": len(rows),
        "family_counts": dict(sorted(Counter(families).items())),
        "unique_top5_anchor_count": len(anchor_names),
        "top5_anchor_counts_by_support": {
            key: len(value) for key, value in sorted(anchors_by_support.items())
        },
        "all_top5_anchors_exact_and_geometry_valid": exact_anchor_valid,
        "current_naca2412_box": {
            "margin": current_margin,
            "inside": int(np.sum(current_inside)),
            "coverage": float(np.mean(current_inside)),
        },
        "global_box_rejection": {
            "required_symmetric_margin": required_margin,
            "log10_volume_increase_over_current_box": log10_volume_increase,
            "reason": (
                "A single NACA2412-centred box would mostly contain unverified off-manifold geometries."
            ),
        },
        "pca_description": {
            "components_for_99_percent": pca99,
            "components_for_99_5_percent": pca995,
            "participation_ratio": effective_rank,
            "mean": np.mean(matrix, axis=0).tolist(),
            "standard_deviation": np.std(matrix, axis=0, ddof=1).tolist(),
            "principal_components": vectors_t.tolist(),
            "explained_variance_ratio": explained.tolist(),
        },
        "local_trust_region": {
            "samples_per_anchor_per_margin": args.samples_per_anchor,
            "acceptance_rule": "overall sampled geometry-valid rate >=0.90 and every family >=0.80",
            "recommended_margin": recommended,
            "action_scale": 0.005,
            "full_actions_to_reach_margin": (
                None if recommended is None else int(round(recommended / 0.005))
            ),
            "invalid_proposals_must_skip_xfoil": True,
        },
        "ready_for_local_trust_region_implementation": bool(
            exact_anchor_valid and recommended is not None
        ),
        "scope": (
            "Geometry-only preflight. Aerodynamic validity of accepted proposals remains an online solver outcome."
        ),
    }
    with (output_dir / "policy_support_domain_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
