"""Freeze the audited V5.1 common/expanded-support training protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


PROTOCOL_VERSION = "task-aware-airfoil-v5.1-common-expanded-support"
FORMAL_SEEDS = (0, 1, 2)
TRUE_VALUES = {"1", "true", "yes", "y", "t"}


def _truth(value: object) -> bool:
    return str(value).strip().lower() in TRUE_VALUES


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _canonical_family(row: Mapping[str, object]) -> str:
    family = str(row.get("family", "") or "").strip().lower()
    source = str(row.get("library_source", "") or "").strip().lower()
    return family or ("naca4" if source == "naca4" else "unknown")


def materialize_training_library(source: Path, destination: Path) -> dict:
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("the source library was empty")
    selected: list[dict[str, object]] = []
    for raw in rows:
        family = _canonical_family(raw)
        geometry_valid = _truth(raw.get("geometry_valid"))
        selected_marker = str(raw.get("formal_candidate_selected", "")).strip()
        formally_selected = (
            _truth(selected_marker) if selected_marker else _truth(raw.get("v5_subset_selected"))
        )
        if family == "naca4":
            formal_aero_valid = _truth(raw.get("aero_valid"))
            sensitivity_complete = True
        else:
            formal_aero_valid = _truth(raw.get("source_ncrit9_valid")) and _truth(
                raw.get("fitted_ncrit9_valid")
            )
            sensitivity_complete = (
                _truth(raw.get("fitted_ncrit5_valid"))
                and _truth(raw.get("fitted_ncrit9_valid"))
                and _truth(raw.get("fitted_ncrit12_valid"))
            )
        if not (formally_selected and geometry_valid and formal_aero_valid):
            continue
        row: dict[str, object] = dict(raw)
        row["family"] = family
        row["aero_valid"] = "True"
        row["formal_aero_valid"] = "True"
        row["formal_aero_definition"] = (
            "stored_naca4_design_point"
            if family == "naca4"
            else "source_and_fitted_ncrit9"
        )
        row["sensitivity_complete"] = str(bool(sensitivity_complete))
        selected.append(row)
    if len(selected) != 416:
        raise RuntimeError(f"expected 416 formal candidates, retained {len(selected)}")
    fields = list(selected[0])
    for added in ("formal_aero_valid", "formal_aero_definition", "sensitivity_complete"):
        if added not in fields:
            fields.append(added)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    return {
        "count": len(selected),
        "family_counts": dict(sorted(Counter(str(row["family"]) for row in selected).items())),
        "sensitivity_incomplete_count": sum(
            str(row["sensitivity_complete"]).lower() != "true" for row in selected
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-protocol", required=True)
    parser.add_argument("--source-library", required=True)
    parser.add_argument("--support-audit", required=True)
    parser.add_argument("--separability-audit", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    candidate_path = Path(args.candidate_protocol).expanduser().resolve()
    source_library = Path(args.source_library).expanduser().resolve()
    support_path = Path(args.support_audit).expanduser().resolve()
    separability_path = Path(args.separability_audit).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = _load_json(candidate_path)
    support = _load_json(support_path)
    separability = _load_json(separability_path)

    required_candidate_gates = candidate.get("gates", {})
    if not candidate.get("ready_for_parameter_domain_preflight") or not all(
        bool(value) if key != "training_evaluation_numeric_overlap" else int(value) == 0
        for key, value in required_candidate_gates.items()
    ):
        raise RuntimeError("candidate-protocol retrieval gates did not pass")
    if not support.get("ready_for_local_trust_region_implementation"):
        raise RuntimeError("policy support-domain audit did not pass")
    if not separability.get("profile_separability_passed"):
        raise RuntimeError("shared-probe task audit did not pass")
    margin = support["local_trust_region"].get("recommended_margin")
    if margin is None:
        raise RuntimeError("support audit did not recommend a local margin")

    training_library = output_dir / "v5_1_training_library_416.csv"
    library_summary = materialize_training_library(source_library, training_library)
    pca = support["pca_description"]
    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "state": "frozen_before_training",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "operating_condition": {
            "alpha_deg": 4.0,
            "reynolds": 1.0e6,
            "mach": 0.0,
            "scope": "fixed-angle geometric response comparison",
        },
        "library": {
            "path": training_library.name,
            "sha256": _sha256(training_library),
            **library_summary,
            "sampling": "uniform over the condition-eligible Top-5 pool",
            "family_stratification": False,
        },
        "parameter_domain": {
            "mode": "retrieval-local",
            "local_trust_margin": float(margin),
            "action_scale": 0.005,
            "invalid_geometry_handling": "reject before XFOIL and retain the attempt in the denominator",
            "parameter_observation": "library-standardized absolute CST coefficients",
            "parameter_observation_center": pca["mean"],
            "parameter_observation_scale": pca["standard_deviation"],
            "global_naca2412_box_used": False,
        },
        "condition_encoding": {
            "version": "v5.1",
            "dimension": 9,
            "order": [
                "target_cl_scale",
                "maximum_cl_error_rel",
                "ld_preference",
                "area_min_ratio",
                "area_max_ratio",
                "minimum_thickness_value",
                "minimum_thickness_active",
                "maximum_thickness_value",
                "maximum_thickness_active",
            ],
            "centers": [1.10, 0.07, 0.50, 0.95, 0.99, 0.12, 0.0, 0.14, 0.0],
            "scales": [0.45, 0.03, 0.40, 0.45, 0.45, 0.04, 1.0, 0.04, 1.0],
            "inactive_thickness_value": 0.0,
            "activity_masks": True,
        },
        "training": {
            "seeds": list(FORMAL_SEEDS),
            "formal_timesteps_requested": 150000,
            "ppo_rollout_steps": 2048,
            "warm_start_top_k": 5,
            "warm_start_ranking": "feasibility-first shared-Q",
            "training_requirements": candidate["training_requirements"],
        },
        "evaluation": {
            "requirements": candidate["evaluation_requirements"],
            "support_classes": ["common", "expanded"],
            "comparison_boundary": candidate["comparison_boundary"],
        },
        "preflight": {
            "candidate_protocol_sha256": _sha256(candidate_path),
            "source_library_sha256": _sha256(source_library),
            "support_audit_sha256": _sha256(support_path),
            "separability_audit_sha256": _sha256(separability_path),
            "retrieval_gates": required_candidate_gates,
            "support_gate": True,
            "shared_probe_gate": True,
            "cruise_high_lift_shared_probe_mean_top5_jaccard": separability[
                "critical_pairs"
            ]["cruise_vs_high_lift"]["mean_top5_jaccard"],
        },
        "claim_boundary": (
            "The six labels are requirement templates, not six independent optimizers. High-lift is primarily distinguished by its target-lift domain and tighter tolerance."
        ),
        "legacy_result_policy": (
            "V4 and V5 results use different libraries, condition supports, encodings, and policies and must not be pooled with V5.1 results."
        ),
    }
    protocol_path = output_dir / "task_aware_protocol_v5_1.json"
    with protocol_path.open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    manifest = {
        "protocol": protocol_path.name,
        "protocol_sha256": _sha256(protocol_path),
        "library": training_library.name,
        "library_sha256": _sha256(training_library),
        "ready_for_new_training": True,
    }
    with (output_dir / "v5_1_freeze_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
