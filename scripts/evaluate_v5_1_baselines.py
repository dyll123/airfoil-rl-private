"""Matched-start random-action and COBYLA controls for V5.1 generalization.

The evaluator consumes the completed V5.1 generalization directory as an
immutable source of online-verified starts and PPO reference trajectories.  It
never redraws or recomputes x0.  Random action uses three frozen random streams;
deterministic COBYLA is run once per start.  Both methods include x0 in the
feasibility-first selector and have at most 40 post-initialization design
attempts.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, minimize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import evaluate_v5_1_generalization as generalization  # noqa: E402
from scripts import v5_1_evaluation_core as core  # noqa: E402


VERSION = "v5.1-matched-baselines-1.2-active-bounds"
METHOD_PPO = "film-ppo"
METHOD_RANDOM = "uniform-random-action"
METHOD_COBYLA = "cobyla"
RANDOM_SEEDS = (0, 1, 2)
MAX_ATTEMPTS = 40
COBYLA_RHOBEG = 0.005
COBYLA_TOL = 1e-4
COBYLA_CATOL = 1e-4
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260912
SCRIPT_FILES = (
    "scripts/evaluate_v5_1_baselines.py",
    "scripts/run_v5_1_baselines.ps1",
)


class BudgetExhausted(RuntimeError):
    """Stop scipy after the frozen number of unique post-x0 designs."""


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def source_hashes() -> dict[str, str]:
    output: dict[str, str] = {}
    for relative in SCRIPT_FILES:
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        output[relative] = core.sha(path)
    return output


def aggregate_hash(paths: Sequence[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((Path(item).resolve() for item in paths), key=lambda item: item.as_posix()):
        relative = path.relative_to(root.resolve()).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(core.sha(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def stable_random_seed(condition_id: str, start_replica: int, random_seed: int) -> int:
    token = f"{VERSION}|random|{condition_id}|{start_replica}|{random_seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def trajectory_path(output: Path, method: str, slot_id: str, seed: int | None = None) -> Path:
    if method == METHOD_RANDOM:
        name = f"random__{slot_id}__seed{int(seed)}.json"
    elif method == METHOD_COBYLA:
        name = f"cobyla__{slot_id}.json"
    else:
        raise ValueError(f"Unknown baseline method: {method}")
    return output / "trajectories" / name


def load_source_generalization(source: Path, protocol_path: Path) -> dict[str, Any]:
    source = Path(source).resolve()
    manifest_path = source / "evaluation_manifest.json"
    summary_path = source / "evaluation_summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Completed V5.1 generalization output is required: {source}")

    manifest = core.read_json(manifest_path)
    payload = {key: value for key, value in manifest.items() if key != "binding"}
    if core.digest(payload) != manifest.get("binding"):
        raise ValueError("Source generalization manifest checksum mismatch")
    if manifest.get("mode") != "evaluate" or len(manifest.get("plan", [])) != 216:
        raise ValueError("Source must be the formal 216-start V5.1 evaluation")
    if manifest.get("version") != core.VERSION:
        raise ValueError("Source generalization evaluator version mismatch")
    if generalization.source_check() != manifest["inputs"]["source_sha256"]:
        raise ValueError("Current frozen training/generalization sources differ from the source manifest")

    protocol, library = core.load_protocol(protocol_path)
    protocol_rows = protocol["evaluation"]["requirements"]
    source_conditions = [slot["condition"] for slot in manifest["plan"] if int(slot["replica"]) == 0]
    if core.digest(source_conditions) != core.digest(protocol_rows):
        raise ValueError("Source plan conditions differ from the frozen V5.1 protocol")

    summary = core.read_json(summary_path)
    if summary.get("binding") != manifest["binding"] or not summary.get("complete"):
        raise ValueError("Source generalization summary is incomplete or bound to another manifest")

    records = generalization.collect_results(source, manifest)
    if len(records) != 648 or any(record.get("status") != "completed" for record in records):
        raise ValueError("Source generalization must contain 648 completed PPO trajectories")

    starts: dict[str, dict[str, Any]] = {}
    start_payload_hashes: dict[str, str] = {}
    start_paths: list[Path] = []
    for slot in manifest["plan"]:
        path = source / "starts" / f"{slot['slot_id']}.json"
        wrapper = core.read_json(path)
        start = core.load_record(path, manifest["binding"])
        if (start.get("slot_id") != slot["slot_id"] or
                start.get("condition_id") != slot["condition"]["condition_id"]):
            raise ValueError(f"Source start identity mismatch: {path}")
        if start.get("status") != "ready" or start.get("initial") is None:
            raise ValueError(f"The completed source contains no valid x0: {path}")
        starts[slot["slot_id"]] = start
        start_payload_hashes[slot["slot_id"]] = str(wrapper["payload_sha256"])
        start_paths.append(path)

    trajectory_paths = sorted((source / "trajectories").glob("*.json"))
    inputs = manifest["inputs"]
    return {
        "source": source,
        "manifest": manifest,
        "summary": summary,
        "protocol": protocol,
        "library": library,
        "records": records,
        "starts": starts,
        "start_payload_hashes": start_payload_hashes,
        "content_hashes": {
            "manifest_sha256": core.sha(manifest_path),
            "summary_sha256": core.sha(summary_path),
            "starts_aggregate_sha256": aggregate_hash(start_paths, source),
            "trajectories_aggregate_sha256": aggregate_hash(trajectory_paths, source),
            "evaluation_raw_sha256": core.sha(source / "evaluation_raw.csv"),
            "budget_curve_raw_sha256": core.sha(source / "budget_curve_raw.csv"),
        },
        "baseline_reference": inputs["baseline_reference"],
        "source_xfoil_sha256": inputs.get("xfoil_sha256"),
    }


def inspect_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    source_data = load_source_generalization(
        project_path(args.source_generalization), project_path(args.protocol)
    )
    missing: list[str] = []
    xfoil = project_path(args.xfoil)
    xfoil_hash = None
    if not xfoil.is_file():
        missing.append(str(xfoil))
    else:
        xfoil_hash = core.sha(xfoil)
        expected = source_data["source_xfoil_sha256"]
        if expected and xfoil_hash != expected:
            raise ValueError("XFOIL binary differs from the completed PPO generalization run")

    packages: dict[str, str | None] = {}
    for name in ("numpy", "scipy", "gymnasium", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
            if name in ("numpy", "scipy", "gymnasium", "matplotlib"):
                missing.append(f"Python dependency: {name}")

    if missing and not args.offline:
        raise FileNotFoundError("Required baseline runtime inputs missing:\n" + "\n".join(missing))

    inputs = {
        "version": VERSION,
        "protocol_sha256": core.PROTOCOL_HASH,
        "library_sha256": core.LIBRARY_HASH,
        "baseline_source_sha256": source_hashes(),
        "generalization_source_binding": source_data["manifest"]["binding"],
        "generalization_content_sha256": source_data["content_hashes"],
        "baseline_reference": source_data["baseline_reference"],
        "xfoil_sha256": xfoil_hash,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
        },
    }
    source_data["xfoil"] = xfoil
    source_data["inputs"] = inputs
    return source_data, missing


def smoke_plan(plan: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for slot in plan:
        row = slot["condition"]
        key = (str(row["task"]), core.support(row))
        if int(slot["replica"]) == 0 and key not in selected:
            selected[key] = dict(slot)
    expected = {
        ("glider", "common"), ("glider", "expanded"),
        ("cargo", "common"), ("cargo", "expanded"),
        ("cruise", "common"), ("general", "common"),
        ("high_lift", "common"), ("high_lift", "expanded"),
        ("structural", "common"),
    }
    if set(selected) != expected:
        raise ValueError(f"Unexpected smoke task/support coverage: {sorted(selected)}")
    return [selected[key] for key in sorted(selected)]


def base_result(method: str, slot: Mapping[str, Any], start: Mapping[str, Any], seed: int) -> dict[str, Any]:
    row = slot["condition"]
    return {
        "method": method,
        "slot_id": slot["slot_id"],
        "seed": int(seed),
        "seed_role": "random_action_repeat" if method == METHOD_RANDOM else "deterministic_single_run",
        "condition_id": row["condition_id"],
        "task": row["task"],
        "split": row["split"],
        "support": core.support(row),
        "replica": int(slot["replica"]),
        "status": "no_valid_start",
        "initial": None,
        "selected": None,
        "trajectory": [],
        "budget_curve": [],
        "attempts": 0,
        "solver_calls": 0,
        "geometry_failures": 0,
        "aero_failures": 0,
        "refinement_seconds": 0.0,
        "initialization_solver_calls": 0,
        "initialization_seconds": 0.0,
        "initialization_cost_scope": "reused online-verified source x0; excluded from baseline refinement budget",
        "source_start_payload_sha256": start.get("source_payload_sha256"),
    }


def run_random_trajectory(
    env,
    slot: Mapping[str, Any],
    start: Mapping[str, Any],
    meter,
    random_seed: int,
) -> dict[str, Any]:
    result = base_result(METHOD_RANDOM, slot, start, random_seed)
    if start.get("status") != "ready":
        return result

    observation, _ = generalization.reset_from_frozen(env, slot, start)
    initial = copy.deepcopy(start["initial"])
    trajectory: list[dict[str, Any]] = []
    beginning = time.perf_counter()
    calls = meter.counts["analysis"]
    rng_seed = stable_random_seed(slot["condition"]["condition_id"], slot["replica"], random_seed)
    rng = np.random.default_rng(rng_seed)
    terminated = False
    truncated = False
    for step in range(1, MAX_ATTEMPTS + 1):
        action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
        previous_calls = meter.counts["analysis"]
        observation, reward, terminated, truncated, info = env.step(action)
        generalization.ensure_backend(env, info["objectives"])
        design = core.metrics(
            info["objectives"], slot["condition"], env.baseline_area,
            env.params.tolist(), info["design_score"], step,
        )
        trajectory.append({
            "step": step,
            "action": action.tolist(),
            "random_stream_seed": int(rng_seed),
            "environment_reward": float(reward),
            "design": design,
            "objectives": core.clean(info["objectives"]),
            "reward_components": core.clean(info["reward_components"]),
            "solver_calls": meter.counts["analysis"] - previous_calls,
            "cumulative_solver_calls": meter.counts["analysis"] - calls,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        })
        if terminated or truncated:
            break

    selected = core.select_best([initial] + [item["design"] for item in trajectory])
    result.update({
        "status": "completed",
        "initial": initial,
        "selected": selected,
        "trajectory": trajectory,
        "budget_curve": core.curve(initial, trajectory),
        "attempts": len(trajectory),
        "solver_calls": meter.counts["analysis"] - calls,
        "geometry_failures": sum(not item["design"]["geometry_valid"] for item in trajectory),
        "aero_failures": sum(
            item["design"]["geometry_valid"] and not item["design"]["aero_valid"]
            for item in trajectory
        ),
        "refinement_seconds": time.perf_counter() - beginning,
        "random_stream_seed": int(rng_seed),
        "action_distribution": "independent Uniform[-1,1] in each of 14 PPO action dimensions",
        "action_scale": float(env.action_scale),
        "terminated_early": len(trajectory) < MAX_ATTEMPTS,
        "termination_reason": (
            "no_improvement_patience" if terminated else
            ("environment_truncation" if truncated and len(trajectory) < MAX_ATTEMPTS else "attempt_budget")
        ),
        "initial_reset_replayed_without_solver": True,
    })
    return result


def constraint_vector(design: Mapping[str, Any], row: Mapping[str, Any]) -> np.ndarray:
    if not design or not design.get("aero_valid") or not design.get("geometry_valid"):
        return np.full(6, -1.0, dtype=float)
    tolerance = max(float(row["maximum_cl_error_rel"]), 1e-12)
    area_span = max(float(row["area_max_ratio"]) - float(row["area_min_ratio"]), 1e-12)
    thickness = float(design["thickness"])
    minimum = row["minimum_thickness_ratio"]
    maximum = row["maximum_thickness_ratio"]
    return np.asarray([
        1.0,
        (tolerance - float(design["cl_error_abs"])) / tolerance,
        (float(design["area_ratio"]) - float(row["area_min_ratio"])) / area_span,
        (float(row["area_max_ratio"]) - float(design["area_ratio"])) / area_span,
        1.0 if minimum is None else (thickness - float(minimum)) / max(float(minimum), 1e-12),
        1.0 if maximum is None else (float(maximum) - thickness) / max(float(maximum), 1e-12),
    ], dtype=float)


def run_cobyla_trajectory(
    env,
    slot: Mapping[str, Any],
    start: Mapping[str, Any],
    meter,
) -> dict[str, Any]:
    result_record = base_result(METHOD_COBYLA, slot, start, 0)
    if start.get("status") != "ready":
        return result_record

    generalization.reset_from_frozen(env, slot, start)
    row = slot["condition"]
    initial = copy.deepcopy(start["initial"])
    # PPO evaluates float32 coefficients inside the box anchored at this start.
    # Use the same box and cache the exact geometry seen by the solver.
    x0 = np.asarray(initial["params"], dtype=np.float32)
    lower = env.active_param_low.copy()
    upper = env.active_param_high.copy()
    margin = np.float32(.08)
    if not (np.array_equal(lower, x0 - margin) and np.array_equal(upper, x0 + margin)):
        raise ValueError("COBYLA requires the frozen retrieval-local bounds around x0")
    evaluated: dict[bytes, dict[str, Any]] = {x0.tobytes(): initial}
    trajectory: list[dict[str, Any]] = []
    beginning = time.perf_counter()
    calls = meter.counts["analysis"]
    objective_calls = 0
    constraint_calls = 0

    def evaluate(x: np.ndarray) -> dict[str, Any]:
        requested = np.asarray(x, dtype=np.float64)
        if requested.shape != x0.shape or not np.all(np.isfinite(requested)):
            raise ValueError("Invalid COBYLA proposal")
        params = np.clip(requested, lower, upper).astype(np.float32)
        key = params.tobytes()
        if key in evaluated:
            return evaluated[key]
        if len(trajectory) >= MAX_ATTEMPTS:
            raise BudgetExhausted
        previous_calls = meter.counts["analysis"]
        env.params = params.copy()
        objectives = env._evaluate_objectives()
        generalization.ensure_backend(env, objectives)
        design = core.metrics(
            objectives, row, env.baseline_area, env.params.tolist(), env_q=None,
            step=len(trajectory) + 1,
        )
        trajectory.append({
            "step": len(trajectory) + 1,
            "params_requested": requested.tolist(),
            "design": design,
            "objectives": core.clean(objectives),
            "solver_calls": meter.counts["analysis"] - previous_calls,
            "cumulative_solver_calls": meter.counts["analysis"] - calls,
        })
        evaluated[key] = design
        return design

    def objective(x: np.ndarray) -> float:
        nonlocal objective_calls
        objective_calls += 1
        design = evaluate(x)
        score = design.get("design_score")
        return -float(score) if score is not None and math.isfinite(float(score)) else 50.0

    def constraints(x: np.ndarray) -> np.ndarray:
        nonlocal constraint_calls
        constraint_calls += 1
        return constraint_vector(evaluate(x), row)

    optimizer_success = False
    optimizer_status = "unknown"
    optimizer_message = ""
    try:
        optimized = minimize(
            objective,
            x0.astype(np.float64),
            method="COBYLA",
            bounds=Bounds(lower.astype(float), upper.astype(float)),
            constraints=[{"type": "ineq", "fun": constraints}],
            options={
                "maxiter": 10 * (MAX_ATTEMPTS + 1),
                "rhobeg": COBYLA_RHOBEG,
                "tol": COBYLA_TOL,
                "catol": COBYLA_CATOL,
                "disp": False,
            },
        )
        optimizer_success = bool(optimized.success)
        optimizer_status = f"scipy_status_{int(optimized.status)}"
        optimizer_message = str(optimized.message)
    except BudgetExhausted:
        optimizer_status = "attempt_budget"
        optimizer_message = "Maximum unique post-initialization design attempts reached"

    selected = core.select_best([initial] + [item["design"] for item in trajectory])
    result_record.update({
        "status": "completed",
        "initial": initial,
        "selected": selected,
        "trajectory": trajectory,
        "budget_curve": core.curve(initial, trajectory),
        "attempts": len(trajectory),
        "solver_calls": meter.counts["analysis"] - calls,
        "geometry_failures": sum(not item["design"]["geometry_valid"] for item in trajectory),
        "aero_failures": sum(
            item["design"]["geometry_valid"] and not item["design"]["aero_valid"]
            for item in trajectory
        ),
        "refinement_seconds": time.perf_counter() - beginning,
        "local_lower": lower.tolist(),
        "local_upper": upper.tolist(),
        "cache_key": "clipped float32 CST coefficients, including x0",
        "optimizer": "scipy.optimize.minimize(method='COBYLA')",
        "optimizer_success": optimizer_success,
        "optimizer_status": optimizer_status,
        "optimizer_message": optimizer_message,
        "optimizer_objective_calls": int(objective_calls),
        "optimizer_constraint_calls": int(constraint_calls),
        "optimizer_parameters": {
            "rhobeg": COBYLA_RHOBEG,
            "tol": COBYLA_TOL,
            "catol": COBYLA_CATOL,
            "bounds": "same retrieval-local CST bounds anchored at the source x0",
            "constraints": (
                "geometry/aerodynamic validity, task lift tolerance, area lower/upper, "
                "and active thickness lower/upper"
            ),
        },
        "terminated_early": len(trajectory) < MAX_ATTEMPTS,
        "termination_reason": optimizer_status if len(trajectory) < MAX_ATTEMPTS else "attempt_budget",
        "initial_reset_replayed_without_solver": True,
    })
    return result_record


def expected_trajectory_names(plan: Sequence[Mapping[str, Any]]) -> set[str]:
    names = {f"random__{slot['slot_id']}__seed{seed}.json" for slot in plan for seed in RANDOM_SEEDS}
    names.update(f"cobyla__{slot['slot_id']}.json" for slot in plan)
    return names


def collect_results(output: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    expected = expected_trajectory_names(manifest["plan"])
    folder = output / "trajectories"
    unexpected = {path.name for path in folder.glob("*.json")} - expected
    if unexpected:
        raise ValueError(f"Unexpected committed baseline records: {sorted(unexpected)}")
    records: list[dict[str, Any]] = []
    for slot in manifest["plan"]:
        for seed in RANDOM_SEEDS:
            path = trajectory_path(output, METHOD_RANDOM, slot["slot_id"], seed)
            if path.is_file():
                record = core.load_record(path, manifest["binding"])
                if (record.get("method") != METHOD_RANDOM or record.get("slot_id") != slot["slot_id"] or
                        record.get("seed") != seed):
                    raise ValueError(f"Random baseline record identity mismatch: {path}")
                records.append(record)
        path = trajectory_path(output, METHOD_COBYLA, slot["slot_id"])
        if path.is_file():
            record = core.load_record(path, manifest["binding"])
            if record.get("method") != METHOD_COBYLA or record.get("slot_id") != slot["slot_id"]:
                raise ValueError(f"COBYLA record identity mismatch: {path}")
            records.append(record)
    return records


def method_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {"all": list(rows)}
    for dimension in ("support", "split", "task"):
        for value in sorted({row[dimension] for row in rows}, key=str):
            groups[f"{dimension}:{value}"] = [row for row in rows if row[dimension] == value]
    return {name: core.group_summary(items) for name, items in groups.items()}


def _cell_matrix(rows: Sequence[Mapping[str, Any]], field: str) -> tuple[list[int], list[str], np.ndarray]:
    seeds = sorted({int(row["seed"]) for row in rows})
    conditions = sorted({str(row["condition_id"]) for row in rows})
    matrix = np.full((len(seeds), len(conditions)), np.nan, dtype=float)
    for i, seed in enumerate(seeds):
        for j, condition in enumerate(conditions):
            values = [float(row[field]) for row in rows
                      if int(row["seed"]) == seed and str(row["condition_id"]) == condition
                      and row.get(field) is not None]
            if values:
                matrix[i, j] = float(np.mean(values))
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Bootstrap requires complete finite seed-condition cells for {field}")
    return seeds, conditions, matrix


def _scoped(rows: Sequence[Mapping[str, Any]], scope: str) -> list[Mapping[str, Any]]:
    if scope == "all":
        return list(rows)
    dimension, value = scope.split(":", 1)
    return [row for row in rows if str(row[dimension]) == value]


def bootstrap_improvement(
    rows: Sequence[Mapping[str, Any]], scope: str, resamples: int, seed: int,
) -> dict[str, Any]:
    selected = _scoped(rows, scope)
    _, conditions, q_gain = _cell_matrix(selected, "delta_q")
    work = [dict(row, feasibility_gain=float(bool(row["final_task_feasible"])) -
                float(bool(row["initial_task_feasible"]))) for row in selected]
    algorithm_seeds, _, feasibility_gain = _cell_matrix(work, "feasibility_gain")
    rng = np.random.default_rng(seed)
    q_samples: list[float] = []
    feasibility_samples: list[float] = []
    for _ in range(resamples):
        seed_indices = rng.integers(len(algorithm_seeds), size=len(algorithm_seeds))
        condition_indices = rng.integers(len(conditions), size=len(conditions))
        index = np.ix_(seed_indices, condition_indices)
        q_samples.append(float(np.mean(q_gain[index])))
        feasibility_samples.append(float(np.mean(feasibility_gain[index])))
    return {
        "estimand": "mean post-x0 improvement; algorithm-repeat and condition axes resampled; three starts retained within condition",
        "algorithm_repeats": len(algorithm_seeds),
        "conditions": len(conditions),
        "resamples": resamples,
        "delta_q_mean": float(np.mean(q_gain)),
        "delta_q_ci95": np.quantile(q_samples, [0.025, 0.975]).tolist(),
        "feasibility_gain_mean": float(np.mean(feasibility_gain)),
        "feasibility_gain_ci95": np.quantile(feasibility_samples, [0.025, 0.975]).tolist(),
    }


def bootstrap_comparison(
    ppo_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    scope: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    ppo = _scoped(ppo_rows, scope)
    baseline = _scoped(baseline_rows, scope)
    ppo_seeds, conditions, ppo_q = _cell_matrix(ppo, "final_design_score")
    base_seeds, base_conditions, base_q = _cell_matrix(baseline, "final_design_score")
    if conditions != base_conditions:
        raise ValueError(f"PPO/baseline condition mismatch for {scope}")
    _, _, ppo_feas = _cell_matrix(ppo, "final_task_feasible")
    _, _, base_feas = _cell_matrix(baseline, "final_task_feasible")
    rng = np.random.default_rng(seed)
    q_samples: list[float] = []
    feasibility_samples: list[float] = []
    for _ in range(resamples):
        condition_indices = rng.integers(len(conditions), size=len(conditions))
        ppo_seed_indices = rng.integers(len(ppo_seeds), size=len(ppo_seeds))
        base_seed_indices = rng.integers(len(base_seeds), size=len(base_seeds))
        ppo_index = np.ix_(ppo_seed_indices, condition_indices)
        base_index = np.ix_(base_seed_indices, condition_indices)
        q_samples.append(float(np.mean(ppo_q[ppo_index]) - np.mean(base_q[base_index])))
        feasibility_samples.append(float(np.mean(ppo_feas[ppo_index]) - np.mean(base_feas[base_index])))
    return {
        "estimand": "PPO minus baseline; independent algorithm-repeat axes and shared condition axis resampled; three starts retained within condition",
        "ppo_training_seeds": len(ppo_seeds),
        "baseline_repeats": len(base_seeds),
        "conditions": len(conditions),
        "resamples": resamples,
        "ppo_final_q_mean": float(np.mean(ppo_q)),
        "baseline_final_q_mean": float(np.mean(base_q)),
        "ppo_minus_baseline_final_q": float(np.mean(ppo_q) - np.mean(base_q)),
        "ppo_minus_baseline_final_q_ci95": np.quantile(q_samples, [0.025, 0.975]).tolist(),
        "ppo_final_task_feasibility": float(np.mean(ppo_feas)),
        "baseline_final_task_feasibility": float(np.mean(base_feas)),
        "ppo_minus_baseline_task_feasibility": float(np.mean(ppo_feas) - np.mean(base_feas)),
        "ppo_minus_baseline_task_feasibility_ci95": np.quantile(feasibility_samples, [0.025, 0.975]).tolist(),
    }


def flat_baseline_rows(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        row = core.flat_row(record)
        row["method"] = record["method"]
        row["seed_role"] = record["seed_role"]
        row["source_start_payload_sha256"] = record.get("source_start_payload_sha256")
        rows.append(row)
    return rows


def ppo_rows(source_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in source_records:
        row = core.flat_row(record)
        row["method"] = METHOD_PPO
        row["seed_role"] = "ppo_training_seed"
        rows.append(row)
    return rows


def validate_shared_initials(
    records: Sequence[Mapping[str, Any]], starts: Mapping[str, Mapping[str, Any]]
) -> None:
    for record in records:
        expected = starts[record["slot_id"]]["initial"]
        if core.canonical(record.get("initial")) != core.canonical(expected):
            raise ValueError(f"Baseline did not retain the exact source x0: {record['method']} {record['slot_id']}")


def budget_rows_for_records(
    records: Sequence[Mapping[str, Any]], method: str, seed_role: str
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for record in records:
        points = {int(point["budget"]): point for point in record["budget_curve"]}
        for budget in core.BUDGETS:
            point = points[budget]
            output.append({
                "method": method,
                "seed": int(record["seed"]),
                "seed_role": seed_role,
                "slot_id": record["slot_id"],
                "condition_id": record["condition_id"],
                "task": record["task"],
                "support": record["support"],
                "start_replica": int(record["replica"]),
                "budget": int(budget),
                "used_attempts": int(point["used_attempts"]),
                "solver_calls": int(point["solver_calls"]),
                "selected_q": point["selected"]["design_score"],
                "task_feasible": bool(point["selected"]["task_feasible"]),
                "engineering_2pct": bool(point["selected"]["engineering_2pct"]),
                "carried_forward": bool(point["carried_forward"]),
            })
    return output


def summarize_budget(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    methods = (METHOD_PPO, METHOD_RANDOM, METHOD_COBYLA)
    for method in methods:
        for support in ("all", "common", "expanded"):
            for budget in core.BUDGETS:
                selected = [row for row in rows if row["method"] == method and row["budget"] == budget
                            and (support == "all" or row["support"] == support)]
                q_values = [float(row["selected_q"]) for row in selected if row["selected_q"] is not None]
                output.append({
                    "method": method,
                    "support": support,
                    "budget": budget,
                    "n_planned": len(selected),
                    "n_q_available": len(q_values),
                    "mean_q_available": float(np.mean(q_values)) if q_values else None,
                    "task_feasible_rate_all_planned": (
                        sum(bool(row["task_feasible"]) for row in selected) / len(selected)
                        if selected else None
                    ),
                    "engineering_2pct_rate_all_planned": (
                        sum(bool(row["engineering_2pct"]) for row in selected) / len(selected)
                        if selected else None
                    ),
                    "mean_used_attempts": float(np.mean([row["used_attempts"] for row in selected])) if selected else None,
                    "mean_solver_calls": float(np.mean([row["solver_calls"] for row in selected])) if selected else None,
                })
    return output


def write_summary(
    output: Path,
    manifest: Mapping[str, Any],
    source_data: Mapping[str, Any],
    resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    records = collect_results(output, manifest)
    expected = len(manifest["plan"]) * 4
    if len(records) != expected or any(record.get("status") != "completed" for record in records):
        raise ValueError(f"Incomplete baseline evaluation: {len(records)}/{expected}; no final summary written")
    validate_shared_initials(records, source_data["starts"])

    baseline_rows = flat_baseline_rows(records)
    random_rows = [row for row in baseline_rows if row["method"] == METHOD_RANDOM]
    cobyla_rows = [row for row in baseline_rows if row["method"] == METHOD_COBYLA]
    source_ppo_rows = ppo_rows(source_data["records"])
    core.write_csv(output / "baseline_raw.csv", baseline_rows)

    ppo_by_slot_seed = {(row["slot_id"], int(row["seed"])): row for row in source_data["records"]}
    ppo_for_plan = [ppo_by_slot_seed[(slot["slot_id"], seed)]
                    for slot in manifest["plan"] for seed in core.SEEDS]
    ppo_plan_rows = ppo_rows(ppo_for_plan)

    budget_rows = []
    budget_rows.extend(budget_rows_for_records(ppo_for_plan, METHOD_PPO, "ppo_training_seed"))
    budget_rows.extend(budget_rows_for_records(
        [record for record in records if record["method"] == METHOD_RANDOM],
        METHOD_RANDOM, "random_action_repeat",
    ))
    budget_rows.extend(budget_rows_for_records(
        [record for record in records if record["method"] == METHOD_COBYLA],
        METHOD_COBYLA, "deterministic_single_run",
    ))
    core.write_csv(output / "budget_curve_raw.csv", budget_rows)
    core.write_csv(output / "budget_curve_summary.csv", summarize_budget(budget_rows))

    scopes = ["all", "support:common", "support:expanded"]
    scopes.extend(f"task:{task}" for task in sorted({row["task"] for row in ppo_plan_rows}))
    improvement = {
        METHOD_PPO: {}, METHOD_RANDOM: {}, METHOD_COBYLA: {},
    }
    comparisons = {
        "ppo_minus_random": {}, "ppo_minus_cobyla": {},
    }
    for index, scope in enumerate(scopes):
        improvement[METHOD_PPO][scope] = bootstrap_improvement(
            ppo_plan_rows, scope, resamples, bootstrap_seed + 100 + index,
        )
        improvement[METHOD_RANDOM][scope] = bootstrap_improvement(
            random_rows, scope, resamples, bootstrap_seed + 200 + index,
        )
        improvement[METHOD_COBYLA][scope] = bootstrap_improvement(
            cobyla_rows, scope, resamples, bootstrap_seed + 300 + index,
        )
        comparisons["ppo_minus_random"][scope] = bootstrap_comparison(
            ppo_plan_rows, random_rows, scope, resamples, bootstrap_seed + 400 + index,
        )
        comparisons["ppo_minus_cobyla"][scope] = bootstrap_comparison(
            ppo_plan_rows, cobyla_rows, scope, resamples, bootstrap_seed + 500 + index,
        )

    method_summary = {
        METHOD_PPO: method_groups(ppo_plan_rows),
        METHOD_RANDOM: method_groups(random_rows),
        METHOD_COBYLA: method_groups(cobyla_rows),
    }
    core.atomic_json(output / "comparison_summary.json", {
        "version": VERSION,
        "binding": manifest["binding"],
        "mode": manifest["mode"],
        "complete": True,
        "source_generalization_binding": source_data["manifest"]["binding"],
        "design": manifest["evaluation_design"],
        "method_groups": method_summary,
        "within_method_improvement": improvement,
        "paired_method_comparisons": comparisons,
        "interpretation": {
            "positive_q_difference": "positive PPO-minus-baseline Q favors PPO",
            "positive_feasibility_difference": "positive PPO-minus-baseline feasibility favors PPO",
            "cobyla_repeat_warning": "COBYLA has one deterministic run per x0; it is not copied across PPO seeds",
            "inference_scope": "frozen 72-condition V5.1 evaluation protocol; condition and algorithm-repeat uncertainty as specified",
        },
        "costs": {
            "random_attempts": sum(row["attempts"] for row in records if row["method"] == METHOD_RANDOM),
            "random_solver_calls": sum(row["solver_calls"] for row in records if row["method"] == METHOD_RANDOM),
            "cobyla_attempts": sum(row["attempts"] for row in records if row["method"] == METHOD_COBYLA),
            "cobyla_solver_calls": sum(row["solver_calls"] for row in records if row["method"] == METHOD_COBYLA),
            "source_x0_solver_calls_excluded": source_data["summary"]["unique_initialization_solver_calls"],
        },
    })
    return records


def make_manifest(
    mode: str,
    plan: Sequence[Mapping[str, Any]],
    source_data: Mapping[str, Any],
    resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    manifest = {
        "version": VERSION,
        "mode": mode,
        "inputs": source_data["inputs"],
        "input_binding": core.digest(source_data["inputs"]),
        "source_generalization_binding": source_data["manifest"]["binding"],
        "plan": list(plan),
        "evaluation_design": {
            "source_starts": "exact saved online-verified x0 from completed V5.1 generalization; no solver reset",
            "methods": {
                METHOD_RANDOM: {
                    "repeats": list(RANDOM_SEEDS),
                    "actions": "independent Uniform[-1,1] in 14 dimensions",
                    "transition": "same environment step, action scale 0.005, and 8-step no-improvement stopping as PPO",
                },
                METHOD_COBYLA: {
                    "repeats": 1,
                    "deterministic": True,
                    "rhobeg": COBYLA_RHOBEG,
                    "tol": COBYLA_TOL,
                    "catol": COBYLA_CATOL,
                    "constraints": "task lift, area lower/upper, active thickness lower/upper, geometry/aerodynamic validity",
                },
            },
            "max_unique_post_x0_design_attempts": MAX_ATTEMPTS,
            "budgets": list(core.BUDGETS),
            "selection": "max(tier, -normalized_violation, shared_Q), includes x0, stable earliest tie",
            "failure_denominator": "all planned cells; invalid geometry consumes an attempt and no XFOIL call; ordinary XFOIL failures consume both",
            "bootstrap": {
                "resamples": resamples,
                "seed": bootstrap_seed,
                "axes": "algorithm repeats independently plus shared conditions; three starts retained within condition",
            },
        },
    }
    manifest["binding"] = core.digest(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "smoke", "evaluate", "summarize"), default="check")
    parser.add_argument("--offline", action="store_true", help="check only; validates frozen inputs without XFOIL")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--protocol", default="results_v5/protocol_v5_1/task_aware_protocol_v5_1.json")
    parser.add_argument("--source-generalization", default="results_v5/generalization_v5_1")
    parser.add_argument("--xfoil", default="xfoil.exe")
    parser.add_argument("--output", default="results_v5/baselines_v5_1_corrected")
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.offline and args.mode != "check":
        parser.error("--offline is only valid with --mode check")
    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100")

    source_data, missing = inspect_inputs(args)
    output_base = project_path(args.output)
    if args.mode == "check":
        print(json.dumps({
            "mode": "offline_check" if args.offline else "runtime_check",
            "inputs_validated": True,
            "runtime_ready": not args.offline and not missing,
            "xfoil_called": False,
            "end_to_end_smoke_required": True,
            "missing": missing,
            "source_generalization_binding": source_data["manifest"]["binding"],
            "source_ppo_trajectories": len(source_data["records"]),
            "shared_starts": len(source_data["starts"]),
            "planned_random_trajectories": len(source_data["manifest"]["plan"]) * len(RANDOM_SEEDS),
            "planned_cobyla_trajectories": len(source_data["manifest"]["plan"]),
            "inputs": source_data["inputs"],
        }, ensure_ascii=False, indent=2))
        return

    mode = args.mode
    if mode == "summarize":
        output = output_base
        manifest = core.read_json(output / "evaluation_manifest.json")
        payload = {key: value for key, value in manifest.items() if key != "binding"}
        if core.digest(payload) != manifest.get("binding"):
            raise ValueError("Baseline manifest checksum mismatch")
        expected = make_manifest(
            manifest["mode"], manifest["plan"], source_data,
            int(args.bootstrap_resamples), int(args.bootstrap_seed),
        )
        if core.canonical(expected) != core.canonical(manifest):
            raise ValueError("Current inputs/statistical settings differ from the baseline manifest")
        with generalization.run_lock(output):
            write_summary(output, manifest, source_data, int(args.bootstrap_resamples), int(args.bootstrap_seed))
        print("Summary complete:", output)
        return

    if mode == "evaluate":
        certificate_path = output_base.with_name(output_base.name + "_smoke") / "smoke_pass.json"
        certificate = core.read_json(certificate_path)
        if (not certificate.get("passed") or
                certificate.get("input_binding") != core.digest(source_data["inputs"])):
            raise ValueError("A passing baseline smoke run with identical inputs is required")
        plan = source_data["manifest"]["plan"]
        output = output_base
    else:
        plan = smoke_plan(source_data["manifest"]["plan"])
        output = output_base.with_name(output_base.name + "_smoke")

    manifest = make_manifest(
        mode, plan, source_data, int(args.bootstrap_resamples), int(args.bootstrap_seed)
    )
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Results already exist: {output}; use --resume")
    output.mkdir(parents=True, exist_ok=True)

    with generalization.run_lock(output):
        manifest_path = output / "evaluation_manifest.json"
        if manifest_path.is_file():
            if core.canonical(core.read_json(manifest_path)) != core.canonical(manifest):
                raise ValueError("Resume manifest differs; refusing to mix baseline runs")
        else:
            if args.resume:
                raise ValueError("Cannot resume without evaluation_manifest.json")
            core.atomic_json(manifest_path, manifest)
        collect_results(output, manifest)

        meter = generalization.SolverMeter(source_data["xfoil"])
        session_path = output / "sessions" / f"{time.time_ns()}.json"
        started = time.perf_counter()
        startup = None
        try:
            with meter.track():
                before = meter.snapshot()
                env = generalization.create_env(
                    source_data["protocol"], source_data["library"],
                    source_data["baseline_reference"],
                )
                startup = {key: meter.counts[key] - before[key] for key in before}
                try:
                    for position, slot in enumerate(plan, start=1):
                        source_start = copy.deepcopy(source_data["starts"][slot["slot_id"]])
                        source_start["source_payload_sha256"] = source_data["start_payload_hashes"][slot["slot_id"]]
                        for seed in RANDOM_SEEDS:
                            path = trajectory_path(output, METHOD_RANDOM, slot["slot_id"], seed)
                            if path.is_file():
                                core.load_record(path, manifest["binding"])
                                continue
                            record = run_random_trajectory(env, slot, source_start, meter, seed)
                            core.save_record(path, record, manifest["binding"])
                            print(
                                f"RANDOM {position}/{len(plan)} slot={slot['slot_id']} seed={seed} "
                                f"attempts={record['attempts']}", flush=True,
                            )
                        path = trajectory_path(output, METHOD_COBYLA, slot["slot_id"])
                        if path.is_file():
                            core.load_record(path, manifest["binding"])
                        else:
                            record = run_cobyla_trajectory(env, slot, source_start, meter)
                            core.save_record(path, record, manifest["binding"])
                            print(
                                f"COBYLA {position}/{len(plan)} slot={slot['slot_id']} "
                                f"attempts={record['attempts']} status={record['optimizer_status']}", flush=True,
                            )
                finally:
                    env.close()
        finally:
            core.atomic_json(session_path, {
                "binding": manifest["binding"],
                "seconds": time.perf_counter() - started,
                "solver_processes": meter.snapshot(),
                "startup": startup,
                "xfoil_version_banner": meter.version_banner,
                "note": "actual work in this invocation, including interrupted uncommitted work; startup baseline and availability are overhead",
            })

        records = write_summary(
            output, manifest, source_data,
            int(args.bootstrap_resamples), int(args.bootstrap_seed),
        )
        if mode == "smoke":
            random_complete = sum(record["method"] == METHOD_RANDOM and record["status"] == "completed" for record in records)
            cobyla_complete = sum(record["method"] == METHOD_COBYLA and record["status"] == "completed" for record in records)
            passed = random_complete == len(plan) * 3 and cobyla_complete == len(plan)
            core.atomic_json(output / "smoke_pass.json", {
                "input_binding": manifest["input_binding"],
                "passed": passed,
                "random_completed": random_complete,
                "cobyla_completed": cobyla_complete,
                "scope": "wiring, constraints, serialization and real-XFOIL smoke; not performance selection",
            })
            if not passed:
                raise RuntimeError("Baseline smoke did not complete every planned method/cell")
    print("Complete:", output, flush=True)


if __name__ == "__main__":
    main()
