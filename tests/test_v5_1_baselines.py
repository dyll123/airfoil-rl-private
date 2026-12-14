"""Offline statistics and real-environment tests for V5.1 matched baselines."""
from __future__ import annotations

import ast
from contextlib import contextmanager, redirect_stdout
import copy
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if os.environ.get("V51_TEST_DEPENDENCIES"):
    sys.path.insert(0, os.environ["V51_TEST_DEPENDENCIES"])

from scripts import evaluate_v5_1_baselines as baselines
from scripts import evaluate_v5_1_generalization as generalization
from tests.protocol_fixture import protocol_inputs
from scripts import v5_1_evaluation_core as core


def real_factory():
    from src.optimization.multi_objective_env import MultiObjectiveAirfoilEnv, ObjectiveWeights

    tree = ast.parse((ROOT / "train_rl.py").read_text(encoding="utf-8-sig"))
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "make_env")
    namespace = {
        "MultiObjectiveAirfoilEnv": MultiObjectiveAirfoilEnv,
        "ObjectiveWeights": ObjectiveWeights,
        "DEFAULT_Q_AREA_SELECTION_FLOOR": 49.0,
        "DEFAULT_LD_LOG_Q05": 3.9,
        "DEFAULT_LD_LOG_Q95": 4.8,
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / "train_rl.py"), "exec"), namespace)
    return namespace["make_env"]


class OfflineBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.library, _ = protocol_inputs(cls)
        from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase

        cls.database = TaskAwareRetrievalDatabase(
            cls.library, expected_params=14, require_current_bounds=False
        )
        cls.area = float(np.median([
            candidate.area / candidate.area_ratio_to_naca2412
            for candidate in cls.database.candidates
        ]))
        cls.plan = core.make_plan(
            cls.protocol["evaluation"]["requirements"], cls.database.candidates, cls.area
        )

    def test_smoke_plan_covers_the_nine_frozen_task_support_groups(self):
        smoke = baselines.smoke_plan(self.plan)
        self.assertEqual(len(smoke), 9)
        self.assertTrue(all(int(slot["replica"]) == 0 for slot in smoke))
        self.assertEqual(
            {(slot["condition"]["task"], core.support(slot["condition"])) for slot in smoke},
            {
                ("glider", "common"), ("glider", "expanded"),
                ("cargo", "common"), ("cargo", "expanded"),
                ("cruise", "common"), ("general", "common"),
                ("high_lift", "common"), ("high_lift", "expanded"),
                ("structural", "common"),
            },
        )

    def test_cobyla_constraints_include_both_thickness_limits(self):
        row = {
            "maximum_cl_error_rel": 0.05,
            "area_min_ratio": 0.9,
            "area_max_ratio": 1.1,
            "minimum_thickness_ratio": 0.10,
            "maximum_thickness_ratio": 0.12,
        }
        design = {
            "aero_valid": True,
            "geometry_valid": True,
            "cl_error_abs": 0.04,
            "area_ratio": 1.0,
            "thickness": 0.13,
        }
        constraints = baselines.constraint_vector(design, row)
        self.assertEqual(constraints.shape, (6,))
        self.assertTrue(np.all(constraints[:5] >= 0.0))
        self.assertLess(constraints[5], 0.0)
        self.assertTrue(np.all(baselines.constraint_vector({}, row) < 0.0))

    def test_comparison_bootstrap_respects_method_repeat_axes(self):
        ppo = []
        random = []
        for seed in range(3):
            for condition in ("c0", "c1"):
                for replica in range(3):
                    ppo.append({
                        "seed": seed, "condition_id": condition, "replica": replica,
                        "support": "common", "task": "general",
                        "final_design_score": 12.0, "final_task_feasible": True,
                    })
                    random.append({
                        "seed": seed, "condition_id": condition, "replica": replica,
                        "support": "common", "task": "general",
                        "final_design_score": 10.0, "final_task_feasible": False,
                    })
        result = baselines.bootstrap_comparison(ppo, random, "all", 100, 11)
        self.assertEqual(result["ppo_training_seeds"], 3)
        self.assertEqual(result["baseline_repeats"], 3)
        self.assertAlmostEqual(result["ppo_minus_baseline_final_q"], 2.0)
        self.assertEqual(result["ppo_minus_baseline_final_q_ci95"], [2.0, 2.0])
        self.assertAlmostEqual(result["ppo_minus_baseline_task_feasibility"], 1.0)

    def test_expected_record_count_is_three_random_plus_one_cobyla_per_start(self):
        names = baselines.expected_trajectory_names(self.plan)
        self.assertEqual(len(names), 864)
        self.assertEqual(sum(name.startswith("random__") for name in names), 648)
        self.assertEqual(sum(name.startswith("cobyla__") for name in names), 216)


class RealEnvironmentBaselineTests(unittest.TestCase):
    def setUp(self):
        try:
            import gymnasium  # noqa: F401
        except ImportError:
            self.skipTest("Gymnasium unavailable")
        self.factory = real_factory()
        self.protocol, self.library, _ = protocol_inputs(self)
        class TestMeter:
            def __init__(self):
                self.counts = {"analysis": 0, "availability": 0, "spawn_failures": 0}
                self.version_banner = "XFOIL(test-double)"

            def snapshot(self):
                return dict(self.counts)

            @contextmanager
            def track(self):
                yield self

        self.meter = TestMeter()

        def aerodynamic_test_double(coords, *, alphas, return_metadata=False, **kwargs):
            self.meter.counts["analysis"] += 1
            # Small geometry dependence keeps COBYLA active while preserving valid XFOIL provenance.
            geometry_signal = float(np.mean(np.asarray(coords)[:, 1]))
            cl = np.full(len(alphas), 0.80 + 0.02 * geometry_signal)
            cd = np.full(len(alphas), 0.008 + 0.0002 * abs(geometry_signal))
            metadata = [dict(source="XFOIL(test-double)", converged=True)] * len(alphas)
            return (cl, cd, cl / cd, metadata) if return_metadata else (cl, cd, cl / cd)

        self.aero_patch = patch(
            "src.optimization.multi_objective_env.aero_score_multi_coords",
            side_effect=aerodynamic_test_double,
        )
        self.aero_patch.start()
        self.addCleanup(self.aero_patch.stop)
        self.env = self.factory(
            condition_pool=[core.condition_dict(self.protocol["evaluation"]["requirements"][0])],
            sample_condition_on_reset=False,
            training=False,
            condition_encoding_version="v5.1",
            parameter_domain_mode="retrieval-local",
            local_trust_margin=0.08,
            standardize_parameter_observation=True,
            warm_start_database=str(self.library),
            warm_start_ranking_mode="q-aligned",
            warm_start_top_k=5,
            warm_start_min_tier=3,
            action_scale=0.005,
            reward_mode="weighted-sum",
            design_score_quality_floor=0.5,
            constraint_combination="multiplicative",
            cl_gate_power=2.0,
            ld_log_q05=3.9,
            ld_log_q95=4.8,
        )
        self.addCleanup(self.env.close)
        self.slot = core.make_plan(
            self.protocol["evaluation"]["requirements"][:1],
            self.env.warm_start_database.candidates,
            self.env.baseline_area,
            replicas=1,
        )[0]
        self.start = generalization.prepare_start(self.env, self.slot, self.meter)
        self.assertEqual(self.start["status"], "ready")
        self.start["source_payload_sha256"] = "test-source-start"

    def test_random_action_replays_x0_without_solver_and_is_reproducible(self):
        before = self.meter.counts["analysis"]
        first = baselines.run_random_trajectory(self.env, self.slot, self.start, self.meter, 0)
        first_calls = self.meter.counts["analysis"] - before
        second = baselines.run_random_trajectory(self.env, self.slot, self.start, self.meter, 0)
        second_calls = self.meter.counts["analysis"] - before - first_calls
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["initial"], self.start["initial"])
        self.assertEqual(first["trajectory"][0]["action"], second["trajectory"][0]["action"])
        self.assertEqual(first["attempts"], second["attempts"])
        self.assertEqual(first_calls, first["solver_calls"])
        self.assertEqual(second_calls, second["solver_calls"])
        self.assertLessEqual(first["attempts"], baselines.MAX_ATTEMPTS)

    def test_cobyla_uses_at_most_forty_unique_post_x0_designs(self):
        before = self.meter.counts["analysis"]
        result = baselines.run_cobyla_trajectory(self.env, self.slot, self.start, self.meter)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["initial"], self.start["initial"])
        self.assertLessEqual(result["attempts"], baselines.MAX_ATTEMPTS)
        self.assertEqual(result["solver_calls"], self.meter.counts["analysis"] - before)
        self.assertEqual(len({
            np.asarray(item["design"]["params"], dtype=np.float32).tobytes()
            for item in result["trajectory"]
        }), result["attempts"])
        x0 = np.asarray(result["initial"]["params"], dtype=np.float32)
        np.testing.assert_array_equal(result["local_lower"], x0 - np.float32(.08))
        np.testing.assert_array_equal(result["local_upper"], x0 + np.float32(.08))
        for item in result["trajectory"]:
            params = np.asarray(item["design"]["params"], dtype=np.float32)
            self.assertFalse(np.array_equal(params, x0))
            self.assertTrue(np.all(params >= result["local_lower"]))
            self.assertTrue(np.all(params <= result["local_upper"]))
        self.assertEqual(len(result["budget_curve"]), len(core.BUDGETS))

    def test_smoke_evaluate_resume_and_combined_summary_entrypoints(self):
        full_plan = core.make_plan(
            self.protocol["evaluation"]["requirements"],
            self.env.warm_start_database.candidates,
            self.env.baseline_area,
        )
        plan = baselines.smoke_plan(full_plan)
        starts = {}
        start_hashes = {}
        source_records = []
        for slot in plan:
            start = generalization.prepare_start(self.env, slot, self.meter)
            self.assertEqual(start["status"], "ready")
            starts[slot["slot_id"]] = start
            start_hashes[slot["slot_id"]] = f"fixture-{slot['slot_id']}"
            for seed in core.SEEDS:
                initial = copy.deepcopy(start["initial"])
                source_records.append({
                    "slot_id": slot["slot_id"], "seed": seed,
                    "condition_id": slot["condition"]["condition_id"],
                    "task": slot["condition"]["task"], "split": slot["condition"]["split"],
                    "support": core.support(slot["condition"]), "replica": slot["replica"],
                    "status": "completed", "initial": initial, "selected": copy.deepcopy(initial),
                    "trajectory": [], "budget_curve": core.curve(initial, []),
                    "attempts": 0, "solver_calls": 0, "geometry_failures": 0,
                    "aero_failures": 0, "refinement_seconds": 0.0,
                    "candidate_id": "fixture", "family": "fixture",
                    "initialization_solver_calls": 0, "initialization_seconds": 0.0,
                })
        inputs = {
            "fixture": "real environment with aerodynamic test double; never scientific output",
            "baseline_source_sha256": baselines.source_hashes(),
        }
        source_data = {
            "manifest": {"binding": "fixture-source-binding", "plan": plan},
            "protocol": self.protocol,
            "library": self.library,
            "records": source_records,
            "starts": starts,
            "start_payload_hashes": start_hashes,
            "baseline_reference": {
                "cl": self.env.baseline_cl,
                "ld": self.env.baseline_ld,
                "area": self.env.baseline_area,
            },
            "summary": {"unique_initialization_solver_calls": 0},
            "xfoil": ROOT / "fake_xfoil.exe",
            "inputs": inputs,
        }

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "formal"

            def invoke(mode, resume=False):
                argv = [
                    "baseline", "--mode", mode, "--output", str(output),
                    "--bootstrap-resamples", "100",
                ]
                if resume:
                    argv.append("--resume")
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                    baselines.main()

            with (
                patch.object(baselines, "inspect_inputs", return_value=(source_data, [])),
                patch.object(generalization, "SolverMeter", return_value=self.meter),
                patch.object(generalization, "create_env", return_value=self.env),
            ):
                invoke("smoke")
                self.assertTrue(core.read_json(output.with_name(output.name + "_smoke") / "smoke_pass.json")["passed"])
                invoke("evaluate")
                paths = sorted((output / "trajectories").glob("*.json"))
                self.assertEqual(len(paths), 36)
                before = {str(path): core.sha(path) for path in paths}
                invoke("evaluate", resume=True)
                self.assertEqual(before, {str(path): core.sha(path) for path in paths})
                comparison = core.read_json(output / "comparison_summary.json")
                self.assertTrue(comparison["complete"])
                self.assertEqual(set(comparison["method_groups"]), {
                    baselines.METHOD_PPO, baselines.METHOD_RANDOM, baselines.METHOD_COBYLA,
                })
                self.assertTrue((output / "budget_curve_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
