"""Offline protocol/statistics tests and real-environment tests with a fake solver.

The factory is extracted from the exact train_rl.py AST so environment integration
can be tested without installing torch/SB3. No checkpoint inference is simulated
as real inference, and no synthetic result is written to formal output directories.
"""
import ast
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if os.environ.get('V51_TEST_DEPENDENCIES'):
    sys.path.insert(0, os.environ['V51_TEST_DEPENDENCIES'])
from tests.protocol_fixture import protocol_inputs
from scripts import v5_1_evaluation_core as c
from scripts import evaluate_v5_1_generalization as runner


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.library, _ = protocol_inputs(cls)
        from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase
        cls.db = TaskAwareRetrievalDatabase(cls.library, expected_params=14, require_current_bounds=False)
        cls.area = float(np.median([x.area / x.area_ratio_to_naca2412 for x in cls.db.candidates]))
        cls.rows = cls.p['evaluation']['requirements']
        cls.plan = c.make_plan(cls.rows, cls.db.candidates, cls.area)

    def test_evaluation_mapping_preserves_all_values_and_masks(self):
        self.assertEqual(len(self.rows), 72)
        self.assertEqual(len(self.plan), 216)
        self.assertEqual(sum(c.support(r) == 'expanded' for r in self.rows), 18)
        for row in self.rows:
            mapped = c.condition_dict(row)
            self.assertEqual(mapped['name'], row['condition_id'])
            self.assertEqual(mapped['target_cl'], row['target_cl'])
            self.assertEqual(mapped['minimum_thickness_ratio'], row['minimum_thickness_ratio'])
            self.assertEqual(mapped['maximum_thickness_ratio'], row['maximum_thickness_ratio'])
            self.assertEqual(mapped['maximum_cl_error_rel'], row['maximum_cl_error_rel'])
        smoke = c.smoke_conditions(self.rows)
        self.assertEqual(len(smoke), 9)
        self.assertTrue(any(r['minimum_thickness_ratio'] is None for r in smoke))
        self.assertTrue(any(r['minimum_thickness_ratio'] is not None for r in smoke))
        self.assertTrue(any(r['maximum_thickness_ratio'] is not None for r in smoke))

    def test_top5_shared_plan_reproducibility_and_no_family_filter(self):
        again = c.make_plan(self.rows, self.db.candidates, self.area)
        self.assertEqual(self.plan, again)
        self.assertTrue(all(s['pool_size'] == 5 for s in self.plan))
        families = {x['candidate']['family'] for s in self.plan for x in s['candidate_order']}
        self.assertEqual(families, {c.family for c in self.db.candidates})
        for s in self.plan:
            self.assertEqual(sorted(x['rank'] for x in s['candidate_order']), [1, 2, 3, 4, 5])
        # Reordering conditions does not change any condition's sampled candidate order.
        reverse = c.make_plan(list(reversed(self.rows)), self.db.candidates, self.area)
        lookup = {(s['condition']['condition_id'], s['replica']): s['candidate_order'] for s in reverse}
        self.assertTrue(all(s['candidate_order'] == lookup[s['condition']['condition_id'], s['replica']] for s in self.plan))

    def test_empty_pool_is_kept(self):
        p = c.make_plan(self.rows[:1], [], self.area)
        self.assertEqual(len(p), 3)
        self.assertTrue(all(s['pool_size'] == 0 for s in p))

    def test_selection_keeps_initial_and_counts_geometry_attempts(self):
        initial = dict(aero_valid=True, selection_tier=3, normalized_violation=0., design_score=45.)
        invalid = dict(aero_valid=False, selection_tier=-1, normalized_violation=None, design_score=-50.)
        infeasible = dict(aero_valid=True, selection_tier=2, normalized_violation=.01, design_score=49.)
        trajectory = [dict(design=invalid, solver_calls=0), dict(design=infeasible, solver_calls=1)]
        curve = c.curve(initial, trajectory)
        self.assertTrue(all(row['selected'] == initial for row in curve))
        self.assertEqual(curve[-1]['used_attempts'], 2)
        self.assertEqual(curve[-1]['solver_calls'], 1)
        self.assertTrue(curve[-1]['carried_forward'])
        self.assertIs(c.select_best([initial, copy.deepcopy(initial)]), initial)

    def test_record_tamper_and_wrong_resume_binding_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'cell.json'
            c.save_record(p, {'value': 1}, 'binding-a')
            with self.assertRaises(FileExistsError):
                c.save_record(p, {'value': 2}, 'binding-a')
            with self.assertRaises(ValueError):
                c.load_record(p, 'binding-b')
            data = c.read_json(p)
            data['payload']['value'] = 2
            c.atomic_json(p, data)
            with self.assertRaises(ValueError):
                c.load_record(p, 'binding-a')

    def test_incomplete_summary_rejected_and_failure_denominator_kept(self):
        rows = [dict(seed=s, condition_id='c', status='no_valid_start',
                     initial_task_feasible=False, final_task_feasible=False,
                     initial_engineering_2pct=False, final_engineering_2pct=False, delta_q=None) for s in (0, 1, 2)]
        rows[0].update(status='completed', final_task_feasible=True, delta_q=4.)
        summary = c.group_summary(rows)
        self.assertAlmostEqual(summary['final_task_feasible_rate_all_planned'], 1/3)
        effect = c.paired_bootstrap(rows, resamples=30)
        self.assertEqual(effect['training_seeds'], 3)
        self.assertEqual(effect['gain_cells_available'], 1)
        with self.assertRaises(ValueError):
            c.summarize([], 648)

    def test_task_tolerance_is_not_uniform_two_percent(self):
        row = copy.deepcopy(self.rows[0])
        o = dict(cl_cruise=row['target_cl'] * 1.04, cd_cruise=.008, ld_mean=100.,
                 area=self.area * (row['area_min_ratio'] + row['area_max_ratio']) / 2,
                 maximum_thickness_ratio=.12, geometry_valid=True, aero_valid=True)
        m = c.metrics(o, row, self.area, [0.] * 14)
        self.assertTrue(m['task_feasible'])
        self.assertFalse(m['engineering_2pct'])

    def test_solver_meter_excludes_availability_and_spawn_failure(self):
        exe = ROOT / 'fake_xfoil.exe'
        meter = runner.SolverMeter(exe)
        result = subprocess.CompletedProcess([str(exe)], 0, stdout=b'XFOIL Version 6.99\n')
        with patch('subprocess.run', return_value=result):
            with meter.track():
                subprocess.run([str(exe)], input=b'QUIT\n')
                subprocess.run([str(exe)], input=b'OPER\nALFA 4\n')
        self.assertEqual(meter.snapshot(), dict(analysis=1, availability=1, spawn_failures=0))
        with patch('subprocess.run', side_effect=OSError('cannot spawn')):
            with meter.track(), self.assertRaises(OSError):
                subprocess.run([str(exe)], input=b'OPER\n')
        self.assertEqual(meter.counts['analysis'], 1)
        self.assertEqual(meter.counts['spawn_failures'], 1)


def real_factory():
    from src.optimization.multi_objective_env import MultiObjectiveAirfoilEnv, ObjectiveWeights
    tree = ast.parse((ROOT / 'train_rl.py').read_text(encoding='utf-8-sig'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_env')
    ns = dict(MultiObjectiveAirfoilEnv=MultiObjectiveAirfoilEnv, ObjectiveWeights=ObjectiveWeights,
              DEFAULT_Q_AREA_SELECTION_FLOOR=49., DEFAULT_LD_LOG_Q05=3.9, DEFAULT_LD_LOG_Q95=4.8)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(ROOT / 'train_rl.py'), 'exec'), ns)
    return ns['make_env']


class EnvironmentIntegrationTests(unittest.TestCase):
    def setUp(self):
        try:
            import gymnasium  # noqa: F401
        except ImportError:
            self.skipTest('Gymnasium unavailable: real-environment integration requires gymnasium')
        self.factory = real_factory()
        self.p, self.library, _ = protocol_inputs(self)
        self.meter = types.SimpleNamespace(counts={'analysis': 0})
        self.fail = False
        def aero(coords, *, alphas, return_metadata=False, **kwargs):
            self.meter.counts['analysis'] += 1
            cl = np.full(len(alphas), np.nan if self.fail else .80)
            cd = np.full(len(alphas), .008)
            meta = [dict(source='XFOIL(test-double)', converged=not self.fail)] * len(alphas)
            return (cl, cd, cl / cd, meta) if return_metadata else (cl, cd, cl / cd)
        self.aero_patch = patch('src.optimization.multi_objective_env.aero_score_multi_coords', side_effect=aero)
        self.aero_patch.start()
        self.addCleanup(self.aero_patch.stop)
        self.env = self.factory(condition_pool=[c.condition_dict(self.p['evaluation']['requirements'][0])],
                                sample_condition_on_reset=False, condition_encoding_version='v5.1',
                                parameter_domain_mode='retrieval-local', local_trust_margin=.08,
                                standardize_parameter_observation=True, warm_start_database=str(self.library),
                                warm_start_ranking_mode='q-aligned', warm_start_top_k=5)
        self.addCleanup(self.env.close)

    def test_all_smoke_conditions_real_env_replay_selection_and_summary(self):
        plan = c.make_plan(c.smoke_conditions(self.p['evaluation']['requirements']),
                           self.env.warm_start_database.candidates, self.env.baseline_area, replicas=1)
        model = types.SimpleNamespace(num_timesteps=151552,
                                      predict=lambda obs, deterministic: (np.zeros(14, dtype=np.float32), None))
        records = []
        for slot in plan:
            start = runner.prepare_start(self.env, slot, self.meter)
            self.assertEqual(start['status'], 'ready')
            before = self.meter.counts['analysis']
            obs, info = runner.reset_from_frozen(self.env, slot, start)
            self.assertEqual(before, self.meter.counts['analysis'])
            self.assertEqual(len(obs), 29)
            masks = (obs[-3], obs[-1])
            row = slot['condition']
            self.assertEqual(masks, (float(row['minimum_thickness_ratio'] is not None), float(row['maximum_thickness_ratio'] is not None)))
            for seed in (0, 1, 2):
                result = runner.run_trajectory(self.env, model, seed, slot, start, self.meter)
                self.assertEqual(result['attempts'], 8)
                self.assertEqual(result['solver_calls'], 8)
                self.assertEqual(result['selected']['step'], 0)
                self.assertEqual(result['initial'], start['initial'])
                records.append(result)
        flat, summary = c.summarize(records, 27)
        self.assertEqual(len(flat), 27)
        self.assertEqual(summary['all']['n_completed_trajectories'], 27)

    def test_failed_starts_retry_then_keep_three_failed_policy_cells(self):
        slot = c.make_plan(self.p['evaluation']['requirements'][:1], self.env.warm_start_database.candidates,
                           self.env.baseline_area, replicas=1)[0]
        self.fail = True
        start = runner.prepare_start(self.env, slot, self.meter)
        self.assertEqual(start['status'], 'no_valid_start')
        self.assertEqual(len(start['attempts']), 15)
        self.assertEqual(start['solver_calls'], 15)
        rows = [c.flat_row(runner.run_trajectory(self.env, None, seed, slot, start, self.meter)) for seed in (0, 1, 2)]
        summary = c.group_summary(rows)
        self.assertEqual(summary['n_planned'], 3)
        self.assertEqual(summary['final_task_feasible_rate_all_planned'], 0.)

    def test_invalid_geometry_uses_attempt_but_no_solver(self):
        bad = self.env.baseline.copy()
        bad[:7] = -1.
        bad[7:] = 1.
        before = self.meter.counts['analysis']
        objectives = self.env._evaluate_params(bad)
        self.assertFalse(objectives['geometry_valid'])
        self.assertEqual(before, self.meter.counts['analysis'])

    def test_entrypoint_smoke_formal_resume_and_offline_summary(self):
        # Small two-condition fixture tests control flow; the nine-group test above
        # independently covers all real masks/tasks. Only temporary output is used.
        p = copy.deepcopy(self.p)
        rows = self.p['evaluation']['requirements']
        p['evaluation']['requirements'] = [rows[0], next(r for r in rows if c.support(r) == 'expanded')]
        reference = dict(cl=self.env.baseline_cl, ld=self.env.baseline_ld, area=self.env.baseline_area)
        inputs = dict(source_sha256=runner.source_check(), baseline_reference=reference,
                      fixture='synthetic solver and zero-action model, not scientific results')
        models = {seed: types.SimpleNamespace(num_timesteps=151552,
                   predict=lambda obs, deterministic: (np.zeros(14, dtype=np.float32), None)) for seed in c.SEEDS}
        prepared = (p, self.library, self.env.warm_start_database, self.env.baseline_area, inputs, models, [])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'formal'
            train_stub = types.ModuleType('train_rl')
            train_stub.make_env = self.factory
            def invoke(mode, resume=False):
                argv = ['eval', '--mode', mode, '--output', str(output)] + (['--resume'] if resume else [])
                with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
                    runner.main()
            with patch.object(runner, 'inspect_inputs', return_value=prepared), patch.dict(sys.modules, {'train_rl': train_stub}):
                invoke('smoke')
                invoke('evaluate')
                paths = sorted((output / 'trajectories').glob('*.json'))
                self.assertEqual(len(paths), 18)
                before = {str(path): c.sha(path) for path in paths}
                invoke('evaluate', resume=True)
                self.assertEqual(before, {str(path): c.sha(path) for path in paths})
                # Simulate interruption by removing one complete synthetic result.
                paths[-1].unlink()
                with self.assertRaises(ValueError):
                    invoke('summarize')
                invoke('evaluate', resume=True)
                invoke('summarize')
                summary = c.read_json(output / 'evaluation_summary.json')
                self.assertTrue(summary['complete'])
                self.assertEqual(summary['groups']['all']['n_planned'], 18)
                self.assertFalse((output / 'RUNNING.lock').exists())
                manifest = c.read_json(output / 'evaluation_manifest.json')
                manifest['inputs']['fixture'] = 'changed'
                c.atomic_json(output / 'evaluation_manifest.json', manifest)
                with self.assertRaises(ValueError):
                    invoke('evaluate', resume=True)


if __name__ == '__main__':
    unittest.main()
