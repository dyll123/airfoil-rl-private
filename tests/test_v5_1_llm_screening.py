"""Offline contract tests; scripted LLM replies are not experimental results."""
import copy
import json
import io
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.protocol_fixture import protocol_inputs
from scripts import v5_1_evaluation_core as core
from scripts.run_v5_1_llm_screening import build_cases, selected_cases
from scripts import evaluate_v5_1_llm_screening as evaluation
from tests import test_v5_1_generalization as legacy_tests
from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase
from src.requirements import llm_screening_v5_1 as s
from src.requirements.models import ExtractionResponse
from src.requirements.v5 import V5_REQUIREMENT_SCHEMA_VERSION


def action(name, **args):
    return dict(action=name, arguments=args, rationale='Contract test')


class Replies:
    def __init__(self, replies):
        self.replies = iter(replies)

    def extract(self, *args, **kwargs):
        return ExtractionResponse(content=json.dumps(next(self.replies)), metadata={'test_only': True})


class ScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, lib, _ = protocol_inputs(cls)
        cls.db = TaskAwareRetrievalDatabase(lib, expected_params=14, require_current_bounds=False)
        cls.rows = cls.p['evaluation']['requirements']
        cls.cases = build_cases(cls.p, cls.db)

    def tools(self, row=None):
        return s.ScreeningTools(self.db.candidates, row or self.rows[0])

    def test_fixed_pools_match_existing_evaluator_all_72_conditions(self):
        for r in self.rows:
            old = core.make_plan([r], self.db.candidates, s.REFERENCE['area'], replicas=1)[0]
            ids = sorted(c['candidate']['naca'] for c in old['candidate_order'])
            self.assertEqual(ids, s.fixed_screen(r, self.db.candidates)['pool_ids'])

    def test_unknown_duplicate_and_unexposed_ids_rejected(self):
        t = self.tools()
        valid = [x.candidate.naca for x in t.shortlist[:5]]
        with self.assertRaises(ValueError):
            t.execute(action('finish', candidate_ids=valid))
        t.execute(action('screen', order='q'))
        for ids in [valid[:-1]+['INVENTED'], valid[:-1]+[valid[0]], valid[:1]]:
            with self.assertRaises(ValueError):
                t.execute(action('finish', candidate_ids=ids))
        self.assertEqual(t.execute(action('finish', candidate_ids=valid))['status'], 'ready')

    def test_llm_cannot_change_weights_or_constraints(self):
        row = copy.deepcopy(self.rows[0])
        t = self.tools(row)
        with self.assertRaises(ValueError):
            t.execute(action('screen', order='q', maximum_cl_error_rel=0.2))
        with self.assertRaises(ValueError):
            t.execute(action('relax', ld_weight=0.1))
        self.assertEqual(row, self.rows[0])

    def test_empty_set_requires_diagnosis_and_no_automatic_relaxation(self):
        r = next(c['condition'] for c in self.cases if c['category']=='empty')
        t = self.tools(r)
        t.execute(action('screen', order='q'))
        with self.assertRaises(ValueError):
            t.execute(action('finish', candidate_ids=[]))
        with self.assertRaises(ValueError):
            t.execute(action('clarify', question='Adjust lift tolerance?'))
        t.execute(action('diagnose'))
        result = t.execute(action('clarify', question='Adjust lift tolerance?'))
        self.assertEqual(result['status'], 'clarification')
        self.assertEqual(t.condition, r)

    def test_guided_loop_uses_feedback_and_rejects_hallucinated_ids(self):
        ids = [x.candidate.naca for x in self.tools().shortlist[:5]]
        planner = Replies([action('screen', order='q'), action('finish', candidate_ids=ids[:-1]+['FAKE']),
                           action('inspect', candidate_ids=ids), action('finish', candidate_ids=ids)])
        result = s.guided_screen('test', self.rows[0], self.db.candidates, planner)
        self.assertEqual(result['pool_ids'], sorted(ids))
        self.assertIn('error', result['events'][1]['observation'])

    def test_failed_planner_has_no_hidden_fixed_pool_fallback(self):
        planner = Replies([action('relax', target_cl=0.5)])
        result = s.guided_screen('test', self.rows[0], self.db.candidates, planner, max_rounds=1)
        self.assertEqual(result['status'], 'round_limit')
        self.assertEqual(result['pool_ids'], [])

    def test_benchmark_and_smoke_strata(self):
        self.assertEqual(len(self.cases), 90)
        smoke = selected_cases(self.cases, 'smoke')
        self.assertEqual(len(smoke), 12)
        self.assertEqual(len([c for c in smoke if c['category']=='complete']), 9)

    def test_expanded_conditions_compile_without_changing_values(self):
        for row in self.rows:
            mapping = dict(schema_version=V5_REQUIREMENT_SCHEMA_VERSION, task_profile=row['task'],
                profile_resolution='explicit', profile_candidates=[row['task']], profile_evidence=['test'],
                target_cl=row['target_cl'], maximum_cl_error_rel=row['maximum_cl_error_rel'],
                area_min=row['area_min_ratio']*s.REFERENCE['area'], area_max=row['area_max_ratio']*s.REFERENCE['area'],
                requested_ld_weight=row['ld_weight'], requested_area_weight=row['area_weight'],
                minimum_thickness_ratio=row['minimum_thickness_ratio'], maximum_thickness_ratio=row['maximum_thickness_ratio'],
                relaxation_priority=[], requested_operating_conditions=dict(alpha_deg=4., reynolds=1e6, mach=0.),
                missing_fields=[], conflicting_fields=[], unsupported_fields=[])
            result = s.compile_request('test', Replies([mapping]), s.domain_for_protocol(self.p))
            self.assertEqual(result['execution_status'], 'ready')
            self.assertTrue(s.numeric_match(result['condition'], row))

    def test_non_task_numeric_conflict_requires_clarification(self):
        # Build a complete valid extraction, then mark an unresolved target conflict.
        row = self.rows[0]
        mapping = dict(schema_version=V5_REQUIREMENT_SCHEMA_VERSION, task_profile=row['task'],
            profile_resolution='explicit', profile_candidates=[row['task']], profile_evidence=['test'],
            target_cl=row['target_cl'], maximum_cl_error_rel=row['maximum_cl_error_rel'],
            area_min=row['area_min_ratio']*s.REFERENCE['area'], area_max=row['area_max_ratio']*s.REFERENCE['area'],
            requested_ld_weight=row['ld_weight'], requested_area_weight=row['area_weight'],
            minimum_thickness_ratio=None, maximum_thickness_ratio=None, relaxation_priority=[],
            requested_operating_conditions=dict(alpha_deg=4., reynolds=1e6, mach=0.),
            missing_fields=[], conflicting_fields=['target_cl'], unsupported_fields=[])
        self.assertEqual(s.compile_request('test', Replies([mapping]), s.domain_for_protocol(self.p))['execution_status'], 'clarification')

    def test_pool_plan_preserves_condition_and_identical_pool_pairing(self):
        row = self.rows[0]
        ids = s.fixed_screen(row, self.db.candidates)['pool_ids']
        a = s.pool_plan(row, ids, self.db.candidates)
        b = s.pool_plan(row, list(reversed(ids)), self.db.candidates)
        self.assertEqual(core.digest(a), core.digest(b))
        self.assertEqual(a[0]['condition'], row)
        self.assertEqual(len(a), 3)

    def test_summary_uses_original_score_and_keeps_failures_in_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            jobs = [dict(job_id=f'{a}_{i}', case_id='one', arm=a) for a in ('fixed','guided') for i in range(2)]
            manifest = dict(jobs=jobs)
            manifest['binding'] = core.digest(manifest)
            core.atomic_json(out/'manifest.json', manifest)
            for job in jobs:
                success = job['job_id']!='guided_1'
                result = dict(**job, seed=0, replica=0, numeric_exact=False,
                              status='completed' if success else 'screening_failed', solver_calls=8 if success else 0)
                if success:
                    result.update(initial_original={'design_score':40.},
                                  selected_original={'design_score':45.,'task_feasible':True})
                core.save_record(out/'records'/f"{job['job_id']}.json", result, manifest['binding'])
            report = evaluation.summarize(out)
            self.assertEqual(report['arms']['guided']['feasibility_rate_all_planned'], .5)
            self.assertEqual(report['arms']['fixed']['mean_Q_successful_only'], 45.)

    def test_new_pools_real_environment_frozen_runner_resume(self):
        # Actual environment and trajectory runner; fake solver/model confined to
        # a temporary directory, never presented as aerodynamic/LLM evidence.
        factory = legacy_tests.real_factory()
        meter = types.SimpleNamespace(counts={'analysis':0})
        def aero(coords, *, alphas, return_metadata=False, **kwargs):
            meter.counts['analysis'] += 1
            cl, cd = np.full(len(alphas), .80), np.full(len(alphas), .008)
            metadata = [dict(source='XFOIL(test-double)', converged=True)]*len(alphas)
            return (cl,cd,cl/cd,metadata) if return_metadata else (cl,cd,cl/cd)
        row = copy.deepcopy(self.rows[0])
        # Match the fake evaluator's baseline area to the actual reference; this
        # is the same CST geometry, only aerodynamic coefficients are mocked.
        pool = s.fixed_screen(row, self.db.candidates)['pool_ids']
        record = dict(case_id='case_test', original_condition=row, numeric_exact=True,
                      compilation={'condition':row}, fixed={'status':'ready','pool_ids':pool},
                      guided={'status':'ready','pool_ids':list(reversed(pool))})
        with tempfile.TemporaryDirectory() as folder, patch('src.optimization.multi_objective_env.aero_score_multi_coords', side_effect=aero):
            env = factory(condition_pool=[core.condition_dict(row)], sample_condition_on_reset=False,
                          condition_encoding_version='v5.1', parameter_domain_mode='retrieval-local',
                          local_trust_margin=.08, standardize_parameter_observation=True,
                          warm_start_database=str(self.db.path),
                          warm_start_ranking_mode='q-aligned', warm_start_top_k=5)
            self.addCleanup(env.close)
            models = {seed:types.SimpleNamespace(num_timesteps=151552,
                       predict=lambda obs,deterministic:(np.zeros(14,dtype=np.float32),None)) for seed in core.SEEDS}
            inputs = dict(baseline_reference={'cl':env.baseline_cl,'area':env.baseline_area,'ld':env.baseline_ld},
                          fixture='fake solver/model, test only')
            prepared = (self.p, self.db.path, self.db,
                        env.baseline_area, inputs, models, [])
            output = Path(folder)/'run'
            def invoke(resume=False, mode='run'):
                argv = ['test','--mode',mode,'--output',str(output)] + (['--resume'] if resume else [])
                with patch.object(sys,'argv',argv), redirect_stdout(io.StringIO()):
                    evaluation.main()
            with patch.object(evaluation.old,'inspect_inputs',return_value=prepared), \
                 patch.object(evaluation,'screening_inputs',return_value=({'binding':'test'},[record])), \
                 patch.object(evaluation.old,'create_env',return_value=env):
                with self.assertRaises(FileNotFoundError):
                    invoke()
                invoke(mode='smoke')
                invoke()
                report = core.read_json(output/'summary.json')
                self.assertEqual(report['planned'],18)
                self.assertEqual(report['pending'],0)
                self.assertEqual(report['arms']['guided']['successful_trajectories'],9)
                hashes = {p.name:core.sha(p) for p in (output/'records').glob('*.json')}
                invoke(resume=True)
                self.assertEqual(hashes,{p.name:core.sha(p) for p in (output/'records').glob('*.json')})
                self.assertEqual(len(list((output/'starts').glob('*.json'))),3)


if __name__ == '__main__':
    unittest.main()
