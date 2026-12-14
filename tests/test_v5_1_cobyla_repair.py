"""Regression tests for local bounds, evaluated precision and COBYLA-only resume."""
from pathlib import Path
from contextlib import redirect_stdout
import copy
import io
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests import test_v5_1_baselines as baseline_tests
from scripts import repair_v5_1_cobyla as repair
from scripts import evaluate_v5_1_baselines as b
from scripts import evaluate_v5_1_generalization as g
from scripts import v5_1_evaluation_core as c

class RepairTests(unittest.TestCase):
    setUp = baseline_tests.RealEnvironmentBaselineTests.setUp

    def slots(self):
        return b.smoke_plan(c.make_plan(self.protocol['evaluation']['requirements'],self.env.warm_start_database.candidates,self.env.baseline_area))

    def test_actual_scipy_all_nine_groups_use_active_bounds(self):
        outside_old=0
        for slot in self.slots():
            start=g.prepare_start(self.env,slot,self.meter)
            x0=np.asarray(start['initial']['params'])
            outside_old+=int(np.any(x0<self.env.param_low) or np.any(x0>self.env.param_high))
            before=self.meter.counts['analysis']
            record=repair.run_cobyla(self.env,slot,start,self.meter)
            repair.validate_corrected(record,start)
            self.assertEqual(self.meter.counts['analysis']-before,record['solver_calls'])
            self.assertEqual(record['initial'],start['initial'])
            self.assertTrue(0<record['attempts']<=40)
        self.assertGreater(outside_old,0,'Fixture must exercise expanded x0 outside old box')

    def test_optimizer_receives_x0_bounds_and_float32_duplicates_are_cached(self):
        slot=next(s for s in self.slots() if c.support(s['condition'])=='expanded')
        start=g.prepare_start(self.env,slot,self.meter)
        calls_before=self.meter.counts['analysis']
        def optimizer(fun,x0,**kwargs):
            lo=kwargs['bounds'].lb; hi=kwargs['bounds'].ub
            self.assertTrue(np.array_equal(lo,self.env.active_param_low))
            self.assertTrue(np.array_equal(hi,self.env.active_param_high))
            self.assertEqual(fun(x0),-start['initial']['design_score'])
            self.assertEqual(calls_before,self.meter.counts['analysis'])
            x=x0.copy(); x[0]+=.005
            fun(x); calls=self.meter.counts['analysis']
            fun(x+1e-12)
            kwargs['constraints'][0]['fun'](x)
            self.assertEqual(calls,self.meter.counts['analysis'])
            # Deliberately request an out-of-bound value: evaluated geometry stays in active bounds.
            fun(hi+1.)
            from types import SimpleNamespace
            return SimpleNamespace(success=True,status=0,message='test optimizer')
        with patch.object(b,'minimize',side_effect=optimizer):
            record=repair.run_cobyla(self.env,slot,start,self.meter)
        self.assertEqual(record['attempts'],2)
        repair.validate_corrected(record,start)

    def test_repair_entrypoints_preserve_random_and_resume_without_solver(self):
        plan=self.slots(); starts={}; randoms={}; hashes={}; source_records=[]
        for slot in plan:
            start=g.prepare_start(self.env,slot,self.meter)
            h=c.digest(start); starts[slot['slot_id']]=copy.deepcopy(start); hashes[slot['slot_id']]=h
            start['source_payload_sha256']=h
            for seed in c.SEEDS:
                r=b.run_random_trajectory(self.env,slot,start,self.meter,seed)
                randoms[slot['slot_id'],seed]=r
                source_records.append(copy.deepcopy(r))
        packages={n:'test' for n in ('numpy','scipy','gymnasium','matplotlib')}
        source=dict(manifest=dict(binding='synthetic',plan=plan),protocol=self.protocol,library=self.library,
            records=source_records,starts=starts,start_payload_hashes=hashes,
            baseline_reference=dict(cl=self.env.baseline_cl,ld=self.env.baseline_ld,area=self.env.baseline_area),
            summary=dict(unique_initialization_solver_calls=0),xfoil=ROOT/'fake_xfoil.exe',
            content_hashes={},inputs=dict(runtime=dict(packages=packages),generalization_content_sha256={}))
        old=dict(binding=repair.OLD_BINDING,inputs=dict(runtime=dict(packages=packages)))
        original_write=b.write_summary
        def quick_summary(output,manifest,data,*args):
            return original_write(output,manifest,data,100,20260912)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'repaired'
            def invoke(mode,resume=False):
                argv=['repair','--mode',mode,'--output',str(output)]+(['--resume'] if resume else [])
                with patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()): repair.main()
            with patch.object(b,'inspect_inputs',return_value=(source,[])),patch.object(repair,'load_previous',return_value=(old,randoms)),patch.object(g,'SolverMeter',return_value=self.meter),patch.object(g,'create_env',return_value=self.env),patch.object(b,'write_summary',side_effect=quick_summary),patch.object(b,'run_random_trajectory',side_effect=AssertionError('Must not rerun random')):
                invoke('smoke'); invoke('evaluate')
                paths=list((output/'trajectories').glob('*.json'))
                self.assertEqual(len(paths),36)
                before={p.name:c.sha(p) for p in paths}; calls=self.meter.counts['analysis']
                with patch.object(g,'create_env',side_effect=AssertionError('Complete resume must not start solver')):
                    invoke('evaluate',True)
                self.assertEqual(calls,self.meter.counts['analysis'])
                self.assertEqual(before,{p.name:c.sha(p) for p in paths})
                with patch.object(b,'load_source_generalization',return_value=source): invoke('summarize')
                self.assertEqual(c.read_json(output/'comparison_summary.json')['version'],repair.VERSION)
                # A stopped run leaves one cell pending; only that cell is recomputed.
                target=b.trajectory_path(output,b.METHOD_COBYLA,plan[0]['slot_id'])
                target.unlink()
                with patch.object(repair,'run_cobyla',wraps=repair.run_cobyla) as run:
                    invoke('evaluate',True)
                    self.assertEqual(run.call_count,1)
                unchanged=[p for p in paths if p!=target]
                self.assertTrue(all(c.sha(p)==before[p.name] for p in unchanged))

if __name__=='__main__': unittest.main()
