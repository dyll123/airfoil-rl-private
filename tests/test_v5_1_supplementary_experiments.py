"""Solver-free checks of budget accounting, geometric identity and pool selection."""
import copy, csv, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import unittest
import tempfile
from scripts import analyze_v5_1_call_efficiency as analysis
from scripts import evaluate_v5_1_cold_start as cold
from scripts import evaluate_v5_1_representative_polars as polars
from scripts import evaluate_v5_1_independent_language as language
from scripts import v5_1_evaluation_core as core

def design(q,feasible=True,violation=0):
    return dict(design_score=q,task_feasible=feasible,selection_tier=3 if feasible else 2,
                normalized_violation=violation,geometry_valid=True,aero_valid=True)

def record(initial, steps):
    cumulative=0;trajectory=[]
    for d,n in steps:
        cumulative+=n
        trajectory.append(dict(design=d,solver_calls=n,cumulative_solver_calls=cumulative))
    return dict(initial=initial,trajectory=trajectory,solver_calls=cumulative,
                selected=core.select_best([initial]+[x[0] for x in steps]))

def test_actual_calls_include_failed_evaluation_and_skip_geometry_rejection():
    initial=design(40)
    invalid=dict(design(-50,False,10),selection_tier=-1,geometry_valid=False,aero_valid=False)
    r=record(initial,[(invalid,0),(design(39,False,1),1),(design(47),1)])
    m=analysis.trajectory_metrics(r,targets=[45])
    assert m['q'][:3]==[40,40,47]
    assert m['hitcalls']==[2]
    assert m['used'][40]==2 and m['attainment'][0,40]==1

def test_feasibility_is_required_and_initial_success_costs_zero():
    r=record(design(49,False,1),[(design(46),1)])
    assert analysis.trajectory_metrics(r,[47])['hitcalls']==[None]
    assert analysis.trajectory_metrics(record(design(48),[]),[47])['hitcalls']==[0]

def test_call_counter_corruption_is_detected():
    r=record(design(40),[(design(45),1)]);r['trajectory'][0]['cumulative_solver_calls']=2
    with unittest.TestCase().assertRaisesRegex(ValueError, "cumulative"):
        analysis.trajectory_metrics(r)


def test_unspent_budget_with_a_multi_call_step_and_a_free_step():
    r = record(design(40), [(design(46), 3), (design(47), 0), (design(48), 2)])
    metrics = analysis.trajectory_metrics(r, [40, 47, 48, 50])
    assert metrics["q"][:6] == [40, 40, 40, 47, 47, 48]
    assert metrics["used"][:6] == [0, 0, 0, 3, 3, 5]
    assert metrics["hitcalls"] == [0, 3, 5, None]
    assert metrics["attainment"][:, 3].tolist() == [1., 1., 0., 0.]
    for invalid in [-1, 1.5, True]:
        r["trajectory"][0]["solver_calls"] = invalid
        with unittest.TestCase().assertRaises(ValueError):
            analysis.trajectory_metrics(r)


def test_bootstrap_retains_identical_seed_condition_pairing():
    m=np.arange(2*4*3).reshape(2,4,3)
    weights=np.random.default_rng(1).multinomial(4,[.25]*4,size=100)/4
    a=analysis.crossed_bootstrap(m,weights,7)
    b=analysis.crossed_bootstrap(m,weights,7)
    assert np.array_equal(a,b)

def test_fixed_start_uses_baseline_and_one_candidate_only():
    params=np.arange(14,dtype=np.float32)/100
    env=SimpleNamespace(baseline=params,active_param_low=params-np.float32(.08),active_param_high=params+np.float32(.08))
    def prepare(e,slot,m):
        assert len(slot['candidate_order'])==1
        assert slot['candidate_order'][0]['candidate']['params']==params.tolist()
        return dict(status='ready',initial={'params':params.tolist()})
    with patch.object(cold.g,'prepare_start',side_effect=prepare):
        assert cold.prepare_fixed(env,{'slot_id':'cold_000'},None)['initialization_kind']=='fixed_NACA2412_CST'

def test_polar_coordinates_are_training_solver_coordinates():
    from src.optimization.multi_objective_env import MultiObjectiveAirfoilEnv
    env=MultiObjectiveAirfoilEnv.__new__(MultiObjectiveAirfoilEnv)
    env.n_weights=7;env.cst_order=6;env.coord_points_per_side=121
    u,l=env._fit_baseline_naca2412();params=np.r_[u,l].astype(np.float32)
    coordinates=polars.coords_for_params(params)
    assert coordinates.shape==(241,2)
    assert np.array_equal(coordinates,env._coords_for_solver(params))

def test_polar_plan_is_paired_and_complete():
    cases=[dict(task=str(i),slot_id=str(i),seed=0,initial=dict(params=[0]*14,cl=1,cd=.01,ld=100),
                selected=dict(params=[1]*14,cl=1,cd=.009,ld=111)) for i in range(6)]
    plan=polars.cases_plan(cases)
    assert len(plan)==348 and len({r['case_id'] for r in plan})==348
    assert sum(r['alpha']==4. for r in plan)==12

def fake_tools():
    items=[]
    for i in range(7):
        params=np.zeros(14);params[0]=i*.1
        candidate=SimpleNamespace(params=params,maximum_thickness_ratio=.1+i*.005)
        items.append(SimpleNamespace(candidate=candidate,design_score=49-i*.05,task_feasible=True))
    return SimpleNamespace(lookup={str(i):s for i,s in enumerate(items)},references={'ref':items[0]},
                           scale=np.ones(14),mean_q_floor=48.4)

def test_oracle_can_choose_different_pool_for_geometric_diversity():
    tools=fake_tools();gold=dict(preference_kind='diversity',reference_candidate_id=None,preferred_thickness=None)
    result=language.oracle_pool(tools,gold)
    assert result!=['0','1','2','3','4']
    assert language.preference_metrics(result,tools,gold)['mean_pairwise_CST']>language.preference_metrics(['0','1','2','3','4'],tools,gold)['mean_pairwise_CST']

def test_oracle_reference_and_quality_floor_are_both_enforced():
    tools=fake_tools();gold=dict(preference_kind='reference',reference_candidate_id='ref',preferred_thickness=None)
    result=language.oracle_pool(tools,gold)
    assert result==['0','1','2','3','4']
    assert language.preference_metrics(result,tools,gold)['mean_Q']>=tools.mean_q_floor

def test_blank_collection_is_not_a_test_dataset():
    with tempfile.TemporaryDirectory() as folder:
        tmp_path=Path(folder)
        file=tmp_path/'requests.csv';file.write_text('request_id,author_id,request_text,independent_author,written_at\n',encoding='utf-8')
        gold=tmp_path/'gold.json';gold.write_text('{"cases": []}',encoding='utf-8')
        with unittest.TestCase().assertRaisesRegex(AssertionError,'20 independently authored'):
            language.load_and_validate(file,gold,SimpleNamespace(candidates=[]))

def load_tests(loader,tests,pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(f) for name,f in sorted(globals().items()) if name.startswith('test_') and callable(f))

if __name__=='__main__':unittest.main()
