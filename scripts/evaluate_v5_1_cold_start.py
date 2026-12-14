"""Fixed NACA 2412-CST deployment control; reuse frozen PPO and corrected COBYLA.

Separate output, immutable original training sources, resumable per-run records.
This evaluates the deployed initialization strategy (including its local domain),
not an independently cold-start-trained policy.
"""
from __future__ import annotations
import argparse, copy, os, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import v5_1_evaluation_core as c
from scripts import evaluate_v5_1_generalization as g

VERSION='v5.1-cold-start-1.0'

def build_plan(protocol, smoke=False):
    rows=protocol['evaluation']['requirements']
    if smoke:
        seen=set();rows=[r for r in rows if not ((r['task'],c.support(r)) in seen or seen.add((r['task'],c.support(r))))]
    return [dict(slot_id=f'cold_{i:03d}',condition=row,replica=0,reset_seed=20260914+i)
            for i,row in enumerate(rows)]

def prepare_fixed(env,slot,meter):
    params=env.baseline.copy()
    work=copy.deepcopy(slot)
    work['candidate_order']=[dict(rank=1,candidate=dict(naca='NACA2412_fixed_CST',family='naca4',params=params.tolist()))]
    start=g.prepare_start(env,work,meter)
    if start['status']=='ready':
        assert np.array_equal(np.asarray(start['initial']['params'],dtype=np.float32),params)
        assert np.array_equal(env.active_param_low,params-np.float32(.08))
        assert np.array_equal(env.active_param_high,params+np.float32(.08))
    start['initialization_kind']='fixed_NACA2412_CST'
    return start

def paired_initialization_effect(warm,cold,seed=20260914):
    """Pair the same policy seed and requirement; average warm-start replicas."""
    conditions=sorted({r['condition_id'] for r in cold})
    seeds=sorted({r['seed'] for r in cold})
    fields=('final_design_score','final_task_feasible','solver_calls')
    data=np.zeros((len(seeds),len(conditions),len(fields)))
    from scripts import v5_1_evaluation_core as core
    warm=[core.flat_row(r) for r in warm];cold=[core.flat_row(r) for r in cold]
    for si,s in enumerate(seeds):
        for ci,cond in enumerate(conditions):
            a=[r for r in warm if r['seed']==s and r['condition_id']==cond]
            b=[r for r in cold if r['seed']==s and r['condition_id']==cond]
            if not a or len(b)!=1:return dict(status='incomplete')
            for j,f in enumerate(fields):
                vals=[r[f] for r in a]+[b[0][f]]
                if any(v is None for v in vals):return dict(status='missing valid initial design; use all-planned feasibility totals')
                data[si,ci,j]=np.mean([float(r[f]) for r in a])-float(b[0][f])
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(10000):
        ss=rng.integers(len(seeds),size=len(seeds));cc=rng.integers(len(conditions),size=len(conditions))
        samples.append(data[np.ix_(ss,cc)].mean(axis=(0,1)))
    ci=np.quantile(samples,[.025,.975],axis=0)
    return dict(direction='retrieved minus fixed NACA2412',
        pairing='shared requirement and identical policy-seed axes; warm start replicas averaged inside each cell',
        fields={f:dict(mean=float(data[:,:,j].mean()),ci95=ci[:,j].tolist()) for j,f in enumerate(fields)})

def summarize(output,manifest,source,baseline):
    records=[];pending=[]
    for slot in manifest['plan']:
        for method,seeds in [('film-ppo',c.SEEDS),('cobyla',(0,))]:
            for seed in seeds:
                path=output/'trajectories'/f"{slot['slot_id']}__{method}__seed{seed}.json"
                if path.exists():records.append(c.load_record(path,manifest['binding']))
                else:pending.append(path.name)
    rows=[dict(c.flat_row(r),method=r['method']) for r in records]
    starts=[c.load_record(output/'starts'/f"{s['slot_id']}.json",manifest['binding'])
            for s in manifest['plan'] if (output/'starts'/f"{s['slot_id']}.json").exists()]
    c.write_csv(output/'evaluation_raw.csv',rows)
    report=dict(version=VERSION,planned=len(manifest['plan'])*4,completed=len(records),pending=len(pending),
        complete=not pending,unique_initialization_solver_calls=sum(s['solver_calls'] for s in starts),
        refinement_solver_calls=sum(r['solver_calls'] for r in records),
        cost_scope='initial verification counted once per shared slot; refinement excludes environment startup probes and smoke runs',
        interpretation='fixed-start deployment of retrieval-trained policies; each initialization defines its own x0 +/- 0.08 domain',
        groups={m:c.group_summary([r for r in rows if r['method']==m]) for m in ['film-ppo','cobyla']})
    if not pending and manifest['stage']=='evaluate':
        from scripts.analyze_v5_1_call_efficiency import load_archive
        wp,_=load_archive(source);wb,_=load_archive(baseline)
        report['warm_minus_cold']={
            'film-ppo':paired_initialization_effect(wp,[r for r in records if r['method']=='film-ppo']),
            'cobyla':paired_initialization_effect([r for r in wb if r['method']=='cobyla'],[r for r in records if r['method']=='cobyla'])}
    c.atomic_json(output/'summary.json',report)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','smoke','evaluate','summarize'],default='check')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--protocol',default='results_v5/protocol_v5_1/task_aware_protocol_v5_1.json')
    parser.add_argument('--models-root',default='models_v5/training_v5_1')
    parser.add_argument('--training-root',default='results_v5/training_v5_1')
    parser.add_argument('--source',default='results_v5/generalization_v5_1')
    parser.add_argument('--baselines',default='results_v5/baselines_v5_1_corrected')
    parser.add_argument('--xfoil',default='xfoil.exe')
    parser.add_argument('--output',default='results_v5/cold_start_v5_1')
    args=parser.parse_args()
    if args.offline and args.mode!='check':parser.error('--offline is for check only')
    source=g.project_path(args.source);baseline=g.project_path(args.baselines)
    root=g.project_path(args.output);root.mkdir(parents=True,exist_ok=True)
    if args.mode=='summarize':
        report=summarize(root,c.read_json(root/'evaluation_manifest.json'),source,baseline)
        print(c.canonical(report));return
    p,library,_,_,inputs,models,missing=g.inspect_inputs(args)
    original=c.read_json(source/'evaluation_manifest.json')
    assert c.digest({k:v for k,v in original.items() if k!='binding'})==original['binding']
    expected=original['inputs']
    for key,value in inputs['model_sha256'].items():
        assert value==expected['model_sha256'][key],f'Final checkpoint differs: {key}'
    if 'xfoil_sha256' in inputs:assert inputs['xfoil_sha256']==expected['xfoil_sha256'],'Use the original solver binary'
    assert c.sha(baseline/'evaluation_manifest.json'), 'Corrected baseline archive missing'
    if args.mode=='check':
        check=dict(offline=args.offline,ready=not missing,missing=missing,
            planned_conditions=72,planned_ppo_runs=216,planned_cobyla_runs=72,
            source_check_passed=True,available_hashes_match=True,
            expected_model_hashes=expected['model_sha256'],expected_solver_hash=expected['xfoil_sha256'])
        c.atomic_json(root/'preflight.json',check);print(c.canonical(check));return
    output=root/'smoke' if args.mode=='smoke' else root
    output.mkdir(parents=True,exist_ok=True)
    plan=build_plan(p,args.mode=='smoke')
    manifest=dict(version=VERSION,stage=args.mode,plan=plan,inputs=inputs,
        source_manifest_sha256=c.sha(source/'evaluation_manifest.json'),baseline_manifest_sha256=c.sha(baseline/'evaluation_manifest.json'),
        runner_sha256=c.sha(Path(__file__)),cobyla_sha256=c.sha(ROOT/'scripts/evaluate_v5_1_baselines.py'),
        fixed_geometry='environment baseline NACA2412 least-squares CST fit; same float32 coefficients for all requirements',
        local_domain='each start +/- 0.08',policy='frozen retrieval-trained FiLM-PPO, no retraining',
        stopping='PPO: 40 attempts / patience 8; COBYLA: corrected original tolerances and 40 unique new designs',
        failures='failed initialization remains in planned denominators; no fallback; backend outage leaves current work pending')
    manifest['binding']=c.digest(manifest)
    mp=output/'evaluation_manifest.json'
    if mp.exists():assert c.read_json(mp)==manifest,'Resume binding differs'
    else:c.atomic_json(mp,manifest)
    from scripts import evaluate_v5_1_baselines as baseline_code
    meter=g.SolverMeter(g.project_path(args.xfoil))
    with g.run_lock(output),meter.track():
        env=g.create_env(p,library,inputs['baseline_reference'])
        try:
            for slot in plan:
                sp=output/'starts'/f"{slot['slot_id']}.json"
                if sp.exists():start=c.load_record(sp,manifest['binding'])
                else:
                    start=prepare_fixed(env,slot,meter);c.save_record(sp,start,manifest['binding'])
                for method,seeds in [('film-ppo',c.SEEDS),('cobyla',(0,))]:
                    for seed in seeds:
                        path=output/'trajectories'/f"{slot['slot_id']}__{method}__seed{seed}.json"
                        if path.exists():c.load_record(path,manifest['binding']);continue
                        if method=='film-ppo':result=g.run_trajectory(env,models[seed],seed,slot,start,meter)
                        elif start['status']=='ready':result=baseline_code.run_cobyla_trajectory(env,slot,start,meter)
                        else:result=baseline_code.base_result(method,slot,start,seed)
                        result.update(method=method,initialization_kind='fixed_NACA2412_CST')
                        c.save_record(path,result,manifest['binding'])
                print(f"Completed {slot['slot_id']} ({slot['condition']['task']})",flush=True)
        finally:env.close()
    print(c.canonical(summarize(output,manifest,source,baseline)))

if __name__=='__main__':main()
