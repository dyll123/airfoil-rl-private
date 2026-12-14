"""Repair V5.1 COBYLA bounds; reuse validated random records, rerun COBYLA only.

Original v1 sources/results remain unchanged for provenance. The corrected
search uses the environment's active episode bounds, which in retrieval-local
mode are x0 +/- .08 and are NOT intersected with the old baseline box.
"""
from __future__ import annotations
import argparse
import copy
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_v5_1_baselines as b
from scripts import evaluate_v5_1_generalization as g
from scripts import v5_1_evaluation_core as c

VERSION = 'v5.1-matched-baselines-1.1-active-bounds'
OLD_BINDING = '72848b8c7c51c7e1580a5fa07251e6c4ce33433bfe8057f2d35d0c58df44ff20'
# The migration reads an archived v1 run, not the current baseline implementation.
PREVIOUS_SOURCES = {
    "scripts/evaluate_v5_1_baselines.py": "212159466f3c69c779776b607a2e3c4d9b5b3a57e0942baa4c40aeef88ae3d4f",
    "scripts/run_v5_1_baselines.ps1": "61da4ff0a45d4235118aee795a7feb7d4939b8d23587c240b56a7aa8b48e9d9b",
}
FILES = ('scripts/repair_v5_1_cobyla.py', 'scripts/run_v5_1_cobyla_repair.ps1', *b.SCRIPT_FILES)

def repair_hashes():
    return {f:c.sha(ROOT/f) for f in FILES}

def load_previous(path, source):
    manifest=c.read_json(path/'evaluation_manifest.json')
    assert manifest['binding']==OLD_BINDING, 'Unexpected baseline source run'
    assert c.digest({k:v for k,v in manifest.items() if k!='binding'})==manifest['binding']
    if manifest["inputs"]["baseline_source_sha256"] != PREVIOUS_SOURCES:
        raise ValueError("Unexpected archived baseline version")
    assert manifest['inputs']['generalization_content_sha256']==source['content_hashes']
    assert manifest['inputs']['xfoil_sha256']==source['source_xfoil_sha256']
    assert c.canonical(manifest['plan'])==c.canonical(source['manifest']['plan'])
    records=b.collect_results(path,manifest)
    assert len(records)==864 and all(r['status']=='completed' for r in records)
    b.validate_shared_initials(records,source['starts'])
    randoms={}
    for r in records:
        if r['method']!=b.METHOD_RANDOM: continue
        assert r['source_start_payload_sha256']==source['start_payload_hashes'][r['slot_id']]
        assert 0<len(r['trajectory'])==r['attempts']<=40
        slot=next(s for s in manifest['plan'] if s['slot_id']==r['slot_id'])
        x=np.asarray(r['initial']['params'],dtype=np.float32)
        lo=x-np.float32(.08); hi=x+np.float32(.08)
        rng=np.random.default_rng(b.stable_random_seed(r['condition_id'],r['replica'],r['seed']))
        calls=0
        for i,t in enumerate(r['trajectory'],1):
            action=rng.uniform(-1,1,14).astype(np.float32)
            assert np.array_equal(action,np.asarray(t['action'],dtype=np.float32))
            x=np.clip(x+action*np.float32(.005),lo,hi)
            assert np.array_equal(x,np.asarray(t['design']['params'],dtype=np.float32))
            calls+=t['solver_calls']; assert calls==t['cumulative_solver_calls']
        assert calls==r['solver_calls']
        assert c.canonical(c.select_best([r['initial']]+[t['design'] for t in r['trajectory']]))==c.canonical(r['selected'])
        assert c.canonical(c.curve(r['initial'],r['trajectory']))==c.canonical(r['budget_curve'])
        randoms[r['slot_id'],r['seed']]=r
    assert len(randoms)==648
    return manifest,randoms

def run_cobyla(env, slot, start, meter):
    record = b.run_cobyla_trajectory(env, slot, start, meter)
    record["repair_version"] = VERSION
    validate_corrected(record, start)
    return record


def validate_corrected(record,start):
    assert c.canonical(record['initial'])==c.canonical(start['initial'])
    x0=np.asarray(start['initial']['params'],dtype=np.float32)
    lo=x0-np.float32(.08); hi=x0+np.float32(.08)
    assert np.array_equal(lo,record['local_lower']) and np.array_equal(hi,record['local_upper'])
    assert record['repair_version']==VERSION
    seen={x0.tobytes()}; calls=0
    for i,t in enumerate(record['trajectory'],1):
        x=np.asarray(t['design']['params'],dtype=np.float32)
        assert np.all(x>=lo) and np.all(x<=hi), 'Design outside episode bounds'
        assert x.tobytes() not in seen, 'Duplicate evaluated float32 design'
        seen.add(x.tobytes()); calls+=t['solver_calls']
        assert t['step']==i and t['cumulative_solver_calls']==calls
    assert len(record['trajectory'])==record['attempts']<=40 and calls==record['solver_calls']
    assert c.canonical(record['selected'])==c.canonical(c.select_best([record['initial']]+[t['design'] for t in record['trajectory']]))
    assert c.canonical(record['budget_curve'])==c.canonical(c.curve(record['initial'],record['trajectory']))

def validate_records(output,manifest,source,randoms):
    records=b.collect_results(output,manifest)
    for r in records:
        assert r['source_start_payload_sha256']==source['start_payload_hashes'][r['slot_id']]
        if r['method']==b.METHOD_RANDOM:
            assert c.canonical(r)==c.canonical(randoms[r['slot_id'],r['seed']]), 'Reused random payload changed'
        else: validate_corrected(r,source['starts'][r['slot_id']])
    return records

def summary(output,manifest,source,randoms):
    validate_records(output,manifest,source,randoms)
    b.write_summary(output,manifest,source,10000,20260912)
    path=output/'comparison_summary.json'; report=c.read_json(path)
    report.update(version=VERSION,repair=manifest['repair'])
    report['costs']['random_solver_calls_note']='historical v1 cost reused; no new random solver calls in this repair'
    c.atomic_json(path,report)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','smoke','evaluate','summarize'],default='check')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--protocol',default='results_v5/protocol_v5_1/task_aware_protocol_v5_1.json')
    parser.add_argument('--source-generalization',default='results_v5/generalization_v5_1')
    parser.add_argument('--source-baselines',default='results_v5/baselines_v5_1')
    parser.add_argument('--output',default='results_v5/baselines_v5_1_corrected')
    parser.add_argument('--xfoil',default='xfoil.exe')
    args=parser.parse_args()
    if args.offline and args.mode!='check': parser.error('--offline is check-only')
    output=b.project_path(args.output)
    if args.mode=='summarize':
        source=b.load_source_generalization(b.project_path(args.source_generalization),b.project_path(args.protocol))
        old,randoms=load_previous(b.project_path(args.source_baselines),source)
        manifest=c.read_json(output/'evaluation_manifest.json')
        assert c.digest({k:v for k,v in manifest.items() if k!='binding'})==manifest['binding']
        assert manifest['inputs']['repair_sources']==repair_hashes()
        assert manifest['inputs']['generalization_content_sha256']==source['content_hashes']
        assert manifest['repair']['previous_binding']==old['binding']
        with g.run_lock(output): summary(output,manifest,source,randoms)
        print('Summary complete:',output); return
    source,missing=b.inspect_inputs(args)
    old,randoms=load_previous(b.project_path(args.source_baselines),source)
    source['inputs'].update(repair_sources=repair_hashes(),previous_baseline_binding=old['binding'])
    if not args.offline:
        for name in ('numpy','scipy','gymnasium','matplotlib'):
            assert source['inputs']['runtime']['packages'][name]==old['inputs']['runtime']['packages'][name], f'Use original baseline environment: {name}'
    if args.mode=='check':
        print(dict(valid=True,runtime_ready=not args.offline and not missing,missing=missing,
                   reusable_random=648,cobyla_to_rerun=216,smoke_cobyla=9)); return
    plan=b.smoke_plan(source['manifest']['plan']) if args.mode=='smoke' else source['manifest']['plan']
    manifest=b.make_manifest(args.mode,plan,source,10000,20260912)
    manifest.pop('binding'); manifest['version']=VERSION
    manifest['repair']=dict(previous_binding=old['binding'],reused_random_payloads='unchanged; bound to this run; zero new random calls',
        cobyla='rerun all selected slots from source x0 using active_param_low/high; old COBYLA excluded',
        bounds='x0 +/- .08 in float32, exactly as PPO; no intersection with old baseline box')
    manifest['binding']=c.digest(manifest)
    if args.mode=='smoke': output=output.with_name(output.name+'_smoke')
    else:
        cert=c.read_json(output.with_name(output.name+'_smoke')/'smoke_pass.json')
        assert cert['passed'] and cert['input_binding']==manifest['input_binding'], 'Passing identical-input repair smoke required'
    assert output!=b.project_path(args.source_baselines) and output!=b.project_path(args.source_generalization)
    if output.exists() and any(output.iterdir()) and not args.resume: raise FileExistsError('Use --resume for existing output')
    output.mkdir(parents=True,exist_ok=True)
    with g.run_lock(output):
        mp=output/'evaluation_manifest.json'
        if mp.exists(): assert c.canonical(c.read_json(mp))==c.canonical(manifest), 'Resume manifest changed'
        else:
            assert not args.resume, 'Cannot resume without manifest'
            c.atomic_json(mp,manifest)
        validate_records(output,manifest,source,randoms)
        for slot in plan:
            for seed in c.SEEDS:
                path=b.trajectory_path(output,b.METHOD_RANDOM,slot['slot_id'],seed)
                if not path.exists(): c.save_record(path,randoms[slot['slot_id'],seed],manifest['binding'])
        pending=[s for s in plan if not b.trajectory_path(output,b.METHOD_COBYLA,s['slot_id']).exists()]
        if pending:
            os.environ['XFOIL_PATH']=str(source['xfoil']); os.environ.setdefault('MPLBACKEND','Agg')
            meter=g.SolverMeter(source['xfoil']); begun=time.perf_counter(); startup=None
            try:
                with meter.track():
                    before=meter.snapshot()
                    env=g.create_env(source['protocol'],source['library'],source['baseline_reference'])
                    startup={k:meter.counts[k]-before[k] for k in before}
                    try:
                        for i,slot in enumerate(pending,1):
                            start=copy.deepcopy(source['starts'][slot['slot_id']])
                            start['source_payload_sha256']=source['start_payload_hashes'][slot['slot_id']]
                            record=run_cobyla(env,slot,start,meter)
                            c.save_record(b.trajectory_path(output,b.METHOD_COBYLA,slot['slot_id']),record,manifest['binding'])
                            print(f"COBYLA REPAIR {i}/{len(pending)} slot={slot['slot_id']} attempts={record['attempts']}",flush=True)
                    finally: env.close()
            finally:
                c.atomic_json(output/'sessions'/f'{time.time_ns()}.json',dict(binding=manifest['binding'],seconds=time.perf_counter()-begun,
                    solver_processes=meter.snapshot(),startup=startup,xfoil_version_banner=meter.version_banner,
                    note='COBYLA-only repair session; reused random cost excluded; interrupted work included'))
        summary(output,manifest,source,randoms)
        if args.mode=='smoke': c.atomic_json(output/'smoke_pass.json',dict(passed=True,input_binding=manifest['input_binding'],
            cobyla_completed=9,reused_random=27,scope='bounds/accounting smoke; no tuning based on scores'))
    print('Complete:',output,flush=True)

if __name__=='__main__': main()
