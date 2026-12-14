"""Frozen-PPO evaluation of committed fixed/guided LLM-screening pools.

No training calls. Reuses the source-locked V5.1 environment, online verifier,
selection rule and trajectory runner. Both arms are scored against the original
request, including when the shared LLM parser made a numerical mistake.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import v5_1_evaluation_core as core
from scripts import evaluate_v5_1_generalization as old
from scripts import run_v5_1_llm_screening as llm
from src.requirements import llm_screening_v5_1 as screening


def screening_inputs(folder):
    manifest = core.read_json(folder/'manifest.json')
    if core.digest({k:v for k,v in manifest.items() if k != 'binding'}) != manifest['binding']:
        raise ValueError('Screening manifest digest mismatch')
    if manifest['protocol_sha256'] != core.PROTOCOL_HASH or manifest['library_sha256'] != core.LIBRARY_HASH:
        raise ValueError('Screening protocol/library mismatch')
    if manifest['training_sources'] != old.source_check():
        raise ValueError('Frozen source changed since screening')
    if manifest['screening_sources'] != {f:core.sha(ROOT/f) for f in llm.FILES}:
        raise ValueError('Screening source changed since screening')
    records = []
    for case in manifest['cases']:
        f = folder/'records'/f"{case['case_id']}.json"
        if not f.is_file():
            raise ValueError('Screening is incomplete: '+case['case_id'])
        record = core.load_record(f, manifest['binding'])
        if record['case_id'] != case['case_id'] or core.digest(record['original_condition']) != core.digest(case['condition']):
            raise ValueError('Screening record case/condition mismatch')
        if case['category'] == 'complete':
            records.append(record)
    if not records:
        raise ValueError('No complete numerical requests to evaluate')
    return manifest, records


def make_jobs(records, candidates, replicas):
    jobs = []
    for record in records:
        for arm in ('fixed', 'guided'):
            row = record['compilation'].get('condition')
            ready = record[arm]['status'] == 'ready'
            if ready:
                if row is None or len(record[arm]['pool_ids']) != screening.TOP_K:
                    raise ValueError('A complete benchmark request must supply a verified five-candidate pool')
                slots = screening.pool_plan(row, record[arm]['pool_ids'], candidates, replicas)
            else:
                slots = [None]*replicas
            for replica, slot in enumerate(slots):
                for seed in core.SEEDS:
                    jobs.append(dict(job_id=f"{record['case_id']}__{arm}__r{replica}__s{seed}",
                                     case_id=record['case_id'], arm=arm, replica=replica, seed=seed,
                                     screening_status=record[arm]['status'], slot=slot,
                                     original_condition=record['original_condition'],
                                     numeric_exact=record['numeric_exact']))
    return jobs


def summarize(output):
    manifest = core.read_json(output/'manifest.json')
    if core.digest({k:v for k,v in manifest.items() if k!='binding'}) != manifest['binding']:
        raise ValueError('Manifest digest mismatch')
    records = []
    for job in manifest['jobs']:
        f = output/'records'/f"{job['job_id']}.json"
        if f.exists():
            records.append(core.load_record(f, manifest['binding']))
    totals = dict(planned=len(manifest['jobs']), completed_records=len(records),
                  pending=len(manifest['jobs'])-len(records), ppo_retrained=False, arms={})
    for arm in ('fixed', 'guided'):
        planned = sum(j['arm']==arm for j in manifest['jobs'])
        done = [r for r in records if r['arm']==arm]
        valid = [r for r in done if r.get('selected_original')]
        feasible = sum(r['selected_original']['task_feasible'] for r in valid)
        totals['arms'][arm] = dict(planned=planned, recorded=len(done), successful_trajectories=len(valid),
            screening_or_initialization_failures=sum(r['status']!='completed' for r in done),
            feasibility_rate_all_planned=feasible/planned if len(done)==planned else None,
            feasible_completed_count=feasible,
            mean_Q_successful_only=sum(r['selected_original']['design_score'] for r in valid)/len(valid) if valid else None,
            mean_refinement_calls_recorded=sum(r.get('solver_calls',0) for r in done)/len(done) if done else None)
    # Cases, starts and training seeds are nested/repeated; aggregate within case
    # before computing paired differences. Do not treat 1296 rows as IID.
    case_rows = []
    for case_id in sorted(set(j['case_id'] for j in manifest['jobs'])):
        values = {}
        for arm in ('fixed','guided'):
            jobs = [j for j in manifest['jobs'] if j['case_id']==case_id and j['arm']==arm]
            done = [r for r in records if r['case_id']==case_id and r['arm']==arm]
            if len(done)!=len(jobs):
                continue
            valid = [r for r in done if r.get('selected_original')]
            values[arm] = dict(feasibility=sum(r['selected_original']['task_feasible'] for r in valid)/len(jobs),
                               Q=sum(r['selected_original']['design_score'] for r in valid)/len(jobs) if len(valid)==len(jobs) else None,
                               solver_calls=sum(r.get('solver_calls',0) for r in done)/len(jobs))
        if len(values)==2:
            case_rows.append(dict(case_id=case_id,
                guided_minus_fixed_feasibility=values['guided']['feasibility']-values['fixed']['feasibility'],
                guided_minus_fixed_Q=(values['guided']['Q']-values['fixed']['Q'])
                    if all(values[a]['Q'] is not None for a in values) else None,
                guided_minus_fixed_calls=values['guided']['solver_calls']-values['fixed']['solver_calls']))
    totals['complete_paired_cases'] = len(case_rows)
    totals['cost_scope'] = 'Refinement calls; shared initialization and LLM costs reported in their own records.'
    totals['uncertainty'] = 'Case-level paired point estimates; no IID trajectory confidence intervals.'
    core.atomic_json(output/'summary.json', totals)
    core.write_csv(output/'paired_case_results.csv', case_rows)
    core.write_csv(output/'trajectory_results.csv', [dict(job_id=r['job_id'], arm=r['arm'], case_id=r['case_id'],
        seed=r['seed'], replica=r['replica'], status=r['status'], numeric_exact=r['numeric_exact'],
        initial_Q=r.get('initial_original',{}).get('design_score'), selected_Q=r.get('selected_original',{}).get('design_score'),
        task_feasible=r.get('selected_original',{}).get('task_feasible'), solver_calls=r.get('solver_calls',0)) for r in records])
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('check','smoke','run','summarize'), default='check')
    parser.add_argument('--screening-root', default='results_v5/llm_screening_v5_1')
    parser.add_argument('--protocol', default='results_v5/protocol_v5_1/task_aware_protocol_v5_1.json')
    parser.add_argument('--training-root', default='results_v5/training_v5_1')
    parser.add_argument('--models-root', default='models_v5/training_v5_1')
    parser.add_argument('--xfoil', default='xfoil.exe')
    parser.add_argument('--output', default='results_v5/llm_screening_v5_1_ppo')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.offline and args.mode!='check':
        parser.error('--offline is only valid for check')
    output = llm.path(args.output)
    if args.mode=='summarize':
        print(json.dumps(summarize(output), indent=2))
        return
    p, library, db, area, inputs, models, missing = old.inspect_inputs(args)
    screen_folder = llm.path(args.screening_root)
    if not (screen_folder/'manifest.json').exists() and args.mode=='check':
        print(json.dumps(dict(screening_ready=False, runtime_ready=False, missing=missing,
                             frozen_sources_verified=True, ppo_training_required=False), indent=2))
        return
    screen_manifest, records = screening_inputs(screen_folder)
    if args.mode=='smoke':
        groups, selected = set(), []
        for record in records:
            r = record['original_condition']
            key = (r['task'], core.support(r))
            if key not in groups:
                selected.append(record)
                groups.add(key)
        records = selected
        output = output.with_name(output.name+'_smoke')
    jobs = make_jobs(records, db.candidates, 1 if args.mode=='smoke' else 3)
    if args.mode=='check':
        print(json.dumps(dict(screening_ready=True, cases=len(records), planned_trajectories=len(jobs),
                             runtime_ready=not args.offline and not missing, missing=missing,
                             models_loaded=len(models), ppo_training_required=False), indent=2))
        return
    # Bind content rather than local paths, so a copied run stays verifiable.
    manifest = dict(version=screening.VERSION, mode=args.mode, inputs=inputs, jobs=jobs,
                    screening_binding=screen_manifest['binding'],
                    screening_record_hashes={r['case_id']:core.digest(r) for r in records},
                    runner_sha256=core.sha(Path(__file__)),
                    score_reference=screening.REFERENCE,
                    evaluation='Original numerical requirement; frozen policy; shared verified start cache')
    smoke_binding = core.digest(dict(inputs=inputs, screening_binding=screen_manifest['binding'],
                                     runner_sha256=manifest['runner_sha256']))
    if args.mode=='run':
        certificate = core.read_json(output.with_name(output.name+'_smoke')/'smoke_pass.json')
        if certificate.get('binding')!=smoke_binding or not certificate.get('passed'):
            raise ValueError('Run a passing PPO smoke with the same screening records, code and model inputs first')
    manifest['binding'] = core.digest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    with old.run_lock(output):
        target = output/'manifest.json'
        if target.exists():
            if not args.resume or core.canonical(core.read_json(target))!=core.canonical(manifest):
                raise ValueError('Existing evaluation requires --resume and identical inputs')
        else:
            core.atomic_json(target, manifest)
        if all((output/'records'/f"{j['job_id']}.json").exists() for j in jobs):
            report = summarize(output)
            if args.mode=='smoke':
                core.atomic_json(output/'smoke_pass.json', dict(binding=smoke_binding,
                    passed=report['pending']==0 and any(a['successful_trajectories'] for a in report['arms'].values())))
            print(json.dumps(report, indent=2))
            return
        meter = old.SolverMeter(old.project_path(args.xfoil))
        env = None
        try:
            with meter.track():
                env = old.create_env(p, library, inputs['baseline_reference'])
                for job in jobs:
                    target = output/'records'/f"{job['job_id']}.json"
                    if target.exists():
                        core.load_record(target, manifest['binding'])
                        continue
                    if job['slot'] is None:
                        result = dict(status='screening_failed', solver_calls=0)
                    else:
                        slot = job['slot']
                        start_id = core.digest(slot)
                        start_path = output/'starts'/f'{start_id}.json'
                        if start_path.exists():
                            start = core.load_record(start_path, manifest['binding'])
                        else:
                            start = old.prepare_start(env, slot, meter)
                            core.save_record(start_path, start, manifest['binding'])
                        result = old.run_trajectory(env, models[job['seed']], job['seed'], slot, start, meter)
                        if result['status']=='completed':
                            truth = job['original_condition']
                            initial_objectives = start['reset_info']['objectives']
                            selected_step = result['selected']['step']
                            selected_objectives = (initial_objectives if selected_step==0 else
                                next(x['objectives'] for x in result['trajectory'] if x['step']==selected_step))
                            result['initial_original'] = core.metrics(initial_objectives, truth, env.baseline_area,
                                                                      result['initial']['params'])
                            result['selected_original'] = core.metrics(selected_objectives, truth, env.baseline_area,
                                                                       result['selected']['params'], step=selected_step)
                    result.update({k:job[k] for k in ('job_id','case_id','arm','seed','replica','numeric_exact')})
                    core.save_record(target, result, manifest['binding'])
                    print('Completed', job['job_id'], result['status'], flush=True)
        finally:
            if env is not None:
                env.close()
            core.atomic_json(output/'sessions'/f'{time.time_ns()}.json', meter.snapshot())
            summarize(output)
    report = summarize(output)
    if args.mode=='smoke':
        core.atomic_json(output/'smoke_pass.json', dict(binding=smoke_binding,
            passed=report['pending']==0 and any(a['successful_trajectories'] for a in report['arms'].values())))
    print(json.dumps(report, indent=2))


if __name__=='__main__':
    main()
