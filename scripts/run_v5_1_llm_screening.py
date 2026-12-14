"""Prepare/check/run a paired LLM-screening pilot without training PPO."""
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
from scripts.evaluate_v5_1_generalization import source_check, run_lock
from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase
from src.requirements.deepseek import DeepSeekConfig
from src.requirements import llm_screening_v5_1 as screening

FILES = ('src/requirements/llm_screening_v5_1.py', 'scripts/run_v5_1_llm_screening.py',
         'src/requirements/deepseek.py', 'src/requirements/v5.py',
         'src/requirements/schema.py', 'src/requirements/extractor.py',
         'src/requirements/models.py')


def path(value):
    p = Path(value)
    return (p if p.is_absolute() else ROOT / p).resolve()


def render_request(r, language='zh'):
    """Authored controlled requests, not a corpus of independently collected users."""
    area = screening.REFERENCE['area']
    labels = dict(glider='滑翔', cargo='载荷', cruise='巡航', general='通用',
                  high_lift='高升力', structural='结构')
    lower, upper = r['minimum_thickness_ratio'], r['maximum_thickness_ratio']
    if language == 'zh':
        return (f"请为{labels[r['task']]}需求筛选翼型（需求类别 {r['task']}）。"
                f"目标升力系数为 {r['target_cl']:.12f}，允许相对升力误差 {r['maximum_cl_error_rel']:.12f}。"
                f"单位弦长截面面积 A/c² 为 [{r['area_min_ratio']*area:.12f}, {r['area_max_ratio']*area:.12f}]。"
                f"升阻比与面积的目标权重分别为 {r['ld_weight']:.12f} 和 {r['area_weight']:.12f}。"
                + ('不设置厚度下限。' if lower is None else f'最大厚度比不得低于 {lower:.12f}。')
                + ('不设置厚度上限。' if upper is None else f'最大厚度比不得高于 {upper:.12f}。')
                + '工况为迎角 4 度、Re=1000000、Mach=0。以上数值均已确认，不允许自动放宽约束。')
    return (f"Select airfoils for the {r['task']} profile. Target CL is {r['target_cl']:.12f}, "
            f"with relative lift tolerance {r['maximum_cl_error_rel']:.12f}. "
            f"Unit-chord sectional area A/c^2 must be in [{r['area_min_ratio']*area:.12f}, "
            f"{r['area_max_ratio']*area:.12f}]. L/D and area weights are {r['ld_weight']:.12f} "
            f"and {r['area_weight']:.12f}. "
            + ('No lower thickness bound. ' if lower is None else f'Maximum thickness ratio must be at least {lower:.12f}. ')
            + ('No upper thickness bound. ' if upper is None else f'Maximum thickness ratio must be at most {upper:.12f}. ')
            + 'Use alpha=4 degrees, Re=1000000 and Mach=0. All numbers are confirmed; do not relax constraints.')


def build_cases(protocol, database):
    cases = []
    rows = protocol['evaluation']['requirements']
    for i, row in enumerate(rows):
        cases.append(dict(case_id=f'case_{i:03d}', category='complete', condition=copy.deepcopy(row),
                          expected_status='ready', request=render_request(row, 'zh' if i % 2 == 0 else 'en')))
    for task in ('glider', 'cargo', 'cruise', 'general', 'high_lift', 'structural'):
        row = next(r for r in rows if r['task'] == task)
        cases.append(dict(case_id=f'missing_{task}', category='missing', condition=None,
                          expected_status='clarification', request=f'请为 {task} 类型筛选翼型，具体升力目标与面积范围尚未确定，请先给出需要确认的条件。'))
        cases.append(dict(case_id=f'unsupported_{task}', category='unsupported', condition=None,
                          expected_status='rejected', request=render_request(row).replace('Mach=0', 'Mach=0.3')))
        # Retain the original valid numerical envelope; use a very tight lift
        # tolerance to create an actually empty feasible set, verified below.
        empty = copy.deepcopy(row)
        empty['condition_id'] = 'empty_' + task
        empty['maximum_cl_error_rel'] = 1e-6
        if screening.fixed_screen(empty, database.candidates)['pool_ids']:
            raise ValueError('Constructed empty-set case is not empty')
        cases.append(dict(case_id='empty_' + task, category='empty', condition=empty,
                          expected_status='clarification', request=render_request(empty)))
    return cases


def selected_cases(cases, mode, limit=None):
    if mode == 'smoke':
        selected, groups = [], set()
        for c in cases:
            if c['category'] != 'complete':
                continue
            key = (c['condition']['task'], core.support(c['condition']))
            if key not in groups:
                groups.add(key)
                selected.append(c)
        selected += [next(c for c in cases if c['category'] == cat) for cat in ('missing', 'unsupported', 'empty')]
    else:
        selected = cases
    return selected[:limit] if limit is not None else selected


def bound_manifest(args, protocol, library, cases, config=None):
    result = dict(version=screening.VERSION, stage=args.mode, cases=cases,
                  protocol_sha256=core.sha(path(args.protocol)), library_sha256=core.sha(library),
                  reference=screening.REFERENCE, training_sources=source_check(),
                  screening_sources={f: core.sha(ROOT/f) for f in FILES},
                  design=dict(arms=['fixed', 'guided'], shared_compilation=True, frozen_ppo=True,
                              k=screening.TOP_K, shortlist=screening.SHORTLIST, max_rounds=screening.MAX_ROUNDS,
                              no_constraint_relaxation=True, request_corpus='authored controlled pilot',
                              ground_truth_hidden_from_llm=True, online_aerodynamics=False),
                  api_configuration=config.safe_dict() if config else None)
    result['binding'] = core.digest(result)
    return result


def summarize(output):
    manifest = core.read_json(output/'manifest.json')
    binding = manifest['binding']
    if core.digest({k:v for k,v in manifest.items() if k != 'binding'}) != binding:
        raise ValueError('Manifest hash mismatch')
    records = []
    for case in manifest['cases']:
        f = output/'records'/f"{case['case_id']}.json"
        if f.exists():
            records.append(core.load_record(f, binding))
    totals = dict(planned=len(manifest['cases']), completed=len(records), pending=len(manifest['cases'])-len(records),
                  online_aerodynamics_run=False, ppo_trained=False, arms={})
    for arm in ('fixed', 'guided'):
        ready = [r for r in records if r[arm]['status'] == 'ready']
        complete = [r for r in records if r['category'] == 'complete']
        totals['arms'][arm] = dict(ready=len(ready),
            status_correct=sum(r[arm]['status'] == r['expected_status'] for r in records),
            numeric_exact=sum(r['numeric_exact'] is True for r in complete),
            complete_request_count=len(complete),
            feasible_pools_against_original=sum(r[arm].get('metrics', {}).get('feasible_count', 0) == screening.TOP_K
                for r in complete if r[arm]['status'] == 'ready'),
            mean_offline_pool_Q=(sum(r[arm]['metrics']['mean_Q'] for r in ready if r[arm].get('metrics')) /
                sum(bool(r[arm].get('metrics')) for r in ready)) if any(r[arm].get('metrics') for r in ready) else None)
    paired = [r for r in records if r['category'] == 'complete' and r['numeric_exact'] and
              r['fixed']['status'] == r['guided']['status'] == 'ready']
    totals['paired_exact_requests'] = len(paired)
    totals['changed_pools'] = sum(set(r['fixed']['pool_ids']) != set(r['guided']['pool_ids']) for r in paired)
    totals['mean_pool_overlap_fraction'] = (sum(len(set(r['fixed']['pool_ids']) & set(r['guided']['pool_ids']))/screening.TOP_K
                                                for r in paired)/len(paired)) if paired else None
    totals['usage'] = dict(api_calls=0, prompt_tokens=0, completion_tokens=0, api_seconds=0.)
    for r in records:
        for event in r['compilation']['events'] + r['guided'].get('events', []):
            u = event['metadata'].get('usage') or {}
            totals['usage']['api_calls'] += 1
            for k in ('prompt_tokens', 'completion_tokens'):
                totals['usage'][k] += u.get(k, 0) or 0
            totals['usage']['api_seconds'] += event['seconds']
    totals['usage']['scope'] = 'committed cases; partial/error API calls remain in events/ for cost audit'
    core.atomic_json(output/'summary.json', totals)
    core.write_csv(output/'comparison.csv', [dict(case_id=r['case_id'], category=r['category'],
        numeric_exact=r['numeric_exact'], expected_status=r['expected_status'],
        fixed_status=r['fixed']['status'], guided_status=r['guided']['status'],
        fixed_pool='|'.join(r['fixed']['pool_ids']), guided_pool='|'.join(r['guided']['pool_ids']),
        fixed_Q=r['fixed'].get('metrics', {}).get('mean_Q'), guided_Q=r['guided'].get('metrics', {}).get('mean_Q')) for r in records])
    return totals


def run_case(case, database, domain, extractor, planner, event_sink):
    compiled = screening.compile_request(case['request'], extractor, domain, event_sink=event_sink)
    row = compiled.get('condition')
    numeric_exact = screening.numeric_match(row, case['condition']) if case['condition'] else None
    if compiled['execution_status'] == 'ready':
        # Use parsed fields for both arms. Gold fields are used only for scoring.
        row['condition_id'] = case['case_id']
        row['split'] = case['condition']['split'] if case['condition'] else 'request'
        fixed = screening.fixed_screen(row, database.candidates)
        guided = screening.guided_screen(case['request'], row, database.candidates, planner, event_sink=event_sink)
        truth = case['condition'] or row
        for arm in (fixed, guided):
            arm['metrics'] = screening.pool_metrics(arm['pool_ids'], database.candidates, truth)
    else:
        fixed = dict(status=compiled['execution_status'], pool_ids=[])
        guided = dict(status=compiled['execution_status'], pool_ids=[], events=[])
    return dict(case_id=case['case_id'], category=case['category'], expected_status=case['expected_status'],
                original_condition=case['condition'], numeric_exact=numeric_exact,
                compilation=compiled, fixed=fixed, guided=guided)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'check', 'smoke', 'run', 'summarize'), default='check')
    parser.add_argument('--protocol', default='results_v5/protocol_v5_1/task_aware_protocol_v5_1.json')
    parser.add_argument('--output', default='results_v5/llm_screening_v5_1')
    parser.add_argument('--limit', type=int, help='Partial pilot only; formal run should omit')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    output = path(args.output)
    if args.mode == 'summarize':
        print(json.dumps(summarize(output), ensure_ascii=False, indent=2))
        return
    p, library = core.load_protocol(path(args.protocol))
    db = TaskAwareRetrievalDatabase(library, expected_params=14, require_current_bounds=False)
    cases = build_cases(p, db)
    domain = screening.domain_for_protocol(p)
    if args.mode in ('prepare', 'check'):
        report = dict(protocol_valid=True, source_files_valid=len(source_check()), candidate_count=len(db.candidates),
                      cases=len(cases), complete_cases=72, challenge_cases=18, ppo_training_required=False,
                      api_called=False, solver_called=False, domain=domain.__dict__)
        try:
            report['api_configuration'] = DeepSeekConfig.from_env().safe_dict()
        except RuntimeError:
            report['api_configuration'] = {'api_key_configured': False}
        if args.mode == 'prepare':
            payload = bound_manifest(args, p, library, cases)
            target = output/'pilot_protocol.json'
            if target.exists() and core.read_json(target) != payload:
                raise ValueError('Existing pilot protocol differs; select a new output folder')
            core.atomic_json(target, payload)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    config = DeepSeekConfig.from_env()
    cases = selected_cases(cases, args.mode, args.limit)
    manifest = bound_manifest(args, p, library, cases, config)
    output = output.with_name(output.name+'_smoke') if args.mode == 'smoke' else output
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        target = output/'manifest.json'
        if target.exists():
            if not args.resume or core.read_json(target) != manifest:
                raise ValueError('Existing run requires --resume with identical code/config/cases')
        else:
            core.atomic_json(target, manifest)
        extractor, planner = screening.make_extractors(config)
        for case in cases:
            record = output/'records'/f"{case['case_id']}.json"
            if record.exists():
                core.load_record(record, manifest['binding'])
                continue
            print('Running', case['case_id'], case['category'], flush=True)
            attempt_id = str(time.time_ns())
            def sink(event):
                target = output/'events'/case['case_id']/f"{attempt_id}_{event['stage']}_{event['attempt']}.json"
                core.save_record(target, event, manifest['binding'])
            try:
                result = run_case(case, db, domain, extractor, planner, sink)
                core.save_record(record, result, manifest['binding'])
                print('Completed', case['case_id'], result['fixed']['status'], result['guided']['status'], flush=True)
            except Exception as exc:
                # Save class only: provider exceptions can contain request headers.
                core.atomic_json(output/'last_error.json', dict(case_id=case['case_id'], type=type(exc).__name__,
                                 message='Request failed; case remains pending. Check provider connectivity/configuration.'))
                summarize(output)
                raise RuntimeError(f"{case['case_id']} failed ({type(exc).__name__}); resume after checking provider") from None
            summarize(output)
        print(json.dumps(summarize(output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
