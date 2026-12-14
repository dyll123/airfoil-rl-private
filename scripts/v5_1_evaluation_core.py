"""Frozen V5.1 evaluation data, selection, persistence and statistics (no torch)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

VERSION = 'v5.1-generalization-1.0'
PROTOCOL_HASH = '60c97907b363256e4f294fe4d3f566c789414c103d0ef6389d92a624c0c4cb9a'
LIBRARY_HASH = 'a94f4de9194aba7aad51059141adeef30a430aa0faf769b52884b3abf42c214a'
SEEDS = (0, 1, 2)
BUDGETS = (0, 5, 10, 20, 40)
NUMERIC_FIELDS = ('target_cl', 'maximum_cl_error_rel', 'ld_weight', 'area_weight',
                  'area_min_ratio', 'area_max_ratio', 'minimum_thickness_ratio', 'maximum_thickness_ratio')


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def canonical(value):
    return json.dumps(clean(value), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_record(path, payload, binding):
    if Path(path).exists():
        raise FileExistsError(f'Refusing to overwrite committed record: {path}')
    atomic_json(path, {'binding': binding, 'payload_sha256': digest(payload), 'payload': payload})


def load_record(path, binding):
    data = read_json(path)
    if data['binding'] != binding or data['payload_sha256'] != digest(data['payload']):
        raise ValueError(f'Record binding/hash mismatch: {path}')
    return data['payload']


def condition_dict(row):
    return dict(target_cl=float(row['target_cl']), ld_ratio=float(row['ld_weight']),
                area=float(row['area_weight']), area_min_ratio=float(row['area_min_ratio']),
                area_max_ratio=float(row['area_max_ratio']),
                minimum_thickness_ratio=row['minimum_thickness_ratio'],
                maximum_thickness_ratio=row['maximum_thickness_ratio'],
                maximum_cl_error_rel=float(row['maximum_cl_error_rel']),
                name=row['condition_id'], task_profile=row['task'], condition_encoding_version='v5.1')


def load_protocol(path):
    path = Path(path)
    p = read_json(path)
    library = path.parent / p['library']['path']
    freeze = read_json(path.parent / 'v5_1_freeze_manifest.json')
    if sha(path) != PROTOCOL_HASH or freeze['protocol_sha256'] != PROTOCOL_HASH:
        raise ValueError('Frozen V5.1 protocol hash mismatch')
    if sha(library) != LIBRARY_HASH or freeze['library_sha256'] != LIBRARY_HASH:
        raise ValueError('Frozen V5.1 library hash mismatch')
    train, test = p['training']['training_requirements'], p['evaluation']['requirements']
    def cell(r):
        return tuple(None if r[k] is None else round(float(r[k]), 8) for k in NUMERIC_FIELDS)
    if len(train) != 240 or len(test) != 72 or set(map(cell, train)) & set(map(cell, test)):
        raise ValueError('Condition count or train/test numeric overlap violation')
    if len({r['condition_id'] for r in test}) != 72:
        raise ValueError('Duplicate evaluation condition IDs')
    if Counter(r['task'] for r in test) != dict.fromkeys(('glider', 'cargo', 'cruise', 'general', 'high_lift', 'structural'), 12):
        raise ValueError('Unexpected task counts')
    for r in test:
        condition_dict(r)  # Require explicit fields; never fill task defaults.
    return p, library


def smoke_conditions(rows):
    # Nine groups: all six tasks, plus expanded glider/cargo/high_lift.
    groups = {}
    for row in rows:
        groups.setdefault((row['task'], support(row)), row)
    return list(groups.values())


def support(row):
    return 'expanded' if row['split'] == 'evaluation_expanded' else 'common'


def stable_seed(condition_id, replica):
    return int.from_bytes(hashlib.sha256(f'{VERSION}|{condition_id}|{replica}'.encode()).digest()[:8], 'little')


def make_plan(rows, candidates, baseline_area, replicas=3):
    from dataclasses import asdict
    from src.optimization.task_aware_retrieval import rank_candidates_q_aligned
    slots = []
    for row in rows:
        ranking = rank_candidates_q_aligned(candidates, row, baseline_area=baseline_area)
        eligible = [x for x in ranking if x.selection_tier >= 3]
        pool = eligible[:5]
        for rep in range(replicas):
            rng = np.random.default_rng(stable_seed(row['condition_id'], rep))
            order = rng.permutation(len(pool)).tolist()
            slots.append(dict(slot_id=f'{len(slots):04d}', condition=row, replica=rep,
                              reset_seed=stable_seed(row['condition_id'], rep),
                              eligible_count=len(eligible), pool_size=len(pool),
                              candidate_order=[dict(candidate=asdict(pool[i].candidate),
                                                    rank=i + 1, offline=pool[i].as_dict(rank=i + 1)) for i in order]))
    return slots


def metrics(objectives, row, baseline_area, params, env_q=None, step=0):
    from src.optimization.ld_normalization import normalized_ld_quality
    from src.optimization.requirement_scoring import requirement_score_components
    o = objectives
    def num(key):
        v = o.get(key)
        return float('nan') if v is None else float(v)
    valid = bool(o.get('aero_valid', False) and o.get('geometry_valid', False))
    ld_quality = normalized_ld_quality(num('ld_mean'), ld_log_q05=3.9, ld_log_q95=4.8)
    # normalized_ld_quality is the shared scalar quality helper.
    values = requirement_score_components(
        cl=num('cl_cruise'), ld_quality=ld_quality, area=num('area'),
        maximum_thickness_ratio=num('maximum_thickness_ratio'), target_cl=row['target_cl'],
        maximum_cl_error_rel=row['maximum_cl_error_rel'], ld_weight=row['ld_weight'], area_weight=row['area_weight'],
        area_min=row['area_min_ratio'] * baseline_area, area_max=row['area_max_ratio'] * baseline_area,
        minimum_thickness_ratio=row['minimum_thickness_ratio'],
        maximum_allowed_thickness_ratio=row['maximum_thickness_ratio'], aero_valid=valid)
    if env_q is not None and valid and not math.isclose(values['design_score'], float(env_q), rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError('Environment Q differs from shared V5 Q; abort before mixing definitions')
    out = dict(values, step=step, params=list(params), geometry_valid=bool(o.get('geometry_valid', False)),
               cl=num('cl_cruise'), cd=num('cd_cruise'), ld=num('ld_mean'), area=num('area'),
               area_ratio=num('area') / baseline_area, thickness=num('maximum_thickness_ratio'),
               failure_reason=o.get('aero_failure_reason', ''),
               lift_within_2pct=bool(valid and abs(num('cl_cruise') / row['target_cl'] - 1) <= .02 + 1e-12))
    out['engineering_2pct'] = bool(out['lift_within_2pct'] and values['area_feasible'] and values['thickness_feasible'])
    return clean(out)


def selection_key(design):
    if not design or not design['aero_valid']:
        return (-1, -math.inf, -math.inf)
    return (int(design['selection_tier']), -float(design['normalized_violation']), float(design['design_score']))


def select_best(designs):
    # Stable ties retain the earliest design, including x0.
    return max(designs, key=selection_key)


def curve(initial, trajectory):
    out = []
    for budget in BUDGETS:
        prefix = trajectory[:budget]
        best = select_best([initial] + [x['design'] for x in prefix])
        out.append(dict(budget=budget, used_attempts=len(prefix), carried_forward=budget > len(trajectory),
                        solver_calls=sum(x['solver_calls'] for x in prefix), selected=best))
    return out


def flat_row(record):
    row = {k: record[k] for k in ('slot_id', 'seed', 'status', 'condition_id', 'task', 'split', 'support', 'replica')}
    initial, final = record.get('initial'), record.get('selected')
    for prefix, d in (('initial', initial), ('final', final)):
        for key in ('design_score', 'cl', 'cd', 'ld', 'area', 'area_ratio', 'thickness', 'cl_error_abs',
                    'normalized_violation', 'task_feasible', 'engineering_2pct', 'selection_tier'):
            row[f'{prefix}_{key}'] = d.get(key) if d else (False if key in ('task_feasible', 'engineering_2pct') else None)
    row['delta_q'] = final['design_score'] - initial['design_score'] if initial and final else None
    for key in ('attempts', 'solver_calls', 'geometry_failures', 'aero_failures', 'refinement_seconds',
                'candidate_id', 'family', 'initialization_solver_calls', 'initialization_seconds'):
        row[key] = record.get(key)
    return row


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def group_summary(rows):
    n = len(rows)
    if not n:
        return {}
    summary = {'n_planned': n, 'n_completed_trajectories': sum(r['status'] == 'completed' for r in rows),
               'status_counts': dict(Counter(r['status'] for r in rows))}
    for field in ('initial_task_feasible', 'final_task_feasible', 'initial_engineering_2pct', 'final_engineering_2pct'):
        summary[field + '_rate_all_planned'] = sum(bool(r[field]) for r in rows) / n
    for field in ('initial_design_score', 'final_design_score', 'delta_q', 'initial_ld', 'final_ld',
                  'initial_cl_error_abs', 'final_cl_error_abs', 'initial_area_ratio', 'final_area_ratio',
                  'initial_thickness', 'final_thickness', 'attempts', 'solver_calls', 'refinement_seconds'):
        values = [float(r[field]) for r in rows if r.get(field) is not None]
        summary[field + '_mean_available'] = float(np.mean(values)) if values else None
        summary[field + '_n_available'] = len(values)
    return summary


def paired_bootstrap(rows, resamples=2000, seed=20260912):
    """Crossed seed/condition resampling; all start replicas remain in each cell."""
    seeds = sorted({r['seed'] for r in rows})
    conditions = sorted({r['condition_id'] for r in rows})
    cells = {(s, c): [r for r in rows if r['seed'] == s and r['condition_id'] == c] for s in seeds for c in conditions}
    if not all(cells.values()):
        raise ValueError('Bootstrap requires complete planned seed-condition cells')
    gains = np.array([[np.mean([r['delta_q'] for r in cells[s, c]])
                       if all(r['delta_q'] is not None for r in cells[s, c]) else np.nan
                       for c in conditions] for s in seeds])
    feasible = np.array([[np.mean([float(bool(r['final_task_feasible'])) - float(bool(r['initial_task_feasible']))
                                 for r in cells[s, c]]) for c in conditions] for s in seeds])
    rng = np.random.default_rng(seed)
    g, f = [], []
    for _ in range(resamples):
        ix = np.ix_(rng.integers(len(seeds), size=len(seeds)), rng.integers(len(conditions), size=len(conditions)))
        sample = gains[ix]
        if np.isfinite(sample).any():
            g.append(float(np.nanmean(sample)))
        f.append(float(np.mean(feasible[ix])))
    return dict(method='paired crossed seed/condition bootstrap; replicas retained within cell',
                resamples=resamples, random_seed=seed, training_seeds=len(seeds),
                delta_q_estimand='available complete-start seed/condition cells; missing cells excluded, counts reported',
                gain_cells_available=int(np.isfinite(gains).sum()), gain_cells_total=int(gains.size),
                delta_q_ci95=np.quantile(g, [.025, .975]).tolist() if g else None,
                feasibility_gain_ci95=np.quantile(f, [.025, .975]).tolist(),
                feasibility_denominator='all planned cells, including no-valid-start failures')


def summarize(records, expected_count):
    if len(records) != expected_count:
        raise ValueError(f'Incomplete evaluation: {len(records)}/{expected_count}; no final summary written')
    keys = [(r['slot_id'], r['seed']) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate result cells')
    rows = [flat_row(r) for r in records]
    groups = {'all': rows}
    for dimension in ('support', 'split', 'task', 'seed'):
        for v in sorted({r[dimension] for r in rows}, key=str):
            groups[f'{dimension}:{v}'] = [r for r in rows if r[dimension] == v]
    for task, sup in sorted({(r['task'], r['support']) for r in rows}):
        groups[f'task_support:{task}:{sup}'] = [r for r in rows if r['task'] == task and r['support'] == sup]
    report = {name: group_summary(items) for name, items in groups.items()}
    for name, items in groups.items():
        if name == 'all' or name.startswith('support:'):
            report[name]['paired_effect_ci'] = paired_bootstrap(items)
    return rows, report
