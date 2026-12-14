"""V5.1 zero-shot evaluator. Run --mode check --offline without torch/XFOIL."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts import v5_1_evaluation_core as core
import numpy as np

MODEL_NAME = 'ppo_airfoil_conditional_film.zip'
SCRIPT_FILES = ('scripts/evaluate_v5_1_generalization.py', 'scripts/v5_1_evaluation_core.py',
                'scripts/run_v5_1_generalization.ps1', 'scripts/v5_1_training_source_lock.json')


def project_path(value):
    p = Path(value)
    return (p if p.is_absolute() else PROJECT_ROOT / p).resolve()


def source_check():
    lock = core.read_json(PROJECT_ROOT / 'scripts/v5_1_training_source_lock.json')
    actual = {}
    for rel, expected in lock['files'].items():
        path = PROJECT_ROOT / rel
        if not path.is_file() or core.sha(path) != expected:
            raise ValueError(f'Training source differs from the supplied 3-seed package: {rel}. Do not overwrite it blindly.')
        actual[rel] = expected
    actual.update({rel: core.sha(PROJECT_ROOT / rel) for rel in SCRIPT_FILES})
    return actual


def reference_from_history(history):
    references = []
    for event in history['eval_history']:
        info = event['reset_info']
        o = info['objectives']
        # The first of the final nine observation entries encodes target/baseline CL.
        v = info['condition_vector']
        references.append(dict(cl=event['condition']['target_cl'] / (float(v[0]) * .45 + 1.10),
                               area=o['area_min'] / event['condition']['area_min_ratio'],
                               ld=o['ld_mean'] / o['ld_ratio_to_baseline']))
    if not references:
        raise ValueError('Training history has no diagnostic baseline reference')
    for r in references[1:]:
        if not np.allclose(list(r.values()), list(references[0].values()), rtol=1e-7, atol=1e-9):
            raise ValueError('Training diagnostic baseline references disagree')
    return references[0]


def inspect_inputs(args):
    p, library_path = core.load_protocol(project_path(args.protocol))
    sources = source_check()
    inputs = dict(protocol_sha256=core.PROTOCOL_HASH, library_sha256=core.LIBRARY_HASH, source_sha256=sources,
                  model_sha256={}, training_log_sha256={}, baseline_reference=None)
    missing = []
    paths = {}
    for seed in core.SEEDS:
        name = f'retrieval-local-film-ppo__seed{seed}'
        paths[seed] = project_path(args.models_root) / name / MODEL_NAME
        summary_path = project_path(args.training_root) / name / 'training_summary.json'
        history_path = project_path(args.training_root) / name / 'training_history.json'
        for kind, path in (('model', paths[seed]), ('summary', summary_path), ('history', history_path)):
            if not path.is_file():
                missing.append(str(path))
            else:
                inputs['model_sha256' if kind == 'model' else 'training_log_sha256'][f'{seed}:{kind}'] = core.sha(path)
        if summary_path.is_file():
            s = core.read_json(summary_path)
            w, a = s['warm_start'], s['reward_config']['action_space']
            required = [s['seed'] == seed, s['actual_model_timesteps'] == 151552,
                        s['condition_protocol_sha256'] == core.PROTOCOL_HASH, w['database']['sha256'] == core.LIBRARY_HASH,
                        s['policy_architecture'] == 'film', w['condition_encoding_version'] == 'v5.1',
                        w['top_k'] == 5, w['ranking_mode'] == 'q-aligned', w['sampling_mode'] == 'uniform',
                        w['database']['compatible_candidates'] == 416, s['condition_pool_size'] == 240,
                        a['parameter_domain_mode'] == 'retrieval-local', a['local_trust_margin'] == .08,
                        a['physical_action_scale'] == .005, a['standardize_parameter_observation'],
                        s['reward_mode'] == 'weighted-sum', s['design_score_quality_floor'] == .5,
                        s['constraint_combination'] == 'multiplicative', s['cl_gate_power'] == 2,
                        s['reward_config']['episode'] == {'max_steps': 40, 'early_stop_patience': 8}]
            if not all(required):
                raise ValueError(f'Training settings do not match V5.1: seed {seed}')
            expected_conditions = [core.condition_dict(r) for r in p['training']['training_requirements']]
            if core.digest(s['condition_pool']) != core.digest(expected_conditions):
                raise ValueError(f'Training condition records differ: seed {seed}')
        if history_path.is_file():
            ref = reference_from_history(core.read_json(history_path))
            if inputs['baseline_reference'] is not None and not np.allclose(list(ref.values()), list(inputs['baseline_reference'].values()), rtol=1e-7, atol=1e-9):
                raise ValueError('Training seeds used different baseline references')
            inputs['baseline_reference'] = ref
        if paths[seed].is_file():
            with zipfile.ZipFile(paths[seed]) as z:
                if z.testzip():
                    raise ValueError(f'Corrupt model ZIP: {paths[seed]}')
                data = json.loads(z.read('data'))
                if data.get('num_timesteps') != 151552 or data.get('seed') != seed:
                    raise ValueError(f'Wrong final model timestep/seed: {paths[seed]}')
    from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase
    database = TaskAwareRetrievalDatabase(library_path, expected_params=14, require_current_bounds=False)
    if len(database.candidates) != 416:
        raise ValueError('Library must load all 416 candidates')
    # Offline checks without logs use the library area reference only for plan inspection.
    baseline_area = (inputs['baseline_reference'] or {}).get('area')
    if baseline_area is None:
        baseline_area = float(np.median([c.area / c.area_ratio_to_naca2412 for c in database.candidates]))
    xfoil = project_path(args.xfoil)
    if not xfoil.is_file():
        missing.append(str(xfoil))
    else:
        inputs['xfoil_sha256'] = core.sha(xfoil)
    inputs['runtime'] = dict(python=sys.version, platform=platform.platform(), packages={})
    for name in ('numpy', 'torch', 'stable-baselines3', 'gymnasium', 'matplotlib', 'scipy'):
        try:
            inputs['runtime']['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            inputs['runtime']['packages'][name] = None
            if name in ('torch', 'stable-baselines3', 'gymnasium', 'matplotlib'):
                missing.append(f'Python dependency: {name}')
    inputs['device'] = 'cpu'
    if missing and not args.offline:
        raise FileNotFoundError('Required runtime inputs missing:\n' + '\n'.join(missing))
    models = {}
    if not args.offline:
        os.environ['XFOIL_PATH'] = str(xfoil)
        os.environ.setdefault('MPLBACKEND', 'Agg')
        from src.optimization.sb3_checkpoint import load_ppo_checkpoint
        from src.optimization.conditional_policy import ConditionalFiLMExtractor
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for seed, path in paths.items():
            model = load_ppo_checkpoint(path, device='cpu')
            extractor = model.policy.features_extractor
            if (model.num_timesteps != 151552 or model.seed != seed or
                model.observation_space.shape != (29,) or model.action_space.shape != (14,) or
                not isinstance(extractor, ConditionalFiLMExtractor) or extractor.condition_dim != 9 or extractor.state_dim != 20):
                raise ValueError(f'Loaded policy structure mismatch: seed {seed}')
            model.policy.set_training_mode(False)
            models[seed] = model
    return p, library_path, database, baseline_area, inputs, models, missing


class SolverMeter:
    """Count launched XFOIL analyses separately from availability probes/spawn failures."""
    def __init__(self, executable):
        self.executable = Path(executable).resolve()
        self.counts = dict(analysis=0, availability=0, spawn_failures=0)
        self.version_banner = None

    def snapshot(self):
        return dict(self.counts)

    @contextmanager
    def track(self):
        original = subprocess.run
        def run(*args, **kwargs):
            command = args[0] if args else kwargs.get('args')
            matched = isinstance(command, (list, tuple)) and Path(command[0]).resolve() == self.executable
            if not matched:
                return original(*args, **kwargs)
            content = kwargs.get('input', b'')
            content = content.decode(errors='replace') if isinstance(content, bytes) else str(content)
            kind = 'analysis' if re.search(r'(?m)^OPER\s*$', content) else 'availability'
            try:
                result = original(*args, **kwargs)
            except subprocess.TimeoutExpired:
                self.counts[kind] += 1
                raise
            except OSError:
                self.counts['spawn_failures'] += 1
                raise
            self.counts[kind] += 1
            stdout = result.stdout or b''
            text = stdout.decode(errors='replace') if isinstance(stdout, bytes) else stdout
            banner = re.search(r'(?im)^.*XFOIL.*(?:version|v\s*\d|\d\.\d).*$|^.*Version\s+\d.*$', text)
            if banner and self.version_banner is None:
                self.version_banner = banner.group(0).strip()[:250]
            return result
        subprocess.run = run
        try:
            yield self
        finally:
            subprocess.run = original


def create_env(p, library, reference):
    from train_rl import make_env
    env = make_env(condition_pool=[core.condition_dict(p['evaluation']['requirements'][0])],
                   sample_condition_on_reset=False, training=False, condition_encoding_version='v5.1',
                   parameter_domain_mode='retrieval-local', local_trust_margin=.08,
                   standardize_parameter_observation=True, warm_start_database=str(library),
                   warm_start_ranking_mode='q-aligned', warm_start_top_k=5, warm_start_min_tier=3,
                   action_scale=.005, reward_mode='weighted-sum', design_score_quality_floor=.5,
                   constraint_combination='multiplicative', cl_gate_power=2., ld_log_q05=3.9, ld_log_q95=4.8)
    for name, tol in (('cl', 1e-6), ('ld', 1e-6), ('area', 1e-9)):
        if abs(getattr(env, 'baseline_' + name) - reference[name]) > tol:
            raise ValueError(f'Live baseline {name} differs from training history; inspect solver/geometry before evaluating')
    for name in ('center', 'scale'):
        if not np.allclose(getattr(env, 'parameter_observation_' + name),
                           p['parameter_domain']['parameter_observation_' + name], rtol=2e-5, atol=1e-7):
            raise ValueError('Parameter observation normalization differs from frozen protocol')
    if env.max_steps != 40 or env.early_stop_patience != 8 or env.condition_dim != 9:
        raise ValueError('Environment horizon/encoding mismatch')
    return env


def ensure_backend(env, objectives):
    reason = str(objectives.get('aero_failure_reason', ''))
    if env._is_aero_backend_unavailable_reason(reason):
        raise RuntimeError('XFOIL backend unavailable; leave current cell pending for resume: ' + reason)
    if objectives.get('aero_valid'):
        metadata = objectives.get('aero_metadata', [])
        if not metadata or any('xfoil' not in str(x.get('source', '')).lower() or not x.get('converged', False) for x in metadata):
            raise RuntimeError('Formal evaluation requires converged XFOIL provenance, no surrogate')


def prepare_start(env, slot, meter):
    start_time, before = time.perf_counter(), meter.counts['analysis']
    attempts = []
    selected = info = observation = None
    for candidate in slot['candidate_order']:
        # All 416 candidates remain eligible offline. Quarantine only within this slot;
        # do not inherit training-run quarantine or replace candidates beyond frozen Top-5.
        for retry in range(3):
            before_attempt = meter.counts['analysis']
            obs, reset_info = env.reset(seed=slot['reset_seed'], options={
                'condition': core.condition_dict(slot['condition']), 'params': candidate['candidate']['params'],
                'random_start': False, 'warm_start': False})
            objectives = reset_info['objectives']
            ensure_backend(env, objectives)
            design = core.metrics(objectives, slot['condition'], env.baseline_area, env.params.tolist(), reset_info['design_score'])
            attempts.append(dict(candidate_id=candidate['candidate']['naca'], rank=candidate['rank'], retry=retry,
                                 solver_calls=meter.counts['analysis'] - before_attempt, design=design,
                                 objectives=core.clean(objectives)))
            if design['aero_valid']:
                selected, info, observation = candidate, core.clean(reset_info), obs.tolist()
                break
        if selected is not None:
            break
    return dict(slot_id=slot['slot_id'], status='ready' if selected else 'no_valid_start',
                condition_id=slot['condition']['condition_id'], attempts=attempts, selected_candidate=selected,
                reset_info=info, observation=observation, initial=attempts[-1]['design'] if selected else None,
                solver_calls=meter.counts['analysis'] - before, seconds=time.perf_counter() - start_time)


def reset_from_frozen(env, slot, start):
    """Replay an already verified x0; no extra solver call or policy-specific reset drift."""
    original = env._evaluate_objectives
    cached = copy.deepcopy(start['reset_info']['objectives'])
    env._evaluate_objectives = lambda: copy.deepcopy(cached)
    try:
        obs, info = env.reset(seed=slot['reset_seed'], options={
            'condition': core.condition_dict(slot['condition']), 'params': start['initial']['params'],
            'warm_start': False, 'random_start': False})
    finally:
        env._evaluate_objectives = original
    if not np.array_equal(env.params, np.asarray(start['initial']['params'], dtype=np.float32)):
        raise ValueError('Frozen x0 was clipped or changed')
    if not np.allclose(obs, start['observation'], rtol=0., atol=1e-6):
        raise ValueError('Frozen x0 observation replay mismatch')
    env.pareto_front.clear()
    env.all_evaluated_solutions.clear()
    return obs, info


def run_trajectory(env, model, seed, slot, start, meter):
    row = slot['condition']
    result = dict(slot_id=slot['slot_id'], seed=seed, condition_id=row['condition_id'], task=row['task'],
                  split=row['split'], support=core.support(row), replica=slot['replica'],
                  initialization_solver_calls=start['solver_calls'], initialization_seconds=start['seconds'],
                  initialization_cost_scope='shared slot; repeated as reference, not additive across seeds',
                  status='no_valid_start', initial=None, selected=None, trajectory=[], budget_curve=[],
                  attempts=0, solver_calls=0, geometry_failures=0, aero_failures=0, refinement_seconds=0.)
    if start['status'] != 'ready':
        return result
    obs, reset_info = reset_from_frozen(env, slot, start)
    original_timesteps = model.num_timesteps
    beginning, calls = time.perf_counter(), meter.counts['analysis']
    trajectory = []
    for step in range(1, 41):
        action, _ = model.predict(obs, deterministic=True)
        if not np.all(np.isfinite(action)):
            raise RuntimeError('Policy produced a non-finite action; cell remains pending')
        previous_calls = meter.counts['analysis']
        obs, reward, terminated, truncated, info = env.step(action)
        ensure_backend(env, info['objectives'])
        design = core.metrics(info['objectives'], row, env.baseline_area, env.params.tolist(), info['design_score'], step)
        trajectory.append(dict(step=step, action=np.asarray(action).tolist(), training_reward=float(reward), design=design,
                               objectives=core.clean(info['objectives']), reward_components=core.clean(info['reward_components']),
                               solver_calls=meter.counts['analysis'] - previous_calls,
                               cumulative_solver_calls=meter.counts['analysis'] - calls,
                               terminated=bool(terminated), truncated=bool(truncated)))
        if terminated or truncated:
            break
    if model.num_timesteps != original_timesteps:
        raise RuntimeError('Model training state changed during zero-shot inference')
    initial = start['initial']
    selected = core.select_best([initial] + [x['design'] for x in trajectory])
    candidate = start['selected_candidate']['candidate']
    result.update(status='completed', initial=initial, selected=selected, trajectory=trajectory,
                  candidate_id=candidate['naca'], family=candidate['family'],
                  budget_curve=core.curve(initial, trajectory), attempts=len(trajectory),
                  solver_calls=meter.counts['analysis'] - calls,
                  geometry_failures=sum(not x['design']['geometry_valid'] for x in trajectory),
                  aero_failures=sum(x['design']['geometry_valid'] and not x['design']['aero_valid'] for x in trajectory),
                  refinement_seconds=time.perf_counter() - beginning,
                  initial_reset_replayed_without_solver=True)
    return result


@contextmanager
def run_lock(output):
    path = output / 'RUNNING.lock'
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Another evaluator may be running. Check the PID in {path}; remove only after that process has stopped.')
    with os.fdopen(fd, 'w') as handle:
        json.dump({'pid': os.getpid(), 'started': time.time()}, handle)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def collect_results(output, manifest):
    records = []
    expected_starts = {s['slot_id'] + '.json' for s in manifest['plan']}
    expected_results = {f"{s['slot_id']}__seed{seed}.json" for s in manifest['plan'] for seed in core.SEEDS}
    for folder, expected in (('starts', expected_starts), ('trajectories', expected_results)):
        unexpected = {p.name for p in (output / folder).glob('*.json')} - expected
        if unexpected:
            raise ValueError(f'Unexpected committed records in {folder}: {sorted(unexpected)}')
    for slot in manifest['plan']:
        start_path = output / 'starts' / (slot['slot_id'] + '.json')
        if not start_path.is_file():
            continue
        start = core.load_record(start_path, manifest['binding'])
        if start['slot_id'] != slot['slot_id'] or start['condition_id'] != slot['condition']['condition_id']:
            raise ValueError(f'Start identity mismatch: {start_path}')
        start_binding = core.digest([manifest['binding'], core.digest(start)])
        for seed in core.SEEDS:
            path = output / 'trajectories' / f"{slot['slot_id']}__seed{seed}.json"
            if path.is_file():
                record = core.load_record(path, start_binding)
                if record['slot_id'] != slot['slot_id'] or record['seed'] != seed or record['condition_id'] != slot['condition']['condition_id']:
                    raise ValueError(f'Result cell identity mismatch: {path}')
                records.append(record)
    return records


def write_summary(output, manifest):
    records = collect_results(output, manifest)
    rows, summary = core.summarize(records, len(manifest['plan']) * 3)
    core.write_csv(output / 'evaluation_raw.csv', rows)
    budget_rows = []
    for record in records:
        for budget in core.BUDGETS:
            item = next((x for x in record['budget_curve'] if x['budget'] == budget), None)
            budget_rows.append(dict(slot_id=record['slot_id'], seed=record['seed'], condition_id=record['condition_id'],
                                    task=record['task'], support=record['support'], budget=budget,
                                    status=record['status'], used_attempts=item['used_attempts'] if item else 0,
                                    solver_calls=item['solver_calls'] if item else 0,
                                    selected_q=item['selected']['design_score'] if item else None,
                                    task_feasible=item['selected']['task_feasible'] if item else False,
                                    carried_forward=item['carried_forward'] if item else False))
    core.write_csv(output / 'budget_curve_raw.csv', budget_rows)
    budget_summary = []
    for sup in ('all', 'common', 'expanded'):
        for budget in core.BUDGETS:
            items = [r for r in budget_rows if r['budget'] == budget and (sup == 'all' or r['support'] == sup)]
            q = [r['selected_q'] for r in items if r['selected_q'] is not None]
            budget_summary.append(dict(support=sup, budget=budget, n_planned=len(items), n_q_available=len(q),
                                       mean_q_available=float(np.mean(q)) if q else None,
                                       task_feasible_rate=sum(r['task_feasible'] for r in items) / len(items)))
    core.write_csv(output / 'budget_curve_summary.csv', budget_summary)
    starts = [core.load_record(output / 'starts' / (s['slot_id'] + '.json'), manifest['binding']) for s in manifest['plan']]
    core.atomic_json(output / 'evaluation_summary.json', dict(binding=manifest['binding'], mode=manifest['mode'],
                     complete=True, groups=summary, unique_initialization_solver_calls=sum(s['solver_calls'] for s in starts),
                     unique_initialization_seconds=sum(s['seconds'] for s in starts),
                     policy_refinement_solver_calls=sum(r['solver_calls'] for r in records),
                     attempt_budget_definition='up to 40 design attempts; early-stop endpoint carried forward, no extra solver calls',
                     missing_score_policy='Q/physical means use available observations with counts; feasibility retains all planned failures'))
    start_rows = []
    for s in starts:
        c = s['selected_candidate']
        start_rows.append(dict(slot_id=s['slot_id'], condition_id=s['condition_id'], status=s['status'],
                               candidate_id=c['candidate']['naca'] if c else None, family=c['candidate']['family'] if c else None,
                               offline_cl=c['candidate']['cl'] if c else None,
                               online_cl=s['initial']['cl'] if c else None,
                               cl_difference=s['initial']['cl'] - c['candidate']['cl'] if c else None,
                               online_task_feasible=s['initial']['task_feasible'] if c else False,
                               candidate_evaluation_attempts=len(s['attempts']), solver_calls=s['solver_calls']))
    core.write_csv(output / 'initialization_audit.csv', start_rows)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('check', 'smoke', 'evaluate', 'summarize'), default='check')
    parser.add_argument('--offline', action='store_true', help='check only: no model loading or solver; never declares runtime ready')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--protocol', default='results_v5/protocol_v5_1/task_aware_protocol_v5_1.json')
    parser.add_argument('--training-root', default='results_v5/training_v5_1')
    parser.add_argument('--models-root', default='models_v5/training_v5_1')
    parser.add_argument('--xfoil', default='xfoil.exe')
    parser.add_argument('--output', default='results_v5/generalization_v5_1')
    args = parser.parse_args()
    if args.offline and args.mode != 'check':
        parser.error('--offline is only valid with --mode check')
    output_base = project_path(args.output)
    if args.mode == 'summarize':
        manifest = core.read_json(output_base / 'evaluation_manifest.json')
        payload = {k: v for k, v in manifest.items() if k != 'binding'}
        if core.digest(payload) != manifest['binding']:
            raise ValueError('Manifest checksum mismatch')
        # Summary needs neither the solver nor models, but refuses changed analysis code.
        if source_check() != manifest['inputs']['source_sha256']:
            raise ValueError('Analysis source differs from the evaluation manifest')
        with run_lock(output_base):
            write_summary(output_base, manifest)
        print('Summary complete:', output_base)
        return
    p, library, database, area, inputs, models, missing = inspect_inputs(args)
    rows = p['evaluation']['requirements']
    all_plan = core.make_plan(rows, database.candidates, area)
    if args.mode == 'check':
        print(json.dumps(dict(mode='offline_check' if args.offline else 'model_check', xfoil_called=False,
                              inputs_validated=True, models_loaded=len(models), runtime_ready=not args.offline and not missing,
                              end_to_end_smoke_required=True, missing=missing, conditions=len(rows),
                              splits=dict(core.Counter(r['split'] for r in rows)),
                              planned_starts=len(all_plan), planned_trajectories=len(all_plan) * 3,
                              pool_sizes=dict(core.Counter(s['pool_size'] for s in all_plan)), inputs=inputs), indent=2))
        return
    mode = args.mode
    input_binding = core.digest(inputs)
    if mode == 'evaluate':
        certificate = core.read_json(output_base.with_name(output_base.name + '_smoke') / 'smoke_pass.json')
        if certificate.get('input_binding') != input_binding or not certificate.get('passed'):
            raise ValueError('A passing smoke run with identical inputs/code/models is required')
    plan = core.make_plan(core.smoke_conditions(rows), database.candidates, area, replicas=1) if mode == 'smoke' else all_plan
    output = output_base.with_name(output_base.name + '_smoke') if mode == 'smoke' else output_base
    manifest = dict(version=core.VERSION, mode=mode, inputs=inputs, input_binding=input_binding, plan=plan,
                    evaluation_design=dict(seeds=list(core.SEEDS), deterministic=True, replicas=1 if mode == 'smoke' else 3,
                    candidate_policy='uniform random permutation of frozen feasible Top-5 per slot; up to 3 evaluations per candidate; no baseline fallback',
                    quarantine='within slot only; no global exclusion; no training quarantine import',
                    pool_shortage='use all available eligible candidates, including empty pool; keep planned denominator',
                    duplicate_starts='permitted across independent replicas, never redraw for uniqueness',
                    initialization='single online verification shared across policy seeds; replay exact verified state',
                    selection='max(tier, -normalized_violation, shared_Q), include x0, stable earliest tie',
                    max_attempts=40, early_stop_patience=8, budgets=list(core.BUDGETS)))
    manifest['binding'] = core.digest(manifest)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f'Results already exist: {output}; use --resume')
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        manifest_path = output / 'evaluation_manifest.json'
        if manifest_path.is_file():
            if core.canonical(core.read_json(manifest_path)) != core.canonical(manifest):
                raise ValueError('Resume manifest differs; refusing to mix runs')
        else:
            if args.resume:
                raise ValueError('Cannot resume without evaluation_manifest.json')
            core.atomic_json(manifest_path, manifest)
        # Validate committed records before launching any new aerodynamic work.
        collect_results(output, manifest)
        meter = SolverMeter(project_path(args.xfoil))
        session_path = output / 'sessions' / f'{time.time_ns()}.json'
        started = time.perf_counter()
        try:
            with meter.track():
                before = meter.snapshot()
                env = create_env(p, library, inputs['baseline_reference'])
                startup = {k: meter.counts[k] - before[k] for k in before}
                try:
                    # Freeze every online start before performing any model rollout.
                    for slot in plan:
                        path = output / 'starts' / (slot['slot_id'] + '.json')
                        if path.is_file():
                            core.load_record(path, manifest['binding'])
                            continue
                        start = prepare_start(env, slot, meter)
                        core.save_record(path, start, manifest['binding'])
                        print(f"START {int(slot['slot_id']) + 1}/{len(plan)} {start['status']}", flush=True)
                    for slot in plan:
                        start = core.load_record(output / 'starts' / (slot['slot_id'] + '.json'), manifest['binding'])
                        start_binding = core.digest([manifest['binding'], core.digest(start)])
                        for seed in core.SEEDS:
                            path = output / 'trajectories' / f"{slot['slot_id']}__seed{seed}.json"
                            if path.is_file():
                                core.load_record(path, start_binding)
                                continue
                            result = run_trajectory(env, models[seed], seed, slot, start, meter)
                            core.save_record(path, result, start_binding)
                            print(f"ROLLOUT slot={slot['slot_id']} seed={seed} {result['status']} attempts={result['attempts']}", flush=True)
                finally:
                    env.close()
        finally:
            core.atomic_json(session_path, dict(binding=manifest['binding'], seconds=time.perf_counter() - started,
                                               solver_processes=meter.snapshot(), startup=locals().get('startup'),
                                               xfoil_version_banner=meter.version_banner,
                                               note='includes actual work in this invocation, including interrupted uncommitted work; baseline and availability are overhead'))
        records = write_summary(output, manifest)
        if mode == 'smoke':
            completed = [r for r in records if r['status'] == 'completed']
            passed = ({r['task'] for r in completed} == {r['task'] for r in rows} and
                      {r['support'] for r in completed} == {'common', 'expanded'})
            core.atomic_json(output / 'smoke_pass.json', dict(input_binding=input_binding, passed=passed,
                             n_planned=len(records), n_completed=len(completed), scope='wiring/serialization smoke, not performance selection'))
            if not passed:
                raise RuntimeError('Smoke did not complete at least one trajectory for every task and both support classes')
    print('Complete:', output, flush=True)


if __name__ == '__main__':
    main()
