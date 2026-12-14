"""Retrospective, paired actual-call and fixed-target analysis of frozen runs.

No solver or model calls. Targets and analysis rules are committed before the
trajectory analysis. Existing endpoint results were already known: this is not
a preregistered confirmatory experiment.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys, json, hashlib, csv, os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import v5_1_evaluation_core as core

TARGETS=(40.,42.5,45.,46.5,47.5,49.)
BUDGETS=np.arange(41)
METHODS=('film-ppo','uniform-random-action','cobyla')

def load_archive(folder):
    """Verify each run, including the per-start binding used for PPO records."""
    from scripts import evaluate_v5_1_baselines as baselines
    from scripts import evaluate_v5_1_generalization as generalization

    folder = Path(folder)
    manifest_path = folder / "evaluation_manifest.json"
    manifest = core.read_json(manifest_path)
    payload = {key: value for key, value in manifest.items() if key != "binding"}
    if core.digest(payload) != manifest.get("binding") or manifest.get("mode") != "evaluate":
        raise ValueError(f"Invalid formal evaluation manifest: {manifest_path}")
    is_ppo = manifest["version"] == core.VERSION
    if not is_ppo and not manifest.get("source_generalization_binding"):
        raise ValueError("Unknown evaluation format")
    reader = generalization if is_ppo else baselines
    records = reader.collect_results(folder, manifest)
    expected = len(manifest["plan"]) * (len(core.SEEDS) if is_ppo else 4)
    if not expected or len(records) != expected or any(r["status"] != "completed" for r in records):
        raise ValueError(f"Incomplete evaluation archive: {folder}")
    if is_ppo:
        for row in records:
            row["method"] = "film-ppo"
    hashes = {p.relative_to(folder).as_posix(): core.sha(p)
              for p in sorted((folder / "trajectories").glob("*.json"))}
    return records, dict(manifest_sha256=core.sha(manifest_path),
                         manifest_binding=manifest["binding"], trajectory_hashes=hashes,
                         source_binding=manifest.get("source_generalization_binding"))


def trajectory_metrics(record, targets=TARGETS):
    """Walk the trajectory once. Zero-cost steps share their predecessor's budget."""
    current = record["initial"]
    snapshots = [(0, current)]
    cumulative = 0
    for step in record["trajectory"]:
        calls = step["solver_calls"]
        if type(calls) is not int or calls < 0:
            raise ValueError("Expected nonnegative integer solver calls")
        cumulative += calls
        if cumulative != step["cumulative_solver_calls"]:
            raise ValueError("Inconsistent cumulative solver calls")
        current = core.select_best((current, step["design"]))
        snapshots.append((cumulative, current))
    if cumulative != record["solver_calls"] or cumulative > BUDGETS[-1]:
        raise ValueError("Inconsistent or over-budget solver total")
    if core.canonical(current) != core.canonical(record["selected"]):
        raise ValueError("Recorded selection differs from the trajectory")

    q, feasible, used = [], [], []
    idx = 0
    for budget in BUDGETS:
        while idx + 1 < len(snapshots) and snapshots[idx + 1][0] <= budget:
            idx += 1
        n, design = snapshots[idx]
        q.append(design["design_score"])
        feasible.append(float(design["task_feasible"]))
        used.append(n)
    hits = [next((n for n, d in snapshots if d["task_feasible"] and d["design_score"] >= target),
                 None) for target in targets]
    first = np.array([np.inf if hit is None else hit for hit in hits])
    return dict(q=q, feasible=feasible, used=used, hitcalls=hits,
                attainment=(first[:, None] <= BUDGETS).astype(float))


def crossed_bootstrap(matrix, condition_weights, seed=1914):
    """matrix = repeat x condition x feature; starts averaged within each cell."""
    rng=np.random.default_rng(seed)
    count=len(condition_weights); reps=matrix.shape[0]
    seed_weights=rng.multinomial(reps,np.full(reps,1/reps),size=count)/reps
    output=np.empty((count,matrix.shape[2]))
    for a in range(0,count,200):
        z=np.einsum('bs,sck->bck',seed_weights[a:a+200],matrix,optimize=True)
        output[a:a+200]=np.einsum('bc,bck->bk',condition_weights[a:a+200],z,optimize=True)
    return output

def csv_write(path, rows):
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def analyze(source, baseline, output, resamples=10000):
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(version='v5.1-actual-calls-1.0',analysis_type='retrospective reanalysis after endpoint review',
        targets=list(TARGETS),primary_display_targets=[45.,47.5],reviewer_suggested_sensitivity_target=46.5,
        call_budgets=BUDGETS.tolist(),max_calls=40,bootstrap_resamples=resamples,bootstrap_seed=20260914,
        target_rule='first selected task-feasible design with Q >= target; initial success costs zero refinement calls',
        failure_rule='never omit failures; report attainment ECDF and observed success-conditioned calls separately',
        capped_time='min(T,40), with T=infinity for nonattainment; failure value 40 is a budget penalty, not spent calls',
        stopped_trajectory='carry selected endpoint forward; do not invent post-stop evaluations',
        cost_scope='post-initialization launched XFOIL analyses, including failed analyses; geometry-only rejections cost zero calls',
        uncertainty='paired shared condition axis; independent method-repeat axes; three starts retained within cells',
        bands='pointwise percentile intervals, not simultaneous confidence bands')
    p=output/'analysis_protocol.json'
    if p.exists() and core.read_json(p) != protocol:
        raise ValueError("Analysis protocol changed. Use a new output directory.")
    if not p.exists():
        core.atomic_json(p, protocol)
    ppo,h1=load_archive(source); base,h2=load_archive(baseline)
    if h2["source_binding"] != h1["manifest_binding"]:
        raise ValueError("The baselines refer to a different generalization run")
    if len(ppo) != 648 or len(base) != 864:
        raise ValueError("Expected 648 PPO and 864 baseline trajectories")
    rows=ppo+base
    conditions = sorted({r["condition_id"] for r in rows})
    if len(conditions) != 72:
        raise ValueError("Expected 72 distinct requirements")
    starts={}
    for r in rows:
        key = r["slot_id"]
        signature = (r["condition_id"], r["replica"], core.digest(r["initial"]))
        if key in starts and starts[key] != signature:
            raise ValueError(f"Unpaired initial state for slot {key}")
        starts[key]=signature
    if len(starts) != 216:
        raise ValueError("Expected 216 shared starts")
    raw=[]; calls=[]; seed_rows=[]; summary={};boots={};points={}
    cw=np.random.default_rng(20260914).multinomial(72,np.full(72,1/72),size=resamples)/72
    for method_index,method in enumerate(METHODS):
        selected=[r for r in rows if r['method']==method]
        seeds=sorted({r['seed'] for r in selected})
        expected_seeds = [0] if method == "cobyla" else list(core.SEEDS)
        if seeds != expected_seeds or len(selected) != 216 * len(seeds):
            raise ValueError(f"Unexpected seed coverage for {method}")
        matrix=np.zeros((len(seeds),72,41*(2+len(TARGETS))))
        allmetrics=[]
        for si,seed in enumerate(seeds):
            seeded=[r for r in selected if r['seed']==seed]
            seed_rows.append(dict(method=method,seed=seed,n=len(seeded),
                final_Q=np.mean([r['selected']['design_score'] for r in seeded]),
                satisfaction=np.mean([r['selected']['task_feasible'] for r in seeded]),
                actual_calls=np.mean([r['solver_calls'] for r in seeded])))
            for ci,condition in enumerate(conditions):
                cell=[r for r in seeded if r['condition_id']==condition]
                if len(cell) != 3 or {r["replica"] for r in cell} != {0, 1, 2}:
                    raise ValueError(f"Missing or duplicate start: {method}, {seed}, {condition}")
                values=[]
                for r in cell:
                    m=trajectory_metrics(r);allmetrics.append(m)
                    values.append(np.concatenate([m['q'],m['feasible'],m['attainment'].ravel()]))
                    common=dict(method=method,seed=seed,condition_id=condition,task=r['task'],
                                support=r['support'],slot_id=r['slot_id'],replica=r['replica'])
                    for k,budget in enumerate(BUDGETS):
                        raw.append(dict(**common,call_budget=int(budget),actually_used_calls=m['used'][k],
                            selected_Q=m['q'][k],task_feasible=bool(m['feasible'][k]),
                            endpoint_carried_forward=bool(budget>r['solver_calls'])))
                    for target,t in zip(TARGETS,m['hitcalls']):
                        calls.append(dict(**common,target_Q=target,attained=t is not None,
                            first_hit_calls=t,capped_target_calls=40 if t is None else t,
                            observed_run_calls=r['solver_calls'],initially_at_target=t==0))
                matrix[si,ci]=np.mean(values,axis=0)
        boot=crossed_bootstrap(matrix,cw,seed=20260914+method_index)
        point=matrix.mean(axis=(0,1));ci=np.quantile(boot,[.025,.975],axis=0)
        points[method]=point;boots[method]=boot
        names=['Q','satisfaction']+[f'attainment_Q{t:g}' for t in TARGETS]
        summary[method]=dict(n=len(selected),repeats=len(seeds),curves={})
        for j,name in enumerate(names):
            sl=slice(j*41,(j+1)*41)
            summary[method]['curves'][name]=dict(mean=point[sl].tolist(),low=ci[0,sl].tolist(),high=ci[1,sl].tolist())
        target_summaries=[]
        for target in TARGETS:
            trows=[r for r in calls if r['method']==method and r['target_Q']==target]
            hit=[r['first_hit_calls'] for r in trows if r['attained']]
            target_summaries.append(dict(target_Q=target,n=len(trows),attained=len(hit),
                success_rate=len(hit)/len(trows),initial_successes=sum(r['initially_at_target'] for r in trows),
                mean_calls_successful_only=float(np.mean(hit)) if hit else None,
                median_calls_successful_only=float(np.median(hit)) if hit else None,
                mean_capped_target_calls=float(np.mean([r['capped_target_calls'] for r in trows]))))
        summary[method]['targets']=target_summaries
    comparisons={}
    for other in METHODS[1:]:
        delta=boots['film-ppo']-boots[other];ci=np.quantile(delta,[.025,.975],axis=0)
        result={}
        for budget in [5,10,20,40]:
            result[str(budget)]={}
            for j,name in enumerate(['Q','satisfaction']+[f'attainment_Q{t:g}' for t in TARGETS]):
                k=j*41+budget
                result[str(budget)][name]=dict(difference=float(points['film-ppo'][k]-points[other][k]),
                                              ci95=ci[:,k].tolist())
        comparisons[other]=result
    seed_stats={}
    for method in METHODS:
        s=[r for r in seed_rows if r['method']==method]
        seed_stats[method]={k:dict(mean=float(np.mean([r[k] for r in s])),
            sample_sd=float(np.std([r[k] for r in s],ddof=1)) if len(s)>1 else None)
            for k in ['final_Q','satisfaction','actual_calls']}
    core.atomic_json(output/'summary.json',dict(protocol=protocol,methods=summary,
        ppo_minus_baselines=comparisons,between_repeat_stats=seed_stats))
    core.atomic_json(output/'input_manifest.json',dict(source=h1,baselines=h2,source_code_sha256=core.sha(Path(__file__)),
        analysis_protocol_sha256=core.sha(p),paired_slots=216,records_checked=1512))
    csv_write(output/'actual_call_curves_raw.csv',raw)
    csv_write(output/'calls_to_target_raw.csv',calls)
    csv_write(output/'seed_summary.csv',seed_rows)
    csv_write(output/'target_summary.csv',[dict(method=m,**r) for m in METHODS for r in summary[m]['targets']])
    plot(output,summary)
    return summary,comparisons,seed_stats

def plot(output, summary):
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    styles={'film-ppo':('#0072B2','-','FiLM-PPO'),'uniform-random-action':('#737980',':','Random actions'),
            'cobyla':('#D55E00','--','COBYLA')}
    contract=dict(backend='Python/matplotlib',archetype='quantitative grid',
        claim='Compare quality and attainment under the same actual XFOIL-call budgets.',
        source='Verified frozen individual trajectories',uncertainty='10,000 crossed repeat/condition bootstrap resamples; pointwise 95% bands',
        cost='Refinement only; endpoint carried forward after stopping; no unobserved solver calls',
        outputs=['actual_call_efficiency.pdf','actual_call_efficiency.svg','actual_call_efficiency.png',
                 'target_attainment.pdf','target_attainment.svg','target_attainment.png'])
    core.atomic_json(output/'figure_contract.json',contract)
    def panel(ax,name,label,rate=False):
        for method,(color,style,title) in styles.items():
            y=summary[method]['curves'][name];factor=100 if rate else 1
            ax.plot(BUDGETS,np.array(y['mean'])*factor,color=color,linestyle=style,label=title,lw=1.5)
            ax.fill_between(BUDGETS,np.array(y['low'])*factor,np.array(y['high'])*factor,color=color,alpha=.12,lw=0)
        ax.set(xlabel='Available refinement XFOIL calls',ylabel=label,xlim=(0,40))
        ax.grid(axis='y',color='#E1E5E9',lw=.5)
        if rate:ax.set_ylim(-2,102)
    def save(fig,name):
        for ext in ['pdf','svg','png']:fig.savefig(output/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.7),layout='constrained')
    panel(axes[0],'Q','Mean selected Q');panel(axes[1],'satisfaction','Requirement satisfaction (%)',True)
    axes[0].set_title('(a) Design quality',loc='left');axes[1].set_title('(b) Constraint satisfaction',loc='left')
    axes[0].legend(fontsize=7,loc='lower right');save(fig,'actual_call_efficiency')
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.6),layout='constrained')
    for ax,target in zip(axes.flat,TARGETS):
        panel(ax,f'attainment_Q{target:g}','Runs reaching target (%)',True)
        ax.set_title(f'Q ≥ {target:g} and all constraints',fontsize=8)
    axes.flat[0].legend(fontsize=7,loc='lower right');save(fig,'target_attainment')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--baselines',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resamples',type=int,default=10000)
    a = p.parse_args()
    if a.resamples < 1000:
        p.error("--resamples must be at least 1000")
    _,comp,seeds=analyze(a.source.resolve(),a.baselines.resolve(),a.output.resolve(),a.resamples)
    print(json.dumps(dict(output=str(a.output),between_repeat_stats=seeds,ppo_minus_cobyla_at_10_calls=comp['cobyla']['10']),indent=2))

if __name__=='__main__':main()
