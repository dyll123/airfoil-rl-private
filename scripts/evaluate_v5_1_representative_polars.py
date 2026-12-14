"""Paired off-design XFOIL sweep of the six frozen representative designs.

Each point is an independent cold XFOIL solve. Failed points remain explicit,
without interpolation or surrogate substitution. No RL training is performed.
"""
from __future__ import annotations
import argparse, sys, os, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import v5_1_evaluation_core as c
from scripts import evaluate_v5_1_generalization as g

VERSION='v5.1-paired-polars-1.0'
ALPHAS=[float(x) for x in np.arange(-2.,12.01,.5)]

def coords_for_params(params):
    from src.optimization.multi_objective_env import MultiObjectiveAirfoilEnv
    env=MultiObjectiveAirfoilEnv.__new__(MultiObjectiveAirfoilEnv)
    env.n_weights=7;env.cst_order=6;env.coord_points_per_side=121
    return env._coords_for_solver(np.asarray(params,dtype=np.float32))

def cases_plan(cases):
    assert len(cases)==6 and len({r['task'] for r in cases})==6
    plan=[]
    for case in cases:
        for state in ['initial','selected']:
            d=case[state]
            for alpha in ALPHAS:
                plan.append(dict(case_id=f"{case['task']}__{state}__a{alpha:+05.1f}",task=case['task'],state=state,
                    alpha=alpha,params=d['params'],source_slot=case['slot_id'],source_seed=case['seed'],
                    design_point_reference=dict(cl=d['cl'],cd=d['cd'],ld=d['ld'])))
    return plan

def summarize(output,manifest):
    rows=[]
    for case in manifest['plan']:
        f=output/'records'/f"{case['case_id']}.json"
        if not f.exists():continue
        r=c.load_record(f,manifest['binding'])
        rows.append({k:v for k,v in r.items() if k not in ['raw_result','params','events','design_point_reference']})
    c.write_csv(output/'polar_points.csv',rows)
    anchors=[]
    for r in rows:
        if r['alpha']==4.:
            ref=next(v['design_point_reference'] for v in manifest['plan'] if v['case_id']==r['case_id'])
            anchors.append(dict(case_id=r['case_id'],valid=r['valid'],
                delta_cl=(r['cl']-ref['cl']) if r['valid'] else None,
                delta_cd=(r['cd']-ref['cd']) if r['valid'] else None))
    report=dict(planned=len(manifest['plan']),completed=len(rows),pending=len(manifest['plan'])-len(rows),
        valid=sum(r['valid'] for r in rows),invalid=sum(not r['valid'] for r in rows),
        solver_calls=sum(r['solver_calls'] for r in rows),design_point_checks=anchors,
        interpretation='paired diagnostic at fixed Re and Mach; no claim of reliable post-stall prediction',
        failed_points='reported and shown as gaps, never interpolated')
    c.atomic_json(output/'summary.json',report)
    if rows:plot(output,rows)
    return report

def plot(output,rows):
    c.atomic_json(output/'figure_contract.json',dict(
        purpose='Paired off-design behavior of six frozen retrieved and refined designs',
        evidence='Independent XFOIL solves; failed points shown as gaps and crosses',
        uncertainty='Deterministic diagnostic; no statistical bands or post-stall accuracy claim',
        exports=['pdf','svg','png'],backend='Python matplotlib'))
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
                        'axes.spines.top':False,'axes.spines.right':False})
    tasks=['glider','cargo','cruise','general','high_lift','structural']
    for field,label in [('cl','$C_L$'),('cd','$C_D$'),('ld','$L/D$')]:
        fig,axes=plt.subplots(2,3,figsize=(7.0,4.7),layout='constrained')
        for ax,task in zip(axes.flat,tasks):
            for state,color,style in [('initial','#737980','--'),('selected','#0072B2','-')]:
                lookup={r['alpha']:r for r in rows if r['task']==task and r['state']==state}
                y=[lookup[a][field] if a in lookup and lookup[a]['valid'] else np.nan for a in ALPHAS]
                ax.plot(ALPHAS,y,color=color,linestyle=style,label='Retrieved' if state=='initial' else 'Refined')
                failed=[a for a in ALPHAS if a in lookup and not lookup[a]['valid']]
                if failed:ax.scatter(failed,[.02 if state=='initial' else .07]*len(failed),transform=ax.get_xaxis_transform(),
                                     marker='x',s=12,color=color,clip_on=False)
            ax.axvline(4.,color='#B8BEC5',lw=.7);ax.set(title=task.replace('_',' ').title(),xlabel='Angle of attack (deg)',ylabel=label)
            ax.grid(axis='y',color='#E1E5E9',lw=.5)
        axes.flat[0].legend(fontsize=7,frameon=False)
        for ext in ['pdf','svg','png']:fig.savefig(output/f'polar_{field}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['check','run','summarize'],default='check')
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--xfoil',default='xfoil.exe');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();output=a.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if a.mode=='summarize':print(c.canonical(summarize(output,c.read_json(output/'manifest.json'))));return
    g.source_check()
    cases=c.read_json(a.cases);plan=cases_plan(cases);exe=g.project_path(a.xfoil)
    expected=c.read_json(a.source_manifest)['inputs']['xfoil_sha256']
    if exe.exists():assert c.sha(exe)==expected,'Use the original XFOIL executable'
    # Export exact solver geometry for all 12 frozen shapes, also in offline checks.
    for case in plan:
        if case['alpha']!=4.:continue
        coords=coords_for_params(case['params']);assert coords.shape==(241,2) and np.isfinite(coords).all()
        geometry=output/'geometry';geometry.mkdir(exist_ok=True)
        np.savetxt(geometry/f"{case['task']}__{case['state']}.dat",coords,header=f"{case['task']} {case['state']}",comments='',fmt='%.12g')
    if a.mode=='check':
        report=dict(ready=exe.is_file(),missing=[] if exe.is_file() else [str(exe)],planned_points=348,
                    geometry_pairs=6,geometry_exports=12,angles=ALPHAS,source_check_passed=True,expected_xfoil_sha256=expected)
        c.atomic_json(output/'preflight.json',report);print(c.canonical(report));return
    if not exe.is_file():raise FileNotFoundError(f'Sync original XFOIL executable: {exe}')
    manifest=dict(version=VERSION,plan=plan,source_cases_sha256=c.sha(a.cases),source_manifest_sha256=c.sha(a.source_manifest),
        xfoil_sha256=c.sha(exe),runner_sha256=c.sha(Path(__file__)),flow=dict(reynolds=1e6,mach=0.,ncrit=9.),
        solver=dict(panel_nodes=200,max_iterations=300,timeout=30,retries=0,surrogate=False,point_initialization='independent XFOIL process'),
        max_attempts_per_point=1)
    manifest['binding']=c.digest(manifest);mp=output/'manifest.json'
    if mp.exists():assert c.read_json(mp)==manifest,'Resume binding changed'
    else:c.atomic_json(mp,manifest)
    from src.aerodynamics.xfoil_interface import XFOILAnalyzer
    meter=g.SolverMeter(exe)
    with g.run_lock(output),meter.track():
        analyzer=XFOILAnalyzer(str(exe),allow_surrogate=False,panel_nodes=200,max_iterations=300)
        if not analyzer.available:raise RuntimeError('XFOIL executable unavailable; no formal points committed')
        # Solve the archived design point before sweeping off-design angles.
        ordered=sorted(plan,key=lambda r:(r['alpha']!=4.,r['task'],r['state'],r['alpha']))
        for case in ordered:
            f=output/'records'/f"{case['case_id']}.json"
            if f.exists():c.load_record(f,manifest['binding']);continue
            before=meter.counts['analysis'];began=time.perf_counter()
            result=dict(**case,valid=False,cl=None,cd=None,ld=None,cm=None,error_type=None)
            try:
                raw=analyzer.analyze_coords(coords_for_params(case['params']),alpha=case['alpha'],reynolds=1e6,mach=0.,ncrit=9.)
                valid=(raw.get('converged',False) and 'xfoil' in str(raw.get('source','')).lower()
                       and np.isfinite([raw['Cl'],raw['Cd'],raw['L/D']]).all() and raw['Cd']>0)
                if not valid:raise ValueError('Invalid aerodynamic result')
                result.update(valid=True,cl=raw['Cl'],cd=raw['Cd'],ld=raw['L/D'],cm=raw.get('Cm'),raw_result=raw)
            except OSError:
                raise # Backend spawn/permission errors remain pending.
            except Exception as exc:
                result['error_type']=type(exc).__name__
            result.update(solver_calls=meter.counts['analysis']-before,seconds=time.perf_counter()-began)
            # At alpha=4, reproduce the archived shape performance before accepting the sweep.
            if case['alpha']==4.:
                ref=case['design_point_reference']
                if not result['valid'] or abs(result['cl']-ref['cl'])>1e-4 or abs(result['cd']-ref['cd'])>1e-6:
                    c.atomic_json(output/'design_point_mismatch.json',result)
                    raise RuntimeError('Archived alpha=4 result was not reproduced; inspect solver/geometry before continuing')
            c.save_record(f,result,manifest['binding'])
            print(case['case_id'], 'valid' if result['valid'] else result['error_type'],flush=True)
    print(c.canonical(summarize(output,manifest)))

if __name__=='__main__':main()
