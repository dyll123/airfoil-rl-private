"""Freeze and evaluate independently authored requests; never generate test requests.

The gold numeric conditions and pool preference labels are hidden from the LLM.
An exact deterministic selector receives gold preference labels for an oracle
reference, separating semantic interpretation from numerical selection.
"""
from __future__ import annotations
import argparse, copy, csv, itertools, json, re, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import v5_1_evaluation_core as c
from scripts import evaluate_v5_1_generalization as g
from src.requirements import llm_screening_v5_1 as base
from src.requirements.deepseek import DeepSeekConfig,DeepSeekExtractor
from src.requirements.schema import parse_json_object
from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase

VERSION='v5.1-independent-language-1.0'
MAX_MEAN_Q_LOSS=.5
PREF_KINDS={'none','diversity','reference','thickness_target'}
SCHEMA=copy.deepcopy(base.ACTION_SCHEMA)
SCHEMA['properties']['action']['enum'].append('reference')
PROMPT=base.PLANNER_PROMPT+"""
Additional independently-authored request protocol:
Choose a pool satisfying the user's stated secondary preference, if any, while
its mean Q remains at least (mean Q of the fixed top-5 pool minus 0.5).
For geometric diversity, larger mean pairwise standardized CST distance is better.
For similarity to a named reference, smaller mean reference CST distance is better.
For a specified preferred thickness, smaller mean absolute thickness deviation is better.
Never invent a numeric preferred thickness or an unidentified reference; if these
are ambiguous, record the need for clarification in your rationale.
reference: arguments {"candidate_id":"exact library ID"}. Returns the measured
reference properties and distances to all exposed feasible candidates. References
can be infeasible and are for comparison only; they cannot enter a pool unless
already exposed by screen. You may not use a family label as a distance proxy.
Unlike the original empty-set-only clarification action, this evaluation also
permits clarify after screen when a secondary preference requires an unknown
reference or an unspecified numerical thickness. Ask a specific question;
do not silently assign that missing preference or change hard constraints.
The original hard numerical requirement stays immutable. Use inspect/reference
to support secondary-preference choices. No human gold labels are supplied.
"""

class PreferenceTools(base.ScreeningTools):
    def __init__(self,candidates,condition):
        super().__init__(candidates,condition)
        self.references={s.candidate.naca:s for s in self.ranking}
        self.reference_seen=[]
        self.mean_q_floor=(float(np.mean([s.design_score for s in self.eligible[:5]]))-MAX_MEAN_Q_LOSS) if self.eligible else None

    def execute(self,action):
        if action.get('action')=='clarify' and self.eligible:
            if set(action)!={'action','arguments','rationale'} or not isinstance(action['rationale'],str):raise ValueError('Invalid action schema')
            args=action['arguments']
            if not self.screened or not isinstance(args,dict) or set(args)!={'question'} or not isinstance(args['question'],str) or not args['question'].strip():
                raise ValueError('Preference clarification follows screen and requires a specific question')
            assert c.digest(self.condition)==self.condition_hash
            return dict(status='clarification',pool_ids=[],question=args['question'],requirement_unchanged=True)
        if action.get('action')=='reference':
            assert c.digest(self.condition)==self.condition_hash
            if set(action)!={'action','arguments','rationale'} or not isinstance(action['rationale'],str):raise ValueError('Invalid action schema')
            args=action['arguments']
            if not isinstance(args,dict) or set(args)!={'candidate_id'} or not self.screened:raise ValueError('reference follows screen and accepts one candidate_id')
            key=args['candidate_id']
            if key not in self.references:raise ValueError('Unknown reference ID; do not infer another airfoil')
            ref=self.references[key];rp=np.asarray(ref.candidate.params)
            self.reference_seen.append(key)
            return dict(reference=self.describe(ref),reference_is_diagnostic_only=True,
                distances=[dict(candidate_id=s.candidate.naca,cst_rms_distance=float(np.sqrt(np.mean(((np.asarray(s.candidate.params)-rp)/self.scale)**2)))) for s in self.shortlist])
        result=super().execute(action)
        if action['action']=='screen':
            result.update(minimum_pool_mean_Q=self.mean_q_floor,reference_ids=sorted(self.references))
        if action['action']=='finish':
            q=np.mean([self.lookup[k].design_score for k in result['pool_ids']])
            if q+1e-10<self.mean_q_floor:raise ValueError('Pool mean Q is below the declared quality floor')
        return result

def preference_metrics(ids,tools,gold):
    if not ids:return dict(pool_size=0,feasible=False,mean_Q=None,mean_pairwise_CST=None,mean_reference_CST=None,mean_thickness_deviation=None)
    if not set(ids)<=set(tools.lookup):return dict(pool_size=len(ids),feasible=False,mean_Q=None,mean_pairwise_CST=None,mean_reference_CST=None,mean_thickness_deviation=None)
    pool=[tools.lookup[i] for i in ids];params=np.asarray([s.candidate.params for s in pool])
    d=[np.sqrt(np.mean(((params[i]-params[j])/tools.scale)**2)) for i,j in itertools.combinations(range(len(ids)),2)]
    ref=gold.get('reference_candidate_id');thick=gold.get('preferred_thickness')
    return dict(pool_size=len(ids),feasible=all(s.task_feasible for s in pool),mean_Q=float(np.mean([s.design_score for s in pool])),
        mean_pairwise_CST=float(np.mean(d)) if d else 0.,
        mean_reference_CST=float(np.mean(np.sqrt(np.mean(((params-np.asarray(tools.references[ref].candidate.params))/tools.scale)**2,axis=1)))) if ref else None,
        mean_thickness_deviation=float(np.mean([abs(s.candidate.maximum_thickness_ratio-thick) for s in pool])) if thick is not None else None)

def oracle_pool(tools,gold):
    """Exact subset enumeration over the identical <=20-candidate shortlist."""
    ids=sorted(tools.lookup);k=min(5,len(ids));kind=gold['preference_kind']
    if not ids:return []
    best=None;best_ids=None
    for subset in itertools.combinations(ids,k):
        m=preference_metrics(subset,tools,gold)
        if m['mean_Q']+1e-10<tools.mean_q_floor:continue
        utility={'none':m['mean_Q'],'diversity':m['mean_pairwise_CST'],
                 'reference':-(m['mean_reference_CST'] or 0.),
                 'thickness_target':-(m['mean_thickness_deviation'] or 0.)}[kind]
        key=(utility,m['mean_Q'])
        if best is None or key>best:best=key;best_ids=list(subset)
    assert best_ids is not None
    return best_ids

def load_and_validate(request_file,gold_file,database,minimum=20):
    with request_file.open(encoding='utf-8-sig',newline='') as f:requests=list(csv.DictReader(f))
    requests=[r for r in requests if r.get('request_text','').strip()]
    gold=c.read_json(gold_file)
    assert len(requests)>=minimum,'At least 20 independently authored requests are required; blank templates are not cases'
    assert len({r['author_id'] for r in requests})>=2,'At least two independent authors required'
    assert all(r['independent_author'].strip().lower()=='true' and r['written_at'].strip() for r in requests)
    assert len({r['request_id'] for r in requests})==len(requests),'Duplicate request ID'
    assert all(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',r['request_id']) for r in requests),'Use safe short request IDs'
    labels={r['request_id']:r for r in gold['cases']}
    assert len(labels)==len(gold['cases'])==len(requests) and set(labels)=={r['request_id'] for r in requests}
    refs={x.naca for x in database.candidates}
    assert gold['review_complete'] is True
    assert len(set(gold['reviewer_ids']))>=2,'Two independent label reviews, with adjudication before inference'
    for request in requests:
        label=labels[request['request_id']]
        assert label['expected_status'] in ['ready','clarification','rejected']
        assert label['preference_kind'] in PREF_KINDS
        assert label['adjudicated'] is True and label['evidence'].strip()
        if label['expected_status']=='ready':
            assert label['condition'] and all(k in label['condition'] for k in c.NUMERIC_FIELDS)
            if label['preference_kind']=='reference':assert label['reference_candidate_id'] in refs
            if label['preference_kind']=='thickness_target':assert float(label['preferred_thickness'])>0
            # Each ready task must have a genuine feasible numerical starting pool.
            assert base.fixed_screen(label['condition'],database.candidates)['pool_ids']
        # Free-form wording is preserved byte-for-byte from the collection form.
    return requests,labels

def run_guided(request,condition,candidates,planner,sink):
    tools=PreferenceTools(candidates,condition);history=[];events=[]
    prompt=c.canonical(dict(request=request,validated_requirement=condition,tool_round_budget=5,top_k=5))
    for turn in range(1,6):
        began=time.perf_counter()
        response=planner.extract(prompt,schema=SCHEMA,attempt=turn,feedback=[c.canonical(x) for x in history])
        event=dict(stage='screen',attempt=turn,raw=response.content,metadata=response.metadata,seconds=time.perf_counter()-began)
        try:
            action,_=parse_json_object(response.content);result=tools.execute(action)
            event.update(action=action,observation=result)
        except (ValueError,KeyError,TypeError,AssertionError) as exc:
            result={'error':str(exc)};event['observation']=result
        events.append(event);sink(event);history.append(dict(raw=response.content,observation=result))
        if result.get('status') in ['ready','clarification']:return dict(**result,events=events)
    return dict(status='round_limit',pool_ids=[],events=events)

def summarize_records(out,manifest,records):
    comparisons=[]
    for r in records:
        for arm in ['fixed','guided','fixed_gold_condition','gold_preference_oracle']:
            if arm not in r:continue
            item=r[arm];metrics=item.get('metrics_against_gold',item.get('metrics',{}))
            comparisons.append(dict(request_id=r['request_id'],author_id=r['author_id'],
                preference_kind=r['preference_kind'],arm=arm,status=item.get('status','ready'),
                numeric_exact=r['numeric_exact'],pool_ids=';'.join(item.get('pool_ids',[])),**metrics))
    c.write_csv(out/'preference_comparisons.csv',comparisons)
    events=[c.load_record(f,manifest['binding']) for f in sorted((out/'events').glob('*/*.json'))]
    usage=[e.get('metadata',{}).get('usage',{}) or {} for e in events]
    summary=dict(planned=manifest['case_count'],completed=len(records),
        status_correct=sum(r['status_correct'] for r in records),
        numeric_exact=sum(r.get('numeric_exact') is True for r in records),
        numeric_scored=sum(r.get('numeric_exact') is not None for r in records),
        audited_api_responses=len(events),audited_api_seconds=sum(e.get('seconds',0.) for e in events),
        reported_total_tokens=sum(u.get('total_tokens',0) or 0 for u in usage),
        responses_with_token_usage=sum('total_tokens' in u for u in usage),
        note='Stored responses include retries and resumed attempts; provider failures before a response may be absent. Human rationale and clarification review remains separate.')
    c.atomic_json(out/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['check','freeze','run','summarize'],default='check')
    p.add_argument('--requests',type=Path,required=True);p.add_argument('--gold',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',default='results_v5/protocol_v5_1/task_aware_protocol_v5_1.json')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    protocol,library=c.load_protocol(g.project_path(a.protocol))
    database=TaskAwareRetrievalDatabase(library,expected_params=14,require_current_bounds=False)
    if a.mode=='summarize':
        manifest=c.read_json(out/'run_manifest.json')
        records=[c.load_record(f,manifest['binding']) for f in sorted((out/'records').glob('*.json'))]
        print(c.canonical(summarize_records(out,manifest,records)));return
    requests,labels=load_and_validate(a.requests,a.gold,database)
    freeze=dict(version=VERSION,request_sha256=c.sha(a.requests),gold_sha256=c.sha(a.gold),case_count=len(requests),
        author_count=len({r['author_id'] for r in requests}),runner_sha256=c.sha(Path(__file__)),
        original_sources=g.source_check(),screening_source_sha256=c.sha(ROOT/'src/requirements/llm_screening_v5_1.py'),
        protocol_sha256=c.PROTOCOL_HASH,library_sha256=c.LIBRARY_HASH,
        design=dict(max_mean_Q_loss=MAX_MEAN_Q_LOSS,tool_rounds=5,arms=['LLM-guided','fixed-Q','gold-preference oracle'],
                    oracle='exact subset enumeration; receives human gold preference labels, hidden from LLM',
                    no_model_calls_before_freeze=True,no_online_aerodynamics=True,
                    primary_endpoints=['status correctness','numeric preservation','hard feasibility','secondary-preference utility'],
                    secondary_endpoints=['pool Q','reference regret','clarification usefulness','API calls and tokens']))
    freeze['binding']=c.digest(freeze)
    if a.mode=='check':print(c.canonical(dict(valid=True,case_count=len(requests),authors=freeze['author_count'],api_called=False)));return
    fp=out/'freeze.json'
    if a.mode=='freeze':
        if fp.exists():assert c.read_json(fp)==freeze
        else:c.atomic_json(fp,freeze)
        print('Frozen independently authored requests and human gold labels.');return
    assert fp.exists() and c.read_json(fp)==freeze,'Freeze reviewed requests before model inference'
    config=DeepSeekConfig.from_env();extractor,_=base.make_extractors(config)
    planner=DeepSeekExtractor(config,system_prompt=PROMPT,example_request=None,example_output=None)
    manifest=dict(freeze_binding=freeze['binding'],case_count=len(requests),api_configuration=config.safe_dict())
    manifest['binding']=c.digest(manifest);mp=out/'run_manifest.json'
    if mp.exists():assert c.read_json(mp)==manifest
    else:c.atomic_json(mp,manifest)
    with g.run_lock(out):
        for request in requests:
            rid=request['request_id'];gold=labels[rid];record=out/'records'/f'{rid}.json'
            if record.exists():c.load_record(record,manifest['binding']);continue
            attempt_id=str(time.time_ns())
            def sink(event):c.save_record(out/'events'/rid/f"{attempt_id}_{event['stage']}_{event['attempt']}.json",event,manifest['binding'])
            compiled=base.compile_request(request['request_text'],extractor,base.domain_for_protocol(protocol),event_sink=sink)
            condition=compiled.get('condition');guided=dict(status=compiled['execution_status'],pool_ids=[])
            fixed=dict(status=compiled['execution_status'],pool_ids=[])
            if compiled['execution_status']=='ready':
                condition.update(condition_id=rid,split='independent-language')
                fixed=base.fixed_screen(condition,database.candidates)
                guided=run_guided(request['request_text'],condition,database.candidates,planner,sink)
            numeric=base.numeric_match(condition,gold['condition']) if gold.get('condition') else None
            result=dict(request_id=rid,author_id=request['author_id'],expected_status=gold['expected_status'],
                preference_kind=gold['preference_kind'],
                status_correct=guided['status']==gold['expected_status'],numeric_exact=numeric,
                compilation=compiled,fixed=fixed,guided=guided)
            # Scoring uses the original human gold conditions, never the model's altered values.
            if gold.get('condition') and gold['expected_status']=='ready':
                tools=PreferenceTools(database.candidates,gold['condition'])
                oracle=oracle_pool(tools,gold)
                result['gold_preference_oracle']=dict(pool_ids=oracle,metrics=preference_metrics(oracle,tools,gold))
                result['fixed_gold_condition']=base.fixed_screen(gold['condition'],database.candidates)
                for key in ['fixed','guided','fixed_gold_condition']:
                    result[key]['metrics_against_gold']=preference_metrics(result[key]['pool_ids'],tools,gold)
            c.save_record(record,result,manifest['binding'])
            print(rid,guided['status'],flush=True)

    records=[c.load_record(f,manifest['binding']) for f in sorted((out/'records').glob('*.json'))]
    print(c.canonical(summarize_records(out,manifest,records)))

if __name__=='__main__':main()
