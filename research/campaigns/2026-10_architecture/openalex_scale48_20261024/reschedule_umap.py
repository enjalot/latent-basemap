"""Give long canonical fits earlier admission and evidence-based time bounds."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate,admission_lock
import math


def run():
    forecast=ROOT/'registrations/benchmark-fit-cost-forecast-v1.json';f=read(forecast)
    queue=[]
    for p in (ROOT/'queue').glob('*.json'):
        q=read(p)
        if not (ROOT/'queue-cancelled'/(q['id']+'.json')).exists():
            queue.append((q,read(q['job']['path'])))
    plans=[];untouched=[]
    for r in f['records']:
        if not r['method'].startswith('U'):continue
        original='bench4m-'+r['dataset']+'-'+r['method']+('' if r['method']=='U3-d' else '-admission-v2')
        pair=next((q,s) for q,s in queue if s['id']==original);q,s=pair
        state=ROOT/'jobs'/original/'state.json'
        if state.exists() and read(state)['status']!='deferred':
            untouched.append(dict(id=original,state=bind(state),reason='Already started; preserve its execution and existing hard timeout.'))
            continue
        predicted=max(r['predictions_fit_seconds'].values())
        seconds=max(s['seconds'],math.ceil(1.15*predicted/1800)*1800)
        priority=61-math.ceil(seconds/3600)
        successor=dict(s,id=original+'-time-v3',seconds=seconds)
        oldreceipt=str(ROOT/'jobs'/original/'receipt.json');newreceipt=str(ROOT/'jobs'/successor['id']/'receipt.json')
        reviewers=[(rq,rs) for rq,rs in queue if oldreceipt in rs['argv'] and not rs['is_fit']]
        assert len(reviewers)==1,(original,[rs['id'] for _,rs in reviewers])
        rq,rs=reviewers[0];assert '--job' in rs['argv']
        argv=list(rs['argv']);assert argv[argv.index('--job')+1]==oldreceipt;argv[argv.index('--job')+1]=newreceipt
        reviewer=dict(rs,id=rs['id']+'-time-v4',argv=argv)
        validate(successor,read(ROOT/'campaign.json'));validate(reviewer,read(ROOT/'campaign.json'))
        assert not (ROOT/'jobs'/rs['id']/'state.json').exists()
        plans.append(dict(dataset=r['dataset'],method=r['method'],original_job=q['job'],original_queue=q,
            original_review_job=rq['job'],original_review_queue=rq,successor=successor,reviewer=reviewer,
            reviewer_dependencies=[newreceipt if d==oldreceipt else d for d in rq['dependencies']],
            priority=priority,maximum_frozen_prediction_seconds=predicted))
    rp=ROOT/'registrations/umap-runtime-admission-v3.json'
    immutable(rp,dict(status='registered',forecast=bind(forecast),plans=plans,active_jobs_unchanged=untouched,
        rule='For unstarted fits only,max(existingbound,roundup_to30minutes(1.15*maxfrozenprediction));priority61-ceil(boundhours),so longer bounds are admitted earlier.',
        reason='Some frozen historical power forecasts exceed the original2hdefault or4h10mn60caps. All fit bounds must finish before the campaign11:37UTCfit cutoff. Earlier admission for long bounds reduces late deadline rejection;it does not alter training.',
        numerical_changes=False,fit_specs_runtime_contracts_memory_and_threads_unchanged=True,
        note='These forecasts are scheduling heuristics,not validated runtime laws. The activeFinewebdefault fit keeps its7200secondbound;any failure remains visible andrequires a new reviewed attempt.',
        source=bind(Path(__file__)),registered_utc=now()))
    with admission_lock(ROOT):
        for plan in plans:
            old=read(plan['original_job']['path']);p=ROOT/'jobs'/old['id']/'state.json'
            assert not p.exists() or (read(p)['status']=='deferred' and not read(p).get('child'))
            assert not (ROOT/'jobs'/old['id']/'receipt.json').exists()
            oldreview=read(plan['original_review_job']['path']);assert not (ROOT/'jobs'/oldreview['id']/'state.json').exists()
            for previous,successor in [(old,plan['successor']),(oldreview,plan['reviewer'])]:
                immutable(ROOT/'queue-cancelled'/(previous['id']+'.json'),dict(reason='Unstarted canonical fit/review rescheduled from frozen fit-cost forecasts;no numerical change.',
                    successor=successor['id'],registration=bind(rp),cancelled_utc=now()))
    for plan in plans:
        for spec,deps,priority in [(plan['successor'],plan['original_queue']['dependencies'],plan['priority']),
                                  (plan['reviewer'],plan['reviewer_dependencies'],plan['original_review_queue']['priority'])]:
            job(spec['id'],spec['argv'],gpu=spec['gpu'],fit=spec['is_fit'],seconds=spec['seconds'],threads=spec['threads'],
                memory=spec['memory_gib'],disk=spec['disk_gib'],outputs=spec['expected_outputs'],dependencies=deps,
                priority=priority,env=spec.get('env',{}))
            assert read(ROOT/'specs'/(spec['id']+'.job.json'))==spec
    print(json.dumps([dict(dataset=p['dataset'],method=p['method'],bound_hours=p['successor']['seconds']/3600,
                           priority=p['priority']) for p in plans]),flush=True)


if __name__=='__main__':run()
