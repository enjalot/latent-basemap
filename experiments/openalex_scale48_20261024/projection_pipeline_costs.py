"""Measure pipeline work and span against the unchanged insertion forecasts."""
from .common import *
from . import projection_pipeline as pipeline
from . import benchmark_projection_costs_v2 as forecast
import sys


QUAL=ROOT/'reports/projection-pipeline-cost-qualification-v1.json'
INTERPRETATION=forecast.INTERPRETATION+' For row-piece successors, scheduler wall seconds is summed job work, not end-to-end elapsed time. Producer elapsed seconds is also a work sum. Pipeline span includes waiting between the earliest preflight/pilot and final assembly. Each distinct job is counted once, including the adopted CLIP pilot and both its original and successor validation. The maximum individual process RSS is not an aggregate concurrent-memory peak.'


def aggregate(jobs):
    assert len({j['id'] for j in jobs})==len(jobs)
    for j in jobs:assert j['status']=='complete' and j['returncode']==0 and j['wall_seconds']>=0
    start=min(datetime.fromisoformat(j['started_utc']) for j in jobs)
    end=max(datetime.fromisoformat(j['ended_utc']) for j in jobs)
    return dict(scheduler_wall_seconds=sum(j['wall_seconds'] for j in jobs),
        scheduler_cpu_seconds=sum(j['cpu_seconds'] for j in jobs),
        scheduler_peak_rss_bytes=max(j['peak_sampled_rss_bytes'] for j in jobs),
        pipeline_first_started_utc=start.isoformat(),pipeline_last_ended_utc=end.isoformat(),
        pipeline_span_seconds=(end-start).total_seconds(),job_count=len(jobs))


def qualify():
    def j(name,start,end,cpu):
        return dict(id=name,status='complete',returncode=0,started_utc=f'2026-01-01T00:00:{start:02d}+00:00',
            ended_utc=f'2026-01-01T00:00:{end:02d}+00:00',wall_seconds=end-start,cpu_seconds=cpu,peak_sampled_rss_bytes=123)
    a,b=j('a',0,30,100),j('b',10,40,110);r=aggregate([a,b])
    assert r['scheduler_wall_seconds']==60 and r['pipeline_span_seconds']==40 and r['scheduler_cpu_seconds']==210
    try:aggregate([a,a])
    except AssertionError:pass
    else:raise AssertionError('Duplicate job work accepted')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),overlapping_span_distinguished_from_work_sum=True,
        duplicate_job_rejected=True,unchanged_forecast=bind(forecast.REG),original_cost_source=bind(forecast.__file__),
        completed_utc=now()))
    print('Projection pipeline cost accounting qualified')


def check(dataset,method):
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['original_cost_source']==bind(forecast.__file__)
    r=pipeline.record(dataset,method);reg=read(pipeline.REG);assert reg['cost_source']==bind(Path(__file__))
    f=next(x for x in read(forecast.REG)['records'] if (x['dataset'],x['method'])==(dataset,method))
    projection,fit,review=map(read,[f['target_projection'],f['target_fit'],f['target_review']])
    assert projection['status']==fit['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==bind(f['target_fit']) and projection['fit_receipt_sha256']==sha(f['target_fit'])
    assert projection['fit_receipt_path']==f['target_fit'] and projection['training_size']==fit['training_size']==4000000
    assert projection['dimension']==fit['parameters']['dimension']
    assert projection['saved_train_coordinates']['unchanged_after_insertion']
    assert projection['saved_train_coordinates']['shape']==[4000000,projection['dimension']]
    assert projection['insertion_batch_permutation_qualification']['passed']
    p=projection['projection_pipeline'];assert p['registration']==bind(pipeline.REG) and p['qualification']==bind(pipeline.QUAL)
    assert p['all_rows_once_in_original_order'] and p['all_original_fit_role_checks_rerun']
    roles={}
    assert set(projection['projection_roles'])==set(forecast.ROLES)
    for role,value in projection['projection_roles'].items():
        s=value['projection'];assert s['fixed_reference_unchanged'] and s['query_parallel']
        assert s['epochs']==100 and s['query_threads']==4 and s['query_batch_size']==1024 and s['seed']==42
        assert s['negative_sample_rate']==fit['parameters']['negative_sample_rate']
        assert value['shape']==[f['target_rows'][role],projection['dimension']] and value['projection_seconds']>0
        roles[role]=dict(rows=value['shape'][0],seconds=value['projection_seconds'],seconds_per_row=value['projection_seconds']/value['shape'][0],
            batch=1024,epochs=100,negative_sample_rate=s['negative_sample_rate'],threads=4)
    expected={r['preflight_job'],r['assembly_job'],*[x['job'] for x in r['pieces']]}
    if r.get('pilot_preflight_job'):expected.add(r['pilot_preflight_job'])
    executions=[];bindings=[]
    for identifier in sorted(expected):
        path=ROOT/'jobs'/identifier/'receipt.json';e=read(path);spec=read(ROOT/'specs'/(identifier+'.job.json'))
        assert e['id']==identifier and e['spec_sha256']==hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        executions.append(e);bindings.append(bind(path))
    totals=aggregate(executions);insertion=sum(v['seconds'] for v in roles.values())
    pre=read(r['preflight']);producer=pre['elapsed_seconds']+projection['elapsed_seconds']
    for x in r['pieces']:producer+=read(x['receipt'])['total_seconds']
    if r.get('pilot_preflight_job'):producer+=read(pipeline.pilot.DIRECTORY/'preflight.json')['elapsed_seconds']
    assert producer>=insertion and totals['scheduler_wall_seconds']>=producer
    assert datetime.fromisoformat(totals['pipeline_first_started_utc'])>datetime.fromisoformat(read(forecast.REG)['registered_utc'])
    audit=read(pre['batch_audit']['path']);assert audit['status']=='passed' and audit['first1024_queries_old_new_reversed_and_single_bitwise']
    observed=dict(projection=bind(f['target_projection']),fit=bind(f['target_fit']),review=bind(f['target_review']),
        training_rows=4000000,dimension=projection['dimension'],roles=roles,insertion_seconds=insertion,
        runner_elapsed_seconds=producer,runner_overhead_seconds=producer-insertion,assembly_elapsed_seconds=projection['elapsed_seconds'],
        scheduler_receipts=bindings,**totals,batch_witness=dict(receipt=pre['batch_audit'],seconds=audit['preflight_wall_seconds']),
        scheduler_minus_runner_seconds=totals['scheduler_wall_seconds']-producer,
        time_accounting='Scheduler and producer elapsed are sums of distinct job work. Pipeline span is separate. Canonical elapsed_seconds counts assembly only.')
    last=f['historical'][-1]
    output=dict(status='complete',dataset=dataset,method=method,forecast=bind(forecast.REG),prospective=True,
        observed=observed,insertion_forecast_errors={k:dict(predicted_seconds=v,actual_over_predicted=insertion/v,actual_minus_predicted_seconds=insertion-v)
            for k,v in f['prediction']['insertion_seconds'].items()},
        observed_role_seconds_per_row_ratios={role:roles[role]['seconds_per_row']/last['roles'][role]['seconds_per_row'] for role in forecast.ROLES},
        batch_changed=any(last['roles'][role]['batch']!=1024 for role in forecast.ROLES),
        interpretation=INTERPRETATION,pipeline_registration=bind(pipeline.REG),source=bind(Path(__file__)),completed_utc=now())
    immutable(ROOT/'reports/benchmark-projection-cost-scaling'/(dataset+'-'+method+'.json'),output)
    print('Projection pipeline cost complete',dataset,method,'insertion',insertion,'work',totals['scheduler_wall_seconds'],'span',totals['pipeline_span_seconds'])


if __name__=='__main__':{'qualify':qualify,'check':check}[sys.argv[1]](*sys.argv[2:])
