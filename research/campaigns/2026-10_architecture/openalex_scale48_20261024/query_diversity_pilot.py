"""Bounded source-only screen for R49, with exact paired R30 replays."""
from .common import *
from . import query_diversity_core as core
from . import query_racing as parent
from . import query_racing_shards as shards
from .query_diversity_forecast import OUT as FORECAST
from .stage_benchmarks import job
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round49-query-diversity-intent-v1.json'
QUAL=ROOT/'reports/query-diversity-pilot-qualification-v1.json'
REG=ROOT/'registrations/round49-query-diversity-pilot-v1.json'
BASE=ROOT/'reports/query-diversity'
OUT=BASE/'pilot.json'


def context(support,count):
    c,r=parent.validate_case(support,count);paths={a:parent.existing.placement(c,parent.METHODS[a]) for a in ['halving8to4','uniform8']}
    records={a:read(p) for a,p in paths.items()}
    for v in records.values():assert v['fit']==bind(c['fit']) and v['bitwise_independent_requests']
    return dict(case=c['key'],support=int(support),reference_count=int(count),parent_registration=bind(c['registration']),
        parent_fit=bind(c['fit']),placements={a:bind(p) for a,p in paths.items()},
        arrays={a:dict(coordinates=v['coordinates'],**v['arrays']) for a,v in records.items()})


def validate():
    parent.validate();q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['source']==bind(q['source']['path'])
    assert q['core']==bind(core.__file__) and q['intent']==bind(INTENT) and q['forecast']==bind(FORECAST)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def task(args):
    rows,points,positives,initial,radii,lower,upper,halving=args;records=[]
    for i,row in enumerate(rows):
        values={}
        for index in np.roll(np.arange(len(core.ARMS)),-int(row)%len(core.ARMS)):
            arm=core.ARMS[index];wall=time.perf_counter();cpu=time.process_time()
            result=core.optimize(points,positives[i],initial[i],halving[i],radii[i],lower[i],upper[i],arm)
            result.update(cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-wall)
            values[arm]=result
        records.append((int(row),values))
    return records


def comparable(value):
    return {k:v for k,v in value.items() if k not in ['cpu_seconds','wall_seconds']}


def equal(a,b):
    assert set(a)==set(b)
    for key in a:
        if isinstance(a[key],dict):equal(a[key],b[key])
        elif a[key] is None:assert b[key] is None
        else:np.testing.assert_array_equal(a[key],b[key])


def control_check(value,arrays,row):
    k=len(value['seed_indices'])
    for a,b in [('coordinates','coordinates'),('sweeps','sweeps'),('winner','winning_start')]:
        np.testing.assert_array_equal(value[a],arrays[b][row])
    np.testing.assert_array_equal(value['proxy'],arrays['proxy'][row,1])
    for a,b in [('proposals','proposals'),('seed_indices','seeds'),('first_scores','first_scores')]:
        np.testing.assert_array_equal(value[a],arrays[b][row,:k])
    np.testing.assert_array_equal(value['survivors'],arrays['survivors'][row,:len(value['survivors'])])


def source_checks(gain,ratio):
    g=read(INTENT)['pilot']['gate']
    return dict(source_B15_mean=gain>=g['minimum_mean_owner_source_B15_gain_over_halving'],
        incremental_search_CPU=ratio<=g['maximum_search_CPU_ratio_over_replayed_halving'])


def run():
    validate();r=read(REG);config=context(2,1000000);assert config==r['context']
    rows=np.asarray(read(INTENT)['pilot']['rows'],np.int64);start=time.monotonic()
    x=shards.source_inputs(2,1000000,rows)
    assert x['inputs']==r['source_inputs']
    arrays={a:{k:np.load(b['path'],mmap_mode='r') for k,b in v.items()} for a,v in config['arrays'].items()}
    for v in config['arrays'].values():
        for b in v.values():assert bind(b['path'])==b
    tasks=[(*args,np.asarray(arrays['halving8to4']['coordinates'][args[0]])) for args in x['tasks']]
    records=[]
    with mp.get_context('spawn').Pool(4,initializer=parent.single_thread) as pool:
        for output in pool.imap_unordered(task,tasks,chunksize=1):records.extend(output)
    records.sort(key=lambda v:v[0]);assert [v[0] for v in records]==rows.tolist()
    for row,values in records:
        for arm in ['halving8to4','uniform8']:control_check(values[arm+'_replay'],arrays[arm],row)
        baseline=values['halving8to4_replay']['proxy']
        for arm in core.ELIGIBLE:assert values[arm]['proxy']>=baseline
        for arm in core.ARMS:assert values['uniform15']['proxy']>=values[arm]['proxy']
    byrow=dict(records);witnesses=rows[[0,len(rows)//2,-1]];replay_start=time.monotonic()
    for row in witnesses[::-1]:
        args=next(a for a in tasks if row in a[0]);i=int(np.flatnonzero(args[0]==row)[0])
        single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        replay=task(single)[0][1]
        for arm in core.ARMS:equal(comparable(byrow[int(row)][arm]),comparable(replay[arm]))
    replay_seconds=time.monotonic()-replay_start;data=dict(rows=rows,before=x['before'])
    for arm in core.ARMS:
        for key in ['coordinates','proxy','sweeps','winner','cpu_seconds','wall_seconds']:
            data[arm+'__'+key]=np.array([v[arm][key] for _,v in records])
        for key in ['seed_indices','survivors','first_scores']:
            values=np.full((len(rows),15),-1. if key=='first_scores' else -1,dtype=np.float64 if key=='first_scores' else np.int32)
            for i,(_,v) in enumerate(records):values[i,:len(v[arm][key])]=v[arm][key]
            data[arm+'__'+key]=values
        for key in ['proposals','performed']:
            values=np.zeros((len(rows),15,2),dtype=bool if key=='performed' else np.int64)
            for i,(_,v) in enumerate(records):values[i,:len(v[arm][key])]=v[arm][key]
            data[arm+'__'+key]=values
        for key in ['sigma','subsets','objective']:
            data[arm+'__diversity_'+key]=np.array([v[arm]['diversity'][key] if v[arm]['diversity'][key] is not None else np.nan for _,v in records])
    control=data['halving8to4_replay__proxy'];control_cpu=float(data['halving8to4_replay__cpu_seconds'].sum());summaries=[]
    for arm in core.ARMS:
        proxy=data[arm+'__proxy'];cpu=float(data[arm+'__cpu_seconds'].sum());ratio=cpu/control_cpu
        gain=float((proxy-control).mean());checks=source_checks(gain,ratio)
        summaries.append(dict(arm=arm,eligible=arm in core.ELIGIBLE,mean_owner_source_B15=float(proxy.mean()),
            gain_over_halving=gain,source_gate_passed=all(checks.values()),gate_checks=checks,
            changed_queries=int(np.any(data[arm+'__coordinates']!=data['halving8to4_replay__coordinates'],axis=1).sum()),
            mean_sweeps=float(data[arm+'__sweeps'].mean()),mean_proposals=float(data[arm+'__proposals'].sum((1,2)).mean()),
            incremental_search_cpu_seconds=cpu,incremental_search_cpu_ratio=ratio,
            search_cpu_including_halving_fallback_seconds=cpu+(control_cpu if arm in core.ELIGIBLE else 0.),
            search_cpu_including_halving_fallback_ratio=ratio+(1. if arm in core.ELIGIBLE else 0.),
            worker_wall_seconds=float(data[arm+'__wall_seconds'].sum()),
            request_cpu_quantiles=np.quantile(data[arm+'__cpu_seconds'],[0,.5,.95,1]).tolist()))
    BASE.mkdir(parents=True,exist_ok=True);ap=BASE/'pilot.npz';assert not ap.exists();np.savez(ap,**data)
    for v in config['arrays'].values():
        for b in v.values():assert bind(b['path'])==b
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),intent=bind(INTENT),forecast=bind(FORECAST),
        source=bind(__file__),core=bind(core.__file__),context=config,source_inputs=x['inputs'],arrays=bind(ap),records=summaries,
        query_count=len(rows),full_initial_replication_admitted=any(v['eligible'] and v['source_gate_passed'] for v in summaries),
        all_two_control_arms_replayed_bitwise=True,independent_query_witnesses=witnesses.tolist(),extra_replay_seconds=replay_seconds,
        all_points_stay_in_original_owner=True,reference_coordinates_unchanged=True,new_source_vector_lookups=0,
        global_evaluation_truth_arrays_used_for_selection=False,new_global_evaluation_outcomes_opened=False,
        timing_scope='Per-arm search timers exclude reused preparation and original single-start construction. Eligible new arms also reuse the halving fallback; inclusive columns add its separately replayed CPU. The frozen incremental cap2 implies at most3 times replayed halving CPU including that fallback, before common source lookup/original baseline costs. Scheduler ledger also includes preparation and independent replays.',
        interpretation='Source-proxy screen only. Diagnostic uniform15 can dominate source recovery while differing in independent global recall; no global claim is made without scoring.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R49 source screen',[(v['arm'],v['gain_over_halving'],v['incremental_search_cpu_ratio'],v['source_gate_passed']) for v in summaries],flush=True)


def stage():
    validate();q=read(QUAL);config=context(2,1000000);assert config==q['initial_context']
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(core.__file__),qualification=bind(QUAL),intent=bind(INTENT),
        forecast=bind(FORECAST),context=config,source_inputs=q['initial_source_inputs'],registered_utc=now()))
    job('r49-query-diversity-source-pilot',[PYTHON,'-m',MODULE+'.query_diversity_pilot','run'],
        seconds=600,threads=4,memory=6,disk=.02,outputs=[OUT],dependencies=[REG,QUAL,INTENT,FORECAST,*[v['path'] for v in config['placements'].values()]],priority=38)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
