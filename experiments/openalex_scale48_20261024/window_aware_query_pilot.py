"""R48 source-only screen of window-aware query neighbors inside fixed owners."""
from .common import *
from . import window_aware_query_core as core
from . import query_window_fusion as parent
from . import reference_queries
from .public_source import Source
from .stage_benchmarks import job
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round48-window-aware-query-intent-v1.json'
QUAL=ROOT/'reports/window-aware-query-pilot-qualification-v1.json'
REG=ROOT/'registrations/round48-window-aware-query-pilot-v1.json'
BASE=ROOT/'reports/window-aware-query'
OUT=BASE/'pilot.json'


def context(support,count):
    c=parent.case(support,count);_,_,fp,fit,p,world,anchors=reference_queries.context(c['name'])
    assert world.shape==(c['count'],2) and anchors.shape==(4096,15)
    routes=read(c['parent_fine_routes']);a=routes['inputs'];index=routes['index']
    bp=parent.racing.existing.placement(c['search_case'],parent.racing.METHODS['halving8to4']);baseline=read(bp)
    prep_path=ROOT/'data/reference-only-queries'/c['name']/'complete.json';prep=read(prep_path)
    assert baseline['fit']==prep['fit']==a['parent_fit']==bind(fp)
    assert baseline['selection_uses_global_evaluation_truth'] is False and baseline['reference_coordinates_unchanged']
    assert a['reference_coordinates']==fit['coordinates']
    return dict(key=c['key'],name=c['name'],support=int(support),reference_count=int(count),role=fit['reference_role'],
        fit=bind(fp),parent_routes=bind(c['parent_fine_routes']),baseline_placement=bind(bp),preparation=bind(prep_path),
        source_manifest=p['source_role_manifest'],
        arrays=dict(points=fit['coordinates'],ids=a['ids'],owners=a['owner'],owner_positive=fit['query_source15'],
            lower=a['lower'],upper=a['upper'],radius=prep['arrays']['scale'],initial=baseline['coordinates'],
            original_proxy=baseline['arrays']['proxy'],order=index['reference_owner_order'],offsets=index['reference_owner_offsets'],
            masks=routes['arms']['priced_fine075']['loaded_leaves'],loaded=routes['arms']['priced_fine075']['loaded_references']))


def validate():
    parent.validate();q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['source']==bind(q['source']['path'])
    assert q['core']==bind(core.__file__) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def worker_init(config):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    global WORK
    arrays={k:np.load(v['path'],mmap_mode='r') for k,v in config['arrays'].items()}
    source=Source('openalex-denseon');n=config['reference_count']
    assert bind(source.path)==config['source_manifest']
    np.testing.assert_array_equal(source.arrays(config['role'])[1][:n],arrays['ids'][:n])
    np.testing.assert_array_equal(source.arrays('dev_queries')[1],arrays['ids'][n:])
    WORK=dict(config=config,arrays=arrays,source=source,owner_counts=np.bincount(arrays['owners'][:n]))


def task(row):
    row=int(row);w=WORK;c=w['config'];a=w['arrays'];source=w['source'];n=c['reference_count']
    start=time.perf_counter();cpu=time.process_time();cell=int(a['owners'][n+row]);leaves=np.flatnonzero(a['masks'][row])
    positions=np.sort(np.concatenate([a['order'][a['offsets'][leaf]:a['offsets'][leaf+1]] for leaf in leaves]))
    assert len(positions)==a['loaded'][row] and len(np.unique(positions))==len(positions)
    points=np.asarray(a['points'][positions]);owner=a['owners'][positions]==cell
    assert owner.sum()==w['owner_counts'][cell]
    own=np.searchsorted(positions,a['owner_positive'][row]);np.testing.assert_array_equal(positions[own],a['owner_positive'][row])
    initial=np.asarray(a['initial'][row]);lower=np.asarray(a['lower'][cell]);upper=np.nextafter(np.asarray(a['upper'][cell]),lower)
    radius=float(a['radius'][row]);timing={key:0. for key in ['fetch_cpu','fetch_wall','distance_cpu','distance_wall','selection_cpu','selection_wall']}
    wall=time.perf_counter();t=time.process_time();query=source.vectors('dev_queries',[row])[0]
    timing['fetch_cpu']+=time.process_time()-t;timing['fetch_wall']+=time.perf_counter()-wall
    distances=np.empty(len(positions),np.float64)
    for first in range(0,len(positions),1024):
        selected=positions[first:first+1024];wall=time.perf_counter();t=time.process_time();v=source.vectors(c['role'],selected)
        timing['fetch_cpu']+=time.process_time()-t;timing['fetch_wall']+=time.perf_counter()-wall
        wall=time.perf_counter();t=time.process_time();distances[first:first+len(selected)]=core.source_cosine(query,v)
        timing['distance_cpu']+=time.process_time()-t;timing['distance_wall']+=time.perf_counter()-wall
    wall=time.perf_counter();t=time.process_time();positive=core.select_source(distances,a['ids'][positions],int(a['ids'][n+row]))
    timing['selection_cpu']=time.process_time()-t;timing['selection_wall']=time.perf_counter()-wall
    before=core.assess(points,owner,own,positive,initial)[0]
    np.testing.assert_array_equal(before[0],a['original_proxy'][row,1])
    values={'halving_frozen':dict(coordinates=initial.copy(),proxy=before,proposals=0,cpu_seconds=0.,wall_seconds=0.)}
    for index in np.roll(np.arange(3),-row%3):
        arm=core.SEARCH_ARMS[index];wall=time.perf_counter();t=time.process_time()
        value=core.search(points,owner,own,positive,initial,radius,lower,upper,arm)
        value.update(cpu_seconds=time.process_time()-t,wall_seconds=time.perf_counter()-wall,
            proxy=core.assess(points,owner,own,positive,value['coordinates'])[0])
        values[arm]=value
    wall=time.perf_counter();t=time.process_time()
    guarded,accepted=core.guarded(points,owner,own,initial,values['window15_windowneg']['coordinates'])
    values['window15_guarded']=dict(coordinates=guarded,proxy=core.assess(points,owner,own,positive,guarded)[0],proposals=0,
        cpu_seconds=time.process_time()-t,wall_seconds=time.perf_counter()-wall,reused_search_arm='window15_windowneg')
    for v in values.values():
        assert ((v['coordinates']>=lower)&(v['coordinates']<=upper)).all()
        assert np.linalg.norm(v['coordinates']-initial)<=radius+1e-9
    return dict(row=row,query_id=int(a['ids'][n+row]),arms=values,source_positions=positions[positive],source_distances=distances[positive],
        loaded_count=len(positions),owner_count=int(owner.sum()),window_positive_owner_count=int(owner[positive].sum()),
        new_source_vector_count=len(positions)+1,source_scalar_values_read=(len(positions)+1)*len(query),guard_accepted=accepted,
        timing=timing,worker_cpu_seconds=time.process_time()-cpu,worker_wall_seconds=time.perf_counter()-start)


def source_checks(window_gain,owner_change):
    gate=read(INTENT)['pilot']['gate']
    return dict(window_source_mean=window_gain>=gate['minimum_mean_window_source_B15_gain_over_equal_search'],
        owner_source_mean=owner_change>=gate['minimum_mean_owner_source_B15_change_over_equal_search'])


def run():
    validate();r=read(REG);config=context(2,1000000);assert config==r['context'];intent=read(INTENT);rows=np.asarray(intent['pilot']['rows'],np.int64)
    for b in config['arrays'].values():assert bind(b['path'])==b
    start=time.monotonic();records=[]
    with mp.get_context('spawn').Pool(4,initializer=worker_init,initargs=(config,)) as pool:
        for v in pool.imap_unordered(task,rows,chunksize=1):records.append(v)
    records.sort(key=lambda v:v['row']);assert [v['row'] for v in records]==rows.tolist()
    worker_init(config);witnesses=[];replay_start=time.monotonic()
    for v in [records[0],records[len(records)//2],records[-1]][::-1]:
        replay=task(v['row'])
        for key in ['source_positions','source_distances','window_positive_owner_count','guard_accepted']:
            np.testing.assert_array_equal(replay[key],v[key])
        for arm in core.ARMS:
            for key in ['coordinates','proxy','proposals']:
                np.testing.assert_array_equal(replay['arms'][arm][key],v['arms'][arm][key])
        witnesses.append(v['row'])
    WORK['source'].close();replay_seconds=time.monotonic()-replay_start
    for b in config['arrays'].values():assert bind(b['path'])==b
    data=dict(rows=rows,query_ids=np.array([v['query_id'] for v in records],np.int64),
        source_positions=np.array([v['source_positions'] for v in records]),source_distances=np.array([v['source_distances'] for v in records]))
    for key in ['loaded_count','owner_count','window_positive_owner_count','new_source_vector_count','source_scalar_values_read','guard_accepted','worker_cpu_seconds','worker_wall_seconds']:
        data[key]=np.array([v[key] for v in records])
    for key in records[0]['timing']:data['lookup__'+key]=np.array([v['timing'][key] for v in records])
    summaries=[];control=np.array([v['arms']['owner15_extra2']['proxy'] for v in records])
    for arm in core.ARMS:
        for key in ['coordinates','proxy','proposals','cpu_seconds','wall_seconds']:data[arm+'__'+key]=np.array([v['arms'][arm][key] for v in records])
        proxy=data[arm+'__proxy'];delta=(proxy-control).mean(0);checks=source_checks(float(delta[1]),float(delta[0]))
        summaries.append(dict(arm=arm,mean_owner_source_B15=float(proxy[:,0].mean()),mean_window_source_B15=float(proxy[:,1].mean()),
            owner_source_difference_vs_equal_search=float(delta[0]),window_source_difference_vs_equal_search=float(delta[1]),
            changed_queries=int(np.any(data[arm+'__coordinates']!=data['halving_frozen__coordinates'],axis=1).sum()),
            mean_proposals=float(data[arm+'__proposals'].mean()),exclusive_search_CPU_seconds=float(data[arm+'__cpu_seconds'].sum()),
            exclusive_worker_wall_seconds=float(data[arm+'__wall_seconds'].sum()),gate_checks=checks,
            source_gate_passed=all(checks.values()),eligible=arm in intent['source_candidates']))
    BASE.mkdir(parents=True,exist_ok=True);ap=BASE/'pilot.npz';assert not ap.exists();np.savez(ap,**data)
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),intent=bind(INTENT),context=config,
        arrays=bind(ap),query_count=len(rows),records=summaries,
        full_initial_replication_admitted=any(v['source_gate_passed'] and v['eligible'] for v in summaries),
        lookup_work={key:float(data['lookup__'+key].sum()) for key in records[0]['timing']},
        new_source_vectors_read=int(data['new_source_vector_count'].sum()),source_scalar_values_read=int(data['source_scalar_values_read'].sum()),
        independent_query_replay_witnesses=witnesses,extra_replay_elapsed_seconds=replay_seconds,
        frozen_owner_proxy_replayed_all128=True,all_points_stay_in_original_owner=True,reference_coordinates_unchanged=True,
        global_evaluation_truth_arrays_used_for_selection=False,new_global_evaluation_outcomes_opened=False,
        interpretation='Source-only screening objectives from newly computed window-local inference neighbors. Not canonical recall or independently scored query retrieval. Guarded arm reuses the complete window search; its exclusive timer is only extra guard work.',
        source=bind(__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R48 source pilot',[(v['arm'],v['window_source_difference_vs_equal_search'],v['source_gate_passed']) for v in summaries],flush=True)


def stage():
    validate();q=read(QUAL);x=context(2,1000000);assert x==q['initial_context']
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(core.__file__),qualification=bind(QUAL),intent=bind(INTENT),context=x,registered_utc=now()))
    job('r48-window-aware-query-source-pilot',[PYTHON,'-m',MODULE+'.window_aware_query_pilot','run'],
        seconds=600,threads=4,memory=8,disk=.02,outputs=[OUT],dependencies=[REG,QUAL,INTENT,x['parent_routes']['path'],x['baseline_placement']['path']],priority=38)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
