"""R38 source-only 256-query timing screen; no new evaluation truth is read."""
from .common import *
from . import bisector_vertex_core as core
from . import qualify_bisector_vertices as qualification
from . import query_racing as racing
from .stage_benchmarks import job
import multiprocessing as mp
import numpy as np
import time
import sys

INTENT=qualification.INTENT
MASTER=ROOT/'registrations/round38-bisector-vertex-search-pilot-v1.json'
QUAL=ROOT/'reports/bisector-vertex-search-pilot-qualification-v1.json'
BASE=ROOT/'reports/bisector-vertex-search-pilot'
OUT=BASE/'summary.json'
ARMS=['race8to4_replay',*core.ARMS]
CANDIDATES=['vertex32','vertex64']
ROWS=np.arange(0,4096,16,dtype=np.int64)
METHOD='queryrace_halving8to4'
STAT_KEYS=['proxy','cpu_seconds','wall_seconds','proposals','selected_bisectors','competitor_pool_rows',
    'normal_line_calls','candidate_pairs','nonparallel_pairs','parallel_pairs','valid_vertices','raw_probes',
    'skipped_small_crossings','contained_probes','movement','normalized_owner_movement','racing_sweeps','racing_proposals']


def validate():
    racing.validate();q=read(qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(core.__file__) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(Path(__file__))
    assert q['core_qualification']==bind(qualification.QUAL) and q['intent']==bind(INTENT)
    decision=read(racing.BASE/'transfer-admitted.json')
    assert decision['transfer_admitted'] and 'halving8to4' in decision['passing_candidates']
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['rows']==ROWS.tolist() and r['arms']==ARMS and r['intent']==bind(INTENT)


def source_inputs(rows):
    rows=np.asarray(rows,np.int64);assert len(rows)>0 and len(np.unique(rows))==len(rows) and ((rows>=0)&(rows<4096)).all()
    c=racing.case(2,1000000);name=c['name'];n=c['count']
    _,_,fp,fit,p,world,anchors=racing.context(name)
    prepared=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(prepared)
    assert prep['fit']==bind(fp);a={k:racing.array(prep['arrays'][k]) for k in ['scale','lower','upper']}
    ip=racing.existing.placement(c,racing.INITIAL);initial_receipt=read(ip);initial=racing.array(initial_receipt['coordinates'])
    bp=racing.existing.placement(c,METHOD);baseline=read(bp);expected=racing.array(baseline['coordinates'])
    proxy=racing.array(baseline['arrays']['proxy'])[:,1]
    assert initial_receipt['fit']==baseline['fit']==bind(fp) and baseline['arm']=='halving8to4'
    assert baseline['bitwise_independent_requests'] and not baseline['query_interactions']
    owner=racing.array(p['owner']);qo=owner[n:];owner=owner[:n]
    assert len(qo)==4096 and (owner[anchors]==qo[:,None]).all()
    order=np.argsort(owner,kind='stable');sizes=np.bincount(owner);begin=np.r_[0,np.cumsum(sizes)[:-1]]
    tasks=[]
    for cell in np.unique(qo[rows]):
        refs=order[begin[cell]:begin[cell]+sizes[cell]];points=np.asarray(world[refs]);selected=rows[qo[rows]==cell]
        for start in range(0,len(selected),16):
            chosen=selected[start:start+16]
            tasks.append((chosen,points,np.asarray(world[anchors[chosen]]),initial[chosen],expected[chosen],proxy[chosen],
                a['scale'][chosen],a['lower'][chosen],a['upper'][chosen]))
    return dict(case=c,tasks=tasks,inputs=[bind(fp),bind(prepared),bind(ip),bind(bp),fit['coordinates'],fit['query_source15']],
        baseline_placement=bind(bp),selected_rows=rows.tolist())


def rotation(row):return (int(row)+int(row)//16)%len(ARMS)


def task(args):
    rows,points,positive,initial,expected,expected_proxy,radii,lower,upper=args;result=[]
    for index,row in enumerate(rows):
        values={}
        for number in np.roll(np.arange(len(ARMS)),-rotation(row)):
            arm=ARMS[number];wall=time.monotonic();cpu=time.process_time()
            if arm=='race8to4_replay':
                value=racing.core.optimize(points,positive[index],initial[index],radii[index],lower[index],upper[index],'halving8to4')
                np.testing.assert_array_equal(value['coordinates'],expected[index]);np.testing.assert_equal(value['proxy'],expected_proxy[index])
                record=dict(coordinates=value['coordinates'],proxy=value['proxy'],racing_sweeps=value['sweeps'],
                    racing_proposals=int(value['proposals'].sum()))
            else:
                record=core.optimize(points,positive[index],expected[index],lower[index],upper[index],arm)
                np.testing.assert_equal(record['initial_proxy'],expected_proxy[index])
            record=dict(record,cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
            assert ((record['coordinates']>=lower[index])&(record['coordinates']<=upper[index])).all()
            values[arm]=record
        result.append((int(row),values))
    return result


def gate(gain,improved,cpu_ratio,projected,violations=0):
    g=read(INTENT)['pilot_gate']
    checks=dict(mean_source_proxy_gain=gain>=g['minimum_mean_source_proxy_gain'],
        fraction_queries_improved=improved>=g['minimum_fraction_queries_strictly_improved'],
        incremental_CPU=cpu_ratio<=g['maximum_incremental_CPU_ratio_to_replayed_racing'],
        projected_full_wall=projected<=g['maximum_projected_shared_full_wall_seconds'],
        ownership=violations<=g['maximum_ownership_violations'])
    return {key:bool(value) for key,value in checks.items()}


def aggregate(records,rows):
    rows=np.asarray(rows,np.int64);lookup={int(row):i for i,row in enumerate(rows)};seen=np.zeros(len(rows),bool)
    values={a:dict(coordinates=np.empty((len(rows),2)),statistics=np.full((len(rows),len(STAT_KEYS)),np.nan)) for a in ARMS}
    for row,by_arm in records:
        i=lookup[row];assert not seen[i] and set(by_arm)==set(ARMS);seen[i]=True
        for arm,record in by_arm.items():
            values[arm]['coordinates'][i]=record['coordinates']
            values[arm]['statistics'][i]=[record.get(k,np.nan) for k in STAT_KEYS]
    assert seen.all()
    proxy=STAT_KEYS.index('proxy');cpu=STAT_KEYS.index('cpu_seconds');control=values[ARMS[0]]['statistics'];assert (control[:,cpu]>0).all()
    projected=1.25*sum(v['statistics'][:,cpu].sum() for v in values.values())/4*(4096/len(rows))
    metrics={};candidates=[]
    for arm,v in values.items():
        a=v['statistics'];delta=a[:,proxy]-control[:,proxy];assert (delta>=0).all()
        metrics[arm]=dict(mean_source_proxy=float(a[:,proxy].mean()),mean_proxy_gain=float(delta.mean()),
            fraction_queries_improved=float((delta>0).mean()),CPU_seconds=float(a[:,cpu].sum()),
            CPU_ratio_to_replayed_racing=float(a[:,cpu].sum()/control[:,cpu].sum()),
            source_proxy_gain_quantiles=np.quantile(delta,[0,.05,.5,.95,1]).tolist(),
            mean_counters={key:(float(a[:,STAT_KEYS.index(key)].mean()) if np.isfinite(a[:,STAT_KEYS.index(key)]).all() else None)
                for key in STAT_KEYS if key not in ['proxy','cpu_seconds','wall_seconds']})
        if arm in CANDIDATES:
            m=metrics[arm];checks=gate(m['mean_proxy_gain'],m['fraction_queries_improved'],m['CPU_ratio_to_replayed_racing'],projected)
            candidates.append(dict(arm=arm,gate_components=checks,pilot_gate_passed=all(checks.values())))
    return values,dict(metrics=metrics,candidates=candidates,projected_shared_full_wall_seconds=float(projected),
        full_query_panel_admitted=any(v['pilot_gate_passed'] for v in candidates))


def run():
    validate();start=time.monotonic();reg=read(MASTER);source=source_inputs(reg['rows'])
    assert source['inputs']==reg['inputs'] and source['selected_rows']==reg['rows']
    for b in source['inputs']:assert bind(b['path'])==b
    records=[]
    with mp.get_context('spawn').Pool(4,initializer=racing.single_thread) as pool:
        for output in pool.imap_unordered(task,source['tasks'],chunksize=1):records.extend(output)
    values,result=aggregate(records,reg['rows']);BASE.mkdir(parents=True,exist_ok=True);arrays=BASE/'pilot-arrays.npz';assert not arrays.exists()
    np.savez(arrays,rows=np.asarray(reg['rows'],np.int64),**{arm+'_coordinates':v['coordinates'] for arm,v in values.items()},
        **{arm+'_statistics':v['statistics'] for arm,v in values.items()})
    immutable(OUT,dict(status='complete',registration=bind(MASTER),intent=bind(INTENT),qualification=bind(QUAL),
        inputs=source['inputs'],baseline_placement=source['baseline_placement'],query_count=len(reg['rows']),
        source_support_rows=2000000,reference_rows=1000000,arrays=bind(arrays),statistic_columns=STAT_KEYS,
        statistic_missingness='NaN array entries and null counter summaries mean not applicable; no query row is dropped.',
        **result,all_replayed_racing_coordinates_and_proxies_bitwise_equal=True,ownership_violations=0,
        independent_requests=True,new_global_evaluation_truth_opened=False,protected_roles_opened=False,
        timing_scope='Vertex timers are added search after the inherited racing coordinate. Racing replay is separately charged. The projection assumes four workers and adds25% headroom; not a runtime guarantee.',
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R38 source-only pilot complete:',{v['arm']:v['pilot_gate_passed'] for v in result['candidates']},flush=True)


def stage():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),intent=bind(INTENT),
        core_qualification=bind(qualification.QUAL),rows=ROWS.tolist(),arms=ARMS,inputs=q['inputs'],
        baseline_placement=q['baseline_placement'],query_count=256,reference_count=1000000,source_support_rows=2000000,
        source_only_pilot=True,registered_utc=now()))
    job('r38-bisector-vertex-source-pilot',[PYTHON,'-m',MODULE+'.bisector_vertex_pilot','run'],
        seconds=600,threads=4,memory=6,disk=.05,outputs=[OUT],dependencies=[MASTER,QUAL,qualification.QUAL],priority=38)
    print('R38 source-only256-query pilot admitted; no new retrieval score or4M transfer yet.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
