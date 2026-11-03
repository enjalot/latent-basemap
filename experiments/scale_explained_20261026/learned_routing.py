"""Matched-cap allocator control and family-held-out learned routing."""
from .common import *
from .jobs import enqueue,spec
from . import learned_allocator as core,learned_router_model_v3 as model,router_features_v2 as features
from . import composition_routing,map_score,routing_oracle
from experiments.openalex_scale48_20261024 import global_structure_core,recall_budget_core
import numpy as np
import itertools
import sys
import time

STUDY='learned-routing-v1'
REG=ROOT/'registrations'/(STUDY+'.json')
QUAL=ROOT/'reports'/(STUDY+'-qualification.json')
REPORT=ROOT/'reports'/(STUDY+'.json')
BASE=ROOT/'routing'/STUDY
ARMS=['incumbent_replay','kernel_allocator','ridge001','ridge010','ridge100']
RIDGES=dict(ridge001='0.001',ridge010='0.01',ridge100='0.1')


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    r=read(model.REG);before=read(checked(r['source_truth_score']));route=read(checked(r['incumbent_routes']))
    assert before['query_coordinates']==[route['placements']['halving8to4']]
    oracle=read(routing_oracle.RESULT);o=next(v for v in oracle['outputs'] if v['case']=='support4m-ref4m' and v['arm']=='crossfit195')
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(core.__file__),
        parent_numeric_sources=[bind(core.parent.__file__),bind(core.utility.__file__),bind(core.parent.bulk.__file__)],
        model_registration=bind(model.REG),feature_registration=bind(features.REG),index=r['index'],
        fit=r['native_fit'],incumbent_routes=r['incumbent_routes'],incumbent_arm='crossfit195',incumbent_score=r['source_truth_score'],
        query_coordinates=route['placements']['halving8to4'],truth=before['truth'],groups=r['groups'],
        oracle=bind(routing_oracle.RESULT),oracle_arrays=o['arrays'],arms=ARMS,primary_arm='ridge010',
        control='kernel_allocator changes only the allocator. Learned arms use the same allocator and family-held-out probabilities. Every arm retains the incumbent as a feasible fallback.',
        allocator='Inherited fixed144-pair source-mass price grid on all fine cells. Enforce actual incumbent payload and actual globally coalesced request count; complete query owner mandatory. A feasible heuristic, not the exact oracle. Stable strict predicted-mass improvement; retain incumbent on ties.',
        qualification='Integer stack cover must replay every nonempty subset of a synthetic binary tree and all4096 incumbent covers. Synthetic allocation checks mandatory inclusion, both caps, nondecreasing predicted mass and an exhaustive upper bound.',
        primary_gate='Hard205 mean coverage gain>=0.02 with paired-family95% lower>0 against incumbent; all six overall recall lower bounds>=-0.002; every actual per-query request/payload cap passes. Prediction-specific claim additionally requires hard205 coverage lower>0 versus kernel_allocator.',
        inference='10000 paired family-bootstrap draws, seed20261026. One prespecified primary ridge; sensitivities are descriptive. Hard205 membership is the retained outcome-defined development cohort, not a new independent sample.',
        costs='Save full allocator CPU/wall latency, candidate counts and each payload/request count. Source lookup, centroid inference, kernel construction and model fitting are separate additional costs; matched caps do not imply matched compute.',
        ordering='Freeze all route outputs before any learned-route scoring. No primary or reserve fresh query access.',registered_utc=now()))
    enqueue(spec(STUDY+'-qualification',MODULE+'.learned_routing',['qualify'],threads=2,memory=8,seconds=600,disk=.01,
        outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'},dict(path=str(features.OUT),status='complete')])
    for arm in ARMS[1:]:
        deps=[dict(path=str(QUAL),status='passed'),{**bind(REG),'status':'registered'}]
        if arm in RIDGES:deps.append(dict(path=str(model.OUT),status='complete'))
        enqueue(spec(STUDY+'-route-'+arm,MODULE+'.learned_routing',['route',arm],threads=2,memory=8,seconds=3600,
            disk=.1,outputs=[BASE/arm/'routes.json']),dependencies=deps)
    route_deps=[dict(path=str(BASE/arm/'routes.json'),status='complete') for arm in ARMS[1:]]
    for arm in ARMS:
        enqueue(spec(STUDY+'-score-'+arm,MODULE+'.learned_routing',['score',arm],threads=2,memory=8,seconds=1800,
            disk=.1,outputs=[BASE/arm/'scores.json']),dependencies=[{**bind(REG),'status':'registered'},*route_deps])
    enqueue(spec(STUDY+'-report',MODULE+'.learned_routing',['report'],threads=2,memory=4,seconds=900,disk=.01,
        outputs=[REPORT]),dependencies=[dict(path=str(BASE/arm/'scores.json'),status='complete') for arm in ARMS])


def context():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['core']==bind(core.__file__)
    for b in reg['parent_numeric_sources']:checked(b)
    checked(reg['model_registration']);checked(reg['feature_registration'])
    _,fine=composition_routing.old_index(reg['index']);prepared=core.parent.prepare(fine)
    route=read(checked(reg['incumbent_routes']));old={k:load(v) for k,v in route['arms'][reg['incumbent_arm']].items()}
    fit=read(checked(reg['fit']));p=read(checked(fit['partition']));owner=load(p['owner'])[fit['reference_count']:]
    return reg,fine,prepared,old,fit,p,owner


def qualify():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();reg,fine,prepared,old,fit,p,owner=context()
    nodes=[]
    def build(a,n):
        i=len(nodes);nodes.append({})
        nodes[i]=dict(leaf_owner=a,children=[]) if n==1 else dict(leaf_owner=None,children=[build(a,n//2),build(a+n//2,n//2)])
        return i
    build(0,8);pop=np.arange(1,9,dtype=np.int64);tree=core.parent.bulk.tree_state(nodes,pop)
    small=dict(nodes=nodes,tree=tree,populations=pop,cell_owner=np.repeat(np.arange(2),4),
        original_owner_nodes=np.array(nodes[0]['children'],np.int32));prep=core.parent.prepare(small)
    subsets=[np.flatnonzero(bits).astype(np.int32) for bits in itertools.product([False,True],repeat=8) if any(bits)]
    for chosen in subsets:np.testing.assert_array_equal(core.cover(tree,chosen[::-1]),core.parent.bulk.exact_cover(tree,chosen))
    rng=np.random.default_rng(20261026);checks=0
    for repeat in range(100):
        q=repeat%2;mandatory=np.flatnonzero(small['cell_owner']==q)
        incumbent=np.union1d(mandatory,np.flatnonzero(rng.random(8)<.5)).astype(np.int32)
        scores=rng.random(8);scores/=scores.sum();cap=int(pop[incumbent].sum());requests=len(core.cover(tree,incumbent))
        result=core.allocate(small,prep,scores,q,incumbent,cap,requests)
        possible=[v for v in subsets if np.isin(mandatory,v).all() and pop[v].sum()<=cap and len(core.cover(tree,v))<=requests]
        upper=max(core.utility.canonical_utility(v,scores) for v in possible)
        assert result['predicted_mass']<=upper+1e-12
        np.testing.assert_array_equal(core.cover(tree,result['selected']),result['cover']);checks+=1
    offsets=old['window_node_offsets'];ids=old['window_node_ids']
    for row,mask in enumerate(old['loaded_leaves']):
        observed=core.cover(fine['tree'],np.flatnonzero(mask))
        np.testing.assert_array_equal(observed,ids[offsets[row]:offsets[row+1]])
    feat=read(features.OUT);kernel=load(feat['arrays']['kernel']);witness=[]
    for row in [0,819,2048,4095]:
        tick=time.monotonic();value=core.allocate(fine,prepared,kernel[row],int(owner[row]),np.flatnonzero(old['loaded_leaves'][row]),
            int(old['loaded_references'][row]),int(old['request_count'][row]));seconds=time.monotonic()-tick
        np.testing.assert_array_equal(value['cover'],core.parent.bulk.exact_cover(fine['tree'],value['selected']))
        witness.append(dict(row=row,seconds=seconds,requests=value['requests'],payload=value['payload']))
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),core=bind(core.__file__),
        exhaustive_cover_subsets=len(subsets),random_feasibility_and_oracle_bound_checks=checks,
        all4096_incumbent_covers_replayed=True,real_source_only_witnesses=witness,
        evaluation_truth_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Matched-cap learned allocator qualified',flush=True)


def route(arm):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();reg,fine,prepared,old,fit,p,owner=context()
    assert read(QUAL)['status']=='passed' and read(QUAL)['registration']==bind(REG)
    if arm=='kernel_allocator':
        probabilities=read(features.OUT)['arrays']['kernel'];model_binding=None
    else:
        fitted=read(model.OUT);assert fitted['status']=='complete' and fitted['registration']==reg['model_registration']
        probabilities=fitted['probabilities'][RIDGES[arm]];model_binding=bind(model.OUT)
    scores=load(probabilities);nq,nf=scores.shape
    masks=np.zeros((nq,nf),bool);requests=np.empty(nq,np.int64);payload=requests.copy();mass=np.empty(nq);before=mass.copy()
    wall=mass.copy();cpu=mass.copy();proposals=requests.copy();retained=np.empty(nq,bool);witness={}
    for row in range(nq):
        tick=time.monotonic();ct=time.process_time()
        value=core.allocate(fine,prepared,scores[row],int(owner[row]),np.flatnonzero(old['loaded_leaves'][row]),
            int(old['loaded_references'][row]),int(old['request_count'][row]))
        wall[row]=time.monotonic()-tick;cpu[row]=time.process_time()-ct
        masks[row,value['selected']]=True;requests[row]=value['requests'];payload[row]=value['payload']
        mass[row]=value['predicted_mass'];before[row]=value['incumbent_predicted_mass']
        proposals[row]=value['distinct_payload_feasible_proposals'];retained[row]=value['incumbent_retained']
        if row in [0,2048,4095]:witness[row]=value
    for row in [4095,2048,0]:
        value=core.allocate(fine,prepared,scores[row],int(owner[row]),np.flatnonzero(old['loaded_leaves'][row]),
            int(old['loaded_references'][row]),int(old['request_count'][row]))
        for k in value:np.testing.assert_array_equal(value[k],witness[row][k])
    assert (requests<=old['request_count']).all() and (payload<=old['loaded_references']).all()
    arrays=composition_routing.save_arrays(BASE/arm/'routes',dict(loaded_leaves=masks,requests=requests,payload=payload,
        predicted_mass=mass,incumbent_predicted_mass=before,wall_seconds=wall,cpu_seconds=cpu,proposals=proposals,incumbent_retained=retained))
    immutable(BASE/arm/'routes.json',dict(status='complete',registration=bind(REG),arm=arm,probabilities=probabilities,
        model=model_binding,arrays=arrays,all_actual_per_query_caps_passed=True,independent_requests_bitwise=True,
        payload_ratio=float(payload.sum()/old['loaded_references'].sum()),request_ratio=float(requests.sum()/old['request_count'].sum()),
        incumbent_retained_fraction=float(retained.mean()),method_cpu_seconds=float(cpu.sum()),method_wall_seconds=float(wall.sum()),
        latency_quantile_levels=[.5,.9,.95,.99],latency_seconds=np.quantile(wall,[.5,.9,.95,.99]).tolist(),
        evaluation_truth_opened=False,fresh_primary_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Learned routes frozen',arm,flush=True)


def score(arm):
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();reg,fine,prepared,old,fit,p,owner=context()
    frozen=[]
    for name in ARMS[1:]:
        path=BASE/name/'routes.json';d=read(path)
        assert d['status']=='complete' and d['registration']==bind(REG) and not d['evaluation_truth_opened']
        frozen.append(bind(path))
    masks=old['loaded_leaves'] if arm=='incumbent_replay' else load(read(BASE/arm/'routes.json')['arrays']['loaded_leaves'])
    coords=load(fit['coordinates']);q=load(reg['query_coordinates']);ids=load(p['ids']);n=fit['reference_count']
    checked(reg['truth']);meta,a=_load_truth_panel(Path(reg['truth']['path']).parent);truth={**meta,**a}
    result=map_score.view_score(q,coords,ids[n:],ids[:n],truth,fine['reference_cell'],(np.flatnonzero(v) for v in masks))
    payload=old['loaded_references'] if arm=='incumbent_replay' else load(read(BASE/arm/'routes.json')['arrays']['payload'])
    np.testing.assert_array_equal(result['eligible_reference_count'],payload)
    replay=[]
    if arm=='incumbent_replay':
        original=read(checked(reg['incumbent_score']))
        for k in ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','actual_budget','coverage']:
            np.testing.assert_array_equal(result[k],load(original['arrays'][k]));replay.append(k)
    upper=load(reg['oracle_arrays']['coverage']);assert (result['coverage']<=upper+2e-12).all()
    source=Source('openalex-denseon')
    excess,receipt=metrics._top15_source_excess(source.store,source.arrays('proj_8m')[0][:n],source.vectors('dev_queries'),
        result,a['cutoff'],meta['metric']);result['top15_source_distance_excess']=excess;source.close()
    saved=map_score.save(BASE/arm/'scores',result)
    immutable(BASE/arm/'scores.json',dict(status='complete',registration=bind(REG),arm=arm,**saved,
        every_route_frozen_before_scoring=frozen,canonical_incumbent_replayed=replay,all_queries_below_exact_matched_cap_oracle=True,
        source_distance_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt,
        fresh_primary_opened=False,reserve_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Learned routing score complete',arm,flush=True)


def report():
    reg=read(REG);groups=load(reg['groups']);hard=load(reg['oracle_arrays']['hard']);assert hard.sum()==205
    incumbent=read(checked(reg['incumbent_routes']))['arms'][reg['incumbent_arm']]
    request_caps=load(incumbent['request_count']);payload_caps=load(incumbent['loaded_references'])
    summaries={};values={};coverage={};records={}
    for arm in ARMS:
        path=BASE/arm/'scores.json';d=read(path);assert d['status']=='complete' and d['registration']==bind(REG)
        summaries[arm]=d;values[arm]=load(d['arrays']['recall']);coverage[arm]=load(d['arrays']['coverage'])
        inverse={k:load(v)[hard] for k,v in d['inverse_arrays'].items()}
        records[arm]=dict(score=bind(path),recall=d['means'],coverage=d['coverage_mean'],inverse=d['inverse_summary'],
            hard205_recall=values[arm][hard].mean(0).tolist(),hard205_coverage=float(coverage[arm][hard].mean()),
            hard205_inverse=recall_budget_core.describe(inverse),source_distance_excess=d['source_distance_excess'])
        if arm!='incumbent_replay':
            rp=BASE/arm/'routes.json';routes=read(rp)
            assert routes['registration']==bind(REG) and routes['all_actual_per_query_caps_passed']
            assert (load(routes['arrays']['requests'])<=request_caps).all()
            assert (load(routes['arrays']['payload'])<=payload_caps).all()
            records[arm]['routing']=bind(rp)
    contrasts={}
    for arm in ARMS[1:]:
        contrasts[arm]=dict(overall_recall=global_structure_core.family_summary(values[arm]-values['incumbent_replay'],groups,seed=20261026,draws=10000),
            hard_coverage=global_structure_core.family_summary((coverage[arm]-coverage['incumbent_replay'])[hard,None],groups[hard],seed=20261026,draws=10000))
    prediction=global_structure_core.family_summary((coverage['ridge010']-coverage['kernel_allocator'])[hard,None],groups[hard],seed=20261026,draws=10000)
    p=contrasts['ridge010'];hard_pass=p['hard_coverage']['mean'][0]>=.02 and p['hard_coverage']['ci95'][0][0]>0
    recall_pass=min(p['overall_recall']['ci95'][0])>=-.002
    immutable(REPORT,dict(status='complete',registration=bind(REG),methods=records,contrasts_against_incumbent=contrasts,
        prediction_gain_against_kernel_allocator=prediction,
        primary_gate=dict(hard_coverage_passed=bool(hard_pass),overall_recall_passed=bool(recall_pass),
            request_and_payload_caps_passed=True,total_pipeline_passed=bool(hard_pass and recall_pass),
            prediction_specific_passed=bool(prediction['ci95'][0][0]>0)),
        primary_deployment_model=read(model.OUT)['primary_deployment_model'],
        interpretation='Development estimates conditional on the same reference map; family cross-fitting protects supervised prediction, while the retained hard205 cohort remains outcome-defined. No independent confirmation claim.',
        fresh_primary_opened=False,reserve_opened=False,completed_utc=now()))
    print('Learned router development result',dict(hard_coverage=hard_pass,recall=recall_pass,prediction_lower=prediction['ci95'][0][0]),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
