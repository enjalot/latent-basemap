"""R47: compose frozen query search and fixed fine windows; test rank fusion."""
from .common import *
from . import bulk_window_routing as previous
from . import bulk_window_inputs as inputs
from . import bulk_window_diagnostics as previous_diagnostics
from . import priced_fine_routing as fineparent
from . import query_racing as racing
from . import query_window_fusion_core as core
from .queue_phase_v11 import injected
from .global_structure_core import family_summary
from .stage_benchmarks import job
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round47-query-window-fusion-intent-v1.json'
MASTER=ROOT/'registrations/round47-query-window-fusion-v1.json'
QUAL=ROOT/'reports/query-window-fusion-qualification-v1.json'
BASE=ROOT/'reports/query-window-fusion'
ARMS=core.ARMS
CASES=inputs.CASES
SOURCE_ARMS=['halving_fine075','rrf60_four_halving']
GATES=dict(minimum_B15_mean_gain=.001,minimum_B15_paired_lower=0.,minimum_other_five_paired_lower=-.002,
    maximum_per_query_payload_ratio_to_fine075=1.,maximum_per_query_requests=8,
    exact_coverage_payload_and_requests_equal_fine075=True)
SCALAR_FIELDS=previous.SCALAR_FIELDS
save_arrays=previous.save_arrays
inverse_core=previous.inverse_core
metrics=previous.metrics


def case(support,count):
    base=inputs.case(support,count);folder=BASE/base['key'];parent=fineparent.case(support,count);search=racing.case(support,count)
    return dict(base,folder=folder,registration=ROOT/'registrations/query-window-fusion'/(base['key']+'.json'),
        routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        parent_fine_routes=parent['routes'],parent_bulk_routes=previous.case(support,count)['routes'],
        fine_control=ROOT/'window-scores/priced-fine-routing'/base['key']/'priced_fine075/summary.json',
        owner_control=racing.inherited.tile_path(search,racing.METHODS['halving8to4']),search_case=search)


def context(support,count):
    c=case(support,count);parent=read(c['parent_fine_routes']);bulk=read(c['parent_bulk_routes'])
    b=parent['inputs']
    assert all(b[k]==v for k,v in bulk['inputs'].items())
    ids=inputs.array(b['ids']);n=c['count'];qi=ids[n:];ri=ids[:n]
    assert len(qi)==4096 and len(np.unique(ids))==len(ids)
    owner=inputs.array(b['owner'])[n:];lo=inputs.array(b['lower']);hi=inputs.array(b['upper'])
    controls={name:read(c[key]) for name,key in [('fine','fine_control'),('owner','owner_control')]}
    identity={k:controls['fine']['identity'][k] for k in ['fit','query_ids_sha256','reference_ids_set_sha256','truth']}
    assert all(controls['owner']['identity'][k]==v for k,v in identity.items())
    assert identity['fit']==b['parent_fit']
    placements={};receipts={};global_scores={}
    for name,method in [('four_start',racing.BASELINE),('halving8to4',racing.METHODS['halving8to4']),('uniform8',racing.METHODS['uniform8'])]:
        p=racing.existing.placement(c['search_case'],method);d=read(p);q=inputs.array(d['coordinates'])
        assert d['status']=='complete' and d['fit']==b['parent_fit'] and q.shape==(4096,2) and np.isfinite(q).all()
        assert ((q>=lo[owner])&(q<hi[owner])).all()
        score=racing.inherited.score_path(c['search_case'],method);s=read(score)
        assert all(s['identity'][k]==v for k,v in identity.items())
        assert s['reference_coordinates']==[b['reference_coordinates']] and s['query_coordinates']==[d['coordinates']]
        if name=='four_start':assert d['coordinates']==b['query_coordinates']
        else:assert d['selection_uses_global_evaluation_truth'] is False and d['reference_coordinates_unchanged']
        placements[name]=d['coordinates'];receipts[name]=bind(p);global_scores[name]=bind(score)
    return dict(inputs=b,placements=placements,placement_receipts=receipts,global_scores=global_scores,
        parent_fine_routes=bind(c['parent_fine_routes']),parent_bulk_routes=bind(c['parent_bulk_routes']),
        fine_control=bind(c['fine_control']),owner_control=bind(c['owner_control']),identity=identity)


def numerical_sources():
    return [Path(m.__file__) for m in [core,previous,inputs,previous_diagnostics,fineparent,racing,inverse_core,metrics]]+[
        Path(__file__).with_name(n+'.py') for n in ['global_structure_core','public_source','query_adaptive_zoom_core','queue_phase_v11']]


def validate():
    fineparent.validate();racing.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['producer']==bind(__file__)
    assert q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    p=read(INTENT);assert p['policies']==core.POLICIES and p['gates']==GATES and p['source_candidates']==SOURCE_ARMS
    if MASTER.exists():
        m=read(MASTER);assert m['source']==bind(__file__) and m['qualification']==bind(QUAL)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(__file__)
    return c,r


def route(support,count):
    c,r=validated_case(support,count);x=context(support,count)
    assert x==r['context']
    fine=read(c['parent_fine_routes']);bulk=read(c['parent_bulk_routes'])
    arms={p['arm']:(bulk['arms']['owner_only'] if p['window']=='owner' else fine['arms']['priced_fine075']) for p in core.POLICIES}
    for p in core.POLICIES:
        data=arms[p['arm']]
        assert inputs.array(data['loaded_references']).shape==(4096,)
        assert inputs.array(data['request_count']).max()<=8
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        inputs=x['inputs'],placements=x['placements'],placement_receipts=x['placement_receipts'],arms=arms,
        index_by_window={'owner':bulk['index'],'fine075':fine['index']},reference_count=c['count'],query_count=4096,
        source_support_rows=c['support']*1000000,parent_fine_routes=x['parent_fine_routes'],parent_bulk_routes=x['parent_bulk_routes'],
        selection_is_exact_frozen_parent_union=True,new_source_lookup_fit_or_routing=False,
        original_owner_and_reference_positions_unchanged=True,evaluation_truth_opened=False,protected_roles_opened=False,
        source=bind(__file__),completed_utc=now()))
    print('R47 frozen windows reused',c['key'],flush=True)


def worker_init(config,truth_positions,offsets,weights):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    def load(b):return np.load(b['path'],mmap_mode='r')
    global WORK
    WORK=dict(config=config,r=load(config['inputs']['reference_coordinates']),ids=load(config['inputs']['ids']),
        queries={a:load(b) for a,b in config['placements'].items()},
        indexes={a:dict(order=load(v['reference_owner_order']),starts=load(v['reference_owner_offsets'])) for a,v in config['index_by_window'].items()},
        masks={a:load(v['loaded_leaves']) for a,v in config['arms'].items()},truth_positions=truth_positions,offsets=offsets,weights=weights)


def score_rows(rows):
    w=WORK;n=w['config']['reference_count'];out=[]
    for row in rows:
        a,b=w['offsets'][row:row+2];views={};results={};timings={}
        for p in core.POLICIES:
            arm=p['arm'];window=p['window']
            if window not in views:
                index=w['indexes'][window];leaves=np.flatnonzero(w['masks'][arm][row])
                positions=np.concatenate([index['order'][index['starts'][leaf]:index['starts'][leaf+1]] for leaf in leaves])
                views[window]=(positions,np.asarray(w['r'][positions],np.float64))
            positions,refs=views[window];queries=np.array([w['queries'][name][row] for name in p['placements']])
            wall=time.perf_counter();cpu=time.process_time()
            results[arm]=core.score_view(p,queries,refs,positions,w['ids'][:n],w['truth_positions'][a:b],w['weights'][a:b],int(w['ids'][n+row]))
            timings[arm]=(time.process_time()-cpu,time.perf_counter()-wall)
        out.append((int(row),results,timings))
    return out


def score(support,count):
    c,r=validated_case(support,count);start=time.monotonic();routing=read(c['routes']);routing_binding=bind(c['routes'])
    assert routing['registration']==bind(c['registration']) and routing['inputs']==r['context']['inputs']
    for v in routing['arms'].values():
        for b in v.values():assert bind(b['path'])==b
    for v in routing['index_by_window'].values():
        for b in v.values():assert bind(b['path'])==b
    for b in [*routing['placements'].values(),routing['inputs']['reference_coordinates'],routing['inputs']['ids']]:assert bind(b['path'])==b
    tp=r['context']['identity']['truth'];assert bind(tp['path'])==tp
    metadata,ta=_load_truth_panel(Path(tp['path']).parent);truth={**metadata,**ta}
    ids=inputs.array(routing['inputs']['ids']);n=c['count'];ri,qi=ids[:n],ids[n:]
    offsets,tids,weights=metrics._validate_truth(truth,qi,ri)
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],tids)]
    keys=['recall','conditional_recall','coverage','requested_budget','actual_budget','eligible_reference_count',
        'full_reference_count_after_self_exclusion','retrieval_top15_reference_positions','retrieval_top15_order_key']
    sample=core.score_view(core.POLICIES[0],np.zeros((1,2)),np.c_[np.arange(16),np.zeros(16)],np.arange(16),np.arange(16),np.arange(15),np.ones(15),99)
    values={arm:{k:np.empty((len(qi),*np.shape(sample[k])),dtype=np.asarray(sample[k]).dtype) for k in keys} for arm in ARMS}
    times={arm:np.empty((len(qi),2)) for arm in ARMS}
    for v in values.values():v.update(truth_offsets=offsets,truth_ids=tids,truth_weights=weights,
        rank_strictly_closer=np.empty(len(tids),np.int64),rank_tie_count=np.empty(len(tids),np.int64))
    seen=np.zeros(len(qi),bool)
    with mp.get_context('spawn').Pool(4,initializer=worker_init,initargs=(routing,positions,offsets,weights)) as pool:
        for rows in pool.imap_unordered(score_rows,[range(first,min(first+16,len(qi))) for first in range(0,len(qi),16)]):
            for row,arms,timing in rows:
                assert not seen[row];seen[row]=True;a,b=offsets[row:row+2]
                for arm,result in arms.items():
                    for key in keys:values[arm][key][row]=result[key]
                    for key in ['rank_strictly_closer','rank_tie_count']:values[arm][key][a:b]=result[key]
                    times[arm][row]=timing[arm]
    assert seen.all() and bind(c['routes'])==routing_binding
    replays={}
    for arm,path in [('fourstart_fine075_replay',c['fine_control']),('halving_owner_replay',c['owner_control'])]:
        control=read(path);replays[arm]=[]
        assert all(control['identity'][k]==v for k,v in r['context']['identity'].items())
        for key,value in values[arm].items():
            original=core.TOP_FIELDS.get(key,key)
            if original in control['arrays']:
                np.testing.assert_array_equal(value,inputs.array(control['arrays'][original]));replays[arm].append(key)
        assert all(k in replays[arm] for k in keys)
    records={};work={}
    for policy in core.POLICIES:
        arm=policy['arm'];v=values[arm]
        np.testing.assert_allclose(inverse_core.recall_at(v,v['requested_budget']),v['recall'],rtol=0,atol=2e-15)
        loaded=inputs.array(routing['arms'][arm]['loaded_references']);np.testing.assert_array_equal(loaded,v['eligible_reference_count'])
        if policy['window']=='fine075':
            for key in ['coverage','eligible_reference_count','requested_budget','actual_budget']:np.testing.assert_array_equal(v[key],values[ARMS[0]][key])
        out=ROOT/'window-scores/query-window-fusion'/c['key']/arm;arrays=save_arrays(out,v);summary=out/'summary.json'
        identity=dict(r['context']['identity'],view='frozen_window_with_query_ranking',window_policy='fine075' if policy['window']=='fine075' else 'owner_only',
            query_ranking_policy=arm,source_support_rows=c['support']*1000000,fitted_reference_count=n)
        immutable(summary,dict(status='complete',identity=identity,arrays=arrays,arm=arm,registration=bind(c['registration']),
            routes=routing_binding,reference_coordinates=[routing['inputs']['reference_coordinates']],
            query_coordinates=[routing['placements'][q] for q in policy['placements']],truth=tp,query_count=len(qi),reference_count=n,
            means=v['recall'].mean(0).tolist(),zero_fraction=(v['recall']==0).mean(0).tolist(),query_quantiles=np.quantile(v['recall'],[0,.05,.5,.95,1],axis=0).tolist(),
            source_neighbor_coverage=dict(mean=float(v['coverage'].mean()),quantiles=np.quantile(v['coverage'],[0,.05,.5,.95,1]).tolist()),
            loaded_references=dict(mean=float(loaded.mean()),quantiles=np.quantile(loaded,[0,.05,.5,.95,1]).tolist()),
            ranking_policy=policy,order_key_semantics='FP64 squared map distance' if policy['kind']=='distance' else 'Negative reciprocal-midrank sum' if policy['kind']=='rrf' else 'Minimum one-based midrank',
            euclidean_single_query_map_ranking=policy['kind']=='distance',original_controls_replayed=replays,
            global_map_or_canonical_score=False,protected_roles_opened=False,source=bind(__file__),completed_utc=now()))
        records[arm]=bind(summary);timing=times[arm]
        work[arm]=dict(arrays=save_arrays(c['folder']/'ordering-work'/arm,dict(cpu_seconds=timing[:,0],wall_seconds=timing[:,1])),
            cpu_seconds=float(timing[:,0].sum()),worker_wall_seconds=float(timing[:,1].sum()),
            cpu_quantiles=np.quantile(timing[:,0],[.5,.95,1]).tolist(),wall_quantiles=np.quantile(timing[:,1],[.5,.95,1]).tolist())
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),routes=routing_binding,scores=records,
        original_controls_replayed=replays,ordering_work=work,source=bind(__file__),elapsed_seconds=time.monotonic()-start,
        timing_scope=read(INTENT)['timing'],completed_utc=now()))
    print('R47 exact query/window ranking',c['key'],{a:values[a]['recall'].mean(0).tolist() for a in ARMS},flush=True)


def checks(pair):
    return dict(B15_mean=pair['mean'][0]>=GATES['minimum_B15_mean_gain'],B15_lower=pair['ci95'][0][0]>0.,
        **{f'budget{j}_lower':pair['ci95'][0][j]>=-.002 for j in range(1,6)})


def readout(support,count):
    c,r=validated_case(support,count);index=read(c['scores']);route=read(c['routes'])
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    a={arm:{k:inputs.array(read(bound['path'])['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']} for arm,bound in index['scores'].items()}
    records=[]
    for policy in core.POLICIES:
        arm=policy['arm'];paired={control:family_summary(a[arm]['recall']-a[control]['recall'],groups) for control in [ARMS[0],'halving_owner_replay','halving_fine075','uniform8_fine075']}
        tests=checks(paired[ARMS[0]])
        if policy['kind']=='rrf':tests.update({'vs_halving_'+k:v for k,v in checks(paired['halving_fine075']).items()})
        requests=inputs.array(route['arms'][arm]['request_count']);base_requests=inputs.array(route['arms'][ARMS[0]]['request_count'])
        equal=all(np.array_equal(a[arm][k],a[ARMS[0]][k]) for k in ['coverage','eligible_reference_count']) and np.array_equal(requests,base_requests)
        tests.update(exact_fine075_coverage_payload_requests=equal,maximum_requests=int(requests.max())<=8)
        records.append(dict(arm=arm,score=index['scores'][arm],paired_recall_differences=paired,gate_checks=tests,
            gate_passed=all(tests.values()),can_authorize_transfer=arm in SOURCE_ARMS,mean_requests=float(requests.mean()),maximum_requests=int(requests.max()),
            mean_loaded_references=float(a[arm]['eligible_reference_count'].mean()),
            maximum_per_query_loading_ratio_to_fine075=float(np.max(a[arm]['eligible_reference_count']/a[ARMS[0]]['eligible_reference_count']))))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),scores=bind(c['scores']),routes=bind(c['routes']),records=records,
        any_source_candidate_passed=any(v['gate_passed'] and v['can_authorize_transfer'] for v in records),
        unchanged_reference_metrics=r['reference_metric_bindings'],uncertainty=read(INTENT)['uncertainty'],source=bind(__file__),completed_utc=now()))
    print('R47 gates',c['key'],{v['arm']:v['gate_passed'] for v in records},flush=True)


def diagnostic_routine(support,count):
    c=case(support,count)
    def reader(path):
        d=read(path)
        if Path(path)==c['scores']:return dict(d,scores=dict(d['scores'],owner_only=d['scores'][ARMS[0]]))
        if 'arrays' in d and 'retrieval_top15_reference_positions' in d['arrays']:
            return dict(d,arrays=dict(d['arrays'],map_top15_reference_positions=d['arrays']['retrieval_top15_reference_positions']))
        return d
    def publication(path,value):
        immutable(path,dict(value,diagnostic_adapter=bind(__file__),diagnostic_qualification=bind(QUAL),
            interpretation='Frozen reference positions and original owners retain their density, shape and tissue. Query placement and within-window ranking can change achieved recall and source-distance excess. Generic fusion keys are not map distances. Inverse targets above fixed source coverage remain unattainable. Costs exclude parent search and routing unless separately listed.'))
    return injected(previous_diagnostics.run,experiment=sys.modules[__name__],read=reader,immutable=publication)


def diagnostics(support,count):
    validate();f=diagnostic_routine(support,count);assert f.__code__ is previous_diagnostics.run.__code__;f(support,count)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        d=read(BASE/'transfer-admitted.json');assert d['transfer_admitted'] and d['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(v for v in master['cases'] if v['key']==c['key']);assert context(support,count)==frozen['context']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(__file__),context=frozen['context'],
        reference_metric_bindings=previous.reference_metrics(c),registered_utc=master['registered_utc']))
    prefix='r47-'+c['key']
    for action,seconds,threads,memory,disk,out,deps,priority in [
        ('route',120,1,3,.01,c['routes'],[MASTER,QUAL,c['registration'],c['parent_fine_routes'],c['parent_bulk_routes']],38),
        ('score',600,4,6 if c['count']==1000000 else 12,.1,c['scores'],[c['routes'],c['fine_control'],c['owner_control']],36),
        ('readout',300,2,3,.01,c['gate'],[c['scores']],35),
        ('diagnostics',300,2,6,.03,c['diagnostics'],[c['scores'],c['routes']],39)]:
        job(prefix+'-'+action,[PYTHON,'-m',MODULE+'.query_window_fusion',action,support,count],seconds=seconds,threads=threads,memory=memory,disk=disk,outputs=[out],dependencies=deps,priority=priority)
    if (c['support'],c['count'])==CASES[0]:
        job('r47-close-initial',[PYTHON,'-m',MODULE+'.query_window_fusion','close_initial'],seconds=120,threads=1,memory=2,disk=.01,
            outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)


def close_initial():
    validate();c=case(*CASES[0]);g=read(c['gate']);assert g['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(MASTER),gate=bind(c['gate']),transfer_admitted=g['any_source_candidate_passed'],
        passing_candidates=[v['arm'] for v in g['records'] if v['gate_passed'] and v['can_authorize_transfer']],policy=read(INTENT)['scale_policy'],completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),cases=q['cases'],
        gates=GATES,policies=core.POLICIES,bound_sources=q['bound_sources'],registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
