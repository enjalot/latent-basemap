"""R57 frozen windows, independent query placement and reference-local scale ranking."""
from .common import *
from . import bulk_window_routing as previous
from . import bulk_window_inputs as inputs
from . import bulk_window_diagnostics as previous_diagnostics
from . import priced_fine_routing as fineparent
from . import query_racing as racing
from . import density_query_composition_core as core
from . import query_window_fusion as composition
from . import source_stopping_routing as windowparent
from .queue_phase_v11 import injected
from .global_structure_core import family_summary
from .stage_benchmarks import job
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round57-density-query-composition-intent-v1.json'
MASTER=ROOT/'registrations/round57-density-query-composition-v1.json'
QUAL=ROOT/'reports/density-query-composition-qualification-v1.json'
BASE=ROOT/'reports/density-query-composition'
ARMS=core.ARMS
CASES=inputs.CASES
SOURCE_ARMS=core.SOURCE_ARMS
GATES=read(INTENT)['gates']
QUERY_COUNT=4096
WINDOW_CONTROL=dict(mass095=ARMS[0],mass098=ARMS[1],fine075=ARMS[2],owner=ARMS[3])
SCALAR_FIELDS=previous.SCALAR_FIELDS
save_arrays=previous.save_arrays
inverse_core=previous.inverse_core
metrics=previous.metrics


def case(support,count):
    c=composition.case(support,count);parent=windowparent.case(support,count);folder=BASE/c['key']
    controls={ARMS[0]:ROOT/'window-scores/source-stopping-routing'/c['key']/'optional_mass095/summary.json',
        ARMS[1]:ROOT/'window-scores/source-stopping-routing'/c['key']/'optional_mass098/summary.json',
        ARMS[2]:ROOT/'window-scores/query-window-fusion'/c['key']/'halving_fine075/summary.json',
        ARMS[3]:ROOT/'window-scores/query-window-fusion'/c['key']/'halving_owner_replay/summary.json'}
    return dict(c,folder=folder,registration=ROOT/'registrations/density-query-composition'/(c['key']+'.json'),
        radii=folder/'radii.json',routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        window_routes=parent['routes'],controls=controls,tau2_score=parent['tau2_score'])


def context(support,count):
    c=case(support,count);x=composition.context(support,count);route=read(c['window_routes'])
    assert route['inputs']==x['inputs'] and route['evaluation_truth_opened'] is False
    for path in [*c['controls'].values(),c['tau2_score']]:
        control=read(path);assert all(control['identity'][k]==v for k,v in x['identity'].items())
    return dict(x,window_routes=bind(c['window_routes']),controls={a:bind(p) for a,p in c['controls'].items()},tau2_score=bind(c['tau2_score']))


def numerical_sources():
    return list(dict.fromkeys([*composition.numerical_sources(),*windowparent.numerical_sources(),Path(core.__file__),Path(composition.__file__),Path(windowparent.__file__)]))


def validate():
    composition.validate();windowparent.validate();q=read(QUAL)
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


def prepare_radii(support,count):
    c,r=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    b=r['context']['inputs']['reference_coordinates'];assert bind(b['path'])==b
    points=inputs.array(b);assert points.shape==(c['count'],2)
    raw,effective,detail=core.radii(points,workers=4)
    arrays=save_arrays(c['folder']/'radii',dict(raw_radius_squared=raw,effective_radius_squared=effective))
    assert bind(b['path'])==b
    immutable(c['radii'],dict(status='complete',registration=bind(c['registration']),reference_coordinates=b,arrays=arrays,diagnostics=detail,
        queries_source_vectors_truth_and_labels_opened=False,reference_coordinates_unchanged=True,source=bind(__file__),
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R57 reference radii',c['key'],detail,flush=True)


def route(support,count):
    c,r=validated_case(support,count);x=context(support,count);assert x==r['context']
    fine=read(c['parent_fine_routes']);bulk=read(c['parent_bulk_routes']);windows=read(c['window_routes']);radius=read(c['radii'])
    assert radius['registration']==bind(c['registration']) and radius['reference_coordinates']==x['inputs']['reference_coordinates']
    bywindow=dict(owner=bulk['arms']['owner_only'],fine075=fine['arms']['priced_fine075'],
        mass095=windows['arms']['optional_mass095'],mass098=windows['arms']['optional_mass098'])
    arms={p['arm']:bywindow[p['window']] for p in core.POLICIES}
    for p in core.POLICIES:
        assert inputs.array(arms[p['arm']]['loaded_references']).shape==(QUERY_COUNT,)
        assert inputs.array(arms[p['arm']]['request_count']).max()<=8
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        inputs=x['inputs'],placements=x['placements'],placement_receipts=x['placement_receipts'],arms=arms,
        radius_receipt=bind(c['radii']),radius_squared=radius['arrays']['effective_radius_squared'],
        index_by_window=dict(owner=bulk['index'],fine075=fine['index'],mass095=windows['index'],mass098=windows['index']),
        bulk12=windows['arms']['bulk12_replay'],reference_count=c['count'],query_count=QUERY_COUNT,source_support_rows=c['support']*1000000,
        parent_fine_routes=x['parent_fine_routes'],parent_bulk_routes=x['parent_bulk_routes'],window_routes=x['window_routes'],
        selection_is_exact_frozen_parent_union=True,new_source_lookup_fit_or_routing=False,
        original_owner_and_reference_positions_unchanged=True,evaluation_truth_opened=False,protected_roles_opened=False,
        source=bind(__file__),completed_utc=now()))
    print('R57 frozen windows and reference radii bound',c['key'],flush=True)


def worker_init(config,truth_positions,offsets,weights):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    def load(b):return np.load(b['path'],mmap_mode='r')
    global WORK
    WORK=dict(config=config,r=load(config['inputs']['reference_coordinates']),ids=load(config['inputs']['ids']),radius=load(config['radius_squared']),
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
            results[arm]=core.score_view(p,queries,refs,positions,w['ids'][:n],w['truth_positions'][a:b],w['weights'][a:b],int(w['ids'][n+row]),radius_squared=w['radius'][positions] if p['kind']=='local_scale' else None)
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
    for b in [*routing['placements'].values(),routing['inputs']['reference_coordinates'],routing['inputs']['ids'],routing['radius_squared']]:assert bind(b['path'])==b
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
    for arm,path in c['controls'].items():
        control=read(path);replays[arm]=[]
        assert all(control['identity'][k]==v for k,v in r['context']['identity'].items())
        for key,value in values[arm].items():
            original=key if key in control['arrays'] else core.TOP_FIELDS.get(key,key)
            if original in control['arrays']:
                np.testing.assert_array_equal(value,inputs.array(control['arrays'][original]));replays[arm].append(key)
        assert all(k in replays[arm] for k in keys)
    records={};work={}
    for policy in core.POLICIES:
        arm=policy['arm'];v=values[arm]
        np.testing.assert_allclose(inverse_core.recall_at(v,v['requested_budget']),v['recall'],rtol=0,atol=2e-15)
        loaded=inputs.array(routing['arms'][arm]['loaded_references']);np.testing.assert_array_equal(loaded,v['eligible_reference_count'])
        for key in ['coverage','eligible_reference_count','requested_budget','actual_budget']:
            np.testing.assert_array_equal(v[key],values[WINDOW_CONTROL[policy['window']]][key])
        out=ROOT/'window-scores/density-query-composition'/c['key']/arm;arrays=save_arrays(out,v);summary=out/'summary.json'
        identity=dict(r['context']['identity'],view='frozen_window_with_query_ranking',window_policy=policy['window'],
            query_ranking_policy=arm,source_support_rows=c['support']*1000000,fitted_reference_count=n)
        immutable(summary,dict(status='complete',identity=identity,arrays=arrays,arm=arm,registration=bind(c['registration']),
            routes=routing_binding,reference_coordinates=[routing['inputs']['reference_coordinates']],
            query_coordinates=[routing['placements'][q] for q in policy['placements']],truth=tp,query_count=len(qi),reference_count=n,
            means=v['recall'].mean(0).tolist(),zero_fraction=(v['recall']==0).mean(0).tolist(),query_quantiles=np.quantile(v['recall'],[0,.05,.5,.95,1],axis=0).tolist(),
            source_neighbor_coverage=dict(mean=float(v['coverage'].mean()),quantiles=np.quantile(v['coverage'],[0,.05,.5,.95,1]).tolist()),
            loaded_references=dict(mean=float(loaded.mean()),quantiles=np.quantile(loaded,[0,.05,.5,.95,1]).tolist()),
            ranking_policy=policy,radius_receipt=routing['radius_receipt'],order_key_semantics='FP64 squared map distance' if policy['kind']=='distance' else 'FP64 squared map distance / effective reference radius squared ** exponent; generic retrieval key',
            euclidean_single_query_map_ranking=policy['kind']=='distance',original_controls_replayed=replays,
            global_map_or_canonical_score=False,protected_roles_opened=False,source=bind(__file__),completed_utc=now()))
        records[arm]=bind(summary);timing=times[arm]
        work[arm]=dict(arrays=save_arrays(c['folder']/'ordering-work'/arm,dict(cpu_seconds=timing[:,0],wall_seconds=timing[:,1])),
            cpu_seconds=float(timing[:,0].sum()),worker_wall_seconds=float(timing[:,1].sum()),
            cpu_quantiles=np.quantile(timing[:,0],[.5,.95,1]).tolist(),wall_quantiles=np.quantile(timing[:,1],[.5,.95,1]).tolist())
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),routes=routing_binding,scores=records,
        original_controls_replayed=replays,ordering_work=work,source=bind(__file__),elapsed_seconds=time.monotonic()-start,
        timing_scope=read(INTENT)['timing'],completed_utc=now()))
    print('R57 exact query/window ranking',c['key'],{a:values[a]['recall'].mean(0).tolist() for a in ARMS},flush=True)


def checks(policy,paired,budget):
    tests={}
    for label,index,threshold in [('matched_fourstart',0,GATES['minimum_B15_gain_over_matched_fourstart']),
        ('halving_fine075',5,GATES['minimum_FFR1_gain_over_halving_fine075']),('tau2',5,GATES['minimum_FFR1_gain_over_tau2'])]:
        pair=paired[label];tests[label+'_mean']=bool(pair['mean'][index]>=threshold);tests[label+'_lower']=bool(pair['ci95'][0][index]>0.)
        for j in range(6):
            if j!=index:tests[label+f'_budget{j}_lower']=bool(pair['ci95'][0][j]>=-.002)
    if policy['kind']=='local_scale':
        pair=paired['ordinary_composition'];tests['local_B15_mean']=bool(pair['mean'][0]>=GATES['local_scale_additional_B15_gain_over_halving_mass095'])
        tests['local_B15_lower']=bool(pair['ci95'][0][0]>GATES['local_scale_additional_B15_paired_lower_over_halving_mass095'])
        for j in range(1,6):tests[f'local_budget{j}_lower']=bool(pair['ci95'][0][j]>=GATES['local_scale_other_five_lower_over_halving_mass095'])
    tests.update(exact_parent_coverage_payload_requests=bool(budget['exact_parent']),
        maximum_payload=bool(budget['maximum_payload_ratio']<=GATES['maximum_per_query_payload_ratio_to_bulk12']),
        mean_requests=bool(budget['mean_request_ratio']<=GATES['maximum_mean_request_ratio_to_bulk12']),
        maximum_requests=bool(budget['maximum_requests']<=GATES['maximum_per_query_requests']))
    return tests


def readout(support,count):
    c,r=validated_case(support,count);index=read(c['scores']);route=read(c['routes'])
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    a={arm:{k:inputs.array(read(bound['path'])['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']} for arm,bound in index['scores'].items()}
    tau=inputs.array(read(c['tau2_score'])['arrays']['recall']);bulk={k:inputs.array(route['bulk12'][k]) for k in ['loaded_references','request_count']}
    records=[]
    for policy in core.POLICIES:
        arm=policy['arm'];control=WINDOW_CONTROL[policy['window']]
        counterparts=dict(matched_fourstart=a[control]['recall'],halving_fine075=a[ARMS[2]]['recall'],tau2=tau,ordinary_composition=a['halving_mass095']['recall'])
        paired={label:family_summary(a[arm]['recall']-v,groups) for label,v in counterparts.items()}
        requests=inputs.array(route['arms'][arm]['request_count']);base_requests=inputs.array(route['arms'][control]['request_count'])
        equal=all(np.array_equal(a[arm][k],a[control][k]) for k in ['coverage','eligible_reference_count']) and np.array_equal(requests,base_requests)
        budget=dict(exact_parent=equal,maximum_payload_ratio=float(np.max(a[arm]['eligible_reference_count']/bulk['loaded_references'])),
            mean_request_ratio=float(requests.mean()/bulk['request_count'].mean()),maximum_requests=int(requests.max()))
        tests=checks(policy,paired,budget)
        records.append(dict(arm=arm,score=index['scores'][arm],matched_window_control=control,paired_recall_differences=paired,gate_checks=tests,
            gate_passed=all(tests.values()),can_authorize_transfer=arm in SOURCE_ARMS,mean_requests=float(requests.mean()),maximum_requests=int(requests.max()),
            mean_loaded_references=float(a[arm]['eligible_reference_count'].mean()),budget_checks=budget))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),scores=bind(c['scores']),routes=bind(c['routes']),records=records,
        any_source_candidate_passed=any(v['gate_passed'] and v['can_authorize_transfer'] for v in records),
        unchanged_reference_metrics=r['reference_metric_bindings'],uncertainty=read(INTENT)['uncertainty'],source=bind(__file__),completed_utc=now()))
    print('R57 gates',c['key'],{v['arm']:v['gate_passed'] for v in records},flush=True)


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
            interpretation='Frozen reference positions and original owners retain their density, shape and tissue. Query placement and within-window ranking can change achieved recall and source-distance excess. Locally normalized ordering keys are not map distances. Reference-local radii do not alter the inherited geometric density metrics. Inverse targets above fixed source coverage remain unattainable. Costs exclude parent search and routing unless separately listed.'))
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
    prefix='r57-'+c['key'];common=[MASTER,QUAL,INTENT,c['registration']]
    for action,seconds,threads,memory,disk,out,deps,priority in [
        ('prepare_radii',1200,4,4,.08,c['radii'],common,37),
        ('route',120,1,3,.01,c['routes'],[*common,c['radii'],c['window_routes'],c['parent_fine_routes'],c['parent_bulk_routes']],38),
        ('score',600,4,6 if c['count']==1000000 else 12,.12,c['scores'],[c['routes'],*c['controls'].values()],36),
        ('readout',300,2,3,.01,c['gate'],[c['scores'],c['tau2_score']],35),
        ('diagnostics',300,2,6,.04,c['diagnostics'],[c['scores'],c['routes']],39)]:
        job(prefix+'-'+action,[PYTHON,'-m',MODULE+'.density_query_composition',action,support,count],seconds=seconds,threads=threads,memory=memory,disk=disk,outputs=[out],dependencies=deps,priority=priority)
    if (c['support'],c['count'])==CASES[0]:
        job('r57-close-initial',[PYTHON,'-m',MODULE+'.density_query_composition','close_initial'],seconds=120,threads=1,memory=2,disk=.01,
            outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)
        job('r57-stage-transfers',[PYTHON,'-m',MODULE+'.density_query_composition','advance'],seconds=120,threads=1,memory=2,disk=.01,
            outputs=[BASE/'transfer-staged.json'],dependencies=[BASE/'transfer-admitted.json'],priority=34)


def close_initial():
    validate();c=case(*CASES[0]);g=read(c['gate']);assert g['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(MASTER),gate=bind(c['gate']),transfer_admitted=g['any_source_candidate_passed'],
        passing_candidates=[v['arm'] for v in g['records'] if v['gate_passed'] and v['can_authorize_transfer']],policy=read(INTENT)['scale_policy'],completed_utc=now()))


def advance():
    validate();decision=read(BASE/'transfer-admitted.json');assert decision['registration']==bind(MASTER)
    if decision['transfer_admitted']:
        for support,count in CASES[1:]:stage(support,count)
    immutable(BASE/'transfer-staged.json',dict(status='complete',registration=bind(MASTER),decision=bind(BASE/'transfer-admitted.json'),
        transfer_admitted=decision['transfer_admitted'],cases=CASES[1:] if decision['transfer_admitted'] else [],completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),cases=q['cases'],
        gates=GATES,policies=core.POLICIES,bound_sources=q['bound_sources'],registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
