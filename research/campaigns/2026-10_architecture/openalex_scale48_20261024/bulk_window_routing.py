"""R31: frozen whole-tile selections and exact restricted-map evaluation."""
from .common import *
from . import bulk_window_core as core
from . import bulk_window_inputs as inputs
from . import qualify_bulk_window_routing as qualification
from . import query_adaptive_zoom_core as scorer
from . import recall_budget_core as inverse_core
from .global_structure_core import family_summary
from .stage_benchmarks import job
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import multiprocessing as mp
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round31-bulk-window-routing-intent-v1.json'
MASTER=ROOT/'registrations/round31-bulk-window-routing-v1.json'
QUAL=ROOT/'reports/bulk-window-routing-dispatch-qualification-v1.json'
BASE=ROOT/'reports/bulk-window-routing'
ARMS=core.ARMS
SOURCE_ARMS=['bulk08','bulk12','bulk14','bulk12_coalesced']
CASES=inputs.CASES
case=inputs.case
GATES=dict(minimum_FFR1_paired_lower=0.,minimum_mean_FFR1_gain=.01,
    minimum_other_five_budget_lower=-.002,maximum_mean_loading_ratio_to_owner=4.,
    maximum_p95_loaded_references_over_mean_leaf_population=8.)
SCALAR_FIELDS=['marked_anchor_count','covered_anchor_count','loaded_references','marked_reference_count',
    'extra_reference_count','request_count','cost_proxy']


def numerical_sources():
    return [Path(m.__file__) for m in [core,inputs,scorer,inverse_core,metrics]]+[
        Path(__file__).with_name(n+'.py') for n in ['hierarchy_coverage_core','metric_profiles','global_structure_core','public_source','bulk_window_diagnostics','qualify_bulk_window_routing']]+[
        REPO/'experiments/openalex_windows_20261024'/f'{n}.py' for n in ['scale_geometry','scale_atlas']]


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(Path(__file__))
    assert q['core_qualification']==bind(qualification.QUAL)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['intent']==bind(INTENT) and r['gates']==GATES


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(Path(__file__))
    return c,r


def save_arrays(folder,values):
    folder.mkdir(parents=True,exist_ok=True);out={}
    for key,value in values.items():
        p=folder/(key+'.npy');assert not p.exists();np.save(p,value);out[key]=bind(p)
    return out


def route(support,count):
    c,reg=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    x=inputs.context(support,count);assert x['bindings']==reg['inputs']
    tree=core.tree_state(x['partition']['geometry']['nodes'],x['populations']);n=c['count'];nq=4096
    values={arm:dict(loaded_leaves=np.zeros((nq,512),bool),marked_leaves=np.zeros((nq,512),bool),
        target_met=np.zeros(nq,bool),overfetch_fallback=np.zeros(nq,bool),
        **{key:np.empty(nq,np.float64 if key=='cost_proxy' else np.int64) for key in SCALAR_FIELDS}) for arm in ARMS}
    nodes={arm:[] for arm in ARMS};wall=np.empty(nq);worker_cpu=np.empty(nq);witnesses={}
    for row in range(nq):
        before=time.monotonic();t=time.process_time()
        result=core.route(tree,x['anchor_owners'][row],int(x['owner'][n+row]),x['queries'][row],x['lower'],x['upper'],n/512)
        wall[row]=time.monotonic()-before;worker_cpu[row]=time.process_time()-t
        for arm,value in result.items():
            target=values[arm]
            for field in ['loaded_leaves','marked_leaves']:target[field][row,value[field]]=True
            for field in SCALAR_FIELDS:target[field][row]=value[field]
            target['target_met'][row]=value['target_met'] is True
            target['overfetch_fallback'][row]=value.get('overfetch_fallback',False)
            nodes[arm].append(value['window_nodes'])
        if row in [0,2048,4095]:witnesses[row]=qualification.normalized(result)
    for row in [4095,2048,0]:
        replay=core.route(tree,x['anchor_owners'][row],int(x['owner'][n+row]),x['queries'][row],x['lower'],x['upper'],n/512)
        assert qualification.normalized(replay)==witnesses[row]
    records={}
    for arm in ARMS:
        v=values[arm];v.update(window_node_offsets=np.r_[0,np.cumsum([len(a) for a in nodes[arm]])].astype(np.int64),
            window_node_ids=np.concatenate(nodes[arm]),marked_leaf_count=v['marked_leaves'].sum(1),loaded_leaf_count=v['loaded_leaves'].sum(1))
        assert (v['loaded_leaves'][np.arange(nq),x['owner'][n:]]).all()
        records[arm]=save_arrays(c['folder']/'routing'/arm,v)
    index=save_arrays(c['folder']/'routing',dict(reference_owner_order=np.argsort(x['owner'][:n],kind='stable'),
        reference_owner_offsets=np.r_[0,np.cumsum(x['populations'])],anchor_owners=x['anchor_owners'],
        selection_wall_seconds=wall,selection_cpu_seconds=worker_cpu))
    for key in ['reference_coordinates','query_coordinates','owner','ids']:
        b=reg['inputs'][key];assert bind(b['path'])==b
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        inputs=reg['inputs'],arms=records,index=index,query_count=nq,reference_count=n,
        source_support_rows=c['support']*1000000,request_price=n/512,source=bind(Path(__file__)),
        reference_and_query_coordinates_unchanged=True,bitwise_independent_request_witnesses=[0,2048,4095],
        evaluation_truth_opened=False,protected_roles_opened=False,
        selection_cpu_seconds=float(worker_cpu.sum()),selection_wall_seconds=float(wall.sum()),
        selection_wall_quantiles=np.quantile(wall,[0,.5,.95,1]).tolist(),
        total_cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,
        timing_note='Shared six-policy selection; all policies timed together. Source lookup, inherited fitting and exact scoring excluded. No isolated per-policy or network-latency claim.',completed_utc=now()))
    print('R31 routes frozen before truth',c['key'],flush=True)


def worker_init(config,truth_positions,offsets,weights):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    global WORK
    def load(b):return np.load(b['path'],mmap_mode='r')
    WORK=dict(config=config,q=load(config['inputs']['query_coordinates']),r=load(config['inputs']['reference_coordinates']),
        ids=load(config['inputs']['ids']),order=load(config['index']['reference_owner_order']),
        starts=load(config['index']['reference_owner_offsets']),
        masks={a:load(config['arms'][a]['loaded_leaves']) for a in ARMS},
        truth_positions=truth_positions,offsets=offsets,weights=weights)


def score_rows(rows):
    w=WORK;n=w['config']['reference_count'];out=[]
    for row in rows:
        a,b=w['offsets'][row:row+2];cache={};arms={}
        for arm in ARMS:
            leaves=np.flatnonzero(w['masks'][arm][row]);key=tuple(leaves.tolist())
            if key not in cache:
                positions=np.concatenate([w['order'][w['starts'][leaf]:w['starts'][leaf+1]] for leaf in leaves])
                cache[key]=scorer.score_view(w['q'][row],w['r'][positions],positions,w['ids'][:n],
                    w['truth_positions'][a:b],w['weights'][a:b],int(w['ids'][n+row]))
            arms[arm]=cache[key]
        out.append((int(row),arms,len(cache)))
    return out


def score(support,count):
    c,reg=validated_case(support,count);start=time.monotonic();routing=read(c['routes'])
    assert routing['status']=='complete' and routing['registration']==bind(c['registration'])
    assert routing['inputs']==reg['inputs'] and routing['evaluation_truth_opened'] is False
    routing_binding=bind(c['routes'])
    for v in [*routing['arms'].values(),routing['index']]:
        for b in v.values():assert bind(b['path'])==b
    for key in ['reference_coordinates','query_coordinates','ids']:assert bind(reg['inputs'][key]['path'])==reg['inputs'][key]
    # The routing receipt and every complete leaf union are frozen before this read.
    base=read(c['global_score']);assert base['identity']['fit']==reg['inputs']['parent_fit']
    tp=base['identity']['truth'];assert bind(tp['path'])==tp
    metadata,ta=_load_truth_panel(Path(tp['path']).parent);truth={**metadata,**ta}
    ids=inputs.array(reg['inputs']['ids']);n=c['count'];ri,qi=ids[:n],ids[n:]
    offsets,tids,weights=metrics._validate_truth(truth,qi,ri)
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],tids)]
    keys=['recall','conditional_recall','coverage','requested_budget','actual_budget','eligible_reference_count',
        'full_reference_count_after_self_exclusion','map_top15_reference_positions','map_top15_distance_squared']
    sample=scorer.score_view(np.array([0.,0.]),np.c_[np.arange(16),np.zeros(16)],np.arange(16),
        np.arange(16),np.arange(15),np.ones(15),99)
    values={arm:{k:np.empty((len(qi),*np.shape(sample[k])),dtype=np.asarray(sample[k]).dtype) for k in keys} for arm in ARMS}
    for arm,v in values.items():v.update(truth_offsets=offsets,truth_ids=tids,truth_weights=weights,
        rank_strictly_closer=np.empty(len(tids),np.int64),rank_tie_count=np.empty(len(tids),np.int64))
    seen=np.zeros(len(qi),bool);unique_views=np.empty(len(qi),np.int32)
    with mp.get_context('spawn').Pool(4,initializer=worker_init,initargs=(routing,positions,offsets,weights)) as pool:
        for rows in pool.imap_unordered(score_rows,[np.arange(first,min(first+16,len(qi))) for first in range(0,len(qi),16)]):
            for row,arms,cached in rows:
                assert not seen[row];seen[row]=True;unique_views[row]=cached;a,b=offsets[row:row+2]
                for arm,result in arms.items():
                    for key in keys:values[arm][key][row]=result[key]
                    for key in ['rank_strictly_closer','rank_tie_count']:values[arm][key][a:b]=result[key]
    assert seen.all() and bind(c['routes'])==routing_binding
    baseline=read(c['tile_score']);assert baseline['global_score']==bind(c['global_score'])
    replayed=[]
    for key,value in values['owner_only'].items():
        if key not in baseline['arrays']:continue
        expected=inputs.array(baseline['arrays'][key]);np.testing.assert_array_equal(value,expected);replayed.append(key)
    assert all(k in replayed for k in keys)
    records={}
    for arm,v in values.items():
        np.testing.assert_allclose(inverse_core.recall_at(v,v['requested_budget']),v['recall'],rtol=0,atol=2e-15)
        loaded=inputs.array(routing['arms'][arm]['loaded_references'])
        # Public role identities are disjoint, and the scorer still independently excludes self IDs.
        np.testing.assert_array_equal(v['eligible_reference_count'],loaded)
        folder=ROOT/'window-scores/bulk-window-routing'/c['key']/arm
        arrays=save_arrays(folder,v);summary=folder/'summary.json'
        identity=dict(base['identity'],view='query_selected_complete_tile_union',window_policy=arm,
            source_support_rows=c['support']*1000000,fitted_reference_count=n)
        immutable(summary,dict(status='complete',identity=identity,arrays=arrays,arm=arm,registration=bind(c['registration']),
            routes=routing_binding,reference_coordinates=[reg['inputs']['reference_coordinates']],
            query_coordinates=[reg['inputs']['query_coordinates']],truth=tp,query_count=len(qi),reference_count=n,
            means=v['recall'].mean(0).tolist(),zero_fraction=(v['recall']==0).mean(0).tolist(),
            query_quantiles=np.quantile(v['recall'],[0,.05,.5,.95,1],axis=0).tolist(),
            source_neighbor_coverage=dict(mean=float(v['coverage'].mean()),quantiles=np.quantile(v['coverage'],[0,.05,.5,.95,1]).tolist()),
            loaded_references=dict(mean=float(loaded.mean()),quantiles=np.quantile(loaded,[0,.05,.5,.95,1]).tolist()),
            original_owner_only_all_arrays_replayed=replayed,source=bind(Path(__file__)),
            metric='Exact FP64 restricted ranks, global source15 denominator, fullN half-up fractional requests clipped to eligible references.',
            global_map_or_canonical_score=False,protected_roles_opened=False,completed_utc=now()))
        records[arm]=bind(summary)
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),routes=routing_binding,
        scores=records,original_owner_only_all_arrays_replayed=replayed,source=bind(Path(__file__)),
        unique_views_per_query_quantiles=np.quantile(unique_views,[0,.5,.95,1]).tolist(),
        timing_note='Shared exact evaluation with identical per-query leaf unions cached across arms. This is evaluator work, not retrieval latency.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R31 exact restricted scores',c['key'],{a:values[a]['recall'].mean(0).tolist() for a in ARMS},flush=True)


def gate_checks(paired,load_ratio,p95,n):
    return dict(FFR1_mean=paired['mean'][5]>=GATES['minimum_mean_FFR1_gain'],
        FFR1_lower=paired['ci95'][0][5]>GATES['minimum_FFR1_paired_lower'],
        **{f'budget_{j}_lower':paired['ci95'][0][j]>=GATES['minimum_other_five_budget_lower'] for j in range(5)},
        mean_loading_ratio=load_ratio<=GATES['maximum_mean_loading_ratio_to_owner'],
        p95_loaded_references=p95<=GATES['maximum_p95_loaded_references_over_mean_leaf_population']*(n/512))


def readout(support,count):
    c,reg=validated_case(support,count);index=read(c['scores']);assert index['registration']==bind(c['registration'])
    routing=read(c['routes']);groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    scores={a:read(index['scores'][a]['path']) for a in ARMS}
    arrays={a:{k:inputs.array(scores[a]['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']} for a in ARMS}
    rows=[];contrasts=[]
    for arm in ARMS:
        value=arrays[arm];base=arrays['owner_only'];paired=family_summary(value['recall']-base['recall'],groups)
        ratio=float(value['eligible_reference_count'].mean()/base['eligible_reference_count'].mean())
        p95=float(np.quantile(value['eligible_reference_count'],.95));checks=gate_checks(paired,ratio,p95,c['count'])
        rows.append(dict(arm=arm,score=index['scores'][arm],paired_recall_difference=paired,
            coverage_difference=family_summary((value['coverage']-base['coverage'])[:,None],groups),
            mean_loading_ratio_to_owner=ratio,p95_loaded_references=p95,gate_checks=checks,
            gate_passed=all(checks.values()),can_authorize_transfer=arm in SOURCE_ARMS))
    for control,candidate in [('geometric_count12','bulk12'),('bulk12','bulk12_coalesced')]:
        contrasts.append(dict(control=control,candidate=candidate,
            paired_recall_difference=family_summary(arrays[candidate]['recall']-arrays[control]['recall'],groups),
            paired_coverage_difference=family_summary((arrays[candidate]['coverage']-arrays[control]['coverage'])[:,None],groups),
            mean_loading_ratio=float(arrays[candidate]['eligible_reference_count'].mean()/arrays[control]['eligible_reference_count'].mean())))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        scores=bind(c['scores']),routes=bind(c['routes']),records=rows,contrasts=contrasts,
        any_source_candidate_passed=any(v['gate_passed'] and v['can_authorize_transfer'] for v in rows),
        unchanged_reference_density_shape_tissue_bindings=reg['reference_metric_bindings'],
        uncertainty=read(INTENT)['uncertainty'],source=bind(Path(__file__)),completed_utc=now()))
    print('R31 gates',c['key'],{r['arm']:r['gate_passed'] for r in rows},flush=True)


def reference_metrics(c):
    # Bind all currently available parent reference diagnostics without remeasuring an unchanged map.
    paths=[ROOT/'reports'/kind/(c['name']+'.json') for kind in
        ['density','density-shape/density','map-tissue-mass-v2/density']]
    return [bind(p) for p in paths if p.exists()]


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        decision=read(BASE/'transfer-admitted.json');assert decision['transfer_admitted'] and decision['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(r for r in master['cases'] if r['key']==c['key'])
    assert frozen['inputs']==inputs.context(support,count)['bindings']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(Path(__file__)),
        inputs=frozen['inputs'],arms=ARMS,primary='bulk12',source_support_rows=c['support']*1000000,
        reference_count=c['count'],reference_metric_bindings=reference_metrics(c),registered_utc=now()))
    prefix='r31-'+c['key']
    job(prefix+'-route',[PYTHON,'-m',MODULE+'.bulk_window_routing','route',support,count],
        seconds=600,threads=2,memory=4,disk=.06,outputs=[c['routes']],dependencies=[MASTER,QUAL,c['registration'],c['placement']],priority=38)
    job(prefix+'-score',[PYTHON,'-m',MODULE+'.bulk_window_routing','score',support,count],
        seconds=1200,threads=4,memory=8 if c['count']==1000000 else 12,disk=.06,
        outputs=[c['scores']],dependencies=[c['routes'],c['global_score'],c['tile_score']],priority=36)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.bulk_window_routing','readout',support,count],
        seconds=300,threads=2,memory=4,disk=.01,outputs=[c['gate']],dependencies=[c['scores']],priority=35)
    job(prefix+'-diagnostics',[PYTHON,'-m',MODULE+'.bulk_window_diagnostics','run',support,count],
        seconds=600,threads=2,memory=6,disk=.04,outputs=[c['diagnostics']],dependencies=[c['scores'],c['routes']],priority=39)
    if (c['support'],c['count'])==CASES[0]:
        job('r31-close-initial',[PYTHON,'-m',MODULE+'.bulk_window_routing','close_initial'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)


def close_initial():
    validate();c=case(*CASES[0]);g=read(c['gate']);assert g['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(MASTER),gate=bind(c['gate']),
        transfer_admitted=g['any_source_candidate_passed'],passing_candidates=[r['arm'] for r in g['records'] if r['gate_passed'] and r['can_authorize_transfer']],
        policy=read(INTENT)['transfer'],completed_utc=now()))


def admit():
    validate();q=read(QUAL);assert read(INTENT)['initial_transfer_gate']==GATES
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        intent=bind(INTENT),core_qualification=bind(qualification.QUAL),gates=GATES,arms=ARMS,
        cases=q['cases'],bound_sources=q['bound_sources'],protected_roles_opened=False,registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
