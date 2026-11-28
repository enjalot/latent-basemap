"""R63 bounded128-query screen with three exact retrieval views."""
from .common import *
from . import neutral_query_walk_core as core
from . import query_racing as parent
from . import query_racing_shards as shards
from . import query_diversity_pilot as replay_helpers
from . import window_aware_query_pilot_v2 as line_qualification
from . import shadow_price_windows as windows
from . import fixed_map_reference_view_counting_v3 as exact
from . import bulk_window_routing as inherited
from .global_structure_core import family_summary
from .public_source import Source
from .stage_benchmarks import job
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.metrics import _top15_source_excess,_distance_excess_summary
from experiments.tile_zoom_round2_20261022.sources import catalog
import multiprocessing as mp
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round63-neutral-query-walk-intent-v1.json'
REG=ROOT/'registrations/round63-neutral-query-walk-pilot-v1.json'
QUAL=ROOT/'reports/neutral-query-walk-pilot-qualification-v1.json'
BASE=ROOT/'reports/neutral-query-walk/pilot-support2m-ref1m'
PLACE=BASE/'placements.json'
SCORES=BASE/'scores.json'
GATE=BASE/'gate.json'
DIAG=BASE/'diagnostics.json'
VIEWS=['global','owner','calibrated_window']
GATES=read(INTENT)['gates']
ARMS=core.ARMS
save_arrays=inherited.save_arrays
inputs=windows.inputs
inverse_core=inherited.inverse_core
metrics=inherited.metrics


def context(support=2,count=1000000):
    c=windows.case(support,count);x=windows.context(support,count);search=replay_helpers.context(support,count)
    owner=read(c['parent_bulk_routes']);route=read(c['routes']);index=read(c['scores'])
    assert route['inputs']==x['inputs'] and route['status']=='complete'
    controls=dict(global_score=x['global_scores']['halving8to4'],owner=x['owner_control'],calibrated_window=index['scores']['crossfit195'])
    controls['global']=controls.pop('global_score')
    for b in controls.values():
        s=read(b['path']);assert all(s['identity'][k]==v for k,v in x['identity'].items())
    return dict(inputs=x['inputs'],identity=x['identity'],controls=controls,search=search,role=c['role'],count=c['count'],support=c['support'],
        calibrated_routes=bind(c['routes']),views=dict(owner=dict(index=owner['index'],arm=owner['arms']['owner_only']),
            calibrated_window=dict(index=route['index'],arm=route['arms']['crossfit195'])),
        reference_metric_bindings=inherited.reference_metrics(c),query_families=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])


def numerical_sources():
    return list(dict.fromkeys([*windows.numerical_sources(),Path(windows.__file__),Path(parent.__file__),Path(shards.__file__),Path(replay_helpers.__file__),
        Path(core.__file__),Path(exact.__file__),Path(line_qualification.__file__),Path(core.proposals.__file__),Path(core.proposals.original.__file__),Path(__file__).with_name('neutral_query_walk_checks.py')]))


def validate():
    parent.validate();windows.validate();exact.validate();line_qualification.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['producer']==bind(__file__) and q['intent']==bind(INTENT)
    assert read(INTENT)['policies']==core.POLICIES and read(INTENT)['gates']==GATES
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def source_inputs(rows):
    value=shards.source_inputs(2,1000000,rows);p=value['p'];n=value['c']['count']
    owner=inputs.array(p['owner'])[n:];lo=inputs.array(p['lower']);hi=inputs.array(p['upper'])
    value['tasks']=[(*args,lo[owner[args[0]]],hi[owner[args[0]]]) for args in value['tasks']]
    value['inputs']=[*value['inputs'],p['lower'],p['upper']]
    return value


def source_task(args):
    rows,points,positives,initial,radii,lower,upper,owner_lower,owner_upper=args;out=[]
    for i,row in enumerate(rows):out.append((int(row),core.optimize(points,positives[i],initial[i],radii[i],lower[i],upper[i],owner_lower[i],owner_upper[i])))
    return out


def source_equal(first,second):
    from .neutral_query_walk_checks import same_walk
    for k in ['strict','neutral']:same_walk(first[k],second[k])
    for arm in ARMS:
        for k in ['coordinates','proxy','best_step','source_gain','neutral_moves','strict_moves','proposal_count','sweeps']:np.testing.assert_array_equal(first['arms'][arm][k],second['arms'][arm][k])


def place():
    validate();r=read(REG);x=context();assert x==r['context'];rows=np.array(read(INTENT)['pilot']['rows'],np.int64);start=time.monotonic()
    source=source_inputs(rows);assert source['inputs']==r['source_inputs']
    old={k:inputs.array(b) for k,b in x['search']['arrays']['halving8to4'].items()};records=[]
    with mp.get_context('spawn').Pool(4,initializer=parent.single_thread) as pool:
        for part in pool.imap_unordered(source_task,source['tasks'],chunksize=1):records.extend(part)
    records.sort(key=lambda v:v[0]);assert [row for row,_ in records]==rows.tolist()
    for row,value in records:replay_helpers.control_check(value['parent'],old,row)
    witnesses=rows[[0,len(rows)//2,-1]];lookup=dict(records)
    for row in witnesses[::-1]:
        task=next(a for a in source['tasks'] if row in a[0]);slot=int(np.flatnonzero(task[0]==row)[0]);single=(np.array([row]),task[1],*[v[slot:slot+1] for v in task[2:]])
        source_equal(lookup[int(row)],source_task(single)[0][1])
    data=dict(rows=rows,parent_search_cpu_seconds=np.array([v['parent_search_cpu_seconds'] for _,v in records]),
        parent_search_wall_seconds=np.array([v['parent_search_wall_seconds'] for _,v in records]))
    for name in ['strict','neutral']:
        for key in ['path','path_proxy','move_types','proposal_counts']:data[name+'_'+key]=np.array([v[name][key] for _,v in records])
    arrays=save_arrays(BASE/'search',data);placements={};policy_data={}
    for arm in ARMS:
        a={k:np.array([v['arms'][arm][k] for _,v in records]) for k in records[0][1]['arms'][arm]}
        policy_data[arm]=save_arrays(BASE/'placements'/arm,a);placements[arm]=policy_data[arm]['coordinates']
    owner=inputs.array(x['inputs']['owner'])[x['count']:][rows];lo=inputs.array(x['inputs']['lower']);hi=inputs.array(x['inputs']['upper'])
    for b in placements.values():assert ((inputs.array(b)>=lo[owner])&(inputs.array(b)<hi[owner])).all()
    initial_proxy=inputs.array(policy_data['halving8to4_replay']['proxy'])
    for arm in ARMS:
        value=inputs.array(policy_data[arm]['proxy']);assert (value>=initial_proxy).all();same=value==initial_proxy
        np.testing.assert_array_equal(inputs.array(placements[arm])[same],inputs.array(placements['halving8to4_replay'])[same])
    immutable(PLACE,dict(status='complete',registration=bind(REG),context=x,arrays=arrays,policies=policy_data,placements=placements,
        all_parent_queries_replayed_exactly=True,independent_query_witnesses=witnesses.tolist(),all_points_stay_in_original_owner=True,
        all_final_source_proxies_nondecreasing=True,all_neutral_only_outputs_revert_to_original=True,
        reference_coordinates_unchanged=True,no_new_source_lookup=True,evaluation_truth_opened=False,source=bind(__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R63 pilot placements complete',flush=True)


def subset_truth(offsets,tids,weights,rows):
    pieces=[slice(int(offsets[row]),int(offsets[row+1])) for row in rows];lengths=[p.stop-p.start for p in pieces]
    return np.r_[0,np.cumsum(lengths)].astype(np.int64),np.concatenate([tids[p] for p in pieces]),np.concatenate([weights[p] for p in pieces])


def score_init(config,truth_positions,offsets,weights):
    parent.single_thread()
    def load(b):return np.load(b['path'],mmap_mode='r')
    global WORK
    x=config['context'];n=x['count']
    WORK=dict(config=config,refs=np.asarray(load(x['inputs']['reference_coordinates']),np.float64),ids=load(x['inputs']['ids']),rows=load(config['arrays']['rows']),
        queries={a:load(b) for a,b in config['placements'].items()},positions=np.arange(n),truth_positions=truth_positions,offsets=offsets,weights=weights,
        views={view:dict(order=load(v['index']['reference_owner_order']),starts=load(v['index']['reference_owner_offsets']),mask=load(v['arm']['loaded_leaves'])) for view,v in x['views'].items()})


def score_rows(slots):
    w=WORK;n=w['config']['context']['count'];out=[];policy=dict(kind='distance',placements=['single'])
    for slot in slots:
        row=int(w['rows'][slot]);a,b=w['offsets'][slot:slot+2];result={}
        for view in VIEWS:
            if view=='global':positions=w['positions'];points=w['refs']
            else:
                v=w['views'][view];positions=np.concatenate([v['order'][v['starts'][leaf]:v['starts'][leaf+1]] for leaf in np.flatnonzero(v['mask'][row])]);points=w['refs'][positions]
            result[view]={arm:exact.EXACT_SCORE(policy,w['queries'][arm][slot:slot+1],points,positions,w['ids'][:n],w['truth_positions'][a:b],w['weights'][a:b],int(w['ids'][n+row])) for arm in ARMS}
        out.append((int(slot),result))
    return out


def pack(rows,offsets,tids,weights):
    fields={}
    for key in rows[0]:
        fields[key]=np.concatenate([np.atleast_1d(v[key]) for v in rows]) if key in ['rank_strictly_closer','rank_tie_count'] else np.array([v[key] for v in rows])
    fields.update(truth_offsets=offsets,truth_ids=tids,truth_weights=weights)
    return fields


def control_arrays(summary,rows):
    old={k:inputs.array(b) for k,b in summary['arrays'].items()};offsets,tids,weights=subset_truth(old['truth_offsets'],old['truth_ids'],old['truth_weights'],rows)
    out=dict(truth_offsets=offsets,truth_ids=tids,truth_weights=weights)
    for key in ['recall','conditional_recall','coverage','requested_budget','actual_budget','eligible_reference_count','full_reference_count_after_self_exclusion',
                'retrieval_top15_reference_positions','retrieval_top15_order_key','rank_strictly_closer','rank_tie_count']:
        original=key if key in old else exact.original.core.TOP_FIELDS.get(key,key)
        if key in ['rank_strictly_closer','rank_tie_count']:out[key]=np.concatenate([old[original][old['truth_offsets'][row]:old['truth_offsets'][row+1]] for row in rows])
        else:out[key]=old[original][rows]
    return out


def score():
    validate();r=read(REG);p=read(PLACE);assert p['registration']==bind(REG) and p['context']==r['context'];x=r['context'];n=x['count'];start=time.monotonic()
    rows=inputs.array(p['arrays']['rows']);ids=inputs.array(x['inputs']['ids']);tp=x['identity']['truth'];assert bind(tp['path'])==tp
    metadata,ta=_load_truth_panel(Path(tp['path']).parent);full_offsets,full_ids,full_weights=metrics._validate_truth({**metadata,**ta},ids[n:],ids[:n])
    offsets,tids,weights=subset_truth(full_offsets,full_ids,full_weights,rows);order=np.argsort(ids[:n],kind='stable');positions=order[np.searchsorted(ids[:n][order],tids)]
    results=[]
    with mp.get_context('spawn').Pool(4,initializer=score_init,initargs=(p,positions,offsets,weights)) as pool:
        for batch in pool.imap_unordered(score_rows,[range(i,min(i+8,len(rows))) for i in range(0,len(rows),8)]):results.extend(batch)
    results.sort(key=lambda v:v[0]);assert [i for i,_ in results]==list(range(len(rows)));scores={};checks={}
    for view in VIEWS:
        control=read(x['controls'][view]['path']);expected=control_arrays(control,rows);scores[view]={};checks[view]=[]
        for arm in ARMS:
            a=pack([v[view][arm] for _,v in results],offsets,tids,weights)
            if arm=='halving8to4_replay':
                for key,value in expected.items():np.testing.assert_array_equal(a[key],value);checks[view].append(key)
            for key in ['coverage','eligible_reference_count','requested_budget','actual_budget']:np.testing.assert_array_equal(a[key],expected[key])
            np.testing.assert_allclose(inverse_core.recall_at(a,a['requested_budget']),a['recall'],rtol=0,atol=2e-15)
            folder=BASE/'scores'/view/arm;arrays=save_arrays(folder,a);path=folder/'summary.json'
            identity=dict(control['identity'],placement='neutral_query_walk_'+arm,query_ids_sha256=array_sha256(ids[n:][rows]),
                query_subset_rows=p['arrays']['rows'],full_query_population_identity=x['identity'],view=view)
            immutable(path,dict(status='complete',identity=identity,arm=arm,view=view,registration=bind(REG),placements=bind(PLACE),arrays=arrays,truth=tp,
                query_rows=p['arrays']['rows'],query_count=len(rows),reference_count=n,reference_coordinates=[x['inputs']['reference_coordinates']],query_coordinates=[p['placements'][arm]],
                means=a['recall'].mean(0).tolist(),zero_fraction=(a['recall']==0).mean(0).tolist(),query_quantiles=np.quantile(a['recall'],[0,.05,.5,.95,1],axis=0).tolist(),
                coverage_mean=float(a['coverage'].mean()),mean_loaded_references=float(a['eligible_reference_count'].mean()),
                original_control=x['controls'][view],selected_view_membership_unchanged=True,global_map_or_canonical_score=False,
                exact_counting_adapter=bind(exact.__file__),exact_counting_qualification=bind(exact.QUAL),source=bind(__file__),completed_utc=now()))
            scores[view][arm]=bind(path)
    immutable(SCORES,dict(status='complete',registration=bind(REG),placements=bind(PLACE),scores=scores,original_controls_replayed=checks,
        source=bind(__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R63 pilot all three views scored',flush=True)


def checks(paired,cpu_ratio,integrity,dose_pair):
    tests=dict(global_B15_mean=paired['global']['mean'][0]>=GATES['minimum_global_B15_gain_over_halving'],
        global_B15_lower=paired['global']['ci95'][0][0]>GATES['minimum_global_B15_paired_lower'],
        inclusive_search_CPU=cpu_ratio<=GATES['maximum_inclusive_search_CPU_ratio_over_replayed_halving'],integrity=bool(integrity))
    for j in range(1,6):tests[f'global_budget{j}_lower']=paired['global']['ci95'][0][j]>=GATES['minimum_other_five_global_lower']
    for view,key in [('owner','minimum_all_six_owner_lower'),('calibrated_window','minimum_all_six_calibrated_window_lower')]:
        for j in range(6):tests[f'{view}_budget{j}_lower']=paired[view]['ci95'][0][j]>=GATES[key]
    tests['global_B15_mean_over_strict4']=dose_pair['mean'][0]>=GATES['minimum_global_B15_mean_over_strict4']
    for j in range(6):tests[f'global_budget{j}_lower_over_strict4']=dose_pair['ci95'][0][j]>=GATES['minimum_all_six_global_lower_over_strict4']
    return {k:bool(v) for k,v in tests.items()}


def should_expand(records):
    return any(v['gate_passed'] and v['can_authorize_full_initial'] and v['arm'] in core.SOURCE_ARMS for v in records)


def readout():
    validate();r=read(REG);p=read(PLACE);index=read(SCORES);rows=inputs.array(p['arrays']['rows']);groups=inputs.array(r['context']['query_families'])[rows]
    data={view:{arm:inputs.array(read(b['path'])['arrays']['recall']) for arm,b in arms.items()} for view,arms in index['scores'].items()}
    base_cpu=float(inputs.array(p['policies']['halving8to4_replay']['inclusive_search_cpu_seconds']).sum());records=[]
    for policy in core.POLICIES:
        arm=policy['arm'];paired={view:family_summary(v[arm]-v['halving8to4_replay'],groups) for view,v in data.items()}
        cpu=float(inputs.array(p['policies'][arm]['inclusive_search_cpu_seconds']).sum());ratio=cpu/base_cpu
        integrity=p['all_parent_queries_replayed_exactly'] and p['all_points_stay_in_original_owner'] and p['all_final_source_proxies_nondecreasing'] and p['all_neutral_only_outputs_revert_to_original'] and all(len(v)>0 for v in index['original_controls_replayed'].values())
        dose_pair=family_summary(data['global'][arm]-data['global']['strict4'],groups);tests=checks(paired,ratio,integrity,dose_pair)
        records.append(dict(arm=arm,paired_recall_differences=paired,paired_global_recall_vs_strict4=dose_pair,gate_checks=tests,gate_passed=all(tests.values()),can_authorize_full_initial=policy['eligible'],
            inclusive_search_cpu_seconds=cpu,inclusive_search_cpu_ratio=ratio,source_proxy_mean=float(inputs.array(p['policies'][arm]['proxy']).mean()),
            search_cost_quantiles={k:np.quantile(inputs.array(p['policies'][arm][k]),[0,.05,.5,.95,.99,1]).tolist() for k in ['inclusive_search_cpu_seconds','inclusive_search_wall_seconds']},
            source_gain_mean=float(inputs.array(p['policies'][arm]['source_gain']).mean()),
            source_gain_quantiles=np.quantile(inputs.array(p['policies'][arm]['source_gain']),[0,.05,.5,.95,1]).tolist(),
            source_improved_queries=int((inputs.array(p['policies'][arm]['source_gain'])>0).sum()),
            mean_neutral_moves=float(inputs.array(p['policies'][arm]['neutral_moves']).mean()),mean_strict_moves=float(inputs.array(p['policies'][arm]['strict_moves']).mean()),
            total_extra_proposals=int(inputs.array(p['policies'][arm]['proposal_count']).sum()),
            changed_queries=int(np.any(inputs.array(p['placements'][arm])!=inputs.array(p['placements']['halving8to4_replay']),axis=1).sum())))
    immutable(GATE,dict(status='complete',registration=bind(REG),scores=bind(SCORES),placements=bind(PLACE),records=records,
        full_initial_replication_admitted=should_expand(records),
        full_initial_requires_separately_qualified_producer=True,source=bind(__file__),completed_utc=now()))
    print('R63 pilot gates',{v['arm']:v['gate_passed'] for v in records},flush=True)


def diagnostics():
    validate();r=read(REG);x=r['context'];p=read(PLACE);index=read(SCORES);rows=inputs.array(p['arrays']['rows']);groups=inputs.array(x['query_families'])[rows]
    metadata,ta=_load_truth_panel(Path(x['identity']['truth']['path']).parent);source=Source('openalex-denseon');records=[]
    cohorts={k:inputs.array(v['labels']).astype(str)[rows] for k,v in catalog()['openalex-denseon']['cohorts'].items() if k!='year_raw'}
    try:
        q=source.vectors('dev_queries',rows);refs=source.arrays(x['role'])[0][:x['count']]
        for view,arms in index['scores'].items():
            baseline=None
            for arm in ARMS:
                b=arms[arm]
                s=read(b['path']);a={k:inputs.array(v) for k,v in s['arrays'].items()};a['map_top15_reference_positions']=a['retrieval_top15_reference_positions']
                inv=inverse_core.inverse(a);descriptions=inverse_core.describe(inv);excess,receipt=_top15_source_excess(source.store,refs,q,a,ta['cutoff'][rows],metadata['metric'])
                assert np.isfinite(excess).all()
                if baseline is None:baseline=excess
                exported=save_arrays(BASE/'diagnostics'/view/arm,dict(source_excess=excess,**{k:inv[k] for k in ['budgets','fractions','attainable']}));tails=[]
                for field,labels in cohorts.items():
                    for label in np.unique(labels):
                        mask=labels==label;v=a['recall'][mask];tails.append(dict(field=field,value=str(label),queries=int(mask.sum()),families=len(np.unique(groups[mask])),means=v.mean(0).tolist(),zero_fraction=(v==0).mean(0).tolist(),
                            coverage=float(a['coverage'][mask].mean()),source_excess=float(excess[mask].mean()),attainable_fractions=inv['attainable'][mask].mean(0).tolist()))
                exhausted=a['actual_budget']==a['eligible_reference_count'][:,None]
                np.testing.assert_allclose(a['recall'][exhausted],np.broadcast_to(a['coverage'][:,None],a['recall'].shape)[exhausted],rtol=0,atol=2e-15)
                records.append(dict(view=view,arm=arm,score=b,arrays=exported,inverse_budget_descriptions=descriptions,
                    source_excess_summary=_distance_excess_summary(excess),paired_source_excess=family_summary((excess.mean(1)-baseline.mean(1))[:,None],groups),
                    source_read_receipt=receipt,cohorts=tails,full_union_returned_fraction=exhausted.mean(0).tolist()))
    finally:source.close()
    immutable(DIAG,dict(status='complete',registration=bind(REG),scores=bind(SCORES),records=records,unchanged_reference_metrics=x['reference_metric_bindings'],
        source=bind(__file__),completed_utc=now()))
    print('R63 pilot broad diagnostics complete',flush=True)


def admit():
    validate();q=read(QUAL);x=context();assert x==q['initial_context']
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),context=x,source_inputs=q['initial_source_inputs'],registered_utc=now()))
    common=[REG,QUAL,INTENT]
    for action,seconds,threads,memory,disk,out,deps,priority in [
        ('place',600,4,6,.01,PLACE,common,38),('score',600,4,6,.03,SCORES,[*common,PLACE],36),
        ('readout',300,2,3,.005,GATE,[*common,SCORES],35),('diagnostics',300,2,6,.02,DIAG,[*common,SCORES],39)]:
        job('r63-neutral-query-pilot-'+action,[PYTHON,'-m',MODULE+'.neutral_query_walk_pilot',action],seconds=seconds,threads=threads,memory=memory,disk=disk,outputs=[out],dependencies=deps,priority=priority)


if __name__=='__main__':globals()[sys.argv[1]]()
