"""R59 source-only rate–distortion choices between two frozen window modes."""
from .common import *
from . import rate_distortion_windows_core as core
from . import density_query_composition as parent
from . import density_query_composition_publication as publication
from . import bulk_window_inputs as inputs
from . import bulk_window_routing as previous
from . import bulk_window_diagnostics as previous_diagnostics
from .queue_phase_v11 import injected
from .global_structure_core import family_summary
from .stage_benchmarks import job
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round59-rate-distortion-windows-intent-v1.json'
MASTER=ROOT/'registrations/round59-rate-distortion-windows-v1.json'
QUAL=ROOT/'reports/rate-distortion-windows-qualification-v1.json'
BASE=ROOT/'reports/rate-distortion-windows'
ARMS=core.ARMS
SOURCE_ARMS=core.SOURCE_ARMS
CASES=parent.CASES
GATES=read(INTENT)['gates']
SCALAR_FIELDS=previous.SCALAR_FIELDS
save_arrays=previous.save_arrays
inverse_core=previous.inverse_core
metrics=previous.metrics


def case(support,count):
    c=parent.case(support,count);folder=BASE/c['key']
    return dict(c,folder=folder,registration=ROOT/'registrations/rate-distortion-windows'/(c['key']+'.json'),
        routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        parent_routes=c['routes'],parent_scores=c['folder']/'published-scores-v1.json',
        fine_score=c['controls']['halving_fine075_replay'])


def context(support,count):
    c=case(support,count);x=parent.context(support,count);index=read(c['parent_scores']);scores={}
    assert index['status']=='complete' and index['publication_qualification']==bind(publication.QUAL)
    for arm in core.PARENTS:
        b=index['scores'][arm];assert bind(b['path'])==b;s=read(b['path'])
        assert all(s['identity'][k]==v for k,v in x['identity'].items())
        assert s['reference_count']==c['count'] and s['query_count']==4096
        assert s['ranking_policy']['kind']=='distance' and s['ranking_policy']['placements']==['halving8to4']
        assert s['routes']==bind(c['parent_routes'])
        scores[arm]=b
    return dict(x,parent_routes=bind(c['parent_routes']),parent_scores=bind(c['parent_scores']),
        score_parents=scores,fine_score=bind(c['fine_score']))


def numerical_sources():
    return list(dict.fromkeys([*parent.numerical_sources(),Path(parent.__file__),Path(publication.__file__),Path(core.__file__)]))


def validate():
    publication.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['producer']==bind(__file__) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    p=read(INTENT);assert p['policies']==core.POLICIES and p['gates']==GATES and p['source_candidates']==SOURCE_ARMS
    if MASTER.exists():
        m=read(MASTER);assert m['source']==bind(__file__) and m['qualification']==bind(QUAL)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(__file__)
    return c,r


def loaded(bindings):
    for b in bindings.values():assert bind(b['path'])==b
    return {k:inputs.array(v) for k,v in bindings.items()}


def route(support,count):
    c,r=validated_case(support,count);start=time.monotonic();cpu=time.process_time();x=context(support,count);assert x==r['context']
    window=read(c['window_routes']);composed=read(c['parent_routes'])
    parents=[loaded(window['arms'][name]) for name in ['optional_mass095','optional_mass098']]
    for a,name in zip(parents,core.PARENTS):
        for field,b in composed['arms'][name].items():np.testing.assert_array_equal(a[field],inputs.array(b))
    arms={};choices={};timings={}
    for p in core.POLICIES:
        tick=time.perf_counter();ctick=time.process_time()
        choice=core.choose(p,parents[0]['selected_score_mass'],parents[1]['selected_score_mass'],parents[0]['request_count'],parents[1]['request_count'])
        timings[p['arm']]=dict(cpu_seconds=time.process_time()-ctick,wall_seconds=time.perf_counter()-tick)
        choices[p['arm']]=save_arrays(c['folder']/'choices'/p['arm'],dict(choose098=choice))['choose098']
        if p['kind']=='control':arms[p['arm']]=composed['arms'][p['arm']]
        else:arms[p['arm']]=save_arrays(c['folder']/'routing'/p['arm'],core.splice_routes(*parents,choice))
        requests=inputs.array(arms[p['arm']]['request_count']);assert requests.max()<=8
        bulk=inputs.array(window['arms']['bulk12_replay']['loaded_references'])
        assert (inputs.array(arms[p['arm']]['loaded_references'])<=bulk).all()
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),inputs=x['inputs'],
        placements=composed['placements'],placement_receipts=composed['placement_receipts'],arms=arms,choices=choices,index=window['index'],
        source_only_decision_timing=timings,source_utility_fields=[window['arms'][a]['selected_score_mass'] for a in ['optional_mass095','optional_mass098']],
        bulk12=window['arms']['bulk12_replay'],query_count=len(parents[0]['request_count']),reference_count=c['count'],source_support_rows=c['support']*1000000,
        parent_routes=x['parent_routes'],window_routes=x['window_routes'],selection_is_exact_parent_union=True,
        reference_and_query_coordinates_unchanged=True,evaluation_truth_opened=False,protected_roles_opened=False,
        parent_costs_required=True,source=bind(__file__),elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,completed_utc=now()))
    print('R59 source-only choices',c['key'],{a:float(inputs.array(b).mean()) for a,b in choices.items()},flush=True)


def witness_rows(choice):
    c=np.asarray(choice);return sorted(set([0,len(c)-1,*np.flatnonzero(~c)[:4].tolist(),*np.flatnonzero(c)[:4].tolist()]))


def verify_witnesses(routing,policy,values,choice):
    n=routing['reference_count'];ids=inputs.array(routing['inputs']['ids']);refs=inputs.array(routing['inputs']['reference_coordinates'])
    queries=inputs.array(routing['placements']['halving8to4']);index=routing['index'];order=inputs.array(index['reference_owner_order']);starts=inputs.array(index['reference_owner_offsets'])
    masks=inputs.array(routing['arms'][policy['arm']]['loaded_leaves']);offsets=values['truth_offsets']
    sorted_order=np.argsort(ids[:n],kind='stable');truth_positions=sorted_order[np.searchsorted(ids[:n][sorted_order],values['truth_ids'])]
    recipe=dict(kind='distance',placements=['halving8to4']);checks=0;rows=witness_rows(choice)
    for row in rows:
        positions=np.concatenate([order[starts[leaf]:starts[leaf+1]] for leaf in np.flatnonzero(masks[row])])
        a,b=offsets[row:row+2]
        actual=parent.core.score_view(recipe,queries[row:row+1],refs[positions],positions,ids[:n],truth_positions[a:b],values['truth_weights'][a:b],int(ids[n+row]))
        for key,value in actual.items():
            expected=values[key][a:b] if key in core.RAGGED_SCORE_FIELDS else values[key][row]
            np.testing.assert_array_equal(value,expected);checks+=1
    return dict(rows=rows,array_comparisons=checks,both_selected_modes_checked=bool(choice.any() and (~choice).any()),exact_fresh_rescoring=True)


def score(support,count):
    c,r=validated_case(support,count);start=time.monotonic();cpu=time.process_time();routing=read(c['routes']);rb=bind(c['routes'])
    assert routing['registration']==bind(c['registration']) and routing['inputs']==r['context']['inputs']
    summaries=[read(r['context']['score_parents'][arm]['path']) for arm in core.PARENTS]
    values=[loaded(s['arrays']) for s in summaries];records={};witnesses={}
    for p in core.POLICIES:
        arm=p['arm'];choice=inputs.array(routing['choices'][arm]);v=core.splice_scores(*values,choice)
        np.testing.assert_allclose(inverse_core.recall_at(v,v['requested_budget']),v['recall'],rtol=0,atol=2e-15)
        np.testing.assert_array_equal(v['eligible_reference_count'],inputs.array(routing['arms'][arm]['loaded_references']))
        witnesses[arm]=verify_witnesses(routing,p,v,choice)
        folder=ROOT/'window-scores/rate-distortion-windows'/c['key']/arm;arrays=save_arrays(folder,v)
        identity=dict(summaries[0]['identity'],placement='rate_distortion_windows_'+arm,query_ranking_policy='halving8to4_euclidean',window_policy=arm)
        path=folder/'summary.json';payload=v['eligible_reference_count']
        immutable(path,dict(status='complete',identity=identity,arrays=arrays,arm=arm,registration=bind(c['registration']),routes=rb,
            reference_coordinates=summaries[0]['reference_coordinates'],query_coordinates=summaries[0]['query_coordinates'],truth=summaries[0]['truth'],
            query_count=len(choice),reference_count=c['count'],means=v['recall'].mean(0).tolist(),zero_fraction=(v['recall']==0).mean(0).tolist(),
            query_quantiles=np.quantile(v['recall'],[0,.05,.5,.95,1],axis=0).tolist(),
            source_neighbor_coverage=dict(mean=float(v['coverage'].mean()),quantiles=np.quantile(v['coverage'],[0,.05,.5,.95,1]).tolist()),
            loaded_references=dict(mean=float(payload.mean()),quantiles=np.quantile(payload,[0,.05,.5,.95,1]).tolist()),
            window_policy=p,choose098=routing['choices'][arm],score_parents=r['context']['score_parents'],fresh_witnesses=witnesses[arm],
            exact_deterministic_row_composition=True,order_key_semantics='FP64 squared map distance',euclidean_single_query_map_ranking=True,
            global_map_or_canonical_score=False,protected_roles_opened=False,source=bind(__file__),completed_utc=now()))
        records[arm]=bind(path)
    assert bind(c['routes'])==rb
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),routes=rb,scores=records,witnesses=witnesses,
        source=bind(__file__),elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,timing_scope=read(INTENT)['timing'],completed_utc=now()))
    print('R59 exact composed score rows',c['key'],{a:read(b['path'])['means'] for a,b in records.items()},flush=True)


def checks(paired,budget):
    tests={}
    for label in ['halving_mass095','halving_fine075','tau2']:
        pair=paired[label];tests[label+'_FFR1_mean']=bool(pair['mean'][5]>=GATES['minimum_FFR1_gain_over_'+label])
        tests[label+'_FFR1_lower']=bool(pair['ci95'][0][5]>GATES['minimum_FFR1_paired_lower'])
        for j in range(5):tests[label+f'_budget{j}_lower']=bool(pair['ci95'][0][j]>=GATES['minimum_other_five_paired_lower'])
    tests.update(exact_parent=bool(budget['exact_parent']),maximum_payload=bool(budget['maximum_payload_ratio']<=GATES['maximum_per_query_payload_ratio_to_bulk12']),
        mean_requests=bool(budget['mean_request_ratio']<=GATES['maximum_mean_request_ratio_to_bulk12']),maximum_requests=bool(budget['maximum_requests']<=GATES['maximum_per_query_requests']))
    return tests


def readout(support,count):
    c,r=validated_case(support,count);index=read(c['scores']);routing=read(c['routes'])
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    summaries={a:read(b['path']) for a,b in index['scores'].items()};values={a:loaded(s['arrays']) for a,s in summaries.items()}
    parent_scores=[read(r['context']['score_parents'][arm]['path']) for arm in core.PARENTS];parent_values=[loaded(s['arrays']) for s in parent_scores]
    window=read(c['window_routes']);parent_routes=[loaded(window['arms'][a]) for a in ['optional_mass095','optional_mass098']]
    counterparts=dict(halving_mass095=values['halving_mass095']['recall'],halving_fine075=inputs.array(read(c['fine_score'])['arrays']['recall']),tau2=inputs.array(read(c['tau2_score'])['arrays']['recall']))
    bulk=loaded(routing['bulk12']);records=[]
    for p in core.POLICIES:
        arm=p['arm'];v=values[arm];choice=inputs.array(routing['choices'][arm]);a=loaded(routing['arms'][arm])
        score_identity=core.splice_scores(*parent_values,choice);route_identity=core.splice_routes(*parent_routes,choice)
        # Conditional recall is intentionally undefined at zero source coverage;
        # matching NaN positions preserve that missingness, not a disagreement.
        exact=all(np.array_equal(v[k],vv,equal_nan=True) for k,vv in score_identity.items()) and all(np.array_equal(a[k],vv,equal_nan=True) for k,vv in route_identity.items())
        paired={label:family_summary(v['recall']-vv,groups) for label,vv in counterparts.items()}
        budget=dict(exact_parent=exact,maximum_payload_ratio=float(np.max(v['eligible_reference_count']/bulk['loaded_references'])),
            mean_request_ratio=float(a['request_count'].mean()/bulk['request_count'].mean()),maximum_requests=int(a['request_count'].max()))
        tests=checks(paired,budget)
        records.append(dict(arm=arm,score=index['scores'][arm],paired_recall_differences=paired,gate_checks=tests,gate_passed=all(tests.values()),
            can_authorize_transfer=arm in SOURCE_ARMS,budget_checks=budget,choose098_fraction=float(choice.mean()),
            mean_requests=float(a['request_count'].mean()),maximum_requests=int(a['request_count'].max()),mean_loaded_references=float(v['eligible_reference_count'].mean())))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),scores=bind(c['scores']),routes=bind(c['routes']),records=records,
        any_source_candidate_passed=any(v['gate_passed'] and v['can_authorize_transfer'] for v in records),unchanged_reference_metrics=r['reference_metric_bindings'],
        uncertainty=read(INTENT)['uncertainty'],source=bind(__file__),completed_utc=now()))
    print('R59 gates',c['key'],{v['arm']:v['gate_passed'] for v in records},flush=True)


def diagnostic_routine(support,count):
    c=case(support,count)
    def reader(path):
        d=read(path)
        if Path(path)==c['scores']:return dict(d,scores=dict(d['scores'],owner_only=d['scores'][ARMS[0]]))
        if 'arrays' in d and 'retrieval_top15_reference_positions' in d['arrays']:
            return dict(d,arrays=dict(d['arrays'],map_top15_reference_positions=d['arrays']['retrieval_top15_reference_positions']))
        return d
    def publish(path,value):
        immutable(path,dict(value,diagnostic_adapter=bind(__file__),diagnostic_qualification=bind(QUAL),
            interpretation='Reference positions, original owners, query positions and Euclidean ranking remain fixed. Source-only per-query window choice changes coverage, candidates and hierarchy requests. Reference density/shape/tissue remain inherited. Inverse targets above source coverage remain unattainable. Decision cost excludes required parent lookup, kernel prediction, finite-pool routing and query search; evaluator row reuse is not deployment latency.'))
    return injected(previous_diagnostics.run,experiment=sys.modules[__name__],read=reader,immutable=publish)


def diagnostics(support,count):
    validate();diagnostic_routine(support,count)(support,count)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        d=read(BASE/'transfer-admitted.json');assert d['transfer_admitted'] and d['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(v for v in master['cases'] if v['key']==c['key']);assert context(support,count)==frozen['context']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(__file__),context=frozen['context'],
        reference_metric_bindings=previous.reference_metrics(c),registered_utc=master['registered_utc']))
    common=[MASTER,QUAL,INTENT,c['registration']];prefix='r59-'+c['key']
    for action,seconds,threads,memory,disk,out,deps,priority in [
        ('route',300,1,4,.35,c['routes'],[*common,c['parent_routes'],c['window_routes']],38),
        ('score',300,2,4,.06,c['scores'],[c['routes'],c['parent_scores']],36),
        ('readout',300,2,4,.01,c['gate'],[c['scores'],c['fine_score'],c['tau2_score']],35),
        ('diagnostics',300,2,6,.04,c['diagnostics'],[c['scores'],c['routes']],39)]:
        job(prefix+'-'+action,[PYTHON,'-m',MODULE+'.rate_distortion_windows',action,support,count],seconds=seconds,threads=threads,memory=memory,disk=disk,outputs=[out],dependencies=deps,priority=priority)
    if (c['support'],c['count'])==CASES[0]:
        job('r59-close-initial',[PYTHON,'-m',MODULE+'.rate_distortion_windows','close_initial'],seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)
        job('r59-stage-transfers',[PYTHON,'-m',MODULE+'.rate_distortion_windows','advance'],seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-staged.json'],dependencies=[BASE/'transfer-admitted.json'],priority=34)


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
