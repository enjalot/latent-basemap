"""R60 family-cross-fitted source-only request-price calibration."""
from .common import *
from . import rate_distortion_windows as previous
from . import shadow_price_windows_core as core
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round60-shadow-price-windows-intent-v1.json'
MASTER=ROOT/'registrations/round60-shadow-price-windows-v1.json'
QUAL=ROOT/'reports/shadow-price-windows-qualification-v1.json'
BASE=ROOT/'reports/shadow-price-windows'
GROUPS=ROOT/'registrations/public-dev-metadata-v1.json'
ARMS=core.ARMS
SOURCE_ARMS=core.SOURCE_ARMS
CASES=previous.CASES
GATES=read(INTENT)['gates']
SCALAR_FIELDS=previous.SCALAR_FIELDS
save_arrays=previous.save_arrays
inverse_core=previous.inverse_core
metrics=previous.metrics
inputs=previous.inputs
loaded=previous.loaded


def case(support,count):
    c=previous.case(support,count);folder=BASE/c['key']
    return dict(c,folder=folder,registration=ROOT/'registrations/shadow-price-windows'/(c['key']+'.json'),
        routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json')


def context(support,count):
    x=previous.context(support,count);groups=read(GROUPS)['datasets']['openalex-denseon']['groups']
    assert bind(groups['path'])==groups and inputs.array(groups).shape==(4096,)
    return dict(x,calibration_groups=groups)


def numerical_sources():
    return list(dict.fromkeys([*previous.numerical_sources(),Path(previous.__file__),Path(core.__file__)]))


def validate():
    previous.validate();q=read(QUAL);p=read(INTENT)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['producer']==bind(__file__) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    assert p['policies']==core.POLICIES and p['gates']==GATES and p['source_candidates']==SOURCE_ARMS
    if MASTER.exists():
        m=read(MASTER);assert m['source']==bind(__file__) and m['qualification']==bind(QUAL)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(__file__)
    return c,r


def route(support,count):
    c,r=validated_case(support,count);start=time.monotonic();cpu=time.process_time();x=context(support,count);assert x==r['context']
    window=read(c['window_routes']);composed=read(c['parent_routes']);parents=[loaded(window['arms'][name]) for name in ['optional_mass095','optional_mass098']]
    for a,name in zip(parents,core.PARENTS):
        for field,b in composed['arms'][name].items():np.testing.assert_array_equal(a[field],inputs.array(b))
    assert bind(x['calibration_groups']['path'])==x['calibration_groups'];groups=inputs.array(x['calibration_groups']);bulk=loaded(window['arms']['bulk12_replay'])
    arms={};choices={};timings={};calibrations={};folds=None
    for p in core.POLICIES:
        tick=time.perf_counter();ctick=time.process_time()
        choice,detail=core.choose(p,parents[0]['selected_score_mass'],parents[1]['selected_score_mass'],parents[0]['request_count'],parents[1]['request_count'],bulk['request_count'],groups)
        timings[p['arm']]=dict(cpu_seconds=time.process_time()-ctick,wall_seconds=time.perf_counter()-tick)
        newfolds=detail.pop('folds')
        if folds is None:folds=save_arrays(c['folder']/'calibration',dict(folds=newfolds))['folds']
        else:np.testing.assert_array_equal(newfolds,inputs.array(folds))
        calibrations[p['arm']]=detail;choices[p['arm']]=save_arrays(c['folder']/'choices'/p['arm'],dict(choose098=choice))['choose098']
        if p['kind']=='control':arms[p['arm']]=composed['arms'][p['arm']]
        else:arms[p['arm']]=save_arrays(c['folder']/'routing'/p['arm'],core.splice_routes(*parents,choice))
        assert inputs.array(arms[p['arm']]['request_count']).max()<=8
        assert (inputs.array(arms[p['arm']]['loaded_references'])<=bulk['loaded_references']).all()
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),inputs=x['inputs'],
        placements=composed['placements'],placement_receipts=composed['placement_receipts'],arms=arms,choices=choices,index=window['index'],
        source_only_decision_timing=timings,calibration_groups=x['calibration_groups'],folds=folds,calibrations=calibrations,
        bulk12=window['arms']['bulk12_replay'],query_count=len(groups),reference_count=c['count'],source_support_rows=c['support']*1000000,
        parent_routes=x['parent_routes'],window_routes=x['window_routes'],selection_is_exact_parent_union=True,
        reference_and_query_coordinates_unchanged=True,evaluation_truth_opened=False,protected_roles_opened=False,
        parent_costs_required=True,source=bind(__file__),elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,completed_utc=now()))
    print('R60 source-only calibration',c['key'],{a:float(inputs.array(b).mean()) for a,b in choices.items()},flush=True)


def numerical_adapter(function,**extra):
    bindings=dict(core=core,ARMS=ARMS,SOURCE_ARMS=SOURCE_ARMS,CASES=CASES,GATES=GATES,INTENT=INTENT,MASTER=MASTER,QUAL=QUAL,BASE=BASE,
        validate=validate,validated_case=validated_case,case=case,context=context,__file__=__file__)
    bindings.update(extra)
    return injected(function,**bindings)


def score(support,count):
    c,r=validated_case(support,count);start=time.monotonic();cpu=time.process_time();routing=read(c['routes']);rb=bind(c['routes'])
    assert routing['registration']==bind(c['registration']) and routing['inputs']==r['context']['inputs']
    summaries=[read(r['context']['score_parents'][arm]['path']) for arm in core.PARENTS]
    values=[loaded(s['arrays']) for s in summaries];records={};witnesses={}
    for p in core.POLICIES:
        arm=p['arm'];choice=inputs.array(routing['choices'][arm]);v=core.splice_scores(*values,choice)
        np.testing.assert_allclose(inverse_core.recall_at(v,v['requested_budget']),v['recall'],rtol=0,atol=2e-15)
        np.testing.assert_array_equal(v['eligible_reference_count'],inputs.array(routing['arms'][arm]['loaded_references']))
        witnesses[arm]=previous.verify_witnesses(routing,p,v,choice)
        folder=ROOT/'window-scores/shadow-price-windows'/c['key']/arm;arrays=save_arrays(folder,v)
        identity=dict(summaries[0]['identity'],placement='shadow_price_windows_'+arm,query_ranking_policy='halving8to4_euclidean',window_policy=arm)
        path=folder/'summary.json';payload=v['eligible_reference_count']
        immutable(path,dict(status='complete',identity=identity,arrays=arrays,arm=arm,registration=bind(c['registration']),routes=rb,
            reference_coordinates=summaries[0]['reference_coordinates'],query_coordinates=summaries[0]['query_coordinates'],truth=summaries[0]['truth'],
            query_count=len(choice),reference_count=c['count'],means=v['recall'].mean(0).tolist(),zero_fraction=(v['recall']==0).mean(0).tolist(),
            query_quantiles=np.quantile(v['recall'],[0,.05,.5,.95,1],axis=0).tolist(),
            source_neighbor_coverage=dict(mean=float(v['coverage'].mean()),quantiles=np.quantile(v['coverage'],[0,.05,.5,.95,1]).tolist()),
            loaded_references=dict(mean=float(payload.mean()),quantiles=np.quantile(payload,[0,.05,.5,.95,1]).tolist()),
            window_policy=p,choose098=routing['choices'][arm],score_parents=r['context']['score_parents'],fresh_witnesses=witnesses[arm],
            calibration=routing['calibrations'][arm],folds=routing['folds'],exact_deterministic_row_composition=True,
            order_key_semantics='FP64 squared map distance',euclidean_single_query_map_ranking=True,
            global_map_or_canonical_score=False,protected_roles_opened=False,source=bind(__file__),completed_utc=now()))
        records[arm]=bind(path)
    assert bind(c['routes'])==rb
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),routes=rb,scores=records,witnesses=witnesses,
        source=bind(__file__),elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,timing_scope=read(INTENT)['timing'],completed_utc=now()))
    print('R60 exact composed score rows',c['key'],{a:read(b['path'])['means'] for a,b in records.items()},flush=True)


def checks(paired,budget):
    return previous.checks(paired,budget)


def readout(support,count):
    numerical_adapter(previous.readout)(support,count)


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
            interpretation='Source-only price calibration on other query families changes which fixed window is selected. Reference geometry, density, tissue and original owners remain unchanged. Full-population budget denominators and coverage ceilings remain unchanged. Family intervals condition on realized calibration and choices. Parent lookup, routing, fitting and query-search costs remain required.'))
    return injected(previous.previous_diagnostics.run,experiment=sys.modules[__name__],read=reader,immutable=publication)


def diagnostics(support,count):
    validate();diagnostic_routine(support,count)(support,count)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        d=read(BASE/'transfer-admitted.json');assert d['transfer_admitted'] and d['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(v for v in master['cases'] if v['key']==c['key']);assert context(support,count)==frozen['context']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(__file__),context=frozen['context'],
        reference_metric_bindings=previous.previous.reference_metrics(c),registered_utc=master['registered_utc']))
    common=[MASTER,QUAL,INTENT,c['registration']];prefix='r60-'+c['key']
    for action,seconds,threads,memory,disk,out,deps,priority in [
        ('route',300,1,4,.35,c['routes'],[*common,GROUPS,c['parent_routes'],c['window_routes']],38),
        ('score',300,2,4,.06,c['scores'],[c['routes'],c['parent_scores']],36),
        ('readout',300,2,4,.01,c['gate'],[c['scores'],c['fine_score'],c['tau2_score']],35),
        ('diagnostics',300,2,6,.04,c['diagnostics'],[c['scores'],c['routes']],39)]:
        job(prefix+'-'+action,[PYTHON,'-m',MODULE+'.shadow_price_windows',action,support,count],seconds=seconds,threads=threads,memory=memory,disk=disk,outputs=[out],dependencies=deps,priority=priority)
    if (c['support'],c['count'])==CASES[0]:
        job('r60-close-initial',[PYTHON,'-m',MODULE+'.shadow_price_windows','close_initial'],seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)
        job('r60-stage-transfers',[PYTHON,'-m',MODULE+'.shadow_price_windows','advance'],seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-staged.json'],dependencies=[BASE/'transfer-admitted.json'],priority=34)


def close_initial():
    numerical_adapter(previous.close_initial)()


def advance():
    numerical_adapter(previous.advance,stage=stage)()


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),cases=q['cases'],
        gates=GATES,policies=core.POLICIES,bound_sources=q['bound_sources'],registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
