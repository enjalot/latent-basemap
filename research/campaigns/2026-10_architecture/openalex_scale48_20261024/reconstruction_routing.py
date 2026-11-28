"""R53: convex source reconstruction weights on the fixed window hierarchy."""
from .common import *
from . import anchor_pseudocount_routing as old
from . import reconstruction_routing_core as core
from . import reconstruction_weights as weight_inputs
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import ast
import inspect
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round53-reconstruction-routing-intent-v1.json'
PREDICTIVE=ROOT/'registrations/round53-reconstruction-prediction-diagnostics-v1.json'
QUAL=ROOT/'reports/reconstruction-routing-qualification-v1.json'
MASTER=ROOT/'registrations/round53-reconstruction-routing-v1.json'
BASE=ROOT/'reports/reconstruction-routing'
ARMS=core.ARMS
SOURCE_ARMS=core.WEIGHT_ARMS
CASES=old.CASES
GATES=dict(old.GATES,minimum_mean_FFR1_gain_over_tau2=.001,minimum_FFR1_paired_lower_over_tau2=0.,minimum_other_five_lower_over_tau2=-.002)
inputs=old.inputs
context=old.context
save_arrays=old.save_arrays
scorer=old.scorer
metrics=old.metrics
inverse_core=old.inverse_core
previous=old.previous
previous_diagnostics=old.previous_diagnostics
SCALAR_FIELDS=old.SCALAR_FIELDS
EXTRA_FIELDS=old.EXTRA_FIELDS
control_at=old.control_at
load_index=old.load_index
coarse_index=old.coarse_index
family_summary=old.family_summary
UNCERTAINTY='Pointwise paired public-development query-family intervals. No adaptive-selection, multiplicity, optimizer-seed or dataset correction; predictive diagnostics change no primary gate.'
QUERY_COUNT=4096
WITNESSES=[0,2048,4095]


def environment(**changes):return {**old.__dict__,**globals(),**changes}


def case(support,count):
    c=old.case(support,count);folder=BASE/c['key'];parent=old.case(support,count)
    return dict(c,registration=ROOT/'registrations/reconstruction-routing'/(c['key']+'.json'),folder=folder,
        routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        predictive=folder/'predictive-diagnostics.json',tau2_parent_routes=parent['routes'],
        tau2_score=ROOT/'window-scores/anchor-pseudocount-routing'/c['key']/'posterior_tau2/summary.json')


def numerical_sources():return list(dict.fromkeys([*old.numerical_sources(),Path(old.__file__),Path(core.__file__),Path(core.old.__file__),Path(core.old.old.__file__),Path(weight_inputs.__file__)]))


def validate():
    old.validate();q=read(QUAL);intent=read(INTENT)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['source']==bind(q['source']['path'])
    assert q['core']==bind(core.__file__) and q['intent']==bind(INTENT)
    assert q['predictive_definition']==bind(PREDICTIVE) and read(PREDICTIVE)['intent']==bind(INTENT)
    assert read(PREDICTIVE)['arms']==core.PREDICTION_ARMS
    assert intent['policies']==core.POLICIES and intent['gates']==GATES and intent['source_candidates']==SOURCE_ARMS
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and r['intent']==bind(INTENT)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(__file__)
    return c,r


def route_adapter(namespace):
    tree=ast.parse(inspect.getsource(old.route));original=ast.dump(tree);changed=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='core' and node.func.attr=='route':
            assert not node.keywords
            node.keywords.append(ast.keyword(arg='weight_state',value=ast.Call(func=ast.Name(id='_query_weight_state',ctx=ast.Load()),args=[ast.Name(id='row',ctx=ast.Load())],keywords=[])))
            changed.append(node)
    assert len(changed)==2
    for node in changed:node.keywords=[]
    assert ast.dump(tree)==original
    for node in changed:node.keywords.append(ast.keyword(arg='weight_state',value=ast.Call(func=ast.Name(id='_query_weight_state',ctx=ast.Load()),args=[ast.Name(id='row',ctx=ast.Load())],keywords=[])))
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['route']


def prepare_weights(support):weight_inputs.prepare(int(support))


def route(support,count):
    c,reg=validated_case(support,count);old_routes=read(c['tau2_parent_routes'])
    query_weight_state,weight_binding=weight_inputs.load(support,reg,MASTER)
    assert bind(c['tau2_parent_routes'])==reg['tau2_parent_routes'];tau=old_routes['arms']['posterior_tau2'];replayed=[]
    def save(path,values):
        if Path(path)==c['folder']/'routing/posterior_tau2_replay':
            assert set(values)==set(tau)
            for key,value in values.items():np.testing.assert_array_equal(value,inputs.array(tau[key]));replayed.append(key)
            return tau
        return save_arrays(path,values)
    def publish(path,value):
        if Path(path)==c['routes']:
            assert set(replayed)==set(tau)
            value=dict(value,original_tau2_all_routing_arrays_replayed=replayed,tau2_parent_routes=bind(c['tau2_parent_routes']),
                numerical_orchestration=bind(old.__file__),core=bind(core.__file__),source_weights=weight_binding,
                route_adapter='Only the two core.route calls gain an explicit per-query weight_state argument.',
                timing_note='All seven policies, shared source context, weighted source-prediction construction and allocation are timed together. Exact old tau2 arrays are reused only after replay. Index construction, inherited source lookup and reference fitting remain separate. Predictive diagnostics reconstruct distributions in a separate job; no isolated-policy or end-to-end latency claim.')
        immutable(path,value)
    f=route_adapter(environment(save_arrays=save,immutable=publish,_query_weight_state=query_weight_state))
    f(support,count)


def worker_init(config,truth_positions,offsets,weights):
    global WORK
    f=injected(previous.worker_init,ARMS=ARMS);f(config,truth_positions,offsets,weights);WORK=f.__globals__['WORK']


def score_rows(rows):return injected(previous.score_rows,ARMS=ARMS,WORK=WORK)(rows)


def score_adapter():
    tree=ast.parse(inspect.getsource(old.score_adapter));changes={}
    mapping={'window-scores/anchor-pseudocount-routing':'window-scores/reconstruction-routing',
        'R46 exact restricted scores':'R53 exact restricted scores'}
    original="for arm,field in [('mixed050_replay','mixed050_score'),('priced_fine075_replay','fine075_score')]:"
    replacement="for arm,field in [('mixed050_replay','mixed050_score'),('priced_fine075_replay','fine075_score'),('posterior_tau2_replay','tau2_score')]:"
    class Adapter(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,str):
                if node.value in mapping:
                    changes[node.value]=changes.get(node.value,0)+1;return ast.copy_location(ast.Constant(mapping[node.value]),node)
                if original in node.value:
                    assert node.value.count(original)==1;changes['tau2_control_replay']=changes.get('tau2_control_replay',0)+1
                    return ast.copy_location(ast.Constant(node.value.replace(original,replacement)),node)
            return node
    tree=Adapter().visit(tree);ast.fix_missing_locations(tree)
    assert changes=={'window-scores/anchor-pseudocount-routing':1,'R46 exact restricted scores':1,'tau2_control_replay':1}
    env=environment();exec(compile(tree,__file__,'exec'),env)
    f,inherited=env['score_adapter']();return f,dict(inherited=inherited,extension=changes)


def score(support,count):
    validate();f,_=score_adapter();f(support,count)


gate_checks=old.gate_checks


def stronger_checks(paired):
    return dict(tau2_FFR1_mean=bool(paired['mean'][5]>=GATES['minimum_mean_FFR1_gain_over_tau2']),
        tau2_FFR1_lower=bool(paired['ci95'][0][5]>GATES['minimum_FFR1_paired_lower_over_tau2']),
        **{f'tau2_budget_{j}_lower':bool(paired['ci95'][0][j]>=GATES['minimum_other_five_lower_over_tau2']) for j in range(5)})


def readout(support,count):
    c,reg=validated_case(support,count);index=read(c['scores'])
    scores={a:read(b['path']) for a,b in index['scores'].items()}
    arrays={a:{k:inputs.array(s['arrays'][k]) for k in ['recall','coverage']} for a,s in scores.items()}
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    def reader(path):
        value=read(path)
        return dict(value,uncertainty=UNCERTAINTY) if Path(path)==INTENT else value
    def publish(path,value):
        assert Path(path)==c['gate']
        for row in value['records']:
            a=arrays[row['arm']];base=arrays['posterior_tau2_replay']
            paired=family_summary(a['recall']-base['recall'],groups)
            row['paired_recall_differences']['posterior_tau2_replay']=paired
            row['coverage_differences']['posterior_tau2_replay']=family_summary((a['coverage']-base['coverage'])[:,None],groups)
            row['gate_checks'].update(stronger_checks(paired));row['gate_passed']=all(row['gate_checks'].values())
        value=dict(value,any_source_candidate_passed=any(row['gate_passed'] and row['can_authorize_transfer'] for row in value['records']),
            tau2_additional_guards=bind(__file__),original_gate_producer=bind(old.__file__))
        immutable(path,value)
    f=injected(old.readout,**environment(read=reader,immutable=publish));assert f.__code__ is old.readout.__code__;f(support,count)


def diagnostic_routine(support,count):
    path=case(support,count)['scores']
    def reader(name):
        value=read(name)
        if Path(name)==path:
            assert set(value['scores'])==set(ARMS) and 'owner_only' not in value['scores']
            return dict(value,scores=dict(value['scores'],owner_only=value['scores']['bulk12_replay']))
        return value
    def publish(path,value):
        immutable(path,dict(value,diagnostic_adapter=bind(__file__),diagnostic_qualification=bind(QUAL),
            baseline='bulk12_replay',original_numerical_diagnostic=bind(previous_diagnostics.__file__)))
    return injected(previous_diagnostics.run,experiment=sys.modules[__name__],read=reader,immutable=publish)


def diagnostics(support,count):
    validate();f=diagnostic_routine(support,count);assert f.__code__ is previous_diagnostics.run.__code__;f(support,count)


def predictive_diagnostics(support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);c,reg=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    route=read(c['routes']);route_binding=bind(c['routes'])
    query_weight_state,weight_binding=weight_inputs.load(support,reg,MASTER)
    assert route['source_weights']==weight_binding
    assert route['registration']==bind(c['registration']) and route['evaluation_truth_opened'] is False
    _,fine=load_index(c,reg);n=c['count'];b=reg['inputs']
    base=read(c['global_score']);assert base['identity']['fit']==b['parent_fit'];truth_binding=base['identity']['truth']
    assert bind(truth_binding['path'])==truth_binding
    meta,ta=old._load_truth_panel(Path(truth_binding['path']).parent)
    ids=inputs.array(b['ids']);ri,qi=ids[:n],ids[n:];offsets,tids,weights=metrics._validate_truth({**meta,**ta},qi,ri)
    assert len(qi)==QUERY_COUNT
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],tids)];np.testing.assert_array_equal(ri[positions],tids)
    cells=fine['reference_cell'][positions];anchors=inputs.array(b['anchors']);training_owner=inputs.array(b['training_owner']);owners=inputs.array(b['owner'])
    fields=['expected_categorical_Brier','capped_cross_entropy','zero_predicted_truth_mass','entropy','predicted_mass_outside_original_owner']
    values={arm:np.empty((QUERY_COUNT,len(fields))) for arm in core.PREDICTION_ARMS};witnesses={}
    def one(row):
        p,h,_=core.source_context(fine,anchors[row],training_owner,fine['cell_owner'],fine['populations'])
        hist=core.anchor_histograms(fine,anchors[row],training_owner,fine['cell_owner'],fine['populations'])
        predictions,_=core.distributions(fine,hist,fine['anchor_degrees'][anchors[row]],training_owner[anchors[row]],p,h,int(owners[n+row]),weight_state=query_weight_state(row))
        a,z=offsets[row:row+2]
        return {arm:np.array([v[k] for k in fields]) for arm,prediction in predictions.items()
            for v in [core.prediction_metrics(prediction,cells[a:z],weights[a:z],fine['cell_owner'],int(owners[n+row]))]}
    for row in range(QUERY_COUNT):
        result=one(row)
        for arm,v in result.items():values[arm][row]=v
        if row in WITNESSES:witnesses[row]=result
    for row in WITNESSES[::-1]:
        replay=one(row)
        for arm in values:np.testing.assert_array_equal(replay[arm],witnesses[row][arm])
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    records=[]
    for arm,value in values.items():
        records.append(dict(arm=arm,means=dict(zip(fields,value.mean(0).tolist())),
            paired={control:family_summary(value-values[control],groups) for control in ['priced_fine075_replay','posterior_tau2_replay']}))
    arrays=save_arrays(c['folder']/'predictive',values)
    assert bind(c['routes'])==route_binding
    immutable(c['predictive'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),intent=bind(INTENT),
        routing=route_binding,source_index=bind(c['source_index']),truth=truth_binding,fields=fields,arrays=arrays,records=records,
        query_count=QUERY_COUNT,reference_count=n,independent_replay_rows=WITNESSES,no_selection_or_gate_change=True,
        source_weights=weight_binding,definition=read(PREDICTIVE)['scope'],predictive_definition=bind(PREDICTIVE),uncertainty=UNCERTAINTY,
        CPU_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,source=bind(__file__),completed_utc=now()))
    print('R53 source-prediction diagnostics',c['key'],flush=True)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        decision=read(BASE/'transfer-admitted.json');assert decision['transfer_admitted'] and decision['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(v for v in master['cases'] if v['key']==c['key']);assert frozen['inputs']==context(support,count)['bindings']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(__file__),inputs=frozen['inputs'],arms=ARMS,
        primary='convex_lle_ridge010',source_support_rows=c['support']*1000000,reference_count=c['count'],
        parent_routes=frozen['parent_routes'],parent_source_index=frozen['parent_source_index'],parent_coarse_source_index=frozen['parent_coarse_source_index'],
        tau2_parent_routes=frozen['tau2_parent_routes'],reference_metric_bindings=previous.reference_metrics(c),registered_utc=master['registered_utc']))
    prefix='r53-'+c['key'];common=[MASTER,QUAL,PREDICTIVE,c['registration']]
    if c['count']==1000000:
        job(f'r53-source{c["support"]}m-weights',[PYTHON,'-m',MODULE+'.reconstruction_routing','prepare_weights',support],
            seconds=600,threads=4,memory=4,disk=.02,outputs=[weight_inputs.path(support)],dependencies=[MASTER,QUAL,INTENT],priority=37)
    job(prefix+'-route',[PYTHON,'-m',MODULE+'.reconstruction_routing','route',support,count],
        seconds=600,threads=4,memory=8,disk=.5,outputs=[c['routes']],
        dependencies=[*common,c['source_index'],c['parent_routes'],c['tau2_parent_routes'],weight_inputs.path(support)],priority=38)
    job(prefix+'-score',[PYTHON,'-m',MODULE+'.reconstruction_routing','score',support,count],
        seconds=600,threads=4,memory=6 if c['count']==1000000 else 12,disk=.3,outputs=[c['scores']],
        dependencies=[c['routes'],c['global_score'],c['control_score'],c['mixed050_score'],c['fine075_score'],c['tau2_score']],priority=36)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.reconstruction_routing','readout',support,count],
        seconds=300,threads=2,memory=6,disk=.01,outputs=[c['gate']],dependencies=[c['scores']],priority=35)
    job(prefix+'-diagnostics',[PYTHON,'-m',MODULE+'.reconstruction_routing','diagnostics',support,count],
        seconds=300,threads=2,memory=6,disk=.04,outputs=[c['diagnostics']],dependencies=[c['scores'],c['routes']],priority=39)
    job(prefix+'-predictive',[PYTHON,'-m',MODULE+'.reconstruction_routing','predictive_diagnostics',support,count],
        seconds=600,threads=2,memory=6,disk=.01,outputs=[c['predictive']],dependencies=[c['routes'],c['global_score']],priority=39)
    if (c['support'],c['count'])==CASES[0]:
        job('r53-close-initial',[PYTHON,'-m',MODULE+'.reconstruction_routing','close_initial'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)
        job('r53-stage-transfers',[PYTHON,'-m',MODULE+'.reconstruction_routing','advance'],
            seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'transfer-staged.json'],dependencies=[BASE/'transfer-admitted.json'],priority=34)


def close_initial():
    f=injected(old.close_initial,**environment());assert f.__code__ is old.close_initial.__code__;f()


def advance():
    validate();decision=read(BASE/'transfer-admitted.json');assert decision['registration']==bind(MASTER)
    if decision['transfer_admitted']:
        for support,count in CASES[1:]:stage(support,count)
    immutable(BASE/'transfer-staged.json',dict(status='complete',registration=bind(MASTER),decision=bind(BASE/'transfer-admitted.json'),
        transfer_admitted=decision['transfer_admitted'],cases=CASES[1:] if decision['transfer_admitted'] else [],completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),core=bind(core.__file__),qualification=bind(QUAL),intent=bind(INTENT),
        parent=bind(old.MASTER),predictive_definition=bind(PREDICTIVE),gates=GATES,arms=ARMS,cases=q['cases'],bound_sources=q['bound_sources'],uncertainty=UNCERTAINTY,
        protected_roles_opened=False,registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
