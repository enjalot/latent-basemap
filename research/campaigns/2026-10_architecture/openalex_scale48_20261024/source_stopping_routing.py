"""R56 fixed caps and source stopping on the frozen distance-kernel pool."""
from .common import *
from . import reconstruction_routing as parent
from . import source_stopping_core as core
from . import request_budget_routing as previous_round
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import ast
import inspect
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round56-source-stopping-intent-v1.json'
QUAL=ROOT/'reports/source-stopping-routing-qualification-v1.json'
MASTER=ROOT/'registrations/round56-source-stopping-routing-v1.json'
BASE=ROOT/'reports/source-stopping-routing'
old=parent.old
ARMS=core.ARMS
SOURCE_ARMS=core.SOURCE_ARMS
CASES=parent.CASES
GATES=parent.GATES
UNCERTAINTY=parent.UNCERTAINTY
QUERY_COUNT=4096
WITNESSES=[0,2048,4095]
inputs=parent.inputs
context=parent.context
save_arrays=parent.save_arrays
load_index=parent.load_index
control_at=parent.control_at
scorer=parent.scorer
metrics=parent.metrics
inverse_core=parent.inverse_core
previous=parent.previous
previous_diagnostics=parent.previous_diagnostics
SCALAR_FIELDS=parent.SCALAR_FIELDS
EXTRA_FIELDS=parent.EXTRA_FIELDS
family_summary=parent.family_summary
gate_checks=parent.gate_checks
stronger_checks=parent.stronger_checks


def environment(**changes):return {**parent.environment(),**globals(),**changes}


def case(support,count):
    c=parent.case(support,count);folder=BASE/c['key']
    return dict(c,registration=ROOT/'registrations/source-stopping-routing'/(c['key']+'.json'),folder=folder,
        routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        kernel_parent_routes=c['routes'],kernel_score=ROOT/'window-scores/reconstruction-routing'/c['key']/'distance_kernel/summary.json')


def numerical_sources():return list(dict.fromkeys([*parent.numerical_sources(),Path(parent.__file__),Path(core.__file__),Path(core.old.__file__),Path(previous_round.__file__)]))


def validate():
    previous_round.validate();parent.validate();q=read(QUAL);intent=read(INTENT)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['source']==bind(q['source']['path'])
    assert q['core']==bind(core.__file__) and q['intent']==bind(INTENT)
    assert intent['policies']==core.POLICIES and intent['controls']==core.CONTROLS and intent['gates']==GATES
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and r['intent']==bind(INTENT)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(__file__)
    return c,r


def route(support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);c,reg=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    receipt,fine=load_index(c,reg);n=c['count'];nq=QUERY_COUNT;nf=len(fine['populations'])
    old_routes=read(c['kernel_parent_routes']);assert bind(c['kernel_parent_routes'])==reg['kernel_parent_routes']
    assert old_routes['inputs']==reg['inputs'] and old_routes['evaluation_truth_opened'] is False
    query_weights,weight_binding=parent.weight_inputs.load(support,reg,parent.MASTER)
    assert old_routes['source_weights']==weight_binding
    stored={a:{k:inputs.array(b) for k,b in old_routes['arms'][a].items()} for a in core.CONTROLS}
    t=time.monotonic();prepared=core.prepare(fine)
    core.forest_request_grid(**prepared,scores=np.zeros(nf),mandatory=0,payload_prices=np.array([0.]))
    prepare_seconds=time.monotonic()-t
    anchors=inputs.array(reg['inputs']['anchors']);trainowner=inputs.array(reg['inputs']['training_owner']);owners=inputs.array(reg['inputs']['owner'])
    anchor_owners=trainowner[anchors];assert len(anchors)==nq and len(owners)==n+nq
    values={a:dict(loaded_leaves=np.zeros((nq,nf),bool),marked_leaves=np.zeros((nq,nf),bool),target_met=np.zeros(nq,bool),
        overfetch_fallback=np.zeros(nq,bool),selected_score_mass=np.empty(nq),
        **{k:np.empty(nq,np.float64 if k=='cost_proxy' else np.int64) for k in [*SCALAR_FIELDS,*EXTRA_FIELDS]}) for a in SOURCE_ARMS}
    covers={a:[] for a in SOURCE_ARMS};solver={a:{k:np.empty(nq) for k in core.SOLVER_FIELDS} for a in SOURCE_ARMS}
    wall=np.empty(nq);worker_cpu=np.empty(nq);stats={k:np.empty(nq) for k in parent.core.CONTEXT_FIELDS};witnesses={}
    def one(row):
        p,h,detail=core.source_context(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
        hist=core.anchor_histograms(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
        distributions,_=parent.core.distributions(fine,hist,fine['anchor_degrees'][anchors[row]],anchor_owners[row],p,h,int(owners[n+row]),weight_state=query_weights(row))
        scores=distributions['distance_kernel'];controls=control_at(stored,row)
        chosen,work=core.allocate_all(fine,prepared,scores,int(owners[n+row]),controls)
        result={a:core.outcome(fine,selected,cover,scores,anchor_owners[row],int(owners[n+row]),n/512) for a,(selected,cover) in chosen.items()}
        return result,work,detail
    for row in range(nq):
        t=time.monotonic();cp=time.process_time();result,work,detail=one(row)
        wall[row]=time.monotonic()-t;worker_cpu[row]=time.process_time()-cp
        for k in stats:stats[k][row]=detail[k]
        for arm,v in result.items():
            for k in ['loaded_leaves','marked_leaves']:values[arm][k][row,v[k]]=True
            for k in [*SCALAR_FIELDS,*EXTRA_FIELDS,'target_met','overfetch_fallback','selected_score_mass']:values[arm][k][row]=v[k]
            covers[arm].append(v['window_nodes'])
            for k in solver[arm]:solver[arm][k][row]=work[arm][k]
        if row in WITNESSES:witnesses[row]=(result,work,detail)
    for row in WITNESSES[::-1]:
        result,work,detail=one(row);assert work==witnesses[row][1] and detail==witnesses[row][2]
        for arm,v in result.items():
            for k in v:np.testing.assert_array_equal(v[k],witnesses[row][0][arm][k])
    records={a:old_routes['arms'][a] for a in core.CONTROLS}
    for a,v in values.items():
        v.update(window_node_offsets=np.r_[0,np.cumsum([len(w) for w in covers[a]])].astype(np.int64),window_node_ids=np.concatenate(covers[a]),
            marked_leaf_count=v['marked_leaves'].sum(1),loaded_leaf_count=v['loaded_leaves'].sum(1))
        assert (v['loaded_references']<=stored['bulk12_replay']['loaded_references']).all() and v['request_count'].max()<=8
        if a.startswith('fixed_cap'):assert (v['request_count']<=next(p['cap'] for p in core.POLICIES if p['arm']==a)).all()
        records[a]=save_arrays(c['folder']/'routing'/a,v)
    np.testing.assert_array_equal(anchor_owners,inputs.array(old_routes['index']['anchor_owners']))
    for k,v in stats.items():np.testing.assert_array_equal(v,inputs.array(old_routes['index'][k]))
    index=dict(old_routes['index']);index.update(save_arrays(c['folder']/'routing',dict(selection_wall_seconds=wall,selection_cpu_seconds=worker_cpu)))
    solvers={a:save_arrays(c['folder']/'routing'/a/'solver',v) for a,v in solver.items()}
    assert bind(c['kernel_parent_routes'])==reg['kernel_parent_routes']
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),inputs=reg['inputs'],
        source_index=bind(c['source_index']),parent_routes=bind(c['kernel_parent_routes']),arms=records,index=index,solver=solvers,
        query_count=nq,reference_count=n,source_support_rows=c['support']*1000000,source_weights=weight_binding,
        original_control_routes_reused_by_verified_binding=core.CONTROLS,forest_preparation_and_jit_seconds=prepare_seconds,
        per_query_candidate_payload_never_exceeds_original_bulk12=True,candidate_maximum_requests=8,
        fixed_caps_and_optional_source_mass_stopping_checked=True,reference_and_query_coordinates_unchanged=True,
        context_distributions=old_routes['context_distributions'],evaluation_truth_opened=False,protected_roles_opened=False,
        bitwise_independent_request_witnesses=WITNESSES,selection_cpu_seconds=float(worker_cpu.sum()),selection_wall_seconds=float(wall.sum()),
        selection_wall_quantiles=np.quantile(wall,[0,.5,.95,1]).tolist(),total_cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,
        timing_note='Incremental four-policy request optimization, shared source context and frozen kernel prediction reconstruction are timed together. Five original control routes are reused by binding. Original source lookup, kernel weight preparation, original routing and reference fitting are separate. Forest preparation/JIT is included in total route work and recorded separately; no isolated-policy or end-to-end latency claim.',
        source=bind(__file__),completed_utc=now()))
    print('R56 request-budget routes frozen before truth scoring',c['key'],flush=True)


def worker_init(config,truth_positions,offsets,weights):
    global WORK
    f=injected(previous.worker_init,ARMS=ARMS);f(config,truth_positions,offsets,weights);WORK=f.__globals__['WORK']


def score_rows(rows):return injected(previous.score_rows,ARMS=ARMS,WORK=WORK)(rows)


def score_adapter():
    tree=ast.parse(inspect.getsource(parent.score_adapter));changes={}
    mapping={'window-scores/reconstruction-routing':'window-scores/source-stopping-routing','R53 exact restricted scores':'R56 exact restricted scores'}
    marker="('posterior_tau2_replay','tau2_score')]:"
    class Adapt(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,str):
                if node.value in mapping:
                    changes[node.value]=changes.get(node.value,0)+1;return ast.copy_location(ast.Constant(mapping[node.value]),node)
                if marker in node.value:
                    assert node.value.count(marker)==1;changes['kernel_control_replay']=changes.get('kernel_control_replay',0)+1
                    return ast.copy_location(ast.Constant(node.value.replace(marker,"('posterior_tau2_replay','tau2_score'),('distance_kernel','kernel_score')]:")),node)
            return node
    tree=Adapt().visit(tree);ast.fix_missing_locations(tree)
    assert changes=={'window-scores/reconstruction-routing':1,'R53 exact restricted scores':1,'kernel_control_replay':1}
    env=environment();exec(compile(tree,__file__,'exec'),env);f,inherited=env['score_adapter']()
    return f,dict(inherited=inherited,extension=changes)


def score(support,count):
    validate();f,_=score_adapter();f(support,count)


def readout(support,count):return injected(parent.readout,**environment())(support,count)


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
    validate();diagnostic_routine(support,count)(support,count)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        decision=read(BASE/'transfer-admitted.json');assert decision['transfer_admitted'] and decision['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(v for v in master['cases'] if v['key']==c['key']);assert frozen['inputs']==context(support,count)['bindings']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(__file__),inputs=frozen['inputs'],arms=ARMS,
        primary='optional_mass098',source_support_rows=c['support']*1000000,reference_count=c['count'],
        parent_source_index=frozen['parent_source_index'],parent_coarse_source_index=frozen['parent_coarse_source_index'],
        kernel_parent_routes=frozen['kernel_parent_routes'],reference_metric_bindings=previous.reference_metrics(c),registered_utc=master['registered_utc']))
    prefix='r56-'+c['key'];common=[MASTER,QUAL,INTENT,c['registration']]
    job(prefix+'-route',[PYTHON,'-m',MODULE+'.source_stopping_routing','route',support,count],seconds=1200,threads=4,memory=8,disk=.3,
        outputs=[c['routes']],dependencies=[*common,c['source_index'],c['kernel_parent_routes'],parent.weight_inputs.path(support)],priority=38)
    job(prefix+'-score',[PYTHON,'-m',MODULE+'.source_stopping_routing','score',support,count],seconds=600,threads=4,memory=6 if c['count']==1000000 else 12,disk=.3,
        outputs=[c['scores']],dependencies=[c['routes'],c['global_score'],c['control_score'],c['mixed050_score'],c['fine075_score'],c['tau2_score'],c['kernel_score']],priority=36)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.source_stopping_routing','readout',support,count],seconds=300,threads=2,memory=6,disk=.01,
        outputs=[c['gate']],dependencies=[c['scores']],priority=35)
    job(prefix+'-diagnostics',[PYTHON,'-m',MODULE+'.source_stopping_routing','diagnostics',support,count],seconds=300,threads=2,memory=6,disk=.04,
        outputs=[c['diagnostics']],dependencies=[c['scores'],c['routes']],priority=39)
    if (c['support'],c['count'])==CASES[0]:
        job('r56-close-initial',[PYTHON,'-m',MODULE+'.source_stopping_routing','close_initial'],seconds=120,threads=1,memory=2,disk=.01,
            outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)
        job('r56-stage-transfers',[PYTHON,'-m',MODULE+'.source_stopping_routing','advance'],seconds=120,threads=1,memory=2,disk=.02,
            outputs=[BASE/'transfer-staged.json'],dependencies=[BASE/'transfer-admitted.json'],priority=34)


def close_initial():return injected(parent.close_initial,**environment())()


def advance():return injected(parent.advance,**environment())()


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),core=bind(core.__file__),qualification=bind(QUAL),intent=bind(INTENT),
        parent=bind(parent.MASTER),gates=GATES,arms=ARMS,cases=q['cases'],bound_sources=q['bound_sources'],uncertainty=UNCERTAINTY,
        protected_roles_opened=False,registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
