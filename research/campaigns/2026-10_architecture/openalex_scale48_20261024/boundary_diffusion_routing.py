"""R33: source-only boundary operators, frozen routes and matched tile scoring."""
from .common import *
from . import bulk_window_routing as previous
from . import bulk_window_inputs as inputs
from . import bulk_window_diagnostics as previous_diagnostics
from . import boundary_diffusion_routing_core as core
from .queue_phase_v11 import injected
from .global_structure_core import family_summary
from .stage_benchmarks import job
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import ast
import inspect
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round33-boundary-diffusion-routing-intent-v1.json'
MASTER=ROOT/'registrations/round33-boundary-diffusion-routing-v1.json'
QUAL=ROOT/'reports/boundary-diffusion-routing-qualification-v1.json'
BASE=ROOT/'reports/boundary-diffusion-routing'
ARMS=core.ARMS
SOURCE_ARMS=['boundary025','boundary050','boundary025_twohop']
CASES=inputs.CASES
SCALAR_FIELDS=previous.SCALAR_FIELDS
GATES=dict(minimum_mean_FFR1_gain=.003,minimum_FFR1_paired_lower=0.,
    minimum_other_five_budget_lower=-.002,maximum_mean_loading_ratio_to_bulk12=1.05,
    maximum_p95_loading_ratio_to_bulk12=1.1)
save_arrays=previous.save_arrays
scorer=previous.scorer
inverse_core=previous.inverse_core
metrics=previous.metrics


def case(support,count):
    c=inputs.case(support,count);folder=BASE/c['key']
    return dict(c,registration=ROOT/'registrations/boundary-diffusion-routing'/(c['key']+'.json'),
        folder=folder,routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',
        diagnostics=folder/'diagnostics.json',parent_routes=c['routes'],parent_scores=c['scores'],
        control_score=ROOT/'window-scores/bulk-window-routing'/c['key']/'bulk12/summary.json')


def operator_path(support):
    return BASE/'operators'/f'support{int(support)}m.json'


def context(support,count):
    x=inputs.context(support,count);graph=x['training']['training_source_graph']
    for v in graph.values():assert bind(v['path'])==v
    receipt=read(graph['receipt']['path'])
    assert receipt['status']=='complete' and receipt['rows']==int(support)*1000000 and receipt['k']==15
    assert {k:receipt['gather_receipt'][k] for k in ['path','sha256']}==graph['gather_receipt']
    for key in ['indices','distances']:
        artifact=receipt['artifacts'][Path(graph[key]['path']).name]
        assert {k:artifact[k] for k in ['path','sha256']}==graph[key]
    return dict(x,bindings=dict(x['bindings'],training_graph=graph))


def numerical_sources():
    return [Path(m.__file__) for m in [core,previous,inputs,previous_diagnostics,scorer,inverse_core,metrics]]+[
        Path(__file__).with_name(n+'.py') for n in ['bulk_window_core','hierarchy_coverage_core','global_structure_core','public_source','queue_phase_v11']]


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(Path(__file__))
    assert q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    r=read(INTENT);assert r['gates']==GATES and r['policies']==core.POLICIES and r['source_candidates']==SOURCE_ARMS
    if MASTER.exists():
        m=read(MASTER);assert m['source']==bind(Path(__file__)) and m['qualification']==bind(QUAL)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(Path(__file__))
    return c,r


def operator(support):
    validate();support=int(support);start=time.monotonic();cpu=time.process_time()
    master=read(MASTER);cells=[v for v in master['cases'] if v['source_support_rows']==support*1000000]
    assert len(cells)==2
    b=cells[0]['inputs'];assert all(c['inputs']['training_graph']==b['training_graph'] and
        c['inputs']['training_owner']==b['training_owner'] for c in cells)
    neighbors=inputs.array(b['training_graph']['indices']);owners=inputs.array(b['training_owner'])
    counts,populations=core.coarse_counts(neighbors,owners)
    transition,isolated=core.boundary_operator(counts)
    arrays=save_arrays(BASE/'operators'/f'support{support}m',dict(counts=counts,training_populations=populations,
        transition=transition,isolated_owners=isolated))
    immutable(operator_path(support),dict(status='complete',master=bind(MASTER),training_graph=b['training_graph'],
        training_owner=b['training_owner'],arrays=arrays,source_support_rows=support*1000000,
        directed_training_edges=int(counts.sum()),boundary_edges=int(counts.sum()-np.trace(counts)),
        isolated_owner_count=int(isolated.sum()),row_sums_match_training_populations=True,
        source=bind(Path(__file__)),evaluation_truth_opened=False,protected_roles_opened=False,
        elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,completed_utc=now()))
    print('R33 boundary operator',support,'M support',flush=True)


def route(support,count):
    c,reg=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    x=context(support,count);assert x['bindings']==reg['inputs']
    op=read(operator_path(c['support']));assert op['master']==bind(MASTER)
    assert op['training_graph']==reg['inputs']['training_graph'] and op['training_owner']==reg['inputs']['training_owner']
    transition=inputs.array(op['arrays']['transition']);train=inputs.array(op['arrays']['training_populations'])
    parent=read(c['parent_routes']);assert parent['inputs']=={k:v for k,v in reg['inputs'].items() if k!='training_graph'}
    nodes=[dict(v,children=v.get('children',[])) for v in x['partition']['geometry']['nodes']]
    tree=previous.core.tree_state(nodes,x['populations']);n=c['count'];nq=4096
    values={a:dict(loaded_leaves=np.zeros((nq,512),bool),marked_leaves=np.zeros((nq,512),bool),
        target_met=np.zeros(nq,bool),overfetch_fallback=np.zeros(nq,bool),selected_score_mass=np.empty(nq),
        **{k:np.empty(nq,np.float64 if k=='cost_proxy' else np.int64) for k in SCALAR_FIELDS}) for a in ARMS}
    covers={a:[] for a in ARMS};wall=np.empty(nq);worker_cpu=np.empty(nq);witnesses={}
    for row in range(nq):
        t=time.monotonic();cp=time.process_time()
        result=core.route(tree,x['anchor_owners'][row],int(x['owner'][n+row]),train,transition,n/512)
        wall[row]=time.monotonic()-t;worker_cpu[row]=time.process_time()-cp
        for arm,v in result.items():
            out=values[arm]
            for k in ['loaded_leaves','marked_leaves']:out[k][row,v[k]]=True
            for k in [*SCALAR_FIELDS,'target_met','overfetch_fallback','selected_score_mass']:out[k][row]=v[k]
            covers[arm].append(v['window_nodes'])
        if row in [0,2048,4095]:witnesses[row]=result
    for row in [4095,2048,0]:
        again=core.route(tree,x['anchor_owners'][row],int(x['owner'][n+row]),train,transition,n/512)
        for a in ARMS:
            for k in again[a]:np.testing.assert_array_equal(again[a][k],witnesses[row][a][k])
    records={};replayed=[]
    for a,v in values.items():
        v.update(window_node_offsets=np.r_[0,np.cumsum([len(x) for x in covers[a]])].astype(np.int64),
            window_node_ids=np.concatenate(covers[a]),marked_leaf_count=v['marked_leaves'].sum(1),loaded_leaf_count=v['loaded_leaves'].sum(1))
        assert v['loaded_leaves'][np.arange(nq),x['owner'][n:]].all()
        np.testing.assert_array_equal(v['marked_leaf_count'],inputs.array(parent['arms']['bulk12']['marked_leaf_count']))
        if a=='bulk12_replay':
            for k,b in parent['arms']['bulk12'].items():np.testing.assert_array_equal(v[k],inputs.array(b));replayed.append(k)
        records[a]=save_arrays(c['folder']/'routing'/a,v)
    index=save_arrays(c['folder']/'routing',dict(reference_owner_order=np.argsort(x['owner'][:n],kind='stable'),
        reference_owner_offsets=np.r_[0,np.cumsum(x['populations'])],anchor_owners=x['anchor_owners'],
        selection_wall_seconds=wall,selection_cpu_seconds=worker_cpu))
    for k in ['reference_coordinates','query_coordinates','owner','ids']:assert bind(reg['inputs'][k]['path'])==reg['inputs'][k]
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        inputs=reg['inputs'],operator=bind(operator_path(c['support'])),parent_routes=bind(c['parent_routes']),
        arms=records,index=index,query_count=nq,reference_count=n,source_support_rows=c['support']*1000000,
        original_bulk12_route_arrays_replayed=replayed,per_query_marked_count_unchanged=True,
        reference_and_query_coordinates_unchanged=True,source=bind(Path(__file__)),evaluation_truth_opened=False,
        protected_roles_opened=False,bitwise_independent_request_witnesses=[0,2048,4095],
        selection_cpu_seconds=float(worker_cpu.sum()),selection_wall_seconds=float(wall.sum()),
        selection_wall_quantiles=np.quantile(wall,[0,.5,.95,1]).tolist(),
        total_cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,
        timing_note='All five policies timed together; excludes inherited source lookup, fitting and shared operator assembly. Not isolated per-policy or end-to-end latency.',completed_utc=now()))
    print('R33 routes frozen before truth',c['key'],flush=True)


def worker_init(config,truth_positions,offsets,weights):
    global WORK
    f=injected(previous.worker_init,ARMS=ARMS);f(config,truth_positions,offsets,weights)
    WORK=f.__globals__['WORK']


def score_rows(rows):
    return injected(previous.score_rows,ARMS=ARMS,WORK=WORK)(rows)


def score_adapter():
    """Keep R31's exact scorer; change output/control labels and one identity check."""
    tree=ast.parse(inspect.getsource(previous.score));changes={}
    mapping={'owner_only':'bulk12_replay','tile_score':'control_score',
        'window-scores/bulk-window-routing':'window-scores/boundary-diffusion-routing',
        'original_owner_only_all_arrays_replayed':'original_bulk12_all_arrays_replayed',
        'R31 exact restricted scores':'R33 exact restricted scores'}
    expected=ast.dump(ast.parse("assert baseline['global_score']==bind(c['global_score'])").body[0])
    class Adapter(ast.NodeTransformer):
        def visit_keyword(self,node):
            if node.arg=='original_owner_only_all_arrays_replayed':
                changes[node.arg]=changes.get(node.arg,0)+1
                node.arg='original_bulk12_all_arrays_replayed'
            return self.generic_visit(node)
        def visit_Assert(self,node):
            if ast.dump(node)==expected:
                changes['baseline_identity']=changes.get('baseline_identity',0)+1
                return ast.parse("assert baseline['identity']['fit']==reg['inputs']['parent_fit']").body[0]
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if isinstance(node.value,str) and node.value in mapping:
                changes[node.value]=changes.get(node.value,0)+1
                return ast.copy_location(ast.Constant(mapping[node.value]),node)
            return node
    tree=Adapter().visit(tree);ast.fix_missing_locations(tree);env=dict(globals())
    exec(compile(tree,__file__,'exec'),env)
    return env['score'],changes


def score(support,count):
    f,_=score_adapter();return f(support,count)


def gate_checks(paired,mean_ratio,p95_ratio):
    return dict(FFR1_mean=paired['mean'][5]>=GATES['minimum_mean_FFR1_gain'],
        FFR1_lower=paired['ci95'][0][5]>GATES['minimum_FFR1_paired_lower'],
        **{f'budget_{j}_lower':paired['ci95'][0][j]>=GATES['minimum_other_five_budget_lower'] for j in range(5)},
        mean_loading_ratio=mean_ratio<=GATES['maximum_mean_loading_ratio_to_bulk12'],
        p95_loading_ratio=p95_ratio<=GATES['maximum_p95_loading_ratio_to_bulk12'])


def readout(support,count):
    c,reg=validated_case(support,count);index=read(c['scores']);assert index['registration']==bind(c['registration'])
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    scores={a:read(b['path']) for a,b in index['scores'].items()}
    arrays={a:{k:inputs.array(s['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']} for a,s in scores.items()}
    base=arrays['bulk12_replay'];rows=[];contrasts=[]
    for a in ARMS:
        value=arrays[a];paired=family_summary(value['recall']-base['recall'],groups)
        ratio=float(value['eligible_reference_count'].mean()/base['eligible_reference_count'].mean())
        p95=float(np.quantile(value['eligible_reference_count'],.95)/np.quantile(base['eligible_reference_count'],.95))
        checks=gate_checks(paired,ratio,p95)
        rows.append(dict(arm=a,score=index['scores'][a],paired_recall_difference=paired,
            coverage_difference=family_summary((value['coverage']-base['coverage'])[:,None],groups),
            mean_loading_ratio_to_bulk12=ratio,p95_loading_ratio_to_bulk12=p95,
            gate_checks=checks,gate_passed=all(checks.values()),can_authorize_transfer=a in SOURCE_ARMS))
    for a in SOURCE_ARMS:
        control=arrays['popularity025'];contrasts.append(dict(control='popularity025',candidate=a,
            paired_recall_difference=family_summary(arrays[a]['recall']-control['recall'],groups),
            mean_loading_ratio=float(arrays[a]['eligible_reference_count'].mean()/control['eligible_reference_count'].mean())))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        scores=bind(c['scores']),routes=bind(c['routes']),records=rows,contrasts=contrasts,
        any_source_candidate_passed=any(v['gate_passed'] and v['can_authorize_transfer'] for v in rows),
        unchanged_reference_density_shape_tissue_bindings=reg['reference_metric_bindings'],
        uncertainty=read(INTENT)['uncertainty'],source=bind(Path(__file__)),completed_utc=now()))
    print('R33 gates',c['key'],{r['arm']:r['gate_passed'] for r in rows},flush=True)


def diagnostics(support,count):
    return injected(previous_diagnostics.run,experiment=sys.modules[__name__])(support,count)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        d=read(BASE/'transfer-admitted.json');assert d['transfer_admitted'] and d['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(r for r in master['cases'] if r['key']==c['key'])
    assert frozen['inputs']==context(support,count)['bindings']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(Path(__file__)),
        inputs=frozen['inputs'],arms=ARMS,primary='boundary025',source_support_rows=c['support']*1000000,
        reference_count=c['count'],reference_metric_bindings=previous.reference_metrics(c),registered_utc=master['registered_utc']))
    op=operator_path(c['support']);prefix='r33-'+c['key']
    job(f'r33-support{c["support"]}m-operator',[PYTHON,'-m',MODULE+'.boundary_diffusion_routing','operator',c['support']],
        seconds=600,threads=2,memory=6,disk=.01,outputs=[op],dependencies=[MASTER,QUAL],priority=38)
    job(prefix+'-route',[PYTHON,'-m',MODULE+'.boundary_diffusion_routing','route',support,count],
        seconds=600,threads=2,memory=4,disk=.05,outputs=[c['routes']],
        dependencies=[MASTER,QUAL,c['registration'],c['placement'],op,c['parent_routes']],priority=38)
    job(prefix+'-score',[PYTHON,'-m',MODULE+'.boundary_diffusion_routing','score',support,count],
        seconds=600,threads=4,memory=8 if c['count']==1000000 else 12,disk=.05,
        outputs=[c['scores']],dependencies=[c['routes'],c['global_score'],c['control_score']],priority=36)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.boundary_diffusion_routing','readout',support,count],
        seconds=300,threads=2,memory=4,disk=.01,outputs=[c['gate']],dependencies=[c['scores']],priority=35)
    job(prefix+'-diagnostics',[PYTHON,'-m',MODULE+'.boundary_diffusion_routing','diagnostics',support,count],
        seconds=600,threads=2,memory=6,disk=.03,outputs=[c['diagnostics']],dependencies=[c['scores'],c['routes']],priority=39)
    if (c['support'],c['count'])==CASES[0]:
        job('r33-close-initial',[PYTHON,'-m',MODULE+'.boundary_diffusion_routing','close_initial'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)


def close_initial():
    validate();c=case(*CASES[0]);g=read(c['gate']);assert g['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(MASTER),gate=bind(c['gate']),
        transfer_admitted=g['any_source_candidate_passed'],passing_candidates=[r['arm'] for r in g['records'] if r['gate_passed'] and r['can_authorize_transfer']],
        policy=read(INTENT)['transfer'],completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),intent=bind(INTENT),
        gates=GATES,arms=ARMS,cases=q['cases'],bound_sources=q['bound_sources'],protected_roles_opened=False,registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
