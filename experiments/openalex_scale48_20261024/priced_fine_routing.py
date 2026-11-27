"""R43: deeper fixed cells selected by resource-priced hierarchy pruning."""
from .common import *
from . import bulk_window_routing as previous
from . import bulk_window_inputs as inputs
from . import bulk_window_diagnostics as previous_diagnostics
from . import boundary_diffusion_routing as boundary
from . import anchor_quadrant_routing as quadrantparent
from . import budgeted_tile_routing as budgetparent
from . import mixed_resolution_routing as mixedparent
from . import subtile_anchor_inputs as anchor_inputs
from . import priced_fine_routing_core as core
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

INTENT=ROOT/'registrations/round43-priced-fine-routing-intent-v1.json'
MASTER=ROOT/'registrations/round43-priced-fine-routing-v1.json'
QUAL=ROOT/'reports/priced-fine-routing-qualification-v1.json'
BASE=ROOT/'reports/priced-fine-routing'
ARMS=core.ARMS
SOURCE_ARMS=['priced_fine050','priced_fine075']
CASES=inputs.CASES
SCALAR_FIELDS=previous.SCALAR_FIELDS
EXTRA_FIELDS=['complete_original_owner_count','touched_original_owner_count']
GATES=dict(minimum_mean_FFR1_gain_over_mixed050=.003,minimum_FFR1_paired_lower_over_mixed050=0.,
    minimum_other_five_lower_over_bulk_and_mixed050=-.002,maximum_per_query_loading_ratio_to_bulk12=1.,
    maximum_mean_request_ratio_to_bulk12=2.,maximum_per_query_requests=8)
save_arrays=previous.save_arrays
scorer=previous.scorer
inverse_core=previous.inverse_core
metrics=previous.metrics
context=anchor_inputs.context


def case(support,count):
    c=inputs.case(support,count);folder=BASE/c['key'];parent=mixedparent.case(support,count)
    return dict(c,registration=ROOT/'registrations/priced-fine-routing'/(c['key']+'.json'),
        folder=folder,source_index=folder/'source-index.json',coarse_source_index=parent['source_index'],
        parent_registration=quadrantparent.case(support,count)['registration'],routes=folder/'routes.json',
        scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        parent_routes=parent['routes'],parent_scores=parent['scores'],
        control_score=ROOT/'window-scores/bulk-window-routing'/c['key']/'bulk12/summary.json',
        quadrant050_score=ROOT/'window-scores/anchor-quadrant-routing'/c['key']/'anchor_quadrant050/summary.json',
        mixed050_score=ROOT/'window-scores/mixed-resolution-routing'/c['key']/'mixed050_u256/summary.json')


def numerical_sources():
    modules=[core,core.parent,mixedparent,anchor_inputs,budgetparent,quadrantparent,previous,inputs,previous_diagnostics,boundary,scorer,inverse_core,metrics]
    extra=['budgeted_tile_routing_core','bulk_window_core','hierarchy_coverage_core','global_structure_core','public_source','queue_phase_v11']
    return [Path(m.__file__) for m in modules]+[Path(__file__).with_name(n+'.py') for n in extra]


def validate():
    mixedparent.validate();audit=read(anchor_inputs.AUDIT)
    assert audit['status']=='passed' and audit['source']==bind(anchor_inputs.__file__)
    q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['source']==bind(q['source']['path'])
    assert q['intent']==bind(INTENT) and q['input_provenance_audit']==bind(anchor_inputs.AUDIT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    r=read(INTENT);assert r['gates']==GATES and r['policies']==core.POLICIES and r['source_candidates']==SOURCE_ARMS
    if MASTER.exists():
        m=read(MASTER);assert m['source']==bind(__file__) and m['qualification']==bind(QUAL)


def validated_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['source']==bind(__file__)
    return c,r


def coarse_index(c,reg):
    receipt=read(c['coarse_source_index'])
    assert bind(c['coarse_source_index'])==reg['parent_source_index']
    assert receipt['registration']==bind(c['parent_registration']) and receipt['inputs']==reg['inputs']
    data={k:inputs.array(v) for k,v in receipt['arrays'].items()}
    return receipt,dict(data,nodes=receipt['nodes'],tree=core.bulk.tree_state(receipt['nodes'],data['populations']))


def source_index(support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    c,reg=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    x=context(support,count);assert x['bindings']==reg['inputs'];n=c['count']
    receipt,coarse=coarse_index(c,reg)
    fine=core.refine(coarse,x['references'])
    csr=core.inverted_counts(x['reference_anchors'][:n],fine['reference_cell'],c['support']*1000000,len(fine['populations']))
    arrays={k:v for k,v in fine.items() if k not in ['nodes','tree']}
    arrays.update(csr,reference_owner_order=np.argsort(fine['reference_cell'],kind='stable'),
        reference_owner_offsets=np.r_[0,np.cumsum(fine['populations'])])
    saved=save_arrays(c['folder']/'source-index',arrays)
    immutable(c['source_index'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        inputs=reg['inputs'],parent_source_index=bind(c['coarse_source_index']),nodes=fine['nodes'],arrays=saved,source=bind(__file__),
        reference_count=n,source_support_rows=c['support']*1000000,original_owners=len(x['populations']),
        nonempty_fine_cells=len(fine['populations']),nonempty_parent_quadrants=len(coarse['populations']),
        nonzero_anchor_cell_pairs=len(csr['anchor_cells']),reference_anchor_incidences=int(csr['anchor_counts'].sum()),
        source_anchors_with_no_references=int((csr['anchor_degrees']==0).sum()),
        total_array_bytes=sum(Path(b['path']).stat().st_size for b in saved.values()),
        all_reference_owner_and_parent_quadrant_assignments_preserved=True,reference_coordinates_unchanged=True,
        evaluation_truth_opened=False,query_rows_used_to_build_index=0,protected_roles_opened=False,
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R43 source index',c['key'],len(fine['populations']),'fine cells',flush=True)


def load_index(c,reg):
    receipt=read(c['source_index'])
    assert receipt['registration']==bind(c['registration']) and receipt['inputs']==reg['inputs']
    assert receipt['parent_source_index']==bind(c['coarse_source_index'])
    data={k:inputs.array(v) for k,v in receipt['arrays'].items()}
    return receipt,dict(data,nodes=receipt['nodes'],tree=core.bulk.tree_state(receipt['nodes'],data['populations']))


def control_at(stored,row):
    result={}
    for a,old in stored.items():
        first,last=old['window_node_offsets'][row:row+2]
        result[a]=dict(loaded_leaves=np.flatnonzero(old['loaded_leaves'][row]),
            marked_leaves=np.flatnonzero(old['marked_leaves'][row]),window_nodes=old['window_node_ids'][first:last],
            **{k:old[k][row] for k in [*SCALAR_FIELDS,*EXTRA_FIELDS,'target_met','overfetch_fallback','selected_score_mass']})
    return result


def route(support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    c,reg=validated_case(support,count);start=time.monotonic();cpu=time.process_time()
    receipt,fine=load_index(c,reg);n=c['count'];nq=4096;nf=len(fine['populations'])
    _,coarse=coarse_index(c,reg)
    prep_start=time.monotonic();prepared=core.prepare(fine);prepared_coarse=core.prepare(coarse)
    core.forest_grid(**prepared,scores=np.zeros(nf),mandatory=0,payload_prices=np.array([0.]),request_prices=np.array([0.]))
    prepare_seconds=time.monotonic()-prep_start
    parent=read(c['parent_routes']);assert bind(c['parent_routes'])==reg['parent_routes']
    assert all(parent['inputs'][k]==v for k,v in reg['inputs'].items() if k in parent['inputs'])
    mapping={'bulk12_replay':'bulk12_replay','anchor_quadrant050_replay':'anchor_quadrant050_replay','mixed050_replay':'mixed050_u256'}
    stored={a:{k:inputs.array(b) for k,b in parent['arms'][old].items()} for a,old in mapping.items()}
    anchors=inputs.array(reg['inputs']['anchors']);trainowner=inputs.array(reg['inputs']['training_owner'])
    owners=inputs.array(reg['inputs']['owner']);anchor_owners=trainowner[anchors]
    values={a:dict(loaded_leaves=np.zeros((nq,nf),bool),marked_leaves=np.zeros((nq,nf),bool),
        target_met=np.zeros(nq,bool),overfetch_fallback=np.zeros(nq,bool),selected_score_mass=np.empty(nq),
        **{k:np.empty(nq,np.float64 if k=='cost_proxy' else np.int64) for k in [*SCALAR_FIELDS,*EXTRA_FIELDS]}) for a in ARMS}
    covers={a:[] for a in ARMS};wall=np.empty(nq);worker_cpu=np.empty(nq);witnesses={}
    stats={k:np.empty(nq) for k in core.CONTEXT_FIELDS}
    solver={a:{k:np.empty(nq) for k in core.SOLVER_FIELDS} for a in ARMS[3:]}
    for row in range(nq):
        t=time.monotonic();cp=time.process_time()
        p,h,detail=core.source_context(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
        coarse_p,coarse_h,_=core.source_context(coarse,anchors[row],trainowner,coarse['cell_owner'],coarse['populations'])
        for small,large in [(coarse_p,p),(coarse_h,h)]:
            np.testing.assert_allclose(np.bincount(fine['cell_parent'],weights=large),small,rtol=0,atol=2e-14)
        controls=control_at(stored,row)
        result,work=core.route(fine,coarse,prepared,prepared_coarse,anchor_owners[row],int(owners[n+row]),controls,p,h,coarse_p,coarse_h,n/512)
        wall[row]=time.monotonic()-t;worker_cpu[row]=time.process_time()-cp
        for k in stats:stats[k][row]=detail[k]
        for a,w in work.items():
            for k in w:solver[a][k][row]=w[k]
        for a,v in result.items():
            for k in ['loaded_leaves','marked_leaves']:values[a][k][row,v[k]]=True
            for k in [*SCALAR_FIELDS,*EXTRA_FIELDS,'target_met','overfetch_fallback','selected_score_mass']:values[a][k][row]=v[k]
            covers[a].append(v['window_nodes'])
        if row in [0,2048,4095]:witnesses[row]=(result,work,p,h,detail)
    for row in [4095,2048,0]:
        p,h,detail=core.source_context(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
        coarse_p,coarse_h,_=core.source_context(coarse,anchors[row],trainowner,coarse['cell_owner'],coarse['populations'])
        for small,large in [(coarse_p,p),(coarse_h,h)]:
            np.testing.assert_allclose(np.bincount(fine['cell_parent'],weights=large),small,rtol=0,atol=2e-14)
        result,work=core.route(fine,coarse,prepared,prepared_coarse,anchor_owners[row],int(owners[n+row]),control_at(stored,row),p,h,coarse_p,coarse_h,n/512)
        for a in ARMS:
            for k in result[a]:np.testing.assert_array_equal(result[a][k],witnesses[row][0][a][k])
        assert work==witnesses[row][1] and detail==witnesses[row][4]
        np.testing.assert_array_equal(p,witnesses[row][2]);np.testing.assert_array_equal(h,witnesses[row][3])
    records={};replayed={}
    for a,v in values.items():
        v.update(window_node_offsets=np.r_[0,np.cumsum([len(w) for w in covers[a]])].astype(np.int64),
            window_node_ids=np.concatenate(covers[a]),marked_leaf_count=v['marked_leaves'].sum(1),loaded_leaf_count=v['loaded_leaves'].sum(1))
        if a in stored:
            old=stored[a];replayed[a]=[]
            for k in [*SCALAR_FIELDS,*EXTRA_FIELDS,'target_met','overfetch_fallback','selected_score_mass','window_node_offsets','window_node_ids']:
                np.testing.assert_array_equal(v[k],old[k]);replayed[a].append(k)
            for k in ['loaded_leaves','marked_leaves']:
                np.testing.assert_array_equal(v[k],old[k][:,fine['cell_parent']])
                replayed[a].append(k+'_expanded_to_fine_cells')
        else:
            assert (v['loaded_references']<=values['bulk12_replay']['loaded_references']).all()
        assert v['request_count'].max()<=8
        records[a]=save_arrays(c['folder']/'routing'/a,v)
    index={k:receipt['arrays'][k] for k in ['reference_owner_order','reference_owner_offsets']}
    index.update(save_arrays(c['folder']/'routing',dict(anchor_owners=anchor_owners,
        selection_wall_seconds=wall,selection_cpu_seconds=worker_cpu,**stats)))
    solver_records={a:save_arrays(c['folder']/'routing'/a/'solver',v) for a,v in solver.items()}
    for k in ['reference_coordinates','query_coordinates','owner','ids','training_owner','anchors','reference_anchors']:
        assert bind(reg['inputs'][k]['path'])==reg['inputs'][k]
    immutable(c['routes'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        inputs=reg['inputs'],source_index=bind(c['source_index']),parent_routes=bind(c['parent_routes']),
        arms=records,index=index,solver=solver_records,query_count=nq,reference_count=n,
        source_support_rows=c['support']*1000000,original_control_eligible_sets_and_scalar_replays=replayed,
        forest_preparation_and_jit_seconds=prepare_seconds,
        granularity='Fixed fine cells nested inside original quadrants. Covered anchors require complete original-owner coverage.',
        per_query_candidate_payload_never_exceeds_original_bulk12=True,candidate_maximum_requests=8,
        context_distributions={k:dict(mean=float(v.mean()),quantiles=np.quantile(v,[0,.5,.95,1]).tolist()) for k,v in stats.items()},
        reference_and_query_coordinates_unchanged=True,source=bind(__file__),evaluation_truth_opened=False,
        protected_roles_opened=False,bitwise_independent_request_witnesses=[0,2048,4095],
        selection_cpu_seconds=float(worker_cpu.sum()),selection_wall_seconds=float(wall.sum()),
        selection_wall_quantiles=np.quantile(wall,[0,.5,.95,1]).tolist(),
        total_cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,
        timing_note='All six policies, shared coarse/fine context and price-grid selection timed together. Fixed forest preparation and JIT load/compilation are included in total route work and recorded separately. Prior controls, inherited source lookup, fitting and index construction are separate. No isolated-policy or end-to-end latency claim.',completed_utc=now()))
    print('R43 all routes frozen before new truth scores',c['key'],flush=True)

def worker_init(config,truth_positions,offsets,weights):
    global WORK
    f=injected(previous.worker_init,ARMS=ARMS);f(config,truth_positions,offsets,weights)
    WORK=f.__globals__['WORK']


def score_rows(rows):
    return injected(previous.score_rows,ARMS=ARMS,WORK=WORK)(rows)


def score_adapter():
    """Original exact arithmetic plus unchanged bulk and two local controls."""
    tree=ast.parse(inspect.getsource(previous.score));changes={}
    mapping={'query_selected_complete_tile_union':'query_selected_fixed_fine_cell_union','owner_only':'bulk12_replay','tile_score':'control_score',
        'window-scores/bulk-window-routing':'window-scores/priced-fine-routing',
        'original_owner_only_all_arrays_replayed':'original_bulk12_all_arrays_replayed',
        'R31 exact restricted scores':'R43 exact restricted scores'}
    expected=ast.dump(ast.parse("assert baseline['global_score']==bind(c['global_score'])").body[0])
    replay_end=ast.dump(ast.parse('assert all(k in replayed for k in keys)').body[0])
    extra=ast.parse("""
assert baseline['truth']==tp
local_replayed={}
for arm,field in [('anchor_quadrant050_replay','quadrant050_score'),('mixed050_replay','mixed050_score')]:
    control=read(c[field])
    assert control['identity']['fit']==reg['inputs']['parent_fit'] and control['truth']==tp
    local_replayed[arm]=[]
    for key,value in values[arm].items():
        if key not in control['arrays']:continue
        expected=inputs.array(control['arrays'][key]);np.testing.assert_array_equal(value,expected)
        local_replayed[arm].append(key)
    assert all(k in local_replayed[arm] for k in keys)
""").body
    class Adapter(ast.NodeTransformer):
        def visit_keyword(self,node):
            if node.arg=='original_owner_only_all_arrays_replayed':
                changes[node.arg]=changes.get(node.arg,0)+1;node.arg='original_bulk12_all_arrays_replayed'
                return [self.generic_visit(node),ast.keyword(arg='original_quadrant_and_mixed_controls_replayed',value=ast.Name(id='local_replayed',ctx=ast.Load()))]
            return self.generic_visit(node)
        def visit_Assert(self,node):
            if ast.dump(node)==expected:
                changes['baseline_identity']=changes.get('baseline_identity',0)+1
                return ast.parse("assert baseline['identity']['fit']==reg['inputs']['parent_fit']").body[0]
            if ast.dump(node)==replay_end:
                changes['quadrant_and_mixed_control_replays']=changes.get('quadrant_and_mixed_control_replays',0)+1
                return [node,*extra]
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


def gate_checks(strong,bulk,max_ratio,request_ratio,max_requests):
    return dict(FFR1_mean=bool(strong['mean'][5]>=GATES['minimum_mean_FFR1_gain_over_mixed050']),
        FFR1_lower=bool(strong['ci95'][0][5]>GATES['minimum_FFR1_paired_lower_over_mixed050']),
        **{f'{name}_budget_{j}_lower':bool(v['ci95'][0][j]>=GATES['minimum_other_five_lower_over_bulk_and_mixed050'])
            for name,v in [('mixed050',strong),('bulk12',bulk)] for j in range(5)},
        every_query_payload=bool(max_ratio<=GATES['maximum_per_query_loading_ratio_to_bulk12']),
        mean_requests=bool(request_ratio<=GATES['maximum_mean_request_ratio_to_bulk12']),
        maximum_requests=bool(max_requests<=GATES['maximum_per_query_requests']))


def readout(support,count):
    c,reg=validated_case(support,count);index=read(c['scores']);assert index['registration']==bind(c['registration'])
    routing=read(c['routes'])
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    scores={a:read(b['path']) for a,b in index['scores'].items()}
    arrays={a:{k:inputs.array(s['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']} for a,s in scores.items()}
    base=arrays['bulk12_replay'];base_requests=inputs.array(routing['arms']['bulk12_replay']['request_count']);rows=[]
    for arm in ARMS:
        value=arrays[arm];controls=list(ARMS[:3])
        if arm.startswith('priced_fine'):controls.append('priced_quadrant050')
        paired={control:family_summary(value['recall']-arrays[control]['recall'],groups) for control in controls}
        ratio=float(value['eligible_reference_count'].mean()/base['eligible_reference_count'].mean())
        p95=float(np.quantile(value['eligible_reference_count'],.95)/np.quantile(base['eligible_reference_count'],.95))
        individual=value['eligible_reference_count']/base['eligible_reference_count']
        requests=inputs.array(routing['arms'][arm]['request_count']);request_ratio=float(requests.mean()/base_requests.mean())
        leaves=inputs.array(routing['arms'][arm]['loaded_leaf_count'])
        checks=gate_checks(paired['mixed050_replay'],paired['bulk12_replay'],float(individual.max()),request_ratio,int(requests.max()))
        rows.append(dict(arm=arm,score=index['scores'][arm],paired_recall_differences=paired,
            coverage_differences={control:family_summary((value['coverage']-arrays[control]['coverage'])[:,None],groups) for control in controls},
            mean_loading_ratio_to_bulk12=ratio,p95_loading_ratio_to_bulk12=p95,
            maximum_per_query_loading_ratio_to_bulk12=float(individual.max()),
            individual_loading_ratio_quantiles=np.quantile(individual,[0,.5,.95,.99,1]).tolist(),
            fraction_queries_loading_more_than_bulk12=float((individual>1).mean()),
            mean_request_ratio_to_bulk12=request_ratio,mean_requests=float(requests.mean()),maximum_requests=int(requests.max()),
            mean_loaded_fine_cells=float(leaves.mean()),maximum_loaded_fine_cells=int(leaves.max()),
            gate_checks=checks,gate_passed=all(checks.values()),can_authorize_transfer=arm in SOURCE_ARMS))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        scores=bind(c['scores']),routes=bind(c['routes']),source_index=bind(c['source_index']),records=rows,
        any_source_candidate_passed=any(v['gate_passed'] and v['can_authorize_transfer'] for v in rows),
        unchanged_reference_density_shape_tissue_bindings=reg['reference_metric_bindings'],
        uncertainty=read(INTENT)['uncertainty'],source=bind(__file__),completed_utc=now()))
    print('R43 gates',c['key'],{r['arm']:r['gate_passed'] for r in rows},flush=True)

def diagnostic_routine(support,count):
    path=case(support,count)['scores']
    def reader(name):
        value=read(name)
        if Path(name)==path:
            assert set(value['scores'])==set(ARMS) and 'owner_only' not in value['scores']
            return dict(value,scores=dict(value['scores'],owner_only=value['scores']['bulk12_replay']))
        return value
    def publish(path,value):
        immutable(path,dict(value,diagnostic_adapter=bind(Path(__file__)),diagnostic_qualification=bind(QUAL),
            baseline='bulk12_replay',original_numerical_diagnostic=bind(previous_diagnostics.__file__)))
    return injected(previous_diagnostics.run,experiment=sys.modules[__name__],read=reader,immutable=publish)


def diagnostics(support,count):
    validate();f=diagnostic_routine(support,count);assert f.__code__ is previous_diagnostics.run.__code__;f(support,count)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        d=read(BASE/'transfer-admitted.json');assert d['transfer_admitted'] and d['registration']==bind(MASTER)
    master=read(MASTER);frozen=next(r for r in master['cases'] if r['key']==c['key'])
    assert frozen['inputs']==context(support,count)['bindings']
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),source=bind(__file__),
        inputs=frozen['inputs'],arms=ARMS,primary='priced_fine050',source_support_rows=c['support']*1000000,
        reference_count=c['count'],parent_routes=frozen['parent_routes'],parent_source_index=frozen['parent_source_index'],
        reference_metric_bindings=previous.reference_metrics(c),registered_utc=master['registered_utc']))
    prefix='r43-'+c['key']
    job(prefix+'-index',[PYTHON,'-m',MODULE+'.priced_fine_routing','source_index',support,count],
        seconds=600,threads=4,memory=12,disk=.4,outputs=[c['source_index']],
        dependencies=[MASTER,QUAL,c['registration'],c['coarse_source_index']],priority=37)
    job(prefix+'-route',[PYTHON,'-m',MODULE+'.priced_fine_routing','route',support,count],
        seconds=600,threads=4,memory=8,disk=.5,outputs=[c['routes']],
        dependencies=[MASTER,QUAL,c['registration'],c['source_index'],c['parent_routes']],priority=38)
    job(prefix+'-score',[PYTHON,'-m',MODULE+'.priced_fine_routing','score',support,count],
        seconds=600,threads=4,memory=6 if c['count']==1000000 else 12,disk=.3,
        outputs=[c['scores']],dependencies=[c['routes'],c['global_score'],c['control_score'],c['quadrant050_score'],c['mixed050_score']],priority=36)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.priced_fine_routing','readout',support,count],
        seconds=300,threads=2,memory=6,disk=.01,outputs=[c['gate']],dependencies=[c['scores']],priority=35)
    job(prefix+'-diagnostics',[PYTHON,'-m',MODULE+'.priced_fine_routing','diagnostics',support,count],
        seconds=300,threads=2,memory=6,disk=.04,outputs=[c['diagnostics']],dependencies=[c['scores'],c['routes']],priority=39)
    if (c['support'],c['count'])==CASES[0]:
        job('r43-close-initial',[PYTHON,'-m',MODULE+'.priced_fine_routing','close_initial'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=34)

def close_initial():
    validate();c=case(*CASES[0]);g=read(c['gate']);assert g['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(MASTER),gate=bind(c['gate']),
        transfer_admitted=g['any_source_candidate_passed'],passing_candidates=[r['arm'] for r in g['records'] if r['gate_passed'] and r['can_authorize_transfer']],
        policy=read(INTENT)['scale_policy'],completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        input_provenance_audit=bind(anchor_inputs.AUDIT),gates=GATES,arms=ARMS,cases=q['cases'],
        bound_sources=q['bound_sources'],protected_roles_opened=False,registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
