"""Synthetic route, exact-score and gate publication checks for R55."""
from .common import *
from . import request_budget_routing as experiment
from . import request_budget_core as core
from . import reconstruction_routing_checks as fixture_source
from . import qualify_anchor_pseudocount_routing as prior
from .queue_phase_v11 import injected
from unittest.mock import patch
import ast
import inspect
import numpy as np
import tempfile


def route_pipeline():
    rng=np.random.default_rng(55027);reference,coarse,fine=fixture_source.fixture();n=len(reference);nq=3;nf=len(fine['populations'])
    trainowner=np.arange(32,dtype=np.int32)%4
    anchors=np.array([rng.choice(32,15,replace=False) for _ in range(nq)],np.int32)
    refanchors=np.array([rng.choice(32,15,replace=False) for _ in range(n)],np.int32)
    fine.update(core.parent.inverted_counts(refanchors,fine['reference_cell'],32,nf))
    query_owner=np.arange(nq,dtype=np.int32);states=[];stats={k:np.empty(nq) for k in experiment.parent.core.CONTEXT_FIELDS}
    outcomes={a:[] for a in core.CONTROLS};predictions=[]
    for row in range(nq):
        delta=rng.normal(size=(15,9));state=experiment.parent.core.source_weights(delta@delta.T);states.append(state)
        p,h,detail=core.source_context(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
        for k in stats:stats[k][row]=detail[k]
        hist=core.anchor_histograms(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
        distributions,_=experiment.parent.core.distributions(fine,hist,fine['anchor_degrees'][anchors[row]],trainowner[anchors[row]],p,h,int(query_owner[row]),weight_state=state)
        scores=distributions['distance_kernel'];predictions.append(scores)
        mandatory=np.flatnonzero(fine['cell_owner']==query_owner[row]);optional=np.flatnonzero(fine['cell_owner']==((row+1)%4))
        for j,arm in enumerate(core.CONTROLS):
            keep=len(optional) if j==0 else max(1,len(optional)-j*2)
            selected=np.sort(np.r_[mandatory,optional[:keep]]).astype(np.int32);cover=core.bulk.exact_cover(fine['tree'],selected)
            outcomes[arm].append(core.outcome(fine,selected,cover,scores,trainowner[anchors[row]],int(query_owner[row]),n/512))
    with tempfile.TemporaryDirectory(prefix='r55-route-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);registration=folder/'registration.json';immutable(registration,dict(synthetic=True));weights=folder/'weights.json';immutable(weights,dict(synthetic=True))
        source=folder/'source.json';immutable(source,dict(synthetic=True))
        b=experiment.save_arrays(folder/'inputs',dict(anchors=anchors,training_owner=trainowner,owner=np.r_[fine['cell_owner'][fine['reference_cell']],query_owner]))
        parent_records={}
        for arm,rows in outcomes.items():
            arrays={k:np.array([r[k] for r in rows]) for k in [*experiment.SCALAR_FIELDS,*experiment.EXTRA_FIELDS,'target_met','overfetch_fallback','selected_score_mass']}
            for k in ['loaded_leaves','marked_leaves']:
                arrays[k]=np.zeros((nq,nf),bool)
                for row,v in enumerate(rows):arrays[k][row,v[k]]=True
            arrays.update(window_node_offsets=np.r_[0,np.cumsum([len(v['window_nodes']) for v in rows])].astype(np.int64),window_node_ids=np.concatenate([v['window_nodes'] for v in rows]),
                marked_leaf_count=arrays['marked_leaves'].sum(1),loaded_leaf_count=arrays['loaded_leaves'].sum(1))
            parent_records[arm]=experiment.save_arrays(folder/'parents'/arm,arrays)
        index=experiment.save_arrays(folder/'index',dict(**stats,anchor_owners=trainowner[anchors],reference_owner_order=np.argsort(fine['reference_cell'],kind='stable'),
            reference_owner_offsets=np.r_[0,np.cumsum(fine['populations'])],selection_wall_seconds=np.zeros(nq),selection_cpu_seconds=np.zeros(nq)))
        parent_routes=folder/'parent.json';immutable(parent_routes,dict(inputs=b,evaluation_truth_opened=False,source_weights=bind(weights),arms=parent_records,index=index,context_distributions=dict(synthetic=True)))
        c=dict(key='synthetic',count=n,support=2,folder=folder/'out',routes=folder/'out/routes.json',registration=registration,kernel_parent_routes=parent_routes,source_index=source)
        reg=dict(inputs=b,kernel_parent_routes=bind(parent_routes))
        producer=injected(experiment.route,MASTER=registration,QUERY_COUNT=nq,WITNESSES=[0,1,2],validated_case=lambda s,n:(c,reg),load_index=lambda c,r:({},fine))
        with patch.object(experiment.parent.weight_inputs,'load',lambda s,r,m:(lambda row:states[row],bind(weights))):producer(2,n)
        result=read(c['routes']);assert result['evaluation_truth_opened'] is False and result['query_count']==nq
        assert result['original_control_routes_reused_by_verified_binding']==core.CONTROLS
        for arm in core.CONTROLS:assert result['arms'][arm]==parent_records[arm]
        prepared=core.prepare(fine);checked=0
        for row in range(nq):
            controls={a:outcomes[a][row] for a in core.CONTROLS};expected,detail=core.allocate_all(fine,prepared,predictions[row],int(query_owner[row]),controls)
            for arm,(selected,cover) in expected.items():
                arrays={k:experiment.inputs.array(v) for k,v in result['arms'][arm].items()}
                np.testing.assert_array_equal(np.flatnonzero(arrays['loaded_leaves'][row]),selected)
                first,last=arrays['window_node_offsets'][row:row+2];np.testing.assert_array_equal(arrays['window_node_ids'][first:last],cover)
                for k,v in detail[arm].items():assert experiment.inputs.array(result['solver'][arm][k])[row]==v
                checked+=1
        for k in stats:assert result['index'][k]==index[k]
        assert result['bitwise_independent_request_witnesses']==[0,1,2]
    return dict(full_synthetic_route_publication=True,three_candidate_saved_replay_rows=checked,all_five_control_bindings_preserved=True,
        context_arrays_replayed_before_reuse=True,individual_query_reverse_witnesses=3)


def score_pipeline():
    body=ast.parse(inspect.getsource(prior.run)).body[0].body
    start=next(i for i,v in enumerate(body) if ast.dump(v)==ast.dump(ast.parse('n=512').body[0]))
    stop=next(i for i,v in enumerate(body) if i>start and isinstance(v,ast.Expr) and isinstance(v.value,ast.Call) and isinstance(v.value.func,ast.Name) and v.value.func.id=='immutable')
    stub=ast.parse('def check(f,rng):\n    pass\n');stub.body[0].body=body[start:stop];changes={}
    class Adapt(ast.NodeTransformer):
        def visit_Subscript(self,node):
            key=ast.unparse(node)
            if key in ['core.ARMS[:3]','core.ARMS[1:3]']:
                changes[key]=changes.get(key,0)+1;node.slice.upper=ast.Constant(5)
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='c':
                assert isinstance(node.value,ast.Call) and node.value.func.id=='dict'
                for name,arm in [('tau2_score','posterior_tau2_replay'),('kernel_score','distance_kernel')]:
                    node.value.keywords.append(ast.keyword(arg=name,value=ast.parse(f"controls['{arm}']",mode='eval').body))
                changes['extra_control_paths']=changes.get('extra_control_paths',0)+2
            return self.generic_visit(node)
    stub=Adapt().visit(stub);assert changes=={'core.ARMS[:3]':1,'core.ARMS[1:3]':1,'extra_control_paths':2}
    stub.body[0].body.append(ast.Return(value=ast.Name(id='checked',ctx=ast.Load())));ast.fix_missing_locations(stub)
    env=dict(prior.__dict__,experiment=experiment,core=core,__file__=__file__);exec(compile(stub,__file__,'exec'),env)
    f,adapter_changes=experiment.score_adapter();checked=env['check'](f,np.random.default_rng(55028));assert checked==24
    return dict(exact_masked_serial_reverse_single_spawned_oracles=checked,explicit_self_exclusion_cases=8,
        full_synthetic_score_publication_and_five_control_replays=True,diagnostic_baseline_alias_verified=True,
        inherited_fixture=bind(prior.__file__),fixture_adapter_changes=changes,score_adapter_changes=adapter_changes)


def gate_pipeline():
    for mode in [0,1]:
        with tempfile.TemporaryDirectory(prefix='r55-gate-qualification-',dir=ROOT/'data') as temp:
            folder=Path(temp);master=folder/'master.json';immutable(master,dict(synthetic=True));registration=folder/'case.json';immutable(registration,dict(synthetic=True))
            source=folder/'index.json';immutable(source,dict(synthetic=True))
            c=dict(key='synthetic',scores=folder/'scores.json',routes=folder/'routes.json',registration=registration,source_index=source,gate=folder/'gate.json')
            groups=experiment.save_arrays(folder/'groups',dict(groups=np.arange(3)))['groups']
            immutable(folder/'registrations/public-dev-metadata-v1.json',dict(datasets={'openalex-denseon':dict(groups=groups)}))
            scores={};routes={}
            for arm in core.ARMS:
                recall=np.full((3,6),.5)
                if arm=='posterior_tau2_replay':recall[:,5]+=.004
                if arm in ['distance_kernel','request_cap2_sparse']:recall[:,5]+=.006
                if arm=='request_cap2_dense':recall[:,5]+=.006 if mode else .0049
                if arm=='request_cap8_dense':recall[:,5]+=.0045
                arrays=experiment.save_arrays(folder/arm/'scores',dict(recall=recall,coverage=np.full(3,.8),eligible_reference_count=np.full(3,100)))
                path=folder/arm/'score.json';immutable(path,dict(arrays=arrays));scores[arm]=bind(path)
                routes[arm]=experiment.save_arrays(folder/arm/'routes',dict(request_count=np.full(3,9 if arm=='request_cap2_sparse' else 2),loaded_leaf_count=np.full(3,4)))
            immutable(c['scores'],dict(registration=bind(registration),scores=scores));immutable(c['routes'],dict(arms=routes))
            reg=dict(reference_metric_bindings=dict(synthetic=True))
            with patch.multiple(experiment,ROOT=folder,MASTER=master,BASE=folder,validated_case=lambda s,n:(c,reg),case=lambda s,n:c,validate=lambda:None):
                experiment.readout(2,1000000);result=read(c['gate']);records={v['arm']:v for v in result['records']}
                assert records['distance_kernel']['gate_passed'] and not records['distance_kernel']['can_authorize_transfer']
                assert not records['request_cap2_sparse']['gate_passed'] and not records['request_cap8_dense']['gate_passed']
                assert result['any_source_candidate_passed']==bool(mode) and records['request_cap2_dense']['gate_passed']==bool(mode)
                experiment.close_initial();decision=read(folder/'transfer-admitted.json')
                assert decision['transfer_admitted']==bool(mode) and decision['passing_candidates']==(['request_cap2_dense'] if mode else [])
    return dict(full_readout_and_transfer_decision_cases=2,passing_control_cannot_authorize=True,
        stronger_tau2_mean_guards_and_request_limit_enforced=True)
