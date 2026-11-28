"""Synthetic full publication and prediction-diagnostic checks for R51."""
from .common import *
from . import optional_tree_routing as experiment
from . import optional_tree_routing_core as core
from . import optional_tree_routing_checks as checks
from . import qualify_anchor_pseudocount_routing as prior
from .queue_phase_v11 import injected
from experiments.benchmark_20261019.truth import array_sha256
from unittest.mock import patch
import ast
import inspect
import math
import numpy as np
import tempfile


def score_pipeline():
    body=ast.parse(inspect.getsource(prior.run)).body[0].body
    start=next(i for i,v in enumerate(body) if ast.dump(v)==ast.dump(ast.parse('n=512').body[0]))
    stop=next(i for i,v in enumerate(body) if i>start and isinstance(v,ast.Expr) and isinstance(v.value,ast.Call)
        and isinstance(v.value.func,ast.Name) and v.value.func.id=='immutable')
    stub=ast.parse('def check(f,rng):\n    pass\n');stub.body[0].body=body[start:stop];changes={}
    class Adapt(ast.NodeTransformer):
        def visit_Subscript(self,node):
            text=ast.unparse(node)
            if text in ['core.ARMS[:3]','core.ARMS[1:3]']:
                changes[text]=changes.get(text,0)+1;node.slice.upper=ast.Constant(4)
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='c':
                assert isinstance(node.value,ast.Call) and node.value.func.id=='dict'
                node.value.keywords.append(ast.keyword(arg='tau2_score',value=ast.parse("controls['posterior_tau2_replay']",mode='eval').body))
                changes['tau2_control_path']=changes.get('tau2_control_path',0)+1
            return self.generic_visit(node)
    stub=Adapt().visit(stub)
    assert changes=={'core.ARMS[:3]':1,'core.ARMS[1:3]':1,'tau2_control_path':1}
    stub.body[0].body.append(ast.Return(value=ast.Name(id='checked',ctx=ast.Load())));ast.fix_missing_locations(stub)
    env=dict(prior.__dict__,experiment=experiment,core=core,__file__=__file__);exec(compile(stub,__file__,'exec'),env)
    f,adapter_changes=experiment.score_adapter();checked=env['check'](f,np.random.default_rng(50027))
    assert checked==21
    return dict(exact_masked_serial_reverse_single_spawned_oracles=checked,explicit_self_exclusion_cases=7,
        full_synthetic_score_publisher_and_four_controls=True,diagnostic_baseline_alias_verified=True,
        inherited_fixture=bind(prior.__file__),fixture_adapter_changes=changes,score_adapter_changes=adapter_changes)


def predictive_pipeline():
    rng=np.random.default_rng(50028);n=512;nq=3;_,coarse,fine=checks.fixture()
    fine=dict(fine);nf=len(fine['populations']);fine['reference_cell']=np.arange(n,dtype=np.int32)%nf
    fine['populations']=np.bincount(fine['reference_cell']).astype(np.int64)
    source_anchors=np.array([rng.choice(24,15,replace=False) for _ in range(n)],np.int32)
    fine.update(core.parent.inverted_counts(source_anchors,fine['reference_cell'],32,nf))
    trainowner=np.arange(32,dtype=np.int32)%4;anchors=np.array([np.r_[rng.choice(24,14,replace=False),31] for _ in range(nq)],np.int32)
    ri=np.arange(n,dtype=np.int64)+100;qi=np.arange(nq,dtype=np.int64)+10000
    positions=np.tile(np.r_[np.arange(14),256,257],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq)
    offsets=np.arange(0,len(positions)+1,16,dtype=np.int64);query_owners=np.array([0,1,2])
    with tempfile.TemporaryDirectory(prefix='r50-predictive-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);b=experiment.save_arrays(folder/'inputs',dict(ids=np.r_[ri,qi],anchors=anchors,training_owner=trainowner,
            owner=np.r_[fine['cell_owner'][fine['reference_cell']],query_owners]))
        fit=folder/'fit.json';immutable(fit,dict(synthetic=True));b['parent_fit']=bind(fit)
        registration=folder/'registration.json';immutable(registration,dict(synthetic=True));reg=dict(inputs=b)
        routes=folder/'routes.json';immutable(routes,dict(status='complete',registration=bind(registration),evaluation_truth_opened=False))
        source_index=folder/'index.json';immutable(source_index,dict(synthetic=True))
        truthfile=folder/'truth/truth.json';immutable(truthfile,dict(synthetic=True));global_score=folder/'global.json'
        immutable(global_score,dict(identity=dict(fit=bind(fit),truth=bind(truthfile))))
        groups=experiment.save_arrays(folder/'groups',dict(groups=np.array([0,1,1])))['groups']
        immutable(folder/'registrations/public-dev-metadata-v1.json',dict(datasets={'openalex-denseon':dict(groups=groups)}))
        c=dict(key='synthetic',count=n,registration=registration,routes=routes,source_index=source_index,global_score=global_score,
            folder=folder/'out',predictive=folder/'out/predictive-diagnostics.json')
        meta=dict(query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
        arrays=dict(offsets=offsets,ids=ri[positions],weights=weights)
        f=injected(experiment.predictive_diagnostics,ROOT=folder,MASTER=registration,QUERY_COUNT=nq,WITNESSES=[0,1,2],
            validated_case=lambda s,n:(c,reg),load_index=lambda c,r:(None,fine))
        with patch.object(experiment.old,'_load_truth_panel',lambda p:(meta,arrays)):f(2,n)
        result=read(c['predictive']);assert result['query_count']==3 and result['no_selection_or_gate_change']
        assert result['independent_replay_rows']==[0,1,2]
        for row in range(nq):
            p,h,_=core.source_context(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
            hist=core.anchor_histograms(fine,anchors[row],trainowner,fine['cell_owner'],fine['populations'])
            predictions,_=core.distributions(fine,hist,fine['anchor_degrees'][anchors[row]],trainowner[anchors[row]],p,h)
            a,z=offsets[row:row+2];cells=fine['reference_cell'][positions[a:z]]
            for arm,prediction in predictions.items():
                got=experiment.inputs.array(result['arrays'][arm])[row]
                expected=math.fsum(float(w/15)*math.fsum((float(v)-(j==int(c)))**2 for j,v in enumerate(prediction)) for c,w in zip(cells,weights[a:z]))
                np.testing.assert_allclose(got[0],expected,rtol=0,atol=2e-15)
        for record in result['records']:
            value=experiment.inputs.array(result['arrays'][record['arm']])
            for control in ['priced_fine075_replay','posterior_tau2_replay']:
                expected=(value-experiment.inputs.array(result['arrays'][control])).mean(0)
                np.testing.assert_allclose(record['paired'][control]['mean'],expected,rtol=0,atol=2e-15)
    return dict(full_synthetic_prediction_publication=True,independent_literal_Brier_published_rows=15,
        reconstructed_single_and_reverse_rows=3,paired_prediction_difference_replays=10,
        full_probability_matrix_not_persisted=True)


def stronger_gate_pipeline():
    for mode in [0,1]:
        with tempfile.TemporaryDirectory(prefix='r51-gate-fixture-',dir=ROOT/'data') as temp:
            folder=Path(temp);master=folder/'master.json';immutable(master,dict(synthetic=True))
            registration=folder/'case.json';immutable(registration,dict(synthetic=True))
            source=folder/'index.json';immutable(source,dict(synthetic=True))
            c=dict(key='synthetic',scores=folder/'scores.json',routes=folder/'routes.json',
                registration=registration,source_index=source,gate=folder/'gate.json')
            groups=experiment.save_arrays(folder/'groups',dict(groups=np.arange(3)))['groups']
            immutable(folder/'registrations/public-dev-metadata-v1.json',dict(datasets={'openalex-denseon':dict(groups=groups)}))
            scores={};routes={}
            for arm in core.ARMS:
                recall=np.full((3,6),.5)
                if arm=='posterior_tau2_replay':recall[:,5]+=.004
                if arm=='optional_mean_alpha2':recall[:,5]+=.0045
                if arm=='optional_mean_alpha05':recall[:,5]+=.006 if mode else .0049
                if arm=='optional_threshold_alpha2':recall[:,5]+=.006
                arrays=experiment.save_arrays(folder/arm/'scores',dict(recall=recall,coverage=np.full(3,.8),eligible_reference_count=np.full(3,100)))
                score=folder/arm/'score.json';immutable(score,dict(arrays=arrays));scores[arm]=bind(score)
                routes[arm]=experiment.save_arrays(folder/arm/'routes',dict(request_count=np.full(3,9 if arm=='optional_threshold_alpha2' else 2),loaded_leaf_count=np.full(3,4)))
            immutable(c['scores'],dict(registration=bind(registration),scores=scores));immutable(c['routes'],dict(arms=routes))
            reg=dict(reference_metric_bindings=dict(synthetic=True))
            with patch.multiple(experiment,ROOT=folder,MASTER=master,BASE=folder,
                    validated_case=lambda s,n:(c,reg),case=lambda s,n:c,validate=lambda:None):
                experiment.readout(2,1000000)
                result=read(c['gate']);records={v['arm']:v for v in result['records']}
                assert records['optional_mean_alpha2']['gate_checks']['FFR1_mean']
                assert not records['optional_mean_alpha2']['gate_checks']['tau2_FFR1_mean']
                assert not records['optional_mean_alpha2']['gate_passed']
                assert not records['optional_threshold_alpha2']['gate_passed']
                assert result['any_source_candidate_passed']==bool(mode)
                assert records['optional_mean_alpha05']['gate_passed']==bool(mode)
                experiment.close_initial();decision=read(folder/'transfer-admitted.json')
                assert decision['transfer_admitted']==bool(mode)
                assert decision['passing_candidates']==(['optional_mean_alpha05'] if mode else [])
    return dict(full_readout_and_transfer_decision_cases=2,original_only_pass_cannot_authorize=True,
        stronger_tau2_guards_update_aggregate_decision=True,request_violation_still_rejected=True)
