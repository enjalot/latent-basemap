"""R53 formulas, known controls, synthetic pipelines and conditional dispatch."""
from .common import *
from . import reconstruction_routing as experiment
from . import reconstruction_routing_core as core
from . import reconstruction_routing_checks as checks
from . import reconstruction_routing_pipeline_checks as pipelines
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from unittest.mock import patch
import numpy as np


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);experiment.old.validate();intent=read(experiment.INTENT)
    assert intent['gates']==experiment.GATES and intent['policies']==core.POLICIES and intent['source_candidates']==experiment.SOURCE_ARMS
    assert read(experiment.PREDICTIVE)['arms']==core.PREDICTION_ARMS
    independent=checks.run();contexts={};cases=[]
    for support,count in experiment.CASES:
        x=experiment.context(support,count);contexts[(support,count)]=x;c=experiment.case(support,count)
        cases.append(dict(key=c['key'],source_support_rows=support*1000000,reference_count=count,inputs=x['bindings'],
            parent_routes=bind(c['parent_routes']),parent_source_index=bind(c['source_index']),parent_coarse_source_index=bind(c['coarse_source_index']),
            tau2_parent_routes=bind(c['tau2_parent_routes']),parent_reference_metrics=experiment.previous.reference_metrics(c)))
    provenance=[]
    source=experiment.weight_inputs.Source('openalex-denseon')
    try:
        for support in [2,4]:
            b=contexts[(support,1000000)]['bindings']
            provenance.append(experiment.weight_inputs.source_binding_check(source,b,support))
    finally:source.close()
    experiment.route_adapter(experiment.environment(_query_weight_state=lambda row:None))
    x=contexts[experiment.CASES[0]];c=experiment.case(*experiment.CASES[0]);prior=read(c['parent_routes']);tau=read(c['tau2_parent_routes'])
    reg=dict(parent_source_index=bind(c['source_index']),parent_coarse_source_index=bind(c['coarse_source_index']),inputs=x['bindings'])
    _,fine=experiment.load_index(c,reg);_,coarse=experiment.coarse_index(c,reg)
    prepared=core.prepare(fine);prepared_coarse=core.prepare(coarse)
    mapping={'bulk12_replay':'bulk12_replay','mixed050_replay':'mixed050_replay','priced_fine075_replay':'priced_fine075'}
    stored={a:{k:experiment.inputs.array(b) for k,b in prior['arms'][old].items()} for a,old in mapping.items()}
    tau_arrays={k:experiment.inputs.array(b) for k,b in tau['arms']['posterior_tau2'].items()}
    def old_only(fine,hist,degrees,anchor_owners,p,h,query_owner=None,weight_state=None):
        value,weights=core.old.old.shrink(hist,degrees,anchor_owners,fine['cell_owner'],fine['populations'],2.)
        detail={k:0. for k in core.DIAGNOSTIC_FIELDS}
        return dict(posterior_tau2_replay=value),dict(posterior_tau2_replay=detail)
    control_route=injected(core.route,ARMS=core.ARMS[:4],distributions=old_only)
    uniform_state=(np.full((3,15),1/15),np.zeros((3,len(core.DIAGNOSTIC_FIELDS))))
    rows=np.linspace(0,4095,32,dtype=int);scalar_checks=0
    query_anchors=experiment.inputs.array(x['bindings']['anchors'])
    for row in rows:
        anchors=query_anchors[row];training_owner=x['training_owner']
        p,h,_=core.source_context(fine,anchors,training_owner,fine['cell_owner'],fine['populations'])
        cp,ch,_=core.source_context(coarse,anchors,training_owner,coarse['cell_owner'],coarse['populations'])
        hist=core.anchor_histograms(fine,anchors,training_owner,fine['cell_owner'],fine['populations'])
        controls=experiment.control_at(stored,row);result,work=control_route(fine,coarse,prepared,prepared_coarse,
            training_owner[anchors],int(x['owner'][1000000+row]),controls,p,h,cp,ch,hist,fine['anchor_degrees'][anchors],1000000/512,weight_state=uniform_state)
        expected=experiment.control_at(dict(posterior_tau2_replay=tau_arrays),row)['posterior_tau2_replay']
        for arm,v in result.items():
            target=expected if arm=='posterior_tau2_replay' else controls[arm]
            for key,value in v.items():np.testing.assert_array_equal(value,target[key]);scalar_checks+=1
    # Gate boundaries remain exactly R46's qualified policy.
    pair=dict(mean=[0.]*5+[.003],ci95=[[-.002]*5+[.000001],[.002]*5+[.01]])
    assert all(experiment.gate_checks(pair,pair,1.,2.,8).values())
    for bad,ratio,requests,maximum in [(dict(pair,mean=[0.]*5+[.002999]),1,2,8),
        (dict(pair,ci95=[[-.002]*5+[0.],[.002]*5+[.01]]),1,2,8),(pair,1.000001,2,8),(pair,1,2.000001,8),(pair,1,2,9)]:
        assert not all(experiment.gate_checks(bad,pair,ratio,requests,maximum).values())
    for j in range(5):
        lows=[-.002]*5+[.000001];lows[j]=-.0020001;bad=dict(pair,ci95=[lows,pair['ci95'][1]])
        assert not all(experiment.gate_checks(bad,pair,1,2,8).values())
        assert not all(experiment.gate_checks(pair,bad,1,2,8).values())
    stronger=dict(mean=[0.]*5+[.001],ci95=[[-.002]*5+[.000001],[.002]*5+[.01]])
    assert all(experiment.stronger_checks(stronger).values())
    assert not all(experiment.stronger_checks(dict(stronger,mean=[0.]*5+[.000999])).values())
    assert not all(experiment.stronger_checks(dict(stronger,ci95=[[-.002]*5+[0.],stronger['ci95'][1]])).values())
    for j in range(5):
        lower=stronger['ci95'][0].copy();lower[j]=-.0020001
        assert not all(experiment.stronger_checks(dict(stronger,ci95=[lower,stronger['ci95'][1]])).values())
    stored={};jobs={};master=dict(cases=cases,registered_utc=now());real_read=experiment.read
    def fake_bind(path):
        key=str(path)
        if key==str(experiment.MASTER):value=master
        elif key in stored:value=stored[key]
        elif Path(path).exists():return bind(path)
        else:return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
        return dict(path=key,sha256=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest())
    def reader(path):
        key=str(path)
        if key==str(experiment.MASTER):return master
        if key==str(experiment.BASE/'transfer-admitted.json'):return dict(transfer_admitted=True,registration=fake_bind(experiment.MASTER))
        return stored[key] if key in stored else real_read(path)
    def publish(path,value):
        key=str(path);assert key not in stored;stored[key]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kw['seconds'],threads=kw['threads'],
            memory_gib=kw['memory'],disk_gib=kw['disk'],expected_outputs=list(map(str,kw['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs
        jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kw['dependencies'])))
    with patch.multiple(experiment,validate=lambda:None,read=reader,bind=fake_bind,immutable=publish,job=capture,
            context=lambda s,n:contexts[(int(s),int(n))]):
        for support,count in experiment.CASES:experiment.stage(support,count)
        assert len(jobs)==24
        outputs=[p for j in jobs.values() for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
        for support,count in experiment.CASES:
            c=experiment.case(support,count);prefix='r53-'+c['key'];route=jobs[prefix+'-route'];score=jobs[prefix+'-score']
            assert str(c['tau2_parent_routes']) in route['dependencies'] and str(c['tau2_score']) in score['dependencies']
            assert not any('score' in d or 'truth' in d for d in route['dependencies'])
            assert stored[str(c['registration'])]['primary']=='convex_lle_ridge010'
            assert stored[str(c['registration'])]['inputs']==contexts[(support,count)]['bindings']
        for item in jobs.values():
            for p in item['dependencies']:
                assert Path(p).exists() or p in outputs or p in stored or p in [str(experiment.MASTER),str(experiment.QUAL)],p
        before=(len(stored),len(jobs))
        def closed(path):
            if Path(path)==experiment.BASE/'transfer-admitted.json':return dict(transfer_admitted=False,registration=fake_bind(experiment.MASTER))
            return reader(path)
        with patch.object(experiment,'read',closed):
            checks.rejected(lambda:experiment.stage(4,1000000));assert (len(stored),len(jobs))==before
            experiment.advance();assert len(jobs)==before[1] and len(stored)==before[0]+1
            assert stored[str(experiment.BASE/'transfer-staged.json')]['cases']==[]
    scoring=pipelines.score_pipeline();predictive=pipelines.predictive_pipeline();stronger_publication=pipelines.stronger_gate_pipeline()
    source_pipeline=pipelines.source_weight_pipeline()
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),core=bind(core.__file__),
        intent=bind(experiment.INTENT),predictive_definition=bind(experiment.PREDICTIVE),parent_qualification=bind(experiment.old.QUAL),input_provenance_audit=bind(experiment.old.anchor_inputs.AUDIT),
        bound_sources=[bind(p) for p in experiment.numerical_sources()]+[bind(checks.__file__),bind(pipelines.__file__)],cases=cases,
        source_role_provenance=provenance,source_weight_pipeline=source_pipeline,explicit_route_weight_injections=2,predictive_policy_list_matches_intent=True,
        independent_core_checks=independent,existing_control_rows=rows.tolist(),existing_four_control_scalar_checks=scalar_checks,
        original_tau2_exact_all_route_fields_replayed=True,
        all_four_current_support_reference_identities_verified=True,
        all15_original_gate_boundaries_unchanged=True,additional_tau2_gate_boundary_checks=8,
        stronger_gate_publication=stronger_publication,virtual_jobs=len(jobs),rejected_transfer_has_no_jobs_or_case_writes=True,
        routing_has_no_truth_or_score_dependencies=True,scoring_pipeline=scoring,predictive_pipeline=predictive,
        no_real_jobs_written=True,no_new_actual_candidate_distributions_or_routes_or_evaluation_outcomes_opened=True,completed_utc=now()))
    print('R53 qualified: convex source weights, four known controls, full exact-scoring/prediction pipelines and24virtual jobs.',flush=True)


if __name__=='__main__':run()
