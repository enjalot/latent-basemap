"""Independent arithmetic, full publishers, known controls and bounded dispatch."""
from .common import *
from . import source_stopping_routing as experiment
from . import source_stopping_core as core
from . import source_stopping_checks as checks
from . import source_stopping_pipeline_checks as pipelines
from .scheduler_phase_v3 import validate as validate_job
from unittest.mock import patch
import numpy as np
import time


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();experiment.previous_round.validate();experiment.parent.validate();intent=read(experiment.INTENT)
    assert intent['policies']==core.POLICIES and intent['controls']==core.CONTROLS and intent['gates']==experiment.GATES
    previous_intent=read(experiment.previous_round.INTENT)
    np.testing.assert_array_equal(previous_intent['price_grids']['half_powers'],core.old.COEFFICIENTS)
    independent=checks.run();routing=pipelines.route_pipeline();scoring=pipelines.score_pipeline();gates=pipelines.gate_pipeline()
    contexts={};cases=[]
    for support,count in experiment.CASES:
        x=experiment.context(support,count);contexts[(support,count)]=x;c=experiment.case(support,count)
        cases.append(dict(key=c['key'],source_support_rows=support*1000000,reference_count=count,inputs=x['bindings'],
            kernel_parent_routes=bind(c['kernel_parent_routes']),parent_source_index=bind(c['source_index']),parent_coarse_source_index=bind(c['coarse_source_index'])))
    c=experiment.parent.case(*experiment.CASES[0]);c,reg=experiment.parent.validated_case(*experiment.CASES[0]);r=read(c['routes'])
    _,fine=experiment.load_index(c,reg);owners=experiment.inputs.array(reg['inputs']['owner']);rows=np.linspace(0,4095,32,dtype=int);control_checks=0
    for arm in core.CONTROLS:
        arrays={k:experiment.inputs.array(v) for k,v in r['arms'][arm].items()}
        for row in rows:
            a,z=arrays['window_node_offsets'][row:row+2];cover=arrays['window_node_ids'][a:z]
            loaded=core.bulk.covered_leaves(fine['tree'],cover);np.testing.assert_array_equal(loaded,np.flatnonzero(arrays['loaded_leaves'][row]))
            assert len(cover)==arrays['request_count'][row] and int(fine['populations'][loaded].sum())==arrays['loaded_references'][row]
            assert np.isin(np.flatnonzero(fine['cell_owner']==owners[c['count']+row]),loaded).all();control_checks+=4
    # A synthetic512-owner kernel timing check bounds the scale of the new DP without opening real new routes.
    _,_,small=pipelines.fixture_source.fixture();prepared=core.prepare(small);groups=len(prepared['length']);copies=512//groups;nf=len(small['populations'])
    big={k:np.tile(v,(copies,1)) if v.ndim==2 else np.tile(v,copies) for k,v in prepared.items()}
    for block in range(copies):
        ids=big['cell_ids'][block*groups:(block+1)*groups];ids[ids>=0]+=block*nf
    rng=np.random.default_rng(56029);scores=np.zeros(nf*copies);active=rng.choice(len(scores),400,replace=False);scores[active]=rng.random(len(active));scores/=scores.sum()
    clock=time.monotonic();masks,loads,objectives,_=core.forest_request_grid(**big,scores=scores,mandatory=0,payload_prices=core.old.COEFFICIENTS/4096)
    synthetic_seconds=time.monotonic()-clock;assert masks.shape==(30,8,512) and loads.shape==objectives.shape==(30,8)
    assert synthetic_seconds*4096<900,('Synthetic kernel alone exceeds practical route bound',synthetic_seconds)
    master=dict(cases=cases,registered_utc=now());stored={};jobs={};real_read=experiment.read
    def fake_bind(path):
        key=str(path)
        if Path(path)==experiment.MASTER:value=master
        elif key in stored:value=stored[key]
        elif Path(path).exists():return bind(path)
        else:return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
        return dict(path=key,sha256=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest())
    def reader(path):
        if Path(path)==experiment.MASTER:return master
        if Path(path)==experiment.BASE/'transfer-admitted.json':return dict(transfer_admitted=True,registration=fake_bind(experiment.MASTER))
        return stored[str(path)] if str(path) in stored else real_read(path)
    def publish(path,value):
        key=str(path);assert key not in stored;stored[key]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kw['seconds'],threads=kw['threads'],memory_gib=kw['memory'],disk_gib=kw['disk'],expected_outputs=list(map(str,kw['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs;jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kw['dependencies'])))
    with patch.multiple(experiment,validate=lambda:None,read=reader,bind=fake_bind,immutable=publish,job=capture,context=lambda s,n:contexts[(int(s),int(n))]):
        for support,count in experiment.CASES:experiment.stage(support,count)
        assert len(jobs)==18;outputs=[p for v in jobs.values() for p in v['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
        for support,count in experiment.CASES:
            c=experiment.case(support,count);prefix='r56-'+c['key'];route=jobs[prefix+'-route'];score=jobs[prefix+'-score']
            assert str(c['kernel_parent_routes']) in route['dependencies'] and str(c['kernel_score']) in score['dependencies']
            assert not any('score' in p or 'truth' in p for p in route['dependencies'])
            assert stored[str(c['registration'])]['primary']=='optional_mass098'
        for item in jobs.values():
            for p in item['dependencies']:assert Path(p).exists() or p in outputs or p in stored or p in [str(experiment.MASTER),str(experiment.QUAL)],p
        before=(len(stored),len(jobs))
        def closed(path):
            if Path(path)==experiment.BASE/'transfer-admitted.json':return dict(transfer_admitted=False,registration=fake_bind(experiment.MASTER))
            return reader(path)
        with patch.object(experiment,'read',closed):
            checks.tiny.rejects(lambda:experiment.stage(4,1000000));assert (len(stored),len(jobs))==before
            experiment.advance();assert len(jobs)==before[1] and len(stored)==before[0]+1
            assert stored[str(experiment.BASE/'transfer-staged.json')]['cases']==[]
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),core=bind(core.__file__),intent=bind(experiment.INTENT),
        parent_qualification=bind(experiment.parent.QUAL),shared_pool_qualification=bind(experiment.previous_round.QUAL),bound_sources=[bind(p) for p in experiment.numerical_sources()]+[bind(checks.__file__),bind(pipelines.__file__),bind(checks.tiny.__file__)],cases=cases,
        independent_core=independent,full_route_pipeline=routing,full_exact_scoring_pipeline=scoring,full_gate_pipeline=gates,
        existing_control_rows=rows.tolist(),five_existing_controls_source_identity_checks=control_checks,all_four_case_bindings_verified=True,
        synthetic512_owner_30_price_kernel_seconds=synthetic_seconds,synthetic_kernel_cost_scope='One warmed numerical DP call only; excludes source context, mask conversion, routing publication, scoring and original source lookup.',
        virtual_bounded_jobs=len(jobs),rejected_transfer_writes_no_jobs_or_cases=True,no_truth_dependencies_in_routing=True,
        no_new_actual_candidate_routes_or_retrieval_outcomes_opened=True,no_actual_jobs_written=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R56 qualified: explicit request states, five exact controls, full route/score/gate pipelines and18virtual jobs.',flush=True)


if __name__=='__main__':run()
