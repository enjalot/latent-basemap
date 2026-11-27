"""Independent counting/routing oracles and persisted R33 admission checks."""
from .common import *
from . import boundary_diffusion_routing as experiment
from . import boundary_diffusion_routing_core as core
from . import bulk_window_routing as previous
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from experiments.benchmark_20261019.truth import array_sha256
import multiprocessing as mp
import numpy as np
import tempfile


def rejected(function):
    try:function()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('invalid fixture accepted')


def run():
    previous.validate();intent=read(experiment.INTENT)
    assert intent['gates']==experiment.GATES and intent['policies']==core.POLICIES
    rng=np.random.default_rng(33025);n=64;owners=np.repeat(np.arange(8),8)
    neighbors=np.stack([rng.choice(np.delete(np.arange(n),i),15,replace=False) for i in range(n)])
    expected=np.zeros((8,8),np.int64)
    for i,row in enumerate(neighbors):
        for j in row:expected[owners[i],owners[j]]+=1
    for chunk in [1,7,64,100]:
        counts,pop=core.coarse_counts(neighbors,owners,8,chunk)
        np.testing.assert_array_equal(counts,expected);np.testing.assert_array_equal(pop,np.full(8,8))
    with_self=np.c_[neighbors[:,:5],np.arange(n),neighbors[:,5:]]
    np.testing.assert_array_equal(core.coarse_counts(with_self,owners,8,9)[0],expected)
    duplicate=neighbors.copy();duplicate[2,4]=duplicate[2,3]
    negative=neighbors.copy();negative[2,4]=-1
    out_of_bounds=neighbors.copy();out_of_bounds[2,4]=n
    self_missing=neighbors.copy();self_missing[2,4]=2
    for bad in [duplicate,negative,out_of_bounds,self_missing,neighbors[:,:14],neighbors.astype(float)]:
        rejected(lambda bad=bad:core.coarse_counts(bad,owners,8))
    rejected(lambda:core.coarse_counts(neighbors,owners.astype(float),8))
    transition,isolated=core.boundary_operator(expected)
    assert not isolated.any();np.testing.assert_array_equal(np.diag(transition),0)
    np.testing.assert_allclose(transition.sum(1),1,rtol=0,atol=3e-16)
    np.testing.assert_array_equal(core.boundary_operator(np.diag(np.arange(1,9)))[0],np.eye(8))
    directed=np.array([[3,2,0,0],[0,8,3,0],[0,0,1,2],[0,0,0,5]],np.int64)
    t,iso=core.boundary_operator(directed)
    np.testing.assert_array_equal(t,[[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,0,1]])
    np.testing.assert_array_equal(np.array([1.,0,0,0])@t@t,[0,0,1,0]);assert iso.tolist()==[False,False,False,True]
    rejected(lambda:core.boundary_operator(np.array([[1,-1],[-1,1]])))
    rejected(lambda:core.boundary_operator(np.ones((2,3),np.int64)))
    contexts={};cases=[];zero_replays=0
    for support,count in experiment.CASES:
        x=experiment.context(support,count);contexts[(support,count)]=x;c=experiment.case(support,count)
        parent=read(c['parent_routes']);mask=experiment.inputs.array(parent['arms']['bulk12']['marked_leaves'])
        train=np.bincount(experiment.inputs.array(x['bindings']['training_owner']),minlength=512)
        identity=np.eye(512)
        for row in range(4096):
            chosen,scores=core.select(x['anchor_owners'][row],int(x['owner'][count+row]),x['populations'],train,identity,core.POLICIES[0])
            np.testing.assert_array_equal(np.sort(chosen),np.flatnonzero(mask[row]));zero_replays+=1
        cases.append(dict(key=c['key'],source_support_rows=support*1000000,reference_count=count,
            inputs=x['bindings'],parent_routes=bind(c['parent_routes']),parent_reference_metrics=previous.reference_metrics(c)))
    stored={};jobs={};calls=[];master=dict(cases=cases,registered_utc=now())
    def fake_bind(path):
        key=str(path)
        if key==str(experiment.MASTER):value=master
        elif key in stored:value=stored[key]
        elif Path(path).exists():return bind(path)
        else:return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
        return dict(path=key,sha256=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest())
    def fake_read(path):
        key=str(path)
        if key==str(experiment.MASTER):return master
        if key==str(experiment.BASE/'transfer-admitted.json'):return dict(transfer_admitted=True,registration=fake_bind(experiment.MASTER))
        return stored[key] if key in stored else read(path)
    def publish(path,value):
        key=str(path);value=json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
        if key in stored:assert stored[key]==value
        else:stored[key]=value
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));row=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])),priority=kwargs['priority'])
        if identifier in jobs:assert jobs[identifier]==row
        else:jobs[identifier]=row
        calls.append(identifier)
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,
        job=capture,context=lambda s,n:contexts[(int(s),int(n))])
    for support,count in experiment.CASES:stage(support,count)
    assert len(calls)==21 and len(jobs)==19
    outputs=[p for v in jobs.values() for p in v['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);prefix='r33-'+c['key']
        route=jobs[prefix+'-route'];score=jobs[prefix+'-score']
        assert str(c['routes']) in score['dependencies'] and str(c['control_score']) in score['dependencies']
        assert not any('score' in d or 'truth' in d for d in route['dependencies'])
        assert str(experiment.operator_path(support)) in route['dependencies']
        assert all(not jobs[prefix+'-'+key]['spec']['gpu'] for key in ['route','score','readout','diagnostics'])
        assert stored[str(c['registration'])]['inputs']==contexts[(support,count)]['bindings']
    def false_read(path):
        if str(path)==str(experiment.BASE/'transfer-admitted.json'):return dict(transfer_admitted=False)
        return fake_read(path)
    writes_before=len(stored);jobs_before=len(calls)
    rejected(lambda:injected(stage,read=false_read)(4,1000000))
    assert len(stored)==writes_before and len(calls)==jobs_before
    pair=dict(mean=[0.]*5+[.003],ci95=[[-.002]*5+[.000001],[.002]*5+[.01]])
    assert all(experiment.gate_checks(pair,1.05,1.1).values())
    for bad,m,p in [(dict(pair,mean=[0.]*5+[.002999]),1,1),
        (dict(pair,ci95=[[-.002]*5+[0.],[.002]*5+[.01]]),1,1),(pair,1.050001,1),(pair,1,1.100001)]:
        assert not all(experiment.gate_checks(bad,m,p).values())
    _,changes=experiment.score_adapter()
    assert changes=={'baseline_identity':1,'owner_only':1,'tile_score':1,'window-scores/bulk-window-routing':1,
        'original_owner_only_all_arrays_replayed':2,'R31 exact restricted scores':1},changes
    n=512;nq=3;references=rng.uniform(0,1,(n,2));queries=rng.uniform(.01,.12,(nq,2));references[3:7]=references[2]
    ri=rng.permutation(n).astype(np.int64)+100;qi=np.array([9999,ri[80],9998],np.int64)
    ro=np.repeat(np.arange(8),64);tree=previous.core.tree_state(previous.qualification.fixture(8),np.bincount(ro))
    anchors=np.array([[0]*5+[1]*4+[2]*3+[3]*2+[4],[0]*6+[2]*5+[4]*4,[0]*8+[7]*7])
    with tempfile.TemporaryDirectory(prefix='r33-qualification-',dir=ROOT/'data') as tmp:
        folder=Path(tmp);saved=experiment.save_arrays(folder,dict(references=references,queries=queries,ids=np.r_[ri,qi],
            order=np.arange(n),starts=np.arange(0,n+1,64)))
        masks={a:np.zeros((nq,8),bool) for a in core.ARMS}
        for row in range(nq):
            result=core.route(tree,anchors[row],0,np.arange(1,9),transition,n/8)
            expected_count=len(previous.core.mark(anchors[row],0,np.bincount(ro),12)[0])
            for a,v in result.items():
                assert len(v['loaded_leaves'])==expected_count and 0 in v['loaded_leaves']
                masks[a][row,v['loaded_leaves']]=True
        bound=experiment.save_arrays(folder/'masks',masks)
        config=dict(reference_count=n,inputs=dict(query_coordinates=saved['queries'],reference_coordinates=saved['references'],ids=saved['ids']),
            index=dict(reference_owner_order=saved['order'],reference_owner_offsets=saved['starts']),
            arms={a:dict(loaded_leaves=b) for a,b in bound.items()})
        positions=np.tile(np.r_[np.arange(14),256,257],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq)
        offsets=np.arange(0,len(positions)+1,16,dtype=np.int64)
        experiment.worker_init(config,positions,offsets,weights)
        forward=experiment.score_rows(np.arange(nq));reverse=experiment.score_rows(np.arange(nq)[::-1])[::-1]
        with mp.get_context('spawn').Pool(2,initializer=experiment.worker_init,initargs=(config,positions,offsets,weights)) as pool:
            parallel=list(pool.map(experiment.score_rows,[[r] for r in range(nq)]))
        checked=0
        for (row,result,cache),(rrow,replay,rcache) in zip(forward,reverse):
            assert row==rrow and cache==rcache<=len(core.ARMS)
            single=experiment.score_rows([row])[0][1];par=parallel[row][0][1];a,b=offsets[row:row+2]
            truth=dict(offsets=np.array([0,b-a]),ids=ri[positions[a:b]],weights=weights[a:b],
                query_ids_sha256=array_sha256(qi[row:row+1]),reference_ids_set_sha256=array_sha256(np.sort(ri)))
            for arm,value in result.items():
                expected=experiment.metrics.score_exact(queries[row:row+1],references,qi[row:row+1],ri,truth,
                    eligible_ref_mask=masks[arm][row,ro],budgets=experiment.metrics.PRIMARY_BUDGETS,scaled_fractions=experiment.metrics.SCALED_FRACTIONS)
                for key,actual in value.items():
                    for other in [replay[arm][key],single[arm][key],par[arm][key]]:np.testing.assert_array_equal(actual,other)
                    target=expected[key] if key in ['rank_strictly_closer','rank_tie_count'] else expected[key][0]
                    np.testing.assert_array_equal(actual,target)
                checked+=1
    immutable(experiment.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(experiment.__file__),
        intent=bind(experiment.INTENT),bound_sources=[bind(p) for p in experiment.numerical_sources()],cases=cases,
        naive_directed_count_oracles=True,chunk_invariance_and_nonself_order_verified=True,
        isolated_owner_absorption_and_directed_twohop_mass_verified=True,invalid_graph_fixtures_rejected=7,
        actual_zero_alpha_route_replays=zero_replays,all_four_current_support_reference_identities_verified=True,
        submitted_job_calls=len(calls),unique_jobs=len(jobs),duplicate_operator_jobs_identical=True,
        persisted_json_registration_and_false_transfer_gate_checked=True,scoring_adapter_changes=changes,
        exact_masked_worker_oracles=checked,serial_reversed_single_and_spawned_workers_identical=True,
        fractional_truth_ties_and_stable_self_exclusion_verified=True,
        unchanged_positions_and_density_bound=True,all_arms_in_all_conditional_cells=True,
        no_real_queue_written=True,no_new_operator_routes_or_evaluation_truth_opened=True,completed_utc=now()))
    print('R33 qualified: naive graph oracle,16384 zero-alpha controls,15 exact masked cases,19 unique virtual jobs.',flush=True)


if __name__=='__main__':run()
