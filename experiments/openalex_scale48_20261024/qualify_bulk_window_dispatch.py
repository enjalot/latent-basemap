"""Real input identities, write-free dispatch and synthetic worker-oracle checks."""
from .common import *
from . import bulk_window_routing as experiment
from . import bulk_window_inputs as inputs
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import types
import tempfile


def run():
    q=read(experiment.qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(experiment.core.__file__)
    assert read(experiment.INTENT)['initial_transfer_gate']==experiment.GATES
    contexts={};cases=[]
    for support,count in experiment.CASES:
        x=inputs.context(support,count);c=x['case'];contexts[(support,count)]=x
        cases.append(dict(key=c['key'],source_support_rows=support*1000000,reference_count=count,
            inputs=x['bindings'],parent_reference_metrics=experiment.reference_metrics(c)))
    stored={};jobs=[];master=dict(cases=cases)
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
        # Exercise the persisted JSON representation, including nested lists.
        key=str(path);value=json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
        assert key not in stored;stored[key]=value
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    adapted=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,
        job=capture,inputs=types.SimpleNamespace(context=lambda s,n:contexts[(int(s),int(n))]))
    for support,count in experiment.CASES:adapted(support,count)
    assert len(jobs)==17 and len({r['spec']['id'] for r in jobs})==17
    outputs=[v for row in jobs for v in row['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);prefix='r31-'+c['key'];rows=[r for r in jobs if r['spec']['id'].startswith(prefix+'-')]
        assert len(rows)==4
        route=next(r for r in rows if r['spec']['id']==prefix+'-route')
        score=next(r for r in rows if r['spec']['id']==prefix+'-score')
        assert str(c['routes']) in score['dependencies'] and str(c['tile_score']) in score['dependencies']
        assert not any('score' in d or 'truth' in d for d in route['dependencies'])
        assert all(not r['spec']['gpu'] for r in rows)
        assert stored[str(c['registration'])]['inputs']==contexts[(support,count)]['bindings']
    pair=dict(mean=[0.]*5+[.01],ci95=[[-.002]*5+[.00001],[.002]*5+[.02]])
    assert all(experiment.gate_checks(pair,4.,8*(1000000/512),1000000).values())
    changed=dict(pair,mean=[0.]*5+[.009999]);assert not all(experiment.gate_checks(changed,4.,1.,1000000).values())
    changed=dict(pair,ci95=[[-.002]*5+[0.],[.002]*5+[.02]]);assert not all(experiment.gate_checks(changed,4.,1.,1000000).values())
    assert not all(experiment.gate_checks(pair,4.00001,1.,1000000).values())
    assert not all(experiment.gate_checks(pair,4.,8*(1000000/512)+1,1000000).values())
    rng=np.random.default_rng(31025);n=512;nq=3
    references=rng.uniform(0,1,(n,2));queries=rng.uniform(.01,.12,(nq,2));references[3:7]=references[2]
    ri=rng.permutation(n).astype(np.int64)+100;qi=np.array([9999,ri[80],9998],np.int64)
    ro=np.repeat(np.arange(8),64);nodes=experiment.qualification.fixture(8)
    tree=experiment.core.tree_state(nodes,np.bincount(ro));lo=np.c_[np.arange(8)/8,np.zeros(8)];hi=lo+[.125,1.]
    anchors=np.array([[0]*5+[1]*4+[2]*3+[3]*2+[4], [0]*6+[2]*5+[4]*4, [0]*8+[7]*7])
    with tempfile.TemporaryDirectory(prefix='r31-worker-qualification-',dir=ROOT/'data') as tmp:
        folder=Path(tmp);saved=experiment.save_arrays(folder,dict(references=references,queries=queries,ids=np.r_[ri,qi],
            order=np.arange(n),starts=np.arange(0,n+1,64)))
        masks={arm:np.zeros((nq,8),bool) for arm in experiment.ARMS}
        for row in range(nq):
            route=experiment.core.route(tree,anchors[row],0,queries[row],lo,hi,n/8)
            for arm,v in route.items():masks[arm][row,v['loaded_leaves']]=True
        bound=experiment.save_arrays(folder/'masks',masks)
        config=dict(reference_count=n,inputs=dict(query_coordinates=saved['queries'],reference_coordinates=saved['references'],ids=saved['ids']),
            index=dict(reference_owner_order=saved['order'],reference_owner_offsets=saved['starts']),
            arms={a:dict(loaded_leaves=b) for a,b in bound.items()})
        positions=np.tile(np.r_[np.arange(14),256,257],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq)
        offsets=np.arange(0,len(positions)+1,16,dtype=np.int64)
        experiment.worker_init(config,positions,offsets,weights)
        forward=experiment.score_rows(np.arange(nq));reverse=experiment.score_rows(np.arange(nq)[::-1])[::-1]
        checked=0
        for (row,result,cache),(rrow,replay,rcache) in zip(forward,reverse):
            assert row==rrow and cache==rcache<=len(experiment.ARMS)
            single=experiment.score_rows([row])[0][1];a,b=offsets[row:row+2]
            truth=dict(offsets=np.array([0,b-a]),ids=ri[positions[a:b]],weights=weights[a:b],
                query_ids_sha256=array_sha256(qi[row:row+1]),reference_ids_set_sha256=array_sha256(np.sort(ri)))
            for arm,value in result.items():
                mask=masks[arm][row,ro]
                expected=experiment.metrics.score_exact(queries[row:row+1],references,qi[row:row+1],ri,truth,
                    eligible_ref_mask=mask,budgets=experiment.metrics.PRIMARY_BUDGETS,scaled_fractions=experiment.metrics.SCALED_FRACTIONS)
                for key,actual in value.items():
                    np.testing.assert_array_equal(actual,replay[arm][key]);np.testing.assert_array_equal(actual,single[arm][key])
                    target=expected[key] if key in ['rank_strictly_closer','rank_tie_count'] else expected[key][0]
                    np.testing.assert_array_equal(actual,target)
                checked+=1
    immutable(experiment.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(experiment.__file__),
        core_qualification=bind(experiment.qualification.QUAL),bound_sources=[bind(p) for p in experiment.numerical_sources()],
        cases=cases,job_count=len(jobs),all_four_actual_support_reference_identities_checked=True,
        global_training_anchor_gather_and_query_identities_replayed=True,current_direct512_geometry_verified=True,
        all_reference_and_query_owners_replayed=True,source_lookup_reused_no_evaluation_truth_for_routes=True,
        synthetic_worker_dense_masked_oracle_cases=checked,single_and_reversed_request_replay=True,
        identical_union_cache_and_stable_self_exclusion=True,persisted_json_dispatch_validated=True,
        route_receipt_required_before_truth_and_baseline_all_array_replay_required=True,
        unchanged_gate_boundary_fixtures=True,all_arms_in_all_conditional_cells=True,
        no_actual_new_routing_outcomes_or_evaluation_truth_opened=True,no_real_queue_written=True,
        completed_utc=now()))
    print('R31 qualified: four actual input cells,17 virtual jobs,18 synthetic masked worker oracles.',flush=True)


if __name__=='__main__':run()
