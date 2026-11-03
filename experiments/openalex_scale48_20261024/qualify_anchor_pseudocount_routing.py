"""R46 literal pseudo-count smoothing, exact scoring and scheduler qualification."""
from .common import *
from . import anchor_pseudocount_routing as experiment
from . import anchor_pseudocount_routing_core as core
from . import bulk_window_routing as previous
from . import boundary_diffusion_routing as boundary
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from experiments.benchmark_20261019.truth import array_sha256
import multiprocessing as mp
import numpy as np
import tempfile
import itertools


def rejected(function):
    try:function()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('invalid fixture accepted')


from .anchor_pseudocount_routing_checks import core_oracles


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    experiment.fineparent.validate();audit=read(experiment.anchor_inputs.AUDIT)
    assert audit['status']=='passed' and audit['source']==bind(experiment.anchor_inputs.__file__)
    intent=read(experiment.INTENT)
    assert intent['gates']==experiment.GATES and intent['policies']==core.POLICIES and intent['source_candidates']==experiment.SOURCE_ARMS
    independent=core_oracles();rng=np.random.default_rng(41026)
    contexts={};cases=[];control_arrays=0
    for support,count in experiment.CASES:
        x=experiment.context(support,count);contexts[(support,count)]=x;c=experiment.case(support,count)
        cases.append(dict(key=c['key'],source_support_rows=support*1000000,reference_count=count,inputs=x['bindings'],
            parent_routes=bind(c['parent_routes']),parent_source_index=bind(c['source_index']),parent_coarse_source_index=bind(c['coarse_source_index']),parent_reference_metrics=previous.reference_metrics(c)))
    x=contexts[experiment.CASES[0]];c=experiment.case(*experiment.CASES[0]);parent=read(c['parent_routes'])
    reg=dict(parent_source_index=bind(c['source_index']),parent_coarse_source_index=bind(c['coarse_source_index']),inputs=x['bindings'])
    _,coarse=experiment.coarse_index(c,reg);_,fine=experiment.load_index(c,reg)
    mapping={'bulk12_replay':'bulk12_replay','mixed050_replay':'mixed050_replay','priced_fine075_replay':'priced_fine075'}
    stored={a:{k:experiment.inputs.array(b) for k,b in parent['arms'][old].items()} for a,old in mapping.items()}
    control_route=injected(core.route,POLICIES=core.POLICIES[:3])
    uniform=np.ones(len(fine['populations']))/len(fine['populations']);small_uniform=np.ones(len(coarse['populations']))/len(coarse['populations'])
    for row in range(4096):
        controls=experiment.control_at(stored,row)
        result,solver=control_route(fine,coarse,None,None,x['anchor_owners'][row],int(x['owner'][1000000+row]),controls,
            uniform,uniform,small_uniform,small_uniform,np.tile(uniform,(15,1)),np.ones(15,np.int64),1000000/512)
        assert solver=={}
        for a,v in result.items():
            old=controls[a]
            for k in v:np.testing.assert_array_equal(v[k],old[k]);control_arrays+=1
            np.testing.assert_array_equal(core.bulk.covered_leaves(fine['tree'],v['window_nodes']),v['loaded_leaves'])
            assert int(fine['populations'][v['loaded_leaves']].sum())==v['loaded_references']
    # Reusing immutable array bindings is safe only after exact key and byte replay.
    for arm,original in mapping.items():
        assert parent['arms'][original]==read(c['parent_routes'])['arms'][original]
        for key,binding in parent['arms'][original].items():
            np.testing.assert_array_equal(stored[arm][key],experiment.inputs.array(binding))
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
        key=str(path);value=json.loads(json.dumps(value,sort_keys=True,allow_nan=False));assert key not in stored;stored[key]=value
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs
        jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])),priority=kwargs['priority']);calls.append(identifier)
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,
        job=capture,context=lambda s,n:contexts[(int(s),int(n))])
    for support,count in experiment.CASES:stage(support,count)
    assert len(jobs)==17 and len(calls)==17
    outputs=[p for v in jobs.values() for p in v['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);prefix='r46-'+c['key'];route=jobs[prefix+'-route'];score=jobs[prefix+'-score']
        assert str(c['source_index']) in route['dependencies']
        assert str(c['routes']) in score['dependencies'] and str(c['control_score']) in score['dependencies'] and str(c['mixed050_score']) in score['dependencies'] and str(c['fine075_score']) in score['dependencies']
        assert not any('score' in d or 'truth' in d for d in route['dependencies'])
        assert stored[str(c['registration'])]['inputs']==contexts[(support,count)]['bindings']
        assert stored[str(c['registration'])]['arms']==core.ARMS
        assert all(jobs[prefix+'-'+key]['spec']['seconds']<=600 for key in ['route','score','readout','diagnostics'])
    def false_read(path):
        if str(path)==str(experiment.BASE/'transfer-admitted.json'):return dict(transfer_admitted=False)
        return fake_read(path)
    writes_before=len(stored);jobs_before=len(calls);rejected(lambda:injected(stage,read=false_read)(4,1000000))
    assert len(stored)==writes_before and len(calls)==jobs_before
    pair=dict(mean=[0.]*5+[.003],ci95=[[-.002]*5+[.000001],[.002]*5+[.01]])
    assert all(experiment.gate_checks(pair,pair,1.,2.,8).values())
    for bad,ratio,requests,maximum in [(dict(pair,mean=[0.]*5+[.002999]),1,2,8),
        (dict(pair,ci95=[[-.002]*5+[0.],[.002]*5+[.01]]),1,2,8),
        (pair,1.000001,2,8),(pair,1,2.000001,8),(pair,1,2,9)]:
        assert not all(experiment.gate_checks(bad,pair,ratio,requests,maximum).values())
    for key in range(5):
        lows=[-.002]*5+[.000001];lows[key]=-.0020001;bad=dict(pair,ci95=[lows,pair['ci95'][1]])
        assert not all(experiment.gate_checks(bad,pair,1,2,8).values())
        assert not all(experiment.gate_checks(pair,bad,1,2,8).values())
    f,changes=experiment.score_adapter()
    assert changes=={'baseline_identity':1,'owner_only':1,'tile_score':1,'window-scores/bulk-window-routing':1,
        'original_owner_only_all_arrays_replayed':2,'R31 exact restricted scores':1,'mixed_and_fine_control_replays':1,'query_selected_complete_tile_union':1},changes
    n=512;nq=3;references=rng.uniform(0,1,(n,2));queries=rng.uniform(.01,.12,(nq,2));references[3:7]=references[2]
    ri=rng.permutation(n).astype(np.int64)+100;qi=np.array([9999,9997,9998],np.int64)
    ro=np.arange(n)%32
    anchors=np.array([[0]*5+[1]*4+[2]*3+[3]*2+[4],[0]*6+[2]*5+[4]*4,[0]*8+[7]*7])
    small_transition=np.full((8,8),1/7);np.fill_diagonal(small_transition,0)
    with tempfile.TemporaryDirectory(prefix='r46-qualification-',dir=ROOT/'data') as tmp:
        folder=Path(tmp);saved=experiment.save_arrays(folder,dict(references=references,queries=queries,ids=np.r_[ri,qi],
            order=np.argsort(ro,kind='stable'),starts=np.arange(0,n+1,16)))
        masks={a:np.zeros((nq,32),bool) for a in core.ARMS}
        # Deliberately distinct eligible unions isolate scorer wiring from selection logic,
        # whose complete pipeline controls were replayed on actual frozen routes above.
        for i,arm in enumerate(core.ARMS):
            masks[arm][:]=False
            for row in range(nq):masks[arm][row,[0,1+(i+row)%31]]=True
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
            assert row==rrow and cache==rcache==len(core.ARMS)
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
        # Explicit self-exclusion fixture independent of the disjoint production roles.
        overlap=qi.copy();overlap[1]=ri[80];overlap_ids=experiment.save_arrays(folder/'overlap',dict(ids=np.r_[ri,overlap]))['ids']
        overlap_config=dict(config,inputs=dict(config['inputs'],ids=overlap_ids))
        experiment.worker_init(overlap_config,positions,offsets,weights);overlap_rows=experiment.score_rows([1])[0][1]
        for arm,value in overlap_rows.items():
            truth=dict(offsets=np.array([0,16]),ids=ri[positions[16:32]],weights=weights[16:32],
                query_ids_sha256=array_sha256(overlap[1:2]),reference_ids_set_sha256=array_sha256(np.sort(ri)))
            expected=experiment.metrics.score_exact(queries[1:2],references,overlap[1:2],ri,truth,
                eligible_ref_mask=masks[arm][1,ro],budgets=experiment.metrics.PRIMARY_BUDGETS,scaled_fractions=experiment.metrics.SCALED_FRACTIONS)
            for key,value in value.items():np.testing.assert_array_equal(value,expected[key] if key in ['rank_strictly_closer','rank_tie_count'] else expected[key][0])
        # Execute the entire adapted publisher against synthetic truth and both exact controls.
        identity=dict(fit=dict(path='synthetic-parent',sha256='synthetic'))
        registration=folder/'registration.json';immutable(registration,dict(status='synthetic'))
        reg=dict(inputs=dict(config['inputs'],parent_fit=identity['fit']))
        routing=dict(config,status='complete',registration=bind(registration),inputs=reg['inputs'],evaluation_truth_opened=False)
        for arm in core.ARMS:
            loaded=experiment.save_arrays(folder/'loaded'/arm,dict(loaded_references=np.array([v[1][arm]['eligible_reference_count'] for v in forward])))
            routing['arms'][arm].update(loaded)
        routes=folder/'routes.json';immutable(routes,routing)
        truthfile=folder/'truth/summary.json';immutable(truthfile,dict(status='synthetic'))
        tp=bind(truthfile);identity['truth']=tp
        global_score=folder/'global.json';immutable(global_score,dict(identity=identity))
        controls={}
        for arm in core.ARMS[:3]:
            rows=[v[1][arm] for v in forward]
            arrays={key:np.concatenate([np.atleast_1d(v[key]) for v in rows]) if key in ['rank_strictly_closer','rank_tie_count'] else np.asarray([v[key] for v in rows]) for key in rows[0]}
            arrays.update(truth_offsets=offsets,truth_ids=ri[positions],truth_weights=weights)
            out=folder/'controls'/arm;summary=out/'summary.json'
            immutable(summary,dict(identity=identity,truth=tp,arrays=experiment.save_arrays(out,arrays)));controls[arm]=summary
        c=dict(key='synthetic',count=n,support=2,registration=registration,routes=routes,global_score=global_score,
            control_score=controls['bulk12_replay'],mixed050_score=controls['mixed050_replay'],
            fine075_score=controls['priced_fine075_replay'],scores=folder/'scores.json')
        truth_arrays=dict(offsets=offsets,ids=ri[positions],weights=weights)
        truth_meta=dict(query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
        pipeline=injected(f,ROOT=folder,validated_case=lambda s,n:(c,reg),_load_truth_panel=lambda p:(truth_meta,truth_arrays))
        pipeline(2,n);index=read(c['scores'])
        assert set(index['scores'])==set(core.ARMS)
        assert set(index['original_bulk12_all_arrays_replayed'])==set(read(controls['bulk12_replay'])['arrays'])
        for arm in core.ARMS[1:3]:assert set(index['original_mixed_and_fine_controls_replayed'][arm])==set(read(controls[arm])['arrays'])
        for arm,entry in index['scores'].items():
            actual=read(entry['path']);assert actual['truth']==tp and actual['identity']['fit']==identity['fit']
            np.testing.assert_array_equal(experiment.inputs.array(actual['arrays']['recall']),np.array([v[1][arm]['recall'] for v in forward]))
        # Diagnostic adapter retains its numerical code and resolves only a baseline alias.
        diagnostic=injected(experiment.diagnostic_routine,case=lambda s,n:c)(2,n)
        assert diagnostic.__code__ is experiment.previous_diagnostics.run.__code__
        alias=diagnostic.__globals__['read'](c['scores'])
        assert alias['scores']['owner_only']==index['scores']['bulk12_replay']
        assert {k:v for k,v in alias.items() if k!='scores'}=={k:v for k,v in index.items() if k!='scores'}
        assert all(diagnostic.__globals__[key] is value for key,value in experiment.previous_diagnostics.run.__globals__.items() if key not in ['experiment','read','immutable'])
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),
        intent=bind(experiment.INTENT),input_provenance_audit=bind(experiment.anchor_inputs.AUDIT),
        bound_sources=[bind(p) for p in experiment.numerical_sources()]+[bind(Path(__file__).with_name('anchor_pseudocount_routing_checks.py'))],cases=cases,independent_core_checks=independent,
        actual_initial_control_query_replays=12288,actual_control_scalar_checks=control_arrays,
        actual_existing_fine_index_control_masks_and_array_bindings_verified=True,actual_original_control_window_nodes_and_scalar_fields_replayed=True,
        mandatory_original_owner_hard_payload_disjoint_covers_verified=True,
        submitted_job_calls=len(calls),unique_jobs=len(jobs),all_four_current_support_reference_identities_verified=True,
        persisted_json_registration_and_false_transfer_gate_checked=True,all15_gate_boundaries_checked=True,
        scoring_adapter_changes=changes,exact_masked_worker_oracles=checked,explicit_self_exclusion_cases=8,
        noncontiguous_reference_cell_index_tested=True,
        serial_reversed_single_and_spawned_workers_identical=True,
        full_synthetic_score_publication_and_three_control_replays=True,eight_distinct_unions_per_synthetic_query=True,
        diagnostic_baseline_alias_and_original_numerical_code_verified=True,
        unchanged_positions_and_density_bound=True,all_eight_arms_in_all_conditional_cells=True,
        no_real_queue_written=True,no_new_actual_index_or_routes_or_evaluation_truth_opened=True,completed_utc=now()))
    print('R46 qualified: literal anchor counts, posterior smoothing, monotone final utilities, three controls, exact scorer, 17 virtual jobs.',flush=True)


if __name__=='__main__':run()
