"""R57 radius, four controls, generic ranking, full publication and bounded dispatch audit."""
from .common import *
from . import density_query_composition as experiment
from . import density_query_composition_core as core
from .density_query_composition_checks import core_oracles,rejected
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from experiments.benchmark_20261019.truth import array_sha256
import multiprocessing as mp
import numpy as np
import tempfile


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);experiment.composition.validate();experiment.windowparent.validate()
    intent=read(experiment.INTENT);assert intent['policies']==core.POLICIES and intent['gates']==experiment.GATES
    independent=core_oracles();cases=[];contexts={}
    for support,n in experiment.CASES:
        x=experiment.context(support,n);c=experiment.case(support,n);contexts[(support,n)]=x
        cases.append(dict(key=c['key'],context=x))
    # Only existing control outcomes are opened here; all new actual ranking and
    # reference-radius outcomes remain unopened until registration.
    c=experiment.case(*experiment.CASES[0]);x=contexts[experiment.CASES[0]];n=c['count']
    refs=experiment.inputs.array(x['inputs']['reference_coordinates']);ids=experiment.inputs.array(x['inputs']['ids'])
    scalar_checks=0
    for arm,route_path,route_arm,query_name in [
        (core.ARMS[0],c['window_routes'],'optional_mass095','four_start'),
        (core.ARMS[1],c['window_routes'],'optional_mass098','four_start'),
        (core.ARMS[2],c['parent_fine_routes'],'priced_fine075','halving8to4'),
        (core.ARMS[3],c['parent_bulk_routes'],'owner_only','halving8to4')]:
        s=read(c['controls'][arm]);a={k:experiment.inputs.array(v) for k,v in s['arrays'].items()}
        route=read(route_path);index=route['index'];order=experiment.inputs.array(index['reference_owner_order']);starts=experiment.inputs.array(index['reference_owner_offsets'])
        masks=experiment.inputs.array(route['arms'][route_arm]['loaded_leaves']);queries=experiment.inputs.array(x['placements'][query_name])
        stable_order=np.argsort(ids[:n],kind='stable');truth_positions=stable_order[np.searchsorted(ids[:n][stable_order],a['truth_ids'])]
        policy=next(p for p in core.POLICIES if p['arm']==arm)
        for row in np.linspace(0,4095,32,dtype=int):
            begin,end=a['truth_offsets'][row:row+2];leaves=np.flatnonzero(masks[row])
            pos=np.concatenate([order[starts[leaf]:starts[leaf+1]] for leaf in leaves])
            result=core.score_view(policy,queries[row:row+1],refs[pos],pos,ids[:n],truth_positions[begin:end],a['truth_weights'][begin:end],int(ids[n+row]))
            for key,value in result.items():
                old=key if key in a else core.TOP_FIELDS.get(key,key);expected=a[old][begin:end] if key in ['rank_strictly_closer','rank_tie_count'] else a[old][row]
                np.testing.assert_array_equal(value,expected);scalar_checks+=1
    rng=np.random.default_rng(57026);n=512;nq=3
    refs=rng.uniform(0,1,(n,2));refs[3:7]=refs[2]
    queries={name:rng.uniform(.01,.12,(nq,2)) for name in ['four_start','halving8to4','uniform8']}
    ri=rng.permutation(n).astype(np.int64)+100;qi=np.array([9999,9997,9998],np.int64);owners=np.arange(n)%32
    truth_positions=np.tile(np.r_[np.arange(14),256,257],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq)
    offsets=np.arange(0,len(truth_positions)+1,16,dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix='r57-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp)
        saved=experiment.save_arrays(folder,dict(references=refs,ids=np.r_[ri,qi],order=np.argsort(owners,kind='stable'),starts=np.arange(0,n+1,16),**queries))
        raw,radius,detail=core.radii(refs,workers=1,chunk=31)
        radius_arrays=experiment.save_arrays(folder/'radii',dict(raw_radius_squared=raw,effective_radius_squared=radius))
        radius_receipt=folder/'radii.json';immutable(radius_receipt,dict(arrays=radius_arrays,diagnostics=detail))
        fine_mask=np.zeros((nq,32),bool);owner_mask=np.zeros((nq,32),bool)
        for row in range(nq):fine_mask[row,[row,(row+1)%32]]=True;owner_mask[row,row]=True
        masks=experiment.save_arrays(folder/'masks',dict(fine=fine_mask,owner=owner_mask))
        config=dict(reference_count=n,radius_squared=radius_arrays['effective_radius_squared'],radius_receipt=bind(radius_receipt),inputs=dict(reference_coordinates=saved['references'],query_coordinates=saved['four_start'],ids=saved['ids']),
            placements={name:saved[name] for name in queries},index_by_window={name:dict(reference_owner_order=saved['order'],reference_owner_offsets=saved['starts']) for name in ['fine075','owner','mass095','mass098']},
            arms={p['arm']:dict(loaded_leaves=masks['owner' if p['window']=='owner' else 'fine']) for p in core.POLICIES})
        experiment.worker_init(config,truth_positions,offsets,weights)
        forward=experiment.score_rows(range(nq));reverse=experiment.score_rows(range(nq-1,-1,-1))[::-1]
        with mp.get_context('spawn').Pool(2,initializer=experiment.worker_init,initargs=(config,truth_positions,offsets,weights)) as pool:
            spawned=list(pool.map(experiment.score_rows,[[r] for r in range(nq)]))
        for (row,values,_),(back,replayed,_) in zip(forward,reverse):
            assert row==back;single=experiment.score_rows([row])[0][1]
            for arm,arrays in values.items():
                for key,value in arrays.items():
                    for other in [replayed[arm][key],single[arm][key],spawned[row][0][1][arm][key]]:np.testing.assert_array_equal(value,other)
        registration=folder/'registration.json';immutable(registration,dict(status='synthetic'))
        truthfile=folder/'truth/truth.json';immutable(truthfile,dict(status='synthetic'));tp=bind(truthfile)
        identity=dict(fit=dict(path='synthetic-fit',sha256='synthetic'),truth=tp,
            query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
        controls={}
        for arm in core.ARMS[:4]:
            records=[row[1][arm] for row in forward]
            a={(core.TOP_FIELDS.get(k,k) if arm in core.ARMS[:2] else k):(np.concatenate([np.atleast_1d(v[k]) for v in records]) if k in ['rank_strictly_closer','rank_tie_count'] else np.asarray([v[k] for v in records])) for k in records[0]}
            a.update(truth_offsets=offsets,truth_ids=ri[truth_positions],truth_weights=weights)
            out=folder/'controls'/arm;p=out/'summary.json';immutable(p,dict(identity=identity,truth=tp,arrays=experiment.save_arrays(out,a)));controls[arm]=p
        for arm in core.ARMS:
            loaded=experiment.save_arrays(folder/'loaded'/arm,dict(loaded_references=np.array([v[1][arm]['eligible_reference_count'] for v in forward])))
            config['arms'][arm].update(loaded)
        routes=folder/'routes.json';immutable(routes,dict(config,status='complete',registration=bind(registration)))
        c=dict(key='synthetic',support=2,count=n,registration=registration,routes=routes,scores=folder/'scores.json',folder=folder,
            controls=controls,radii=radius_receipt)
        reg=dict(context=dict(inputs=config['inputs'],identity=identity))
        metadata=dict(query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
        truth_arrays=dict(offsets=offsets,ids=ri[truth_positions],weights=weights)
        scorer=injected(experiment.score,ROOT=folder,validated_case=lambda s,n:(c,reg),_load_truth_panel=lambda p:(metadata,truth_arrays))
        scorer(2,n);result=read(c['scores']);assert set(result['scores'])==set(core.ARMS)
        assert set(result['original_controls_replayed'])==set(core.ARMS[:4])
        for policy in core.POLICIES:
            s=read(result['scores'][policy['arm']]['path']);assert s['ranking_policy']==policy
            assert not any(k.startswith('map_top15') for k in s['arrays'])
            a={k:experiment.inputs.array(v) for k,v in s['arrays'].items()}
            inverse=experiment.inverse_core.inverse(a);assert inverse['budgets'].shape==(nq,4)
            assert s['euclidean_single_query_map_ranking']==(policy['kind']=='distance')
        diagnostic=injected(experiment.diagnostic_routine,case=lambda s,n:c)(2,n)
        assert diagnostic.__code__ is experiment.previous_diagnostics.run.__code__
        reader=diagnostic.__globals__['read'];alias=reader(c['scores'])
        assert alias['scores']['owner_only']==result['scores'][core.ARMS[0]]
        for b in result['scores'].values():
            s=reader(b['path']);assert s['arrays']['map_top15_reference_positions']==s['arrays']['retrieval_top15_reference_positions']
    stored={};jobs={};master=dict(cases=cases,registered_utc=now())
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
        key=str(path);assert key not in stored;stored[key]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs;jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])))
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture,context=lambda s,n:contexts[(int(s),int(n))])
    for s,n in experiment.CASES:stage(s,n)
    assert len(jobs)==22
    outputs=[p for j in jobs.values() for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for s,n in experiment.CASES:
        c=experiment.case(s,n);prefix='r57-'+c['key']
        assert str(c['routes']) in jobs[prefix+'-score']['dependencies']
        assert all(str(p) in jobs[prefix+'-score']['dependencies'] for p in c['controls'].values())
        assert str(c['radii']) in jobs[prefix+'-route']['dependencies']
        assert str(c['tau2_score']) in jobs[prefix+'-readout']['dependencies']
    before=(len(stored),len(jobs))
    def no_transfer(path):
        if str(path)==str(experiment.BASE/'transfer-admitted.json'):return dict(transfer_admitted=False)
        return fake_read(path)
    rejected(lambda:injected(stage,read=no_transfer)(4,1000000));assert before==(len(stored),len(jobs))
    budget=dict(exact_parent=True,maximum_payload_ratio=1.,mean_request_ratio=2.,maximum_requests=8)
    pair=dict(mean=[.002]+[0.]*4+[.004],ci95=[[.0001]+[-.002]*4+[.0001],[.01]*6])
    pairs={name:pair for name in ['matched_fourstart','halving_fine075','tau2','ordinary_composition']}
    gate_boundaries=0
    for policy in [core.POLICIES[4],core.POLICIES[-1]]:
        assert all(experiment.checks(policy,pairs,budget).values())
        for field,bad in [('exact_parent',False),('maximum_payload_ratio',1.00001),('mean_request_ratio',2.00001),('maximum_requests',9)]:
            assert not all(experiment.checks(policy,pairs,dict(budget,**{field:bad})).values());gate_boundaries+=1
        for label,index,threshold in [('matched_fourstart',0,.001),('halving_fine075',5,.003),('tau2',5,.001)]+([('ordinary_composition',0,.001)] if policy['kind']=='local_scale' else []):
            for lower in [False,True]:
                bad=json.loads(json.dumps(pair))
                if lower:bad['ci95'][0][index]=0.
                else:bad['mean'][index]=threshold-1e-8
                assert not all(experiment.checks(policy,dict(pairs,**{label:bad}),budget).values());gate_boundaries+=1
            for j in range(6):
                if j==index:continue
                bad=json.loads(json.dumps(pair));bad['ci95'][0][j]=-.002001
                assert not all(experiment.checks(policy,dict(pairs,**{label:bad}),budget).values());gate_boundaries+=1
    dispatch=[]
    for eligible in [False,True]:
        published={};staged=[]
        decision=dict(transfer_admitted=eligible,registration=fake_bind(experiment.MASTER))
        def decision_read(path):
            return decision if str(path)==str(experiment.BASE/'transfer-admitted.json') else fake_read(path)
        advance=injected(experiment.advance,validate=lambda:None,read=decision_read,bind=fake_bind,
            stage=lambda s,n:staged.append((s,n)),immutable=lambda p,v:published.update({str(p):v}))
        advance();assert staged==(experiment.CASES[1:] if eligible else [])
        assert len(published)==1;dispatch.append(eligible)
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),intent=bind(experiment.INTENT),
        bound_sources=[bind(p) for p in experiment.numerical_sources()]+[bind(Path(__file__).with_name('density_query_composition_checks.py'))],cases=cases,
        independent_core_checks=independent,actual_control_query_replays=128,actual_control_array_checks=scalar_checks,
        all_four_parent_reference_query_identity_and_owner_containment_checks=True,
        serial_reversed_single_and_spawned_workers_identical=True,full_synthetic_publication_and_four_controls_replayed=True,
        all_generic_rank_outputs_inverted_with_minimal_budget_check=True,diagnostic_unchanged_numerical_function_and_position_alias_verified=True,
        submitted_virtual_jobs=22,false_transfer_has_no_writes=True,numeric_gate_boundary_checks=gate_boundaries,both_conditional_dispatch_branches=dispatch,
        no_new_actual_composition_or_radius_outcomes_opened=True,no_real_queue_written=True,completed_utc=now()))
    print('R57 qualified: radii, four frozen controls, literal ranking, publication and 22 virtual jobs.',flush=True)


if __name__=='__main__':run()
