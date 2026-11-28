"""R59 independent decisions, deterministic composition and publication audit."""
from .common import *
from . import rate_distortion_windows as experiment
from . import rate_distortion_windows_core as core
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from .query_window_fusion_checks import rejected
import numpy as np
import tempfile
import time


def core_oracles():
    rng=np.random.default_rng(59026);decisions=ragged=0
    for trial in range(64):
        n=31;u0=rng.uniform(0,.8,n);u1=u0+rng.uniform(0,.2,n);r0=rng.integers(1,5,n);r1=r0+rng.integers(0,4,n)
        u0[:4]=0;u1[:4]=[0,.004,.008,.012];r0[:4]=1;r1[:4]=[1,2,3,2]
        for p in core.POLICIES:
            actual=core.choose(p,u0,u1,r0,r1)
            expected=np.array([bool(p['parent']) if p['kind']=='control' else float(y-x)>float(p['penalty'])*int(b-a) for x,y,a,b in zip(u0,u1,r0,r1)])
            np.testing.assert_array_equal(actual,expected)
            order=rng.permutation(n);np.testing.assert_array_equal(core.choose(p,u0[order],u1[order],r0[order],r1[order]),actual[order]);decisions+=1
        la=rng.integers(0,8,n);lb=rng.integers(0,8,n);oa=np.r_[0,np.cumsum(la)];ob=np.r_[0,np.cumsum(lb)]
        a=np.arange(oa[-1]);b=10000+np.arange(ob[-1]);c=rng.integers(0,2,n).astype(bool)
        values,offsets=core.splice_ragged(a,oa,b,ob,c);expected=[];lengths=[]
        for row,high in enumerate(c):
            piece=(b[ob[row]:ob[row+1]] if high else a[oa[row]:oa[row+1]]).tolist();expected.extend(piece);lengths.append(len(piece))
        np.testing.assert_array_equal(values,expected);np.testing.assert_array_equal(offsets,np.r_[0,np.cumsum(lengths)]);ragged+=1
    bads=[lambda:core.choose(core.POLICIES[2],[.2],[.1],[1],[2]),lambda:core.choose(core.POLICIES[2],[.1],[.2],[2],[1]),
        lambda:core.choose(core.POLICIES[2],[np.nan],[.2],[1],[2]),lambda:core.choose(core.POLICIES[2],[.1],[.2],[1.],[2.]),
        lambda:core.splice_ragged(np.arange(2),np.array([1,2]),np.arange(2),np.array([0,2]),np.array([True]))]
    for f in bads:rejected(f)
    return dict(literal_scalar_decisions=decisions,query_permutation_replays=decisions,unequal_ragged_splices=ragged,
        exact_ties_zero_cost_gains_and_empty_ragged_rows_checked=True,invalid_inputs_rejected=len(bads))


def synthetic_publication(folder):
    rng=np.random.default_rng(59027);n=512;nq=12;leaves=16;width=n//leaves
    refs=rng.integers(-8,9,(n,2)).astype(float)/8;refs[3:20]=refs[2]
    queries=rng.integers(-8,9,(nq,2)).astype(float)/8;ri=rng.permutation(n).astype(np.int64)+100
    qi=np.arange(9000,9000+nq,dtype=np.int64);qi[0]=ri[7]
    tids=[];weights=[];offsets=[0]
    for row in range(nq):
        selected=np.arange(20,35) if row%2 else np.arange(20,36)
        tids.extend(ri[selected].tolist());weights.extend(([1.]*15 if row%2 else [1.]*14+[.5,.5]));offsets.append(len(tids))
    offsets=np.array(offsets,np.int64);tids=np.array(tids,np.int64);weights=np.array(weights,np.float64)
    truth_positions=np.argsort(ri)[np.searchsorted(np.sort(ri),tids)]
    saved=experiment.save_arrays(folder/'input',dict(refs=refs,queries=queries,ids=np.r_[ri,qi],order=np.arange(n),starts=np.arange(0,n+1,width)))
    input_bindings=dict(reference_coordinates=saved['refs'],query_coordinates=saved['queries'],ids=saved['ids'])
    index=dict(reference_owner_order=saved['order'],reference_owner_offsets=saved['starts'])
    u0=np.full(nq,.7);u1=u0+np.linspace(0,.06,nq);masks=[];routes=[];scores=[];summaries={}
    truth=folder/'truth.json';immutable(truth,dict(status='synthetic'));tp=bind(truth)
    identity=dict(dataset='synthetic',dimension=2,truth=tp,fit=dict(path='synthetic',sha256='synthetic'),source_support_rows=2000000,fitted_reference_count=n)
    policy=dict(kind='distance',placements=['halving8to4'])
    for number,arm in enumerate(core.PARENTS):
        mask=np.zeros((nq,leaves),bool)
        for row in range(nq):mask[row,[(row+j)%leaves for j in range(2+number*2)]]=True
        masks.append(mask);counts=mask.sum(1).astype(np.int64);nodeids=np.concatenate([np.flatnonzero(v) for v in mask]);nodeoffsets=np.r_[0,np.cumsum(counts)]
        a={k:counts.copy() for k in experiment.SCALAR_FIELDS}
        a.update(loaded_references=counts*width,marked_reference_count=counts*width,extra_reference_count=np.zeros(nq,np.int64),
            loaded_leaves=mask,marked_leaves=mask.copy(),loaded_leaf_count=counts,marked_leaf_count=counts.copy(),
            complete_original_owner_count=counts.copy(),touched_original_owner_count=counts.copy(),
            overfetch_fallback=np.zeros(nq,bool),target_met=np.ones(nq,bool),selected_score_mass=u0 if number==0 else u1,
            window_node_ids=nodeids,window_node_offsets=nodeoffsets)
        routes.append(a);rows=[]
        for row in range(nq):
            pos=np.concatenate([np.arange(leaf*width,(leaf+1)*width) for leaf in np.flatnonzero(mask[row])]);begin,end=offsets[row:row+2]
            rows.append(experiment.parent.core.score_view(policy,queries[row:row+1],refs[pos],pos,ri,truth_positions[begin:end],weights[begin:end],int(qi[row])))
        v={k:(np.concatenate([np.atleast_1d(row[k]) for row in rows]) if k in core.RAGGED_SCORE_FIELDS else np.asarray([row[k] for row in rows])) for k in rows[0]}
        v.update(truth_offsets=offsets,truth_ids=tids,truth_weights=weights);scores.append(v)
        # The synthetic self-query's effective payload excludes itself. Actual
        # campaign query/reference roles are disjoint and never need this case.
        a['loaded_references']=v['eligible_reference_count']
        out=folder/'parents'/arm;path=out/'summary.json';immutable(path,dict(identity=identity,arrays=experiment.save_arrays(out,v),truth=tp,
            reference_coordinates=[saved['refs']],query_coordinates=[saved['queries']]))
        summaries[arm]=bind(path)
    direct_checks=0
    for p in core.POLICIES:
        choice=core.choose(p,u0,u1,routes[0]['request_count'],routes[1]['request_count']);mixed=core.splice_scores(*scores,choice)
        for row in range(nq):
            mask=masks[int(choice[row])][row];pos=np.concatenate([np.arange(leaf*width,(leaf+1)*width) for leaf in np.flatnonzero(mask)])
            begin,end=offsets[row:row+2];actual=experiment.parent.core.score_view(policy,queries[row:row+1],refs[pos],pos,ri,truth_positions[begin:end],weights[begin:end],int(qi[row]))
            for key,value in actual.items():
                np.testing.assert_array_equal(value,mixed[key][begin:end] if key in core.RAGGED_SCORE_FIELDS else mixed[key][row]);direct_checks+=1
        reversed_values=core.splice_scores(*scores,~choice)
        for row in range(nq):np.testing.assert_array_equal(reversed_values['recall'][row],scores[int(not choice[row])]['recall'][row])
    master=folder/'master.json';immutable(master,dict(status='synthetic'))
    regpath=folder/'registration.json';immutable(regpath,dict(status='synthetic'))
    route_arms={arm:experiment.save_arrays(folder/'parent-route'/arm,a) for arm,a in zip(core.PARENTS,routes)}
    window=folder/'window.json';immutable(window,dict(index=index,arms=dict(optional_mass095=route_arms[core.PARENTS[0]],optional_mass098=route_arms[core.PARENTS[1]],bulk12_replay=route_arms[core.PARENTS[1]])))
    composed=folder/'composed.json';immutable(composed,dict(arms=route_arms,placements=dict(halving8to4=saved['queries']),placement_receipts={}))
    parent_index=folder/'parent-scores.json';immutable(parent_index,dict(scores=summaries))
    x=dict(inputs=input_bindings,score_parents=summaries,parent_routes=bind(composed),window_routes=bind(window))
    c=dict(key='synthetic',support=2,count=n,registration=regpath,window_routes=window,parent_routes=composed,parent_scores=parent_index,
        folder=folder,role='synthetic',routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',
        fine_score=Path(summaries[core.PARENTS[0]]['path']),tau2_score=Path(summaries[core.PARENTS[0]]['path']))
    reg=dict(context=x,reference_metric_bindings={})
    route=injected(experiment.route,MASTER=master,validated_case=lambda s,n:(c,reg),context=lambda s,n:x);route(2,n)
    score=injected(experiment.score,ROOT=folder,validated_case=lambda s,n:(c,reg));score(2,n)
    result=read(c['scores']);assert set(result['scores'])==set(core.ARMS)
    for p in core.POLICIES:
        s=read(result['scores'][p['arm']]['path']);v={k:experiment.inputs.array(b) for k,b in s['arrays'].items()}
        choice=experiment.inputs.array(s['choose098']);expected=core.splice_scores(*scores,choice)
        for key,value in v.items():np.testing.assert_array_equal(value,expected[key])
        assert s['euclidean_single_query_map_ranking'] and s['exact_deterministic_row_composition']
        assert experiment.inverse_core.inverse(v)['budgets'].shape==(nq,4)
    groups=experiment.save_arrays(folder/'groups',dict(groups=np.arange(nq)))['groups']
    immutable(folder/'registrations/public-dev-metadata-v1.json',dict(datasets={'openalex-denseon':dict(groups=groups)}))
    readout=injected(experiment.readout,ROOT=folder,MASTER=master,validated_case=lambda s,n:(c,reg));readout(2,n)
    gate=read(c['gate']);assert len(gate['records'])==6 and all(v['budget_checks']['exact_parent'] for v in gate['records'])
    routine=injected(experiment.diagnostic_routine,case=lambda s,n:c)(2,n);assert routine.__code__ is experiment.previous_diagnostics.run.__code__
    reader=routine.__globals__['read'];assert reader(c['scores'])['scores']['owner_only']==result['scores'][core.PARENTS[0]]
    for b in result['scores'].values():
        s=reader(b['path']);assert s['arrays']['map_top15_reference_positions']==s['arrays']['retrieval_top15_reference_positions']
    return dict(fresh_synthetic_score_array_comparisons=direct_checks,self_exclusion_ties_and_ragged_truth_checked=True,
        full_route_score_gate_publication=True,all6_policy_inverse_budgets_and_diagnostic_aliases_checked=True)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();experiment.publication.validate()
    assert not experiment.MASTER.exists() and not experiment.QUAL.exists()
    intent=read(experiment.INTENT);assert intent['policies']==core.POLICIES and intent['gates']==experiment.GATES
    independent=core_oracles();cases=[];contexts={};actual_checks=actual_queries=0
    for support,n in experiment.CASES:
        c=experiment.case(support,n);assert not c['folder'].exists();x=experiment.context(support,n);contexts[(support,n)]=x
        cases.append(dict(key=c['key'],context=x));route=read(c['parent_routes']);window=read(c['window_routes']);route=dict(route,index=window['index'])
        for p in core.POLICIES[:2]:
            s=read(x['score_parents'][p['arm']]['path']);v=experiment.loaded(s['arrays']);choice=np.full(len(v['recall']),bool(p['parent']))
            verify=injected(experiment.verify_witnesses,witness_rows=lambda c:np.linspace(0,len(c)-1,16,dtype=int).tolist())
            result=verify(route,p,v,choice);actual_checks+=result['array_comparisons'];actual_queries+=len(result['rows'])
    with tempfile.TemporaryDirectory(prefix='r59-qualification-',dir=ROOT/'data') as temp:synthetic=synthetic_publication(Path(temp))
    budget=dict(exact_parent=True,maximum_payload_ratio=1.,mean_request_ratio=2.,maximum_requests=8)
    pair=dict(mean=[0.]*5+[.004],ci95=[[-.002]*5+[.0001],[.01]*6]);pairs={label:pair for label in ['halving_mass095','halving_fine075','tau2']}
    assert all(experiment.checks(pairs,budget).values());boundary_checks=0
    for field,bad in [('exact_parent',False),('maximum_payload_ratio',1.00001),('mean_request_ratio',2.00001),('maximum_requests',9)]:
        assert not all(experiment.checks(pairs,dict(budget,**{field:bad})).values());boundary_checks+=1
    for label in pairs:
        for field in ['mean','ci95']:
            bad=json.loads(json.dumps(pair))
            if field=='mean':bad[field][5]=experiment.GATES['minimum_FFR1_gain_over_'+label]-1e-8
            else:bad[field][0][5]=0.
            assert not all(experiment.checks(dict(pairs,**{label:bad}),budget).values());boundary_checks+=1
        for j in range(5):
            bad=json.loads(json.dumps(pair));bad['ci95'][0][j]=-.002001
            assert not all(experiment.checks(dict(pairs,**{label:bad}),budget).values());boundary_checks+=1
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
    assert len(jobs)==18;outputs=[p for j in jobs.values() for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for s,n in experiment.CASES:
        c=experiment.case(s,n);prefix='r59-'+c['key'];assert str(c['routes']) in jobs[prefix+'-score']['dependencies']
        assert str(c['parent_scores']) in jobs[prefix+'-score']['dependencies'] and str(c['tau2_score']) in jobs[prefix+'-readout']['dependencies']
    before=(len(stored),len(jobs))
    def no_transfer(path):
        return dict(transfer_admitted=False) if str(path)==str(experiment.BASE/'transfer-admitted.json') else fake_read(path)
    rejected(lambda:injected(stage,read=no_transfer)(4,1000000));assert before==(len(stored),len(jobs))
    for eligible in [False,True]:
        published={};staged=[];decision=dict(transfer_admitted=eligible,registration=fake_bind(experiment.MASTER))
        def reader(path):return decision if str(path)==str(experiment.BASE/'transfer-admitted.json') else fake_read(path)
        injected(experiment.advance,validate=lambda:None,read=reader,bind=fake_bind,stage=lambda s,n:staged.append((s,n)),immutable=lambda p,v:published.update({str(p):v}))()
        assert staged==(experiment.CASES[1:] if eligible else []) and len(published)==1
        # A passing historical control cannot authorize transfer.
        gate=dict(master=fake_bind(experiment.MASTER),any_source_candidate_passed=eligible,
            records=[dict(arm=core.PARENTS[0],gate_passed=True,can_authorize_transfer=False),dict(arm=core.SOURCE_ARMS[0],gate_passed=eligible,can_authorize_transfer=True)])
        def gate_reader(path):return gate if str(path)==str(experiment.case(*experiment.CASES[0])['gate']) else fake_read(path)
        decisions={};injected(experiment.close_initial,validate=lambda:None,read=gate_reader,bind=fake_bind,immutable=lambda p,v:decisions.update({str(p):v}))()
        d=next(iter(decisions.values()));assert d['transfer_admitted']==eligible and d['passing_candidates']==([core.SOURCE_ARMS[0]] if eligible else [])
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),intent=bind(experiment.INTENT),
        bound_sources=[bind(p) for p in experiment.numerical_sources()],cases=cases,independent_core_checks=independent,synthetic_publication=synthetic,
        actual_parent_control_queries=actual_queries,actual_parent_control_array_checks=actual_checks,all_four_parent_identity_and_original_owner_checks=True,
        numeric_gate_boundary_checks=boundary_checks,submitted_virtual_jobs=len(jobs),both_conditional_dispatch_branches=True,passing_control_cannot_admit_transfer=True,
        no_new_actual_hybrid_retrieval_outcomes_computed=True,no_real_queue_written=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R59 qualification passed',actual_queries,'actual control queries;',len(jobs),'virtual jobs',flush=True)


if __name__=='__main__':run()
