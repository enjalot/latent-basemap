"""R66 independent tail-mean prices and complete publication checks."""
from .common import *
from . import tail_risk_windows as experiment
from . import tail_risk_windows_core as core
from .queue_phase_v11 import injected
from .query_window_fusion_checks import rejected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import tempfile
import time


def literal_tail(u0,u1,r0,r1,bulk,folds,heldout,target):
    du=u1-u0;dr=r1-r0;labels=[f for f in range(4) if f!=heldout];train=folds!=heldout
    def risk(price,baseline=False):
        ratios=[]
        for label in labels:
            keep=folds==label
            costs=[int(a) if baseline else (int(b) if ((float(gain)>0 and int(extra)==0) if price is None else float(gain)>price*int(extra)) else int(a)) for gain,extra,a,b in zip(du[keep],dr[keep],r0[keep],r1[keep])]
            ratios.append(sum(costs)/sum(map(int,bulk[keep])))
        value=sum(sorted(ratios)[-2:])/2
        hinge=min(z+sum(max(t-z,0) for t in ratios)/2 for z in ratios)
        np.testing.assert_allclose(value,hinge,rtol=0,atol=2e-14)
        return value
    if risk(None,baseline=True)>target:return None,False
    prices=sorted(set([0.]+[float(np.nextafter(float(a)/int(b),np.inf)) for a,b in zip(du[train],dr[train]) if a>0 and b>0]))
    for price in prices:
        if risk(price)<=target:return price,True
    raise AssertionError('No feasible price')


def core_oracles():
    rng=np.random.default_rng(66026);literal=permutations=isolation=0;hinge_cases=0
    for trial in range(64):
        n=128;u0=rng.uniform(0,.7,n);u1=u0+rng.uniform(0,.2,n);r0=rng.integers(1,5,n);r1=r0+rng.integers(0,4,n);bulk=rng.integers(1,5,n)
        u0[:6]=0;u1[:6]=[0,.004,.008,.012,.012,.02];r0[:6]=1;r1[:6]=[1,2,3,2,2,1]
        groups=np.repeat(np.arange(n//2),2);folds=core.folds(groups)
        losses=rng.integers(0,8,3).astype(float)/2
        expected=min(float(z)+sum(max(float(t-z),0.) for t in losses)/2. for z in losses)
        assert core.tail_mean(losses)==expected;hinge_cases+=1
        for p in core.POLICIES:
            choice,detail=core.choose(p,u0,u1,r0,r1,bulk,groups);order=rng.permutation(n)
            again,record=core.choose(p,u0[order],u1[order],r0[order],r1[order],bulk[order],groups[order])
            np.testing.assert_array_equal(again,choice[order]);assert record['calibrations']==detail['calibrations'];permutations+=1
            if p['kind']!='tail2':
                expected,_=core.parent.choose(p,u0,u1,r0,r1,bulk,groups);np.testing.assert_array_equal(choice,expected);continue
            for v in detail['calibrations']:
                price,feasible=literal_tail(u0,u1,r0,r1,bulk,folds,v['fold'],p['target_ratio']);literal+=1
                assert price==v['price'] and feasible==v['feasible'];keep=folds==v['fold']
                expected=[bool(a>0 and b==0) if price is None else bool(float(a)>float(price)*int(b)) for a,b in zip((u1-u0)[keep],(r1-r0)[keep])]
                np.testing.assert_array_equal(choice[keep],expected)
                assert all(s['calibration_fold']!=v['fold'] for s in v['scenarios']) and v['family_disjoint']
                if feasible:assert v['tail_mean_calibration_request_ratio']<=p['target_ratio']
                altered=u1.copy();altered[keep]=u0[keep]+.25
                _,after=core.choose(p,u0,altered,r0,r1,bulk,groups)
                a=after['calibrations'][v['fold']]
                for key in ['price','feasible','scenarios','tail_mean_calibration_request_ratio','selected_requests']:assert a[key]==v[key]
                isolation+=1
        for target in [.5,10.]:
            p=dict(core.POLICIES[4],target_ratio=target);_,detail=core.choose(p,u0,u1,r0,r1,bulk,groups)
            for v in detail['calibrations']:
                price,feasible=literal_tail(u0,u1,r0,r1,bulk,folds,v['fold'],target);assert (price,feasible)==(v['price'],v['feasible']);literal+=1
    for p in [dict(core.POLICIES[4],target_ratio=np.nan),dict(core.POLICIES[4],target_ratio=-1)]:rejected(lambda:core.choose(p,u0,u1,r0,r1,bulk,groups))
    rejected(lambda:core.choose(core.POLICIES[4],[.1],[.2],[1],[2],[1],[0]))
    for bad in [[1,2],[1,2,float('inf')],[-1,2,3]]:rejected(lambda:core.tail_mean(bad))
    return dict(literal_joint_price_enumerations=literal,query_permutations=permutations,evaluation_fold_calibration_isolation_checks=isolation,
        tied_discrete_hinge_CVaR_cases=hinge_cases,hinge_identity_checked_at_every_oracle_grid_evaluation=True,
        infeasible_floor_zero_extra_ties_empty_fold_and_invalid_targets_checked=True,all_R60_R65_control_choices_replayed=True)


def synthetic_publication(folder):
    rng=np.random.default_rng(60027);n=512;nq=64;leaves=16;width=n//leaves
    refs=rng.integers(-8,9,(n,2)).astype(float)/8;refs[3:20]=refs[2];queries=rng.integers(-8,9,(nq,2)).astype(float)/8
    ri=rng.permutation(n).astype(np.int64)+100;qi=np.arange(9000,9000+nq,dtype=np.int64);qi[0]=ri[7]
    tids=np.tile(ri[20:36],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq);offsets=np.arange(0,len(tids)+1,16,dtype=np.int64)
    truth_positions=np.tile(np.arange(20,36),nq);groups=np.repeat(np.arange(nq//2),2)
    saved=experiment.save_arrays(folder/'input',dict(refs=refs,queries=queries,ids=np.r_[ri,qi],order=np.arange(n),starts=np.arange(0,n+1,width),groups=groups))
    inputs=dict(reference_coordinates=saved['refs'],query_coordinates=saved['queries'],ids=saved['ids']);index=dict(reference_owner_order=saved['order'],reference_owner_offsets=saved['starts'])
    u0=np.full(nq,.7);u1=u0+np.linspace(0,.06,nq);routes=[];scores=[];summaries={}
    truth=folder/'truth.json';immutable(truth,dict(status='synthetic'));tp=bind(truth)
    identity=dict(dataset='synthetic',dimension=2,truth=tp,fit=dict(path='synthetic',sha256='synthetic'),source_support_rows=2000000,fitted_reference_count=n)
    policy=dict(kind='distance',placements=['halving8to4'])
    for number,arm in enumerate(core.PARENTS):
        mask=np.zeros((nq,leaves),bool)
        for row in range(nq):mask[row,[(row+j)%leaves for j in range(2+number*2)]]=True
        counts=mask.sum(1).astype(np.int64);a={k:counts.copy() for k in experiment.SCALAR_FIELDS}
        a.update(loaded_references=counts*width,marked_reference_count=counts*width,extra_reference_count=np.zeros(nq,np.int64),loaded_leaves=mask,marked_leaves=mask.copy(),
            loaded_leaf_count=counts,marked_leaf_count=counts.copy(),complete_original_owner_count=counts.copy(),touched_original_owner_count=counts.copy(),
            overfetch_fallback=np.zeros(nq,bool),target_met=np.ones(nq,bool),selected_score_mass=u0 if number==0 else u1,
            window_node_ids=np.concatenate([np.flatnonzero(v) for v in mask]),window_node_offsets=np.r_[0,np.cumsum(counts)])
        rows=[]
        for row in range(nq):
            pos=np.concatenate([np.arange(leaf*width,(leaf+1)*width) for leaf in np.flatnonzero(mask[row])]);begin,end=offsets[row:row+2]
            rows.append(experiment.previous.parent.core.score_view(policy,queries[row:row+1],refs[pos],pos,ri,truth_positions[begin:end],weights[begin:end],int(qi[row])))
        v={k:(np.concatenate([np.atleast_1d(row[k]) for row in rows]) if k in core.RAGGED_SCORE_FIELDS else np.asarray([row[k] for row in rows])) for k in rows[0]}
        v.update(truth_offsets=offsets,truth_ids=tids,truth_weights=weights);scores.append(v);a['loaded_references']=v['eligible_reference_count'];routes.append(a)
        out=folder/'parents'/arm;path=out/'summary.json';immutable(path,dict(identity=identity,arrays=experiment.save_arrays(out,v),truth=tp,reference_coordinates=[saved['refs']],query_coordinates=[saved['queries']]))
        summaries[arm]=bind(path)
    master=folder/'master.json';immutable(master,dict(status='synthetic'));registration=folder/'registration.json';immutable(registration,dict(status='synthetic'))
    arms={arm:experiment.save_arrays(folder/'parent-route'/arm,a) for arm,a in zip(core.PARENTS,routes)}
    bulk=dict(routes[1],request_count=1+np.arange(nq)%2);bulk_bound=experiment.save_arrays(folder/'bulk',bulk)
    window=folder/'window.json';immutable(window,dict(index=index,arms=dict(optional_mass095=arms[core.PARENTS[0]],optional_mass098=arms[core.PARENTS[1]],bulk12_replay=bulk_bound)))
    composed=folder/'composed.json';immutable(composed,dict(arms=arms,placements=dict(halving8to4=saved['queries']),placement_receipts={}))
    parent_index=folder/'parent-scores.json';immutable(parent_index,dict(scores=summaries))
    x=dict(inputs=inputs,score_parents=summaries,parent_routes=bind(composed),window_routes=bind(window),calibration_groups=saved['groups'])
    c=dict(key='synthetic',support=2,count=n,registration=registration,window_routes=window,parent_routes=composed,parent_scores=parent_index,folder=folder,role='synthetic',
        routes=folder/'routes.json',scores=folder/'scores.json',gate=folder/'gate.json',diagnostics=folder/'diagnostics.json',fine_score=Path(summaries[core.PARENTS[0]]['path']),tau2_score=Path(summaries[core.PARENTS[0]]['path']))
    reg=dict(context=x,reference_metric_bindings={});injected(experiment.route,MASTER=master,validated_case=lambda s,n:(c,reg),context=lambda s,n:x)(2,n)
    route=read(c['routes']);assert set(route['calibrations'])==set(core.ARMS)
    injected(experiment.score,ROOT=folder,validated_case=lambda s,n:(c,reg))(2,n)
    result=read(c['scores']);comparisons=0
    for p in core.POLICIES:
        s=read(result['scores'][p['arm']]['path']);v=experiment.loaded(s['arrays']);choice,detail=core.choose(p,u0,u1,routes[0]['request_count'],routes[1]['request_count'],bulk['request_count'],groups)
        assert Path(result['scores'][p['arm']]['path']).is_relative_to(folder/'window-scores/tail-risk-windows')
        assert s['identity']['placement']=='tail_risk_windows_'+p['arm'] and s['calibration']==route['calibrations'][p['arm']]
        np.testing.assert_array_equal(choice,experiment.inputs.array(s['choose098']))
        for row in range(nq):
            for key,value in v.items():
                if key in core.SHARED_SCORE_FIELDS:expected=scores[0][key];actual=value
                elif key in core.RAGGED_SCORE_FIELDS:
                    begin,end=offsets[row:row+2];expected=scores[int(choice[row])][key][begin:end];actual=value[begin:end]
                else:expected=scores[int(choice[row])][key][row];actual=value[row]
                np.testing.assert_array_equal(actual,expected);comparisons+=1
        assert experiment.inverse_core.inverse(v)['budgets'].shape==(nq,4)
    immutable(folder/'registrations/public-dev-metadata-v1.json',dict(datasets={'openalex-denseon':dict(groups=saved['groups'])}))
    injected(experiment.readout,ROOT=folder,MASTER=master,validated_case=lambda s,n:(c,reg))(2,n)
    gate=read(c['gate']);assert len(gate['records'])==6 and all(v['budget_checks']['exact_parent'] for v in gate['records'])
    assert {v['arm'] for v in gate['records'] if v['can_authorize_transfer']}==set(core.SOURCE_ARMS)
    routine=injected(experiment.diagnostic_routine,case=lambda s,n:c)(2,n);assert routine.__code__ is experiment.previous.previous_diagnostics.run.__code__
    reader=routine.__globals__['read'];assert reader(c['scores'])['scores']['owner_only']==result['scores'][core.PARENTS[0]]
    for b in result['scores'].values():
        s=reader(b['path']);assert s['arrays']['map_top15_reference_positions']==s['arrays']['retrieval_top15_reference_positions']
    return dict(synthetic_parent_row_array_comparisons=comparisons,full_crossfit_route_score_gate_publication=True,all6_inverse_budgets_verified=True,
        fresh_direct_scoring_witnesses_verified=True,undefined_conditional_recall_preserved=True,diagnostic_function_and_aliases_verified=True)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();experiment.baseline.validate()
    assert not experiment.MASTER.exists() and not experiment.QUAL.exists() and not experiment.BASE.exists()
    intent=read(experiment.INTENT);assert intent['policies']==core.POLICIES and intent['gates']==experiment.GATES
    independent=core_oracles();contexts={};cases=[];actual_queries=actual_checks=0
    for support,n in experiment.CASES:
        c=experiment.case(support,n);x=experiment.context(support,n);contexts[(support,n)]=x;cases.append(dict(key=c['key'],context=x))
        window=read(c['window_routes']);parents=[experiment.loaded(window['arms'][a]) for a in ['optional_mass095','optional_mass098']];bulk=experiment.loaded(window['arms']['bulk12_replay'])
        groups=experiment.inputs.array(x['calibration_groups']);old=read(x['r60_routes']['path']);old_scores=read(x['r60_scores']['path'])
        parent_values=[experiment.loaded(read(x['score_parents'][a]['path'])['arrays']) for a in core.PARENTS]
        for policy in core.POLICIES[:4]:
            if policy['arm']=='worst195':old=read(x['r65_routes']['path']);old_scores=read(x['r65_scores']['path'])
            choice,_=core.choose(policy,parents[0]['selected_score_mass'],parents[1]['selected_score_mass'],parents[0]['request_count'],parents[1]['request_count'],bulk['request_count'],groups)
            np.testing.assert_array_equal(choice,experiment.inputs.array(old['choices'][policy['arm']]));actual_queries+=len(choice)
            for observed,expected in [(core.splice_routes(*parents,choice),experiment.loaded(old['arms'][policy['arm']])),(core.splice_scores(*parent_values,choice),experiment.loaded(read(old_scores['scores'][policy['arm']]['path'])['arrays']))]:
                for key,value in observed.items():np.testing.assert_array_equal(value,expected[key]);actual_checks+=1
    with tempfile.TemporaryDirectory(prefix='r66-qualification-',dir=ROOT/'data') as temp:synthetic=synthetic_publication(Path(temp))
    budget=dict(exact_parent=True,maximum_payload_ratio=1.,mean_request_ratio=2.,maximum_requests=8,maximum_fold_request_ratio=2.,all_calibrations_feasible=True)
    paired=dict(crossfit195=dict(mean=[0.]*6,ci95=[[0.]*6,[.01]*6]));assert all(experiment.checks(paired,budget).values());boundary_checks=0
    for key,value in [('exact_parent',False),('maximum_payload_ratio',1.00001),('mean_request_ratio',2.00001),('maximum_requests',9),('maximum_fold_request_ratio',2.00001),('all_calibrations_feasible',False)]:
        assert not all(experiment.checks(paired,dict(budget,**{key:value})).values());boundary_checks+=1
    for j in range(6):
        changed=json.loads(json.dumps(paired));changed['crossfit195']['ci95'][0][j]=-.002001
        assert not all(experiment.checks(changed,budget).values());boundary_checks+=1
    for field in ['mean','ci95']:
        changed=json.loads(json.dumps(paired))
        if field=='mean':changed['crossfit195'][field][5]=-.001001
        else:changed['crossfit195'][field][0][5]=-.001001
        assert not all(experiment.checks(changed,budget).values());boundary_checks+=1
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
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs and identifier.startswith('r66-');assert MODULE+'.tail_risk_windows' in spec['argv']
        jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])))
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture,context=lambda s,n:contexts[(int(s),int(n))])
    for s,n in experiment.CASES:stage(s,n)
    assert len(jobs)==18;outputs=[p for j in jobs.values() for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for s,n in experiment.CASES:
        c=experiment.case(s,n);prefix='r66-'+c['key'];assert str(c['routes']) in jobs[prefix+'-score']['dependencies']
        assert str(c['parent_scores']) in jobs[prefix+'-score']['dependencies'] and str(experiment.GROUPS) in jobs[prefix+'-route']['dependencies']
    before=(len(stored),len(jobs))
    def no_transfer(path):return dict(transfer_admitted=False) if str(path)==str(experiment.BASE/'transfer-admitted.json') else fake_read(path)
    rejected(lambda:injected(stage,read=no_transfer)(4,1000000));assert before==(len(stored),len(jobs))
    for eligible in [False,True]:
        published={};staged=[];decision=dict(transfer_admitted=eligible,registration=fake_bind(experiment.MASTER))
        def reader(path):return decision if str(path)==str(experiment.BASE/'transfer-admitted.json') else fake_read(path)
        experiment.numerical_adapter(experiment.previous.advance,validate=lambda:None,read=reader,bind=fake_bind,stage=lambda s,n:staged.append((s,n)),immutable=lambda p,v:published.update({str(p):v}))()
        assert staged==(experiment.CASES[1:] if eligible else []) and len(published)==1
        gate=dict(master=fake_bind(experiment.MASTER),any_source_candidate_passed=eligible,
            records=[dict(arm='worst195',gate_passed=True,can_authorize_transfer=False),dict(arm=core.SOURCE_ARMS[0],gate_passed=eligible,can_authorize_transfer=True)])
        def gate_reader(path):return gate if str(path)==str(experiment.case(*experiment.CASES[0])['gate']) else fake_read(path)
        decisions={};experiment.numerical_adapter(experiment.previous.close_initial,validate=lambda:None,read=gate_reader,bind=fake_bind,immutable=lambda p,v:decisions.update({str(p):v}))()
        d=next(iter(decisions.values()));assert d['transfer_admitted']==eligible and d['passing_candidates']==([core.SOURCE_ARMS[0]] if eligible else [])
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),intent=bind(experiment.INTENT),
        bound_sources=[bind(p) for p in experiment.numerical_sources()],cases=cases,independent_core_checks=independent,synthetic_publication=synthetic,
        actual_existing_control_query_choices=actual_queries,actual_existing_control_array_checks=actual_checks,
        numeric_gate_boundary_checks=boundary_checks,submitted_virtual_jobs=len(jobs),both_conditional_dispatch_branches=True,
        passing_diagnostic_cannot_admit_transfer=True,new_output_namespace_and_metadata_checked=True,
        no_new_actual_tail_mean_choices_or_retrieval_outcomes_computed=True,no_real_queue_written=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R66 qualification passed',actual_queries,'existing control choices;',len(jobs),'virtual jobs',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
