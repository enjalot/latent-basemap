"""R60 literal shadow prices and cross-fitted full-pipeline qualification."""
from .common import *
from . import shadow_price_windows as experiment
from . import shadow_price_windows_core as core
from .queue_phase_v11 import injected
from .query_window_fusion_checks import rejected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import tempfile
import time


def literal_calibration(u0,u1,r0,r1,bulk,target):
    du=np.asarray(u1)-np.asarray(u0);dr=np.asarray(r1)-np.asarray(r0);capacity=float(target*int(sum(bulk)))
    if sum(r0)>capacity:return None,False
    prices=sorted(set([0.]+[float(np.nextafter(float(a)/int(b),np.inf)) for a,b in zip(du,dr) if a>0 and b>0]))
    for price in prices:
        cost=sum(int(b) if float(gain)>float(price)*int(extra) else int(a) for gain,extra,a,b in zip(du,dr,r0,r1))
        if cost<=capacity:return price,True
    raise AssertionError('No feasible calibration price')


def core_oracles():
    rng=np.random.default_rng(60026);calibrations=permutations=isolation=0
    for trial in range(64):
        n=128;u0=rng.uniform(0,.7,n);u1=u0+rng.uniform(0,.2,n);r0=rng.integers(1,5,n);r1=r0+rng.integers(0,4,n);bulk=rng.integers(1,5,n)
        u0[:6]=0;u1[:6]=[0,.004,.008,.012,.012,.02];r0[:6]=1;r1[:6]=[1,2,3,2,2,1]
        groups=np.repeat(np.arange(n//2),2);folds=core.folds(groups);assert len(set(folds))==4
        for target in [.5,1.,1.95,1.975,2.,10.]:
            expected,feasible=literal_calibration(u0,u1,r0,r1,bulk,target);result=core.calibrate(u0,u1,r0,r1,bulk,target)
            assert result['price']==expected and result['feasible']==feasible;calibrations+=1
        for p in core.POLICIES:
            choices,detail=core.choose(p,u0,u1,r0,r1,bulk,groups);order=rng.permutation(n)
            reordered,again=core.choose(p,u0[order],u1[order],r0[order],r1[order],bulk[order],groups[order]);np.testing.assert_array_equal(reordered,choices[order]);permutations+=1
            assert detail['calibrations']==again['calibrations']
            for record in detail['calibrations']:
                fold=record['fold'];test=folds==fold if fold>=0 else np.ones(n,bool);train=~test if fold>=0 else test
                price,feasible=literal_calibration(u0[train],u1[train],r0[train],r1[train],bulk[train],p['target_ratio'])
                assert record['price']==price and record['feasible']==feasible
                expected=[bool(gain>0 and extra==0) if price is None else float(gain)>float(price)*int(extra) for gain,extra in zip((u1-u0)[test],(r1-r0)[test])]
                np.testing.assert_array_equal(choices[test],expected);calibrations+=1
            if p['kind']=='crossfit':
                changed=u1.copy();changed[folds==0]=u0[folds==0]+.25
                _,altered=core.choose(p,u0,changed,r0,r1,bulk,groups)
                before=detail['calibrations'][0];after=altered['calibrations'][0]
                for key in ['price','capacity','selected_requests','selected_ratio','candidate_price_count','predecessor_requests']:assert before[key]==after[key]
                assert all(r['family_disjoint'] for r in detail['calibrations']);isolation+=1
    for f in [lambda:core.calibrate([.2],[.1],[1],[2],[1],1.95),lambda:core.calibrate([.1],[.2],[2],[1],[1],1.95),
              lambda:core.calibrate([.1],[.2],[1],[2],[0],1.95),lambda:core.calibrate([.1],[.2],[1],[2],[1],np.nan),
              lambda:core.choose(core.POLICIES[2],[.1],[.2],[1],[2],[1],[0])]:rejected(f)
    return dict(literal_calibration_enumerations=calibrations,query_permutation_replays=permutations,evaluation_fold_price_isolation_checks=isolation,
        equal_breakpoints_ties_zero_cost_gains_infeasible_baselines_and_empty_folds_checked=True,invalid_inputs_rejected=5)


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
        assert Path(result['scores'][p['arm']]['path']).is_relative_to(folder/'window-scores/shadow-price-windows')
        assert s['identity']['placement']=='shadow_price_windows_'+p['arm'] and s['calibration']==route['calibrations'][p['arm']]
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
    experiment.numerical_adapter(experiment.previous.readout,ROOT=folder,MASTER=master,validated_case=lambda s,n:(c,reg))(2,n)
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
    threadpool_limits(1);start=time.monotonic();experiment.previous.validate()
    assert not experiment.MASTER.exists() and not experiment.QUAL.exists()
    intent=read(experiment.INTENT);assert intent['policies']==core.POLICIES and intent['gates']==experiment.GATES
    independent=core_oracles();cases=[];contexts={};actual_checks=actual_queries=0
    for support,n in experiment.CASES:
        c=experiment.case(support,n);assert not c['folder'].exists();x=experiment.context(support,n);contexts[(support,n)]=x
        cases.append(dict(key=c['key'],context=x));route=read(c['parent_routes']);window=read(c['window_routes']);route=dict(route,index=window['index'])
        assert set(core.folds(experiment.inputs.array(x['calibration_groups'])))==set(range(4))
        for p in core.POLICIES[:2]:
            s=read(x['score_parents'][p['arm']]['path']);v=experiment.loaded(s['arrays']);choice=np.full(len(v['recall']),bool(p['parent']))
            verify=injected(experiment.previous.verify_witnesses,witness_rows=lambda c:np.linspace(0,len(c)-1,16,dtype=int).tolist())
            result=verify(route,p,v,choice);actual_checks+=result['array_comparisons'];actual_queries+=len(result['rows'])
    with tempfile.TemporaryDirectory(prefix='r60-qualification-',dir=ROOT/'data') as temp:synthetic=synthetic_publication(Path(temp))
    # Numeric gates are exactly the frozen R59 function and dictionary.
    assert experiment.GATES==experiment.previous.GATES
    assert experiment.numerical_adapter(experiment.previous.readout).__code__ is experiment.previous.readout.__code__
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
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs and identifier.startswith('r60-');assert MODULE+'.shadow_price_windows' in spec['argv']
        jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])))
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture,context=lambda s,n:contexts[(int(s),int(n))])
    for s,n in experiment.CASES:stage(s,n)
    assert len(jobs)==18;outputs=[p for j in jobs.values() for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for s,n in experiment.CASES:
        c=experiment.case(s,n);prefix='r60-'+c['key'];assert str(c['routes']) in jobs[prefix+'-score']['dependencies']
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
            records=[dict(arm='batch195',gate_passed=True,can_authorize_transfer=False),dict(arm=core.SOURCE_ARMS[0],gate_passed=eligible,can_authorize_transfer=True)])
        def gate_reader(path):return gate if str(path)==str(experiment.case(*experiment.CASES[0])['gate']) else fake_read(path)
        decisions={};experiment.numerical_adapter(experiment.previous.close_initial,validate=lambda:None,read=gate_reader,bind=fake_bind,immutable=lambda p,v:decisions.update({str(p):v}))()
        d=next(iter(decisions.values()));assert d['transfer_admitted']==eligible and d['passing_candidates']==([core.SOURCE_ARMS[0]] if eligible else [])
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),intent=bind(experiment.INTENT),
        bound_sources=[bind(p) for p in experiment.numerical_sources()],cases=cases,independent_core_checks=independent,synthetic_publication=synthetic,
        actual_parent_control_queries=actual_queries,actual_parent_control_array_checks=actual_checks,all_four_parent_identity_and_original_owner_checks=True,
        original_gate_numerical_function_unchanged=True,numeric_gate_boundary_checks=boundary_checks,submitted_virtual_jobs=len(jobs),both_conditional_dispatch_branches=True,
        passing_same_batch_control_cannot_admit_transfer=True,new_output_namespace_and_metadata_checked=True,
        no_new_actual_calibration_choices_or_retrieval_outcomes_computed=True,no_real_queue_written=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R60 qualification passed',actual_queries,'actual control queries;',len(jobs),'virtual jobs',flush=True)


if __name__=='__main__':run()
