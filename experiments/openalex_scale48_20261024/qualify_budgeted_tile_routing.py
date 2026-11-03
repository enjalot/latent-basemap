"""Independent graph/context, route, exact scorer and admission checks for R40."""
from .common import *
from . import budgeted_tile_routing as experiment
from . import budgeted_tile_routing_core as core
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


def oracle(graph,owners,anchors,leaves):
    def neighborhood(i):
        found=[]
        for j in graph[i]:
            if int(j)!=i and int(j) not in found:found.append(int(j))
            if len(found)==15:return found
        raise AssertionError('short neighborhood')
    result={k:np.zeros(leaves) for k in ['all','boundary','reciprocal_boundary']}
    counts=dict(boundary_pair_fraction=0,reciprocal_pair_fraction=0,reciprocal_boundary_pair_fraction=0,
        empty_boundary_anchor_fraction=0,empty_reciprocal_boundary_anchor_fraction=0)
    requested=list(map(int,anchors))
    for anchor in anchors:
        neighbors=neighborhood(int(anchor));requested+=neighbors
        crossing=[b for b in neighbors if owners[b]!=owners[anchor]]
        reciprocal=[b for b in neighbors if int(anchor) in neighborhood(b)]
        both=[b for b in crossing if b in reciprocal]
        for kind,rows in [('all',neighbors),('boundary',crossing),('reciprocal_boundary',both)]:
            hist=np.zeros(leaves)
            if rows:
                for row in rows:hist[owners[row]]+=1
                hist/=len(rows)
            else:hist[owners[anchor]]=1
            result[kind]+=hist/15
        counts['boundary_pair_fraction']+=len(crossing)/225
        counts['reciprocal_pair_fraction']+=len(reciprocal)/225
        counts['reciprocal_boundary_pair_fraction']+=len(both)/225
        counts['empty_boundary_anchor_fraction']+=float(not crossing)/15
        counts['empty_reciprocal_boundary_anchor_fraction']+=float(not both)/15
    counts.update(graph_rows_requested=len(requested),unique_graph_rows_requested=len(set(requested)))
    return result,counts


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    boundary.validate();experiment.localparent.validate();cq=read(experiment.corequalification.QUAL)
    assert cq['status']=='passed' and cq['core']==bind(core.__file__)
    intent=read(experiment.INTENT)
    assert intent['gates']==experiment.GATES and intent['policies']==core.POLICIES and intent['source_candidates']==experiment.SOURCE_ARMS
    rng=np.random.default_rng(39025);n=128;owners=np.repeat(np.arange(8),16)
    random=np.stack([rng.choice(np.delete(np.arange(n),i),15,replace=False) for i in range(n)])
    cyclic=(np.arange(n)[:,None]+np.arange(1,16))%n
    symmetric=(np.arange(n)[:,None]+np.r_[np.arange(1,8),-np.arange(1,8),64])%n
    isolated=np.stack([np.delete(np.arange((i//16)*16,(i//16+1)*16),i%16) for i in range(n)])
    self_columns=np.c_[random[:,:5],np.arange(n),random[:,5:]]
    duplicate_columns=np.c_[random[:,:5],random[:,3],random[:,5:]]
    graph_cases=[random,cyclic,symmetric,isolated,self_columns,duplicate_columns]
    context_checks=0
    for graph in graph_cases:
        for anchors in [np.arange(15),np.arange(0,120,8),rng.choice(n,15,replace=False)]:
            actual,stats=core.local_context(graph,owners,anchors,8);expected,detail=oracle(graph,owners,anchors,8)
            for key in actual:np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=4e-16)
            for key in detail:np.testing.assert_allclose(stats[key],detail[key],rtol=0,atol=4e-16)
            again,again_stats=core.local_context(graph,owners,anchors.copy(),8)
            for key in actual:np.testing.assert_array_equal(actual[key],again[key])
            assert stats==again_stats;context_checks+=1
    for graph in [self_columns,duplicate_columns]:np.testing.assert_array_equal(core.local.nonself(graph,np.arange(n)),random)
    assert core.local_context(cyclic,owners,np.arange(15),8)[1]['reciprocal_pair_fraction']==0
    assert core.local_context(symmetric,owners,np.arange(15),8)[1]['reciprocal_pair_fraction']==1
    iso,detail=core.local_context(isolated,owners,np.arange(15),8)
    for value in iso.values():np.testing.assert_array_equal(value,np.r_[1.,np.zeros(7)])
    assert detail['empty_boundary_anchor_fraction']==detail['empty_reciprocal_boundary_anchor_fraction']==1
    bad=random.copy();bad[0,1]=-1
    short=random.copy();short[0,1]=short[0,0]
    for graph in [bad,short,random[:,:14],random.astype(float)]:rejected(lambda graph=graph:core.local.nonself(graph,np.arange(15)))
    rejected(lambda:core.local.nonself(random,np.array([n])))
    rejected(lambda:core.local_context(random,owners,np.zeros(15,np.int64),8))
    rejected(lambda:core.local_context(random,owners,np.arange(15),0))
    counts,train=boundary.core.coarse_counts(random,owners,8);transition,_=boundary.core.boundary_operator(counts)
    tree=previous.core.tree_state(previous.qualification.fixture(8),np.arange(1,9)*64)
    for anchors in [np.arange(0,120,8),np.arange(15),np.arange(15,30)]:
        spreads,_=core.local_context(random,owners,anchors,8);ao=owners[anchors]
        for query_owner in np.unique(ao):
            route,solver=core.route(tree,ao,query_owner,train,transition,spreads,64)
            baseline,_=previous.core.mark(ao,query_owner,tree['populations'],12,8)
            p=np.bincount(ao,minlength=8)/15
            for policy in core.POLICIES:
                kind=policy['kind'];spread=p if kind=='baseline' else spreads['boundary']
                scores=(1-policy['alpha'])*p+policy['alpha']*spread
                value=route[policy['arm']];chosen=value['marked_leaves']
                if kind!='budget':
                    def priority(leaf):
                        first=next((j for j,v in enumerate(ao) if v==leaf),15)
                        return (-scores[leaf],tree['populations'][leaf],first,leaf)
                    expected=[query_owner]+sorted([j for j in range(8) if j!=query_owner],key=priority)[:len(baseline)-1]
                    np.testing.assert_array_equal(chosen,expected)
                else:
                    budget=int(tree['populations'][baseline].sum());remaining=budget-int(tree['populations'][query_owner])
                    expected=core.canonical_utility(baseline,scores)
                    others=[j for j in range(8) if j!=query_owner and scores[j]>0]
                    if remaining:
                        for count in range(8):
                            for subset in itertools.combinations(others,count):
                                rounded=sum((int(tree['populations'][j])*policy['units']+remaining-1)//remaining for j in subset)
                                if rounded<=policy['units']:expected=max(expected,core.canonical_utility(np.array([query_owner,*subset]),scores))
                    np.testing.assert_allclose(core.canonical_utility(chosen,scores),expected,rtol=0,atol=4e-16)
                    assert value['loaded_references']<=budget and len(chosen)<=8
                np.testing.assert_array_equal(previous.core.covered_leaves(tree,value['window_nodes']),np.sort(chosen))
                assert value['extra_reference_count']==0 and value['loaded_references']==sum(tree['populations'][j] for j in chosen)
    contexts={};cases=[];control_arrays=0
    for support,count in experiment.CASES:
        x=experiment.context(support,count);contexts[(support,count)]=x;c=experiment.case(support,count)
        op=boundary.operator_path(support)
        cases.append(dict(key=c['key'],source_support_rows=support*1000000,reference_count=count,inputs=x['bindings'],
            operator=bind(op),parent_routes=bind(c['parent_routes']),parent_reference_metrics=previous.reference_metrics(c)))
    x=contexts[experiment.CASES[0]];c=experiment.case(*experiment.CASES[0]);parent=read(c['parent_routes'])
    op=read(boundary.operator_path(2));transition=experiment.inputs.array(op['arrays']['transition'])
    train=experiment.inputs.array(op['arrays']['training_populations'])
    nodes=[dict(v,children=v.get('children',[])) for v in x['partition']['geometry']['nodes']]
    tree=previous.core.tree_state(nodes,x['populations'])
    stored_controls={a:{k:experiment.inputs.array(b) for k,b in parent['arms'][a].items()} for a in ['bulk12_replay','local_boundary025','local_boundary050']}
    graph=experiment.inputs.array(x['bindings']['training_graph']['indices']);owners_actual=experiment.inputs.array(x['bindings']['training_owner'])
    actual_anchors=experiment.inputs.array(x['bindings']['anchors'])
    control_route=injected(core.route,POLICIES=core.POLICIES[:3])
    for row in range(4096):
        local_spread,_=core.local_context(graph,owners_actual,actual_anchors[row],512)
        result,solver=control_route(tree,x['anchor_owners'][row],int(x['owner'][1000000+row]),train,transition,local_spread,1000000/512)
        assert solver=={}
        for arm,v in result.items():
            source_arm={'bulk12_replay':'bulk12_replay','local_boundary025_replay':'local_boundary025','local_boundary050_replay':'local_boundary050'}[arm];old=stored_controls[source_arm]
            for key,value in v.items():
                if key=='window_nodes':
                    begin,end=old['window_node_offsets'][row:row+2];expected=old['window_node_ids'][begin:end]
                elif key in ['loaded_leaves','marked_leaves']:expected=np.flatnonzero(old[key][row]);value=np.sort(value)
                else:expected=old[key][row]
                np.testing.assert_array_equal(value,expected);control_arrays+=1
            assert old['marked_leaf_count'][row]==old['loaded_leaf_count'][row]==len(v['loaded_leaves'])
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
        c=experiment.case(support,count);prefix='r40-'+c['key'];route=jobs[prefix+'-route'];score=jobs[prefix+'-score']
        assert str(c['routes']) in score['dependencies'] and str(c['control_score']) in score['dependencies'] and str(c['local025_score']) in score['dependencies'] and str(c['local050_score']) in score['dependencies']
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
    assert all(experiment.gate_checks(pair,1.,8).values())
    for bad,ratio,leaves in [(dict(pair,mean=[0.]*5+[.002999]),1,8),
        (dict(pair,ci95=[[-.002]*5+[0.],[.002]*5+[.01]]),1,8),(pair,1.000001,8),(pair,1,9)]:
        assert not all(experiment.gate_checks(bad,ratio,leaves).values())
    for key in range(5):
        lows=[-.002]*5+[.000001];lows[key]=-.0020001;bad=dict(pair,ci95=[lows,pair['ci95'][1]])
        assert not all(experiment.gate_checks(bad,1,8).values())
    f,changes=experiment.score_adapter()
    assert changes=={'baseline_identity':1,'owner_only':1,'tile_score':1,'window-scores/bulk-window-routing':1,
        'original_owner_only_all_arrays_replayed':2,'R31 exact restricted scores':1,'two_local_control_replays':1},changes
    n=512;nq=3;references=rng.uniform(0,1,(n,2));queries=rng.uniform(.01,.12,(nq,2));references[3:7]=references[2]
    ri=rng.permutation(n).astype(np.int64)+100;qi=np.array([9999,9997,9998],np.int64)
    ro=np.repeat(np.arange(8),64);tree=previous.core.tree_state(previous.qualification.fixture(8),np.bincount(ro))
    anchors=np.array([[0]*5+[1]*4+[2]*3+[3]*2+[4],[0]*6+[2]*5+[4]*4,[0]*8+[7]*7])
    small_transition=np.full((8,8),1/7);np.fill_diagonal(small_transition,0)
    with tempfile.TemporaryDirectory(prefix='r40-qualification-',dir=ROOT/'data') as tmp:
        folder=Path(tmp);saved=experiment.save_arrays(folder,dict(references=references,queries=queries,ids=np.r_[ri,qi],
            order=np.arange(n),starts=np.arange(0,n+1,64)))
        masks={a:np.zeros((nq,8),bool) for a in core.ARMS}
        for row in range(nq):
            spread,_=core.local_context(random,owners,np.arange(row,row+15),8)
            result,solver=core.route(tree,anchors[row],0,np.arange(1,9),small_transition,spread,n/8)
            for a,v in result.items():masks[a][row,v['loaded_leaves']]=True
        # Deliberately distinct eligible unions isolate scorer wiring from selection logic,
        # whose complete pipeline controls were replayed on actual frozen routes above.
        for i,arm in enumerate(core.ARMS):
            masks[arm][:]=False
            for row in range(nq):masks[arm][row,[0,1+(i+row)%7]]=True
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
            control_score=controls['bulk12_replay'],local025_score=controls['local_boundary025_replay'],
            local050_score=controls['local_boundary050_replay'],scores=folder/'scores.json')
        truth_arrays=dict(offsets=offsets,ids=ri[positions],weights=weights)
        truth_meta=dict(query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
        pipeline=injected(f,ROOT=folder,validated_case=lambda s,n:(c,reg),_load_truth_panel=lambda p:(truth_meta,truth_arrays))
        pipeline(2,n);index=read(c['scores'])
        assert set(index['scores'])==set(core.ARMS)
        assert set(index['original_bulk12_all_arrays_replayed'])==set(read(controls['bulk12_replay'])['arrays'])
        for arm in core.ARMS[1:3]:assert set(index['original_local_boundary_controls_replayed'][arm])==set(read(controls[arm])['arrays'])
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
    immutable(experiment.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(experiment.__file__),
        intent=bind(experiment.INTENT),core_qualification=bind(experiment.corequalification.QUAL),bound_sources=[bind(p) for p in experiment.numerical_sources()],cases=cases,
        independent_scalar_context_oracles=context_checks,stable_nonself_dedup_and_reciprocity_verified=True,
        isolated_and_asymmetric_graph_fallbacks_verified=True,invalid_fixtures_rejected=7,
        actual_initial_control_query_replays=12288,actual_control_array_checks=control_arrays,
        mandatory_owner_variable_count_hard_payload_stable_ties_disjoint_covers_verified=True,
        submitted_job_calls=len(calls),unique_jobs=len(jobs),all_four_current_support_reference_identities_verified=True,
        persisted_json_registration_and_false_transfer_gate_checked=True,all9_gate_boundaries_checked=True,
        scoring_adapter_changes=changes,exact_masked_worker_oracles=checked,explicit_self_exclusion_cases=7,
        serial_reversed_single_and_spawned_workers_identical=True,full_synthetic_score_publication_and_three_control_replays=True,seven_distinct_unions_per_synthetic_query=True,
        diagnostic_baseline_alias_and_original_numerical_code_verified=True,
        unchanged_positions_and_density_bound=True,all_seven_arms_in_all_conditional_cells=True,
        no_real_queue_written=True,no_new_actual_routes_or_evaluation_truth_opened=True,completed_utc=now()))
    print('R40 qualified:360coreDPfixtures,12288actual control routes,21distinct exact masked cases,full synthetic publisher,17virtual jobs.',flush=True)


if __name__=='__main__':run()
