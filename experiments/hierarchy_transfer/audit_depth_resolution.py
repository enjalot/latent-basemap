"""Whole independent audit of nested routing, source search, scores and costs."""
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_resolution_math import PREFIX, PART16, N, Q, BUDGETS, Inputs, bytes_guard
from report_metric import export


def complete(a,root):
    r=a.receipt(root)
    for path,digest in r.get('bindings',{}).items():a.bind(path,digest)
    for name,digest in r.get('files',{}).items():a.bind(root/name,digest)
    return r


def stage(a,name):
    root=H/name;a.bind(root/'terminal.json');t=read(root/'terminal.json')
    assert t['status']=='complete' and t['returncode']==0 and t['worker_exited']
    a.bind(root/'summary.json',t['summary_sha256']);s=read(root/'summary.json')
    return root,s,t


def source_witness(local,queries,neighbors,cosine,self_positions=None):
    ref=np.asarray(local,np.float64);ref=ref/np.linalg.norm(ref,axis=1,keepdims=True)
    q=np.asarray(queries,np.float64);q=q/np.linalg.norm(q,axis=1,keepdims=True)
    exact=q@ref.T;credits=[];maximum=0.
    if self_positions is not None:exact[np.arange(len(q)),self_positions]=-np.inf
    for row,nn,cos in zip(exact,neighbors,cosine):
        cutoff=np.partition(row,-30)[-30]
        strict={int(i) for i in np.flatnonzero(row>cutoff+1e-12)}
        boundary=sum(abs(float(row[i])-float(cutoff))<=1e-12 for i in nn)
        credit=(sum(int(i) in strict for i in nn)+min(boundary,30-len(strict)))/30
        credits.append(credit);maximum=max(maximum,max(abs(float(row[i])-float(c)) for i,c in zip(nn,cos)))
    assert min(credits)>=.98 and math.fsum(credits)/len(credits)>=.995
    assert maximum<=1e-12
    return dict(rows=len(q),minimum_credit=min(credits),mean_credit=math.fsum(credits)/len(credits),maximum_cosine_error=maximum)


def scalar_geometry(points,route,truth,scores):
    chosen=np.unique(np.linspace(0,Q-1,32).astype(int));maximum=0.
    ip,ids,mass=truth
    for query in chosen:
        refs=np.arange(N) if route is None else np.flatnonzero(route[:N]==route[N+query])
        lo,hi=ip[query:query+2]
        if not len(refs):
            np.testing.assert_array_equal(scores[query],0);continue
        distance=np.sqrt(np.sum((np.asarray(points[refs],np.float64)-np.asarray(points[N+query],np.float64))**2,axis=1))
        for j,requested in enumerate(BUDGETS):
            budget=min(requested,len(refs));cutoff=float(np.partition(distance,budget-1)[budget-1])
            epsilon=8*np.finfo(float).eps*max(1.,cutoff)
            below=int(np.count_nonzero(distance<=cutoff-epsilon)) if cutoff>=epsilon else 0
            border=int(np.count_nonzero(distance<=cutoff+epsilon))-below
            share=(budget-below)/border
            terms=[]
            for global_id,weight in zip(ids[lo:hi],mass[lo:hi]):
                position=int(np.searchsorted(refs,global_id))
                if position<len(refs) and refs[position]==global_id:
                    value=float(distance[position]);credit=1. if value<=cutoff-epsilon else share if value<=cutoff+epsilon else 0.
                    terms.append(float(weight)*credit)
            expected=math.fsum(terms)/15;maximum=max(maximum,abs(expected-float(scores[query,j])))
    assert maximum<=1e-13
    return dict(witnesses=chosen.tolist(),score_cells=len(chosen)*4,maximum_error=maximum)


def verify_costs(a,key,dimension,record):
    large=complete(a,H/'large-maps-v1'/key);oldlocal=complete(a,H/'backbone-hierarchy-maps-v1'/key/PART16)
    oldflat=complete(a,H/'backbone-hierarchy-flat-v1'/key)
    newlocal=complete(a,H/(PREFIX+'maps-v1')/key);newflat=complete(a,H/(PREFIX+'flat-v1')/key)
    base=complete(a,H/'backbone-hierarchy-evaluation-v1'/key);le=complete(a,H/'large-evaluation-v1'/key)
    parent=[large['fits']['flat263long']];first=[x['fit'] for x in oldlocal['fits']];second=[x['fit'] for x in newlocal['windows']]
    assert len(first)==16 and len(second)==64
    for nodes in [first,second]:assert sum(n['rows'] for n in nodes)==393216 and all(n['epochs']==100 for n in nodes)
    p=le['maps']['flat263-long']['projection_seconds'];u=base['fine_projection_seconds'];v=record['projection_seconds']['local64']
    specs={
        'fine16':(parent+first,1,1,393216,u),
        'fine64_route_only':(parent+first,1,1,393216,u),
        'fine64_refit':(parent+second,1,1,393216,v),
        'policy16':(parent+first,2,2,655360,p+u),
        'policy64':(parent+second,2,2,655360,p+v),
        'policy_three':(parent+first+second,3,3,1048576,p+u+v),
        'flat413':([oldflat['fit']],1,1,N,base['flat_projection_seconds']),
        'flat563':([newflat['fit']],1,1,N,record['projection_seconds']['flat563'])}
    assert set(specs)==set(record['full_recipe_costs']);checks=0
    for label,(nodes,levels,passes,support,seconds) in specs.items():
        cost=record['full_recipe_costs'][label];assert nodes==cost['original_fit_records']
        route=int(label not in ['flat413','flat563'])
        expected=dict(fit_row_epochs=sum(n['rows']*n['epochs'] for n in nodes),fit_calls=len(nodes),
            fit_schedule_edge_checks=sum(n['directed_edges_after_pruning']*n['epochs'] for n in nodes),
            recorded_fit_call_seconds=math.fsum(n['seconds'] for n in nodes),query_placement_passes=passes,
            recorded_full_panel_placement_seconds=seconds,reference_coordinate_levels=levels,support_coordinate_bytes=support*dimension*4,
            reference_coordinate_route_bytes=N*(4*dimension*levels+route),query_coordinate_route_bytes=Q*(4*dimension*levels+route),route_bytes_per_reference=route)
        for field,value in expected.items():assert abs(value-cost[field])<=max(1e-10,abs(value)*1e-14),(label,field);checks+=1
        for field in ['isolated_source_search_seconds','isolated_end_to_end_wall_seconds','source_index_embedding_metadata_bytes']:
            assert cost[field] is None;checks+=1
        if label=='fine64_route_only':assert cost['new_local_source_whole_case_seconds_nonadditive'] is None
    return checks


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs()
    intent_path=H/(PREFIX+'intent-v1.json');a.bind(intent_path);intent=read(intent_path)
    resources=[];stages={}
    for label in ['parents','source','maps','flat','evaluation']:
        root,s,t=stage(a,PREFIX+label+'-v1');stages[label]=(root,s)
        assert {(r['name'],r['dimension']) for r in s['cases']}=={(n,d) for n in intent['panels'] for d in intent['dimensions']}
        assert len(s['cases'])==8
        resource=t['resources'];assert resource['peak_group_RSS_bytes']<=16*2**30
        assert resource['minimum_available_host_bytes']>=16*2**30
        assert min(resource['minimum_free_bytes'].values())>=150*2**30
        assert resource['peak_GPU_bytes']<=30e9 and resource['last_allocated_campaign_bytes']<=80*2**30
        resources.append(dict(stage=label,terminal_sha256=a.bind(root/'terminal.json'),seconds=t['seconds'],resources=resource))
    root,summary=stages['evaluation'];contrasts=[];cohorts=[];coverage_rows=[];transition_rows=[];motion_rows=[];costs=[];case_checks=[]
    for case in summary['cases']:
        guard();name=case['name'];dimension=case['dimension'];key=f'{name}-{dimension}d';folder=root/key
        a.bind(folder/'complete.json',case['receipt_sha256']);r=complete(a,folder)
        source=H/(PREFIX+'source-v1')/key;sr=complete(a,source)
        parent=H/(PREFIX+'parents-v1')/key;pr=complete(a,parent)
        maps=H/(PREFIX+'maps-v1')/key;mr=complete(a,maps)
        assert mr['source_receipt_sha256']==a.bind(source/'complete.json')
        assert mr['parent_receipt_sha256']==sr['parent_receipt_sha256']==a.bind(parent/'complete.json')
        for label in ['source','parents','maps','flat']:
            stage_record=next(c for c in stages[label][1]['cases'] if c['name']==name and c['dimension']==dimension)
            a.bind(stages[label][0]/key/'complete.json',stage_record['receipt_sha256'])
        owner=a.array(parent,'owner64.i16.npy',pr)
        owner16=a.array(H/'backbone-hierarchy-parents-v1'/key/PART16,'owner.i16.npy')
        np.testing.assert_array_equal(owner//4,owner16)
        route64=a.array(source,'route64.u8.npy',sr)
        old=H/'backbone-hierarchy-evaluation-v1'/key;oldr=complete(a,old)
        route16=a.array(old,'route.u8.npy',oldr);np.testing.assert_array_equal(route64//4,route16)
        search=H/'large-source-search-v1'/name;gr=complete(a,search)
        global_nn=a.array(search,'nearest-support.i32.npy',gr);labels=owner[global_nn[:,:15]]
        encoded=labels+64*np.arange(N+Q,dtype=np.int64)[:,None]
        histogram=np.bincount(encoded.ravel(),minlength=64*(N+Q)).reshape(N+Q,64)
        offset=4*route16.astype(np.int64);counts=np.take_along_axis(histogram,offset[:,None]+np.arange(4),axis=1)
        np.testing.assert_array_equal(a.array(source,'child-votes.i16.npy',sr),counts)
        np.testing.assert_array_equal(route64,offset+counts.argmax(1))
        del histogram,encoded,labels,global_nn
        training=H/'training-panels-v1'/name;train=a.array(training,'vectors.f32.npy',mmap=True)
        roles=H/'evaluation-panels-v1'/name;rr=complete(a,roles)
        refs=a.array(roles,'reference-vectors.f32.npy',rr,mmap=True);queries=a.array(roles,'query-vectors.f32.npy',rr,mmap=True)
        source_checks=[];core_seen=np.zeros(N,np.uint8)
        for window in range(64):
            part=source/f'w{window:02d}';wr=complete(a,part);assert wr==sr['windows'][window]
            assert mr['windows'][window]['graph_receipt_sha256']==a.bind(part/'complete.json')
            core=a.array(parent,f'w{window:02d}-core.i32.npy',pr);ids=a.array(parent,f'w{window:02d}-ids.i32.npy',pr)
            assert len(core)==4096 and len(ids)==len(np.unique(ids))==6144
            assert np.all(owner[core]==window);core_seen[core]+=1;np.testing.assert_array_equal(ids[:4096],core)
            assert wr['window_ids_sha256']==a.bind(parent/f'w{window:02d}-ids.i32.npy')
            graph=wr['graph_qualification'];assert graph['minimum_recall']>=.98 and graph['mean_recall']>=.995
            positions=a.array(part,'assigned-positions.i32.npy',wr)
            np.testing.assert_array_equal(positions,np.flatnonzero(route64==window))
            local=train[ids];row=(window*97)%6144
            nn=a.array(part,'neighbors.i32.npy',wr,mmap=True);cos=a.array(part,'cosine.f64.npy',wr,mmap=True)
            source_checks.append(source_witness(local,local[row:row+1],nn[row:row+1],cos[row:row+1],[row]))
            if len(positions):
                placement=wr['placement_qualification'];assert placement['mean_recall']>=.995 and placement['min_recall']>=.98
                witnesses=[]
                for select in [np.flatnonzero(positions<N),np.flatnonzero(positions>=N)]:
                    if len(select):witnesses.append(int(select[len(select)//2]))
                vectors=np.stack([refs[positions[z]] if positions[z]<N else queries[positions[z]-N] for z in witnesses])
                nn=a.array(part,'nearest.i32.npy',wr,mmap=True);cos=a.array(part,'support-cosine.f64.npy',wr,mmap=True)
                source_checks.append(source_witness(local,vectors,nn[witnesses],cos[witnesses]))
        assert np.all(core_seen==1)
        truthroot=H/'source-search-v1'/name;tr=complete(a,truthroot)
        assert gr['unchanged_truth_receipt_sha256']==sha(truthroot/'complete.json')
        truth=[a.array(truthroot,f,tr) for f in ['truth-indptr.i64.npy','truth-indices.i32.npy','truth-weights.f64.npy']]
        ip,ids,mass=truth;cv16=a.array(folder,'source-coverage16.f64.npy',r);cv64=a.array(folder,'source-coverage64.f64.npy',r)
        for q in range(Q):
            lo,hi=ip[q:q+2]
            for route,actual in [(route16,cv16),(route64,cv64)]:
                expected=math.fsum(float(weight) for idx,weight in zip(ids[lo:hi],mass[lo:hi]) if route[idx]==route[N+q])/15
                assert abs(expected-actual[q])<=1e-13
        assert np.all(cv64<=cv16+1e-13)
        scores={label:a.array(folder,label+'-recall.f64.npy',r) for label in r['full_recipe_costs']}
        large=H/'large-evaluation-v1'/key;lr=complete(a,large)
        parent_scores=a.array(large,'flat263-long-recall.f64.npy',lr)
        direct=[('fine16',a.array(old,'per-view-raw.f32.npy',oldr),route16),
                ('fine64_route_only',a.array(old,'per-view-raw.f32.npy',oldr),route64),
                ('fine64_refit',a.array(folder,'per-view64-raw.f32.npy',r),route64),
                ('flat563',a.array(folder,'flat563-projected.f32.npy',r),None),
                ('flat413',a.array(old,'flat413-long-projected.f32.npy',oldr),None)]
        geometry=[scalar_geometry(points,route,truth,scores[label]) for label,points,route in direct]
        geometry.append(scalar_geometry(a.array(large,'flat263-long-projected.f32.npy',lr),None,truth,parent_scores))
        np.testing.assert_array_equal(scores['fine16'][:,:2],a.array(old,'fine263-recall.f64.npy',oldr))
        oldlocal=complete(a,H/'backbone-hierarchy-maps-v1'/key/PART16)
        q16=a.array(old,'per-view-raw.f32.npy',oldr)[N:]
        q64=a.array(folder,'per-view64-raw.f32.npy',r)[N:]
        parentquery=a.array(large,'flat263-long-projected.f32.npy',lr)[N:]
        training_parent=a.array(H/'large-maps-v1'/key,'flat263-long.f32.npy').astype(np.float64)
        centered=training_parent-training_parent.mean(0)
        radius=math.sqrt(math.fsum(float(v) for v in np.einsum('ij,ij->i',centered,centered))/N)
        assert abs(radius-r['query_motion']['radius'])<1e-12
        motion=[]
        for q in range(Q):
            first=oldlocal['fits'][int(route16[N+q])]['alignment'];second=mr['windows'][int(route64[N+q])]['alignment']
            point16=first['scale']*q16[q].astype(np.float64)@np.asarray(first['rotation'])+np.asarray(first['offset'])
            point64=second['scale']*q64[q].astype(np.float64)@np.asarray(second['rotation'])+np.asarray(second['offset'])
            motion.append([math.dist(point64,point16)/radius,math.dist(point16,parentquery[q])/radius,math.dist(point64,parentquery[q])/radius])
        np.testing.assert_allclose(a.array(folder,'query-level-shifts.f64.npy',r),motion,rtol=2e-13,atol=2e-13)
        np.testing.assert_allclose(r['query_motion']['quantiles'],np.quantile(motion,[0,.1,.5,.9,.95,1],axis=0),rtol=2e-13,atol=2e-13)
        for j,label in enumerate(['64_to16','16_to_parent','64_to_parent']):
            values=np.asarray(motion)[:,j]
            motion_rows.append(dict(representation=name,dimension=dimension,transition=label,
                median=float(np.quantile(values,.5)),p90=float(np.quantile(values,.9)),p95=float(np.quantile(values,.95)),
                maximum=float(values.max()),parent_training_RMS_radius=radius))
        sources={**scores,'parent263':parent_scores}
        for policy in ['policy16','policy64','policy_three']:
            definitions=intent['arms'][policy]
            for j,definition in enumerate(definitions):
                label,budget=definition.split('@');assert int(budget)==BUDGETS[j]
                np.testing.assert_array_equal(scores[policy][:,j],sources[label][:,j])
            for j,t in enumerate(r['transitions'][policy]):
                difference=[float(row[j+1])-float(row[j]) for row in scores[policy]]
                assert t['from_budget']==BUDGETS[j] and t['to_budget']==BUDGETS[j+1]
                assert abs(t['mean_delta']-math.fsum(difference)/Q)<2e-13
                assert t['loss_fraction']==sum(x < -1e-13 for x in difference)/Q
                np.testing.assert_allclose(t['quantiles'],np.quantile(difference,[0,.05,.5,.95,1]),rtol=0,atol=2e-13)
                transition_rows.append(dict(representation=name,dimension=dimension,policy=policy,from_budget=t['from_budget'],to_budget=t['to_budget'],delta_pp=100*t['mean_delta'],query_loss_fraction=t['loss_fraction']))
        inf=r['inference'];cols=inf['contrasts'];assert [{k:c[k] for k in ['candidate','control','budget']} for c in cols]==intent['contrasts']
        delta=a.array(folder,'query-delta.f64.npy',r);replicates=a.array(folder,'paired-bootstrap-delta.f64.npy',r)
        assert delta.shape==(Q,32) and replicates.shape==(20000,32)
        bounds=np.quantile(replicates,[.025/32,1-.025/32],axis=0).T
        assert inf['bootstrap']['family_size']==32 and inf['bootstrap']['seed']==intent['inference']['seed']
        rng=np.random.default_rng(intent['inference']['seed']);draws=0
        for begin in range(0,20000,128):
            sample=rng.integers(Q,size=(min(128,20000-begin),Q))
            for draw in sorted({0,127,128,9999,19999}.intersection(range(begin,begin+len(sample)))):
                expected=[math.fsum(delta[sample[draw-begin],j])/Q for j in range(32)]
                np.testing.assert_allclose(replicates[draw],expected,rtol=0,atol=2e-13);draws+=1
        assert draws==5
        for j,c in enumerate(cols):
            b=BUDGETS.index(c['budget']);np.testing.assert_array_equal(delta[:,j],scores[c['candidate']][:,b]-scores[c['control']][:,b])
            mean=math.fsum(delta[:,j])/Q;assert abs(mean-c['delta'])<2e-13
            np.testing.assert_allclose(bounds[j],c['conditional_family_adjusted95_interval'],atol=2e-13,rtol=0)
            assert c['loss_fraction']==sum(v < -1e-13 for v in delta[:,j])/Q
            assert c['gain_fraction']==sum(v > 1e-13 for v in delta[:,j])/Q
            contrasts.append(dict(representation=name,dimension=dimension,candidate=c['candidate'],control=c['control'],budget=c['budget'],delta_pp=100*mean,CI_low_pp=100*bounds[j,0],CI_high_pp=100*bounds[j,1],query_loss_fraction=c['loss_fraction'],original_family_size=32))
        families=a.array(roles,'query-family.npy',rr);assert len(np.unique(families))==Q
        cr=complete(a,H/'cohorts-v1'/name);a.bind(H/'cohorts-v1'/name/'labels.json',cr['files']['labels.json'])
        axes=read(H/'cohorts-v1'/name/'labels.json');boundary=a.array(H/'static-evaluation-v2'/key,'query-boundary.bool.npy')
        axes['boundary']=np.where(boundary,'boundary','interior');assert set(axes)==set(inf['cohorts'])
        for axis,labels in axes.items():
            labels=np.asarray(labels);grouped=inf['cohorts'][axis];eligible=[]
            assert set(grouped['groups'])==set(np.unique(labels))
            for label,group in grouped['groups'].items():
                mask=labels==label;size=int(mask.sum());assert size==group['queries'] and group['eligible']==(size>=40)
                means=[math.fsum(delta[mask,j])/size for j in range(32)]
                np.testing.assert_allclose(group['delta_means'],means,rtol=0,atol=2e-13)
                if size>=40:eligible.append(means)
                for j,c in enumerate(cols):cohorts.append(dict(representation=name,dimension=dimension,axis=axis,group=label,queries=size,eligible=size>=40,candidate=c['candidate'],control=c['control'],budget=c['budget'],delta_pp=100*means[j]))
            assert set(grouped['unassessable_groups'])=={label for label,g in grouped['groups'].items() if not g['eligible']}
            for field,values in [('eligible_macro',np.mean(eligible,axis=0) if eligible else None),('worst_eligible',np.min(eligible,axis=0) if eligible else None)]:
                if values is None:assert grouped[field] is None
                else:np.testing.assert_allclose(grouped[field],values,rtol=0,atol=2e-13)
        cost_checks=verify_costs(a,key,dimension,r)
        costs.extend(dict(representation=name,dimension=dimension,recipe=label,**cost) for label,cost in r['full_recipe_costs'].items())
        for label,coverage in [('fine16',cv16),('fine64_route_only',cv64),('fine64_refit',cv64)]:
            for j,budget in enumerate(BUDGETS):
                coverage_rows.append(dict(representation=name,dimension=dimension,arm=label,budget=budget,
                    outside_view_loss_percent=100*float((1-coverage).mean()),inside_view_miss_percent=100*float((coverage-scores[label][:,j]).mean()),recall_percent=100*float(scores[label][:,j].mean())))
        case_checks.append(dict(case=key,independent_source_witnesses=source_checks,independent_geometry=geometry,
                                all_nested_routes_checked=N+Q,all_query_coverage_cells=Q*2,independent_query_motion_cells=Q*3,
                                independent_bootstrap_draws=draws,independent_cost_cells=cost_checks))
        write(out/'progress.json',dict(status='whole_depth_audit',utc=now(),complete=len(case_checks),total=8))
    assert len(contrasts)==256 and len(costs)==64 and len(transition_rows)==72
    for filename,rows in [('all-contrasts.csv',contrasts),('all-cohorts.csv',cohorts),('view-loss-components.csv',coverage_rows),('all-transitions.csv',transition_rows),('all-query-motion.csv',motion_rows)]:export(out/filename,rows)
    write(out/'full-recipe-costs.json',costs);write(out/'case-checks.json',case_checks);write(out/'execution-resources.json',resources);write(out/'bindings.json',a.bindings)
    files={name:sha(out/name) for name in ['all-contrasts.csv','all-cohorts.csv','view-loss-components.csv','all-transitions.csv','all-query-motion.csv','full-recipe-costs.json','case-checks.json','execution-resources.json']}
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=8,contrasts=256,cohort_rows=len(cohorts),cost_records=64,transition_rows=72,
        independent_geometric_score_cells=sum(g['score_cells'] for c in case_checks for g in c['independent_geometry']),
        maximum_geometric_error=max(g['maximum_error'] for c in case_checks for g in c['independent_geometry']),
        independent_source_rows=sum(g['rows'] for c in case_checks for g in c['independent_source_witnesses']),
        source_minimum_credit=min(g['minimum_credit'] for c in case_checks for g in c['independent_source_witnesses']),
        independent_cost_cells=sum(c['independent_cost_cells'] for c in case_checks),
        verified_bindings=len(a.bindings),bindings_sha256=sha(out/'bindings.json'),files=files,artifact_bytes=bytes_guard(),
        fresh_query_access=False,completed_fresh_nomination_changed=False,
        scope='Whole exploratory development audit. All256contrasts and original32-contrast case families retained. More fits and placement levels are fully charged. No new significance family, ranking or production promotion.'))


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
