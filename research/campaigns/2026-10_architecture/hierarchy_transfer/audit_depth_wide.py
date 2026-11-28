"""Whole independent verification of the streaming million-reference extension."""
import math
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_wide_math import PREFIX, OLD, NREF, Q, BUDGETS, TRUTH, Inputs, completed, scalar_geometry, bytes_guard
from audit_depth_resolution import complete, source_witness, verify_costs
from projection import project
from report_metric import export


def wide_costs(a, key, dimension, r, main, local, flat, wide):
    checks = verify_costs(a, key, dimension, main)
    wr = complete(a, H/'wide-evaluation-v2'/key)
    fine = complete(a, H/'hierarchy-wide-extension-evaluation-v2'/key/'fine263long')
    p = wr['global_checks']['large_flat263long']['extra_projection_seconds']
    u, v = fine['projection_seconds'], local['sum_placement_call_seconds']
    extras = {'fine16':u,'fine64_route_only':u,'fine64_refit':v,'policy16':p+u,'policy64':p+v,
              'policy_three':p+u+v,'flat413':wide['flat_checks']['projection_seconds'],'flat563':flat['projection_seconds']}
    name=key.rsplit('-',1)[0]
    gs=complete(a,H/'wide-source-v2'/name);oldgs=complete(a,H/'large-source-search-v1'/name)
    for label, cost in r['full_recipe_costs'].items():
        original = main['full_recipe_costs'][label]
        for field, value in original.items():
            if field not in ['recorded_full_panel_placement_seconds','reference_coordinate_route_bytes','scope']:
                assert cost[field] == value, (label, field); checks += 1
        expected = dict(reference_coordinate_route_bytes=NREF*(4*dimension*original['reference_coordinate_levels']+original['route_bytes_per_reference']),
                        original_prefix_and_query_placement_seconds=original['recorded_full_panel_placement_seconds'],
                        extra_reference_placement_seconds=extras[label],
                        recorded_full_panel_placement_seconds=original['recorded_full_panel_placement_seconds']+extras[label],
                        shared_original_global_source_stage_seconds_nonadditive=oldgs['seconds'],
                        shared_extra_global_source_stage_seconds_nonadditive=gs['seconds'])
        for field,value in expected.items():assert abs(cost[field]-value)<=max(1e-10,abs(value)*1e-14);checks+=1
        for field, value in [('additional_local_source_window_call_seconds_nonadditive',local['source_seconds']),
                             ('additional_local_stage_wall_seconds_nonadditive',local['seconds'])]:
            assert cost[field] == (value if label in ['fine64_refit','policy64','policy_three'] else None); checks+=1
    assert set(r['full_recipe_costs']) == set(main['full_recipe_costs'])
    return checks


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();a.bind(H/(PREFIX+'intent-v1.json'));intent=read(H/(PREFIX+'intent-v1.json'))
    mainaudit, main_summary, _ = completed(a,'depth-resolution-audit-v1')
    a.bind(mainaudit/'bindings.json',main_summary['bindings_sha256'])
    for path,digest in read(mainaudit/'bindings.json').items():a.bind(path,digest)
    resources=[];stages={}
    for label in ['local','flat','evaluation']:
        root,s,t=completed(a,PREFIX+label+'-v1');stages[label]=(root,s)
        assert len(s['cases'])==8 and {(c['name'],c['dimension']) for c in s['cases']}=={(n,d) for n in intent['panels'] for d in intent['dimensions']}
        cap=24 if label=='local' else 16;resource=t['resources']
        assert resource['peak_group_RSS_bytes']<=cap*2**30 and resource['minimum_available_host_bytes']>=16*2**30
        assert min(resource['minimum_free_bytes'].values())>=150*2**30
        assert resource['peak_GPU_bytes']<=30e9 and resource['last_allocated_campaign_bytes']<=80*2**30
        for p,digest in s.get('stage_bindings',{}).items():a.bind(p,digest)
        resources.append(dict(stage=label,terminal_sha256=a.bind(root/'terminal.json'),seconds=t['seconds'],resources=resource))
    root,summary=stages['evaluation'];contrasts=[];cohorts=[];components=[];transitions=[];costs=[];case_checks=[]
    for case in summary['cases']:
        guard();name=case['name'];dimension=case['dimension'];key=f'{name}-{dimension}d';folder=root/key
        a.bind(folder/'complete.json',case['receipt_sha256']);r=complete(a,folder)
        mainroot=H/'depth-resolution-evaluation-v1'/key;main=complete(a,mainroot)
        localroot=stages['local'][0]/key;local=complete(a,localroot)
        flatroot=stages['flat'][0]/key;flat=complete(a,flatroot)
        for mode,record in [('local',local),('flat',flat)]:
            c=next(c for c in stages[mode][1]['cases'] if c['name']==name and c['dimension']==dimension)
            a.bind(stages[mode][0]/key/'complete.json',c['receipt_sha256'])
            assert record['main_evaluation_receipt_sha256']==a.bind(mainroot/'complete.json') and record['new_fits']==0
        wideroot=H/'hierarchy-wide-extension-evaluation-v2'/key;wide=complete(a,wideroot)
        firstroot=wideroot/'fine263long';first=complete(a,firstroot)
        source=H/'wide-source-v2'/name;sr=complete(a,source)
        parents=H/'depth-resolution-parents-v1'/key;pr=complete(a,parents)
        maps=H/'depth-resolution-maps-v1'/key;mr=complete(a,maps)
        owner=a.array(parents,'owner64.i16.npy',pr)
        global_nn=a.array(source,'large-nearest.i32.npy',sr,mmap=True)
        route16=a.array(firstroot,'route.u8.npy',first);route64=a.array(localroot,'route64.u8.npy',local)
        np.testing.assert_array_equal(route64//4,route16)
        for begin in range(0,NREF+Q,65536):
            end=min(begin+65536,NREF+Q);labels=owner[global_nn[begin:end,:15]]
            encoded=labels+64*np.arange(end-begin,dtype=np.int64)[:,None]
            histogram=np.bincount(encoded.ravel(),minlength=64*(end-begin)).reshape(end-begin,64)
            ancestor=histogram.reshape(-1,16,4).sum(2).argmax(1)
            np.testing.assert_array_equal(route16[begin:end],ancestor)
            child=np.take_along_axis(histogram,4*ancestor[:,None]+np.arange(4),axis=1).argmax(1)
            np.testing.assert_array_equal(route64[begin:end],4*ancestor+child)
        oldroute=a.array(H/'depth-resolution-source-v1'/key,'route64.u8.npy')
        np.testing.assert_array_equal(route64[:OLD],oldroute[:OLD]);np.testing.assert_array_equal(route64[NREF:],oldroute[OLD:])
        points64=a.array(localroot,'per-view64-raw.f32.npy',local)
        flatpoints=a.array(flatroot,'flat563-projected.f32.npy',flat)
        for points,filename in [(points64,'per-view64-raw.f32.npy'),(flatpoints,'flat563-projected.f32.npy')]:
            original=a.array(mainroot,filename,main)
            np.testing.assert_array_equal(points[:OLD],original[:OLD]);np.testing.assert_array_equal(points[NREF:],original[OLD:])
        training=H/'training-panels-v1'/name;train=a.array(training,'vectors.f32.npy',mmap=True)
        roles=H/'wide-roles-v2'/name;rr=complete(a,roles);extra=a.array(roles,'extra-vectors.f32.npy',rr,mmap=True)
        windows=read(localroot/'window-receipts.json');assert len(windows)==64
        witnesses=[];projection_cells=0;seen=np.zeros(NREF-OLD,np.uint8)
        for window,record in enumerate(windows):
            guard();assert record['window']==window and not record['source_arrays_persisted']
            ids=a.array(parents,f'w{window:02d}-ids.i32.npy',pr)
            assert record['ids_sha256']==a.bind(parents/f'w{window:02d}-ids.i32.npy')
            positions=np.flatnonzero(route64[OLD:NREF]==window).astype(np.int32)+OLD
            assert record['positions_array_sha256']==array_sha(positions) and len(positions)==record['extra_references']
            seen[positions-OLD]+=1
            assert record['projected_array_sha256']==array_sha(points64[positions])
            chosen=np.unique(np.linspace(0,len(positions)-1,min(8,len(positions))).astype(int)) if len(positions) else np.empty(0,np.int32)
            np.testing.assert_array_equal(chosen,record['witness_relative_positions'])
            np.testing.assert_array_equal(positions[chosen],record['witness_global_positions'])
            if len(positions):
                q=record['source_qualification'];assert q['mean_recall']>=.995 and q['min_recall']>=.98 and q['max_score_error']<=1e-12
                nn=np.asarray(record['witness_nearest'],np.int32);cos=np.asarray(record['witness_cosine'],np.float64)
                assert nn.shape==cos.shape==(len(chosen),30)
                witnesses.append(source_witness(train[ids],extra[positions[chosen]-OLD],nn,cos))
                fixed=a.array(maps,f'w{window:02d}-raw.f32.npy',mr)
                independent=project(fixed,nn,cos,batch=3,parallel=False)
                np.testing.assert_array_equal(independent,points64[positions[chosen]])
                np.testing.assert_array_equal(independent,np.asarray(record['witness_projected_coordinates'],np.float32));projection_cells+=len(chosen)*dimension
                assert record['placement']['canary']['serial_batch3_parallel_batch4_bit_exact']
                assert record['placement']['canary']['public_single_query_bit_exact']
                assert record['placement']['mixed_placement']['mixed_old_new_serial_parallel_batch_bitexact']
            assert record['placement']['production_witnesses_bitexact']
        assert np.all(seen==1) and local['maximum_inflight_windows']==2 and not local['source_arrays_persisted']
        assert abs(math.fsum(w['source_seconds'] for w in windows)-local['source_seconds'])<1e-9
        assert abs(math.fsum(w['placement']['seconds'] for w in windows)-local['sum_placement_call_seconds'])<1e-9
        truth=[a.array(source,f,sr) for f in TRUTH];ip,ids,mass=truth
        cv16=a.array(folder,'source-coverage16.f64.npy',r);cv64=a.array(folder,'source-coverage64.f64.npy',r)
        for q in range(Q):
            lo,hi=ip[q:q+2]
            for route,actual in [(route16,cv16),(route64,cv64)]:
                expected=math.fsum(float(w) for idx,w in zip(ids[lo:hi],mass[lo:hi]) if route[idx]==route[NREF+q])/15
                assert abs(expected-actual[q])<=1e-13
        assert np.all(cv64<=cv16+1e-13)
        scores={label:a.array(folder,label+'-recall.f64.npy',r) for label in r['full_recipe_costs']}
        parent=a.array(wideroot,'flat263_long-recall.f64.npy',wide)
        points16=a.array(firstroot,'per-view-raw.f32.npy',first)
        direct=[('fine16',points16,route16),('fine64_route_only',points16,route64),('fine64_refit',points64,route64),
                ('flat563',flatpoints,None),('flat413',a.array(wideroot,'flat413_long-projected.f32.npy',wide),None)]
        geometry=[scalar_geometry(points,route,truth,scores[label]) for label,points,route in direct]
        geometry.append(scalar_geometry(a.array(wideroot,'flat263_long-projected.f32.npy',wide),None,truth,parent))
        np.testing.assert_array_equal(scores['fine16'][:,:2],a.array(firstroot,'fine-recall.f64.npy',first))
        np.testing.assert_array_equal(scores['policy16'],a.array(wideroot,'backbone_fine15-recall.f64.npy',wide))
        assert set(r['original_prefix_score_replays'])=={'fine16','fine64_route_only','fine64_refit','flat563'}
        assert all(x['all_original_query_scores_bitexact'] for x in r['original_prefix_score_replays'].values())
        assert r['query_motion_unchanged'] and r['main_query_motion_receipt_sha256']==a.bind(mainroot/'complete.json')
        allscores={**scores,'parent263':parent}
        for policy in ['policy16','policy64','policy_three']:
            for j,definition in enumerate(intent['arms'][policy]):
                label,budget=definition.split('@');assert int(budget)==BUDGETS[j]
                np.testing.assert_array_equal(scores[policy][:,j],allscores[label][:,j])
            for j,t in enumerate(r['transitions'][policy]):
                diff=[float(row[j+1])-float(row[j]) for row in scores[policy]]
                assert t['from_budget']==BUDGETS[j] and t['to_budget']==BUDGETS[j+1]
                assert abs(t['mean_delta']-math.fsum(diff)/Q)<2e-13 and t['loss_fraction']==sum(x < -1e-13 for x in diff)/Q
                np.testing.assert_allclose(t['quantiles'],np.quantile(diff,[0,.05,.5,.95,1]),atol=2e-13,rtol=0)
                transitions.append(dict(representation=name,dimension=dimension,policy=policy,from_budget=t['from_budget'],to_budget=t['to_budget'],delta_pp=100*t['mean_delta'],query_loss_fraction=t['loss_fraction']))
        inf=r['inference'];cols=inf['contrasts'];assert [{k:c[k] for k in ['candidate','control','budget']} for c in cols]==intent['contrasts']
        delta=a.array(folder,'query-delta.f64.npy',r);rep=a.array(folder,'paired-bootstrap-delta.f64.npy',r)
        assert delta.shape==(Q,40) and rep.shape==(20000,40)
        assert inf['bootstrap']['seed']==intent['inference']['seed'] and inf['bootstrap']['family_size']==40
        bounds=np.quantile(rep,[.025/40,1-.025/40],axis=0).T
        rng=np.random.default_rng(intent['inference']['seed']);draws=0
        for begin in range(0,20000,128):
            sample=rng.integers(Q,size=(min(128,20000-begin),Q))
            for draw in sorted({0,127,128,9999,19999}.intersection(range(begin,begin+len(sample)))):
                expected=[math.fsum(delta[sample[draw-begin],j])/Q for j in range(40)]
                np.testing.assert_allclose(rep[draw],expected,atol=2e-13,rtol=0);draws+=1
        assert draws==5
        for j,c in enumerate(cols):
            b=BUDGETS.index(c['budget']);np.testing.assert_array_equal(delta[:,j],scores[c['candidate']][:,b]-scores[c['control']][:,b])
            mean=math.fsum(delta[:,j])/Q;assert abs(mean-c['delta'])<2e-13
            np.testing.assert_allclose(bounds[j],c['conditional_family_adjusted95_interval'],atol=2e-13,rtol=0)
            assert c['loss_fraction']==sum(v < -1e-13 for v in delta[:,j])/Q and c['gain_fraction']==sum(v > 1e-13 for v in delta[:,j])/Q
            contrasts.append(dict(representation=name,dimension=dimension,candidate=c['candidate'],control=c['control'],budget=c['budget'],delta_pp=100*mean,
                                  CI_low_pp=100*bounds[j,0],CI_high_pp=100*bounds[j,1],query_loss_fraction=c['loss_fraction'],original_family_size=40))
        originalroles=H/'evaluation-panels-v1'/name;families=a.array(originalroles,'query-family.npy');assert len(np.unique(families))==Q
        cr=complete(a,H/'cohorts-v1'/name);a.bind(H/'cohorts-v1'/name/'labels.json',cr['files']['labels.json'])
        axes=read(H/'cohorts-v1'/name/'labels.json');boundary=a.array(H/'static-evaluation-v2'/key,'query-boundary.bool.npy')
        axes['boundary']=np.where(boundary,'boundary','interior');assert set(axes)==set(inf['cohorts'])
        for axis,labels in axes.items():
            labels=np.asarray(labels);grouped=inf['cohorts'][axis];eligible=[]
            assert set(grouped['groups'])==set(np.unique(labels))
            for label,group in grouped['groups'].items():
                mask=labels==label;size=int(mask.sum());assert size==group['queries'] and group['eligible']==(size>=40)
                means=[math.fsum(delta[mask,j])/size for j in range(40)]
                np.testing.assert_allclose(group['delta_means'],means,rtol=0,atol=2e-13)
                if size>=40:eligible.append(means)
                for j,c in enumerate(cols):cohorts.append(dict(representation=name,dimension=dimension,axis=axis,group=label,queries=size,eligible=size>=40,candidate=c['candidate'],control=c['control'],budget=c['budget'],delta_pp=100*means[j]))
            assert set(grouped['unassessable_groups'])=={label for label,g in grouped['groups'].items() if not g['eligible']}
            for field,values in [('eligible_macro',np.mean(eligible,axis=0) if eligible else None),('worst_eligible',np.min(eligible,axis=0) if eligible else None)]:
                if values is None:assert grouped[field] is None
                else:np.testing.assert_allclose(grouped[field],values,rtol=0,atol=2e-13)
        cost_checks=wide_costs(a,key,dimension,r,main,local,flat,wide)
        costs.extend(dict(representation=name,dimension=dimension,recipe=label,**cost) for label,cost in r['full_recipe_costs'].items())
        for label,coverage in [('fine16',cv16),('fine64_route_only',cv64),('fine64_refit',cv64)]:
            for j,budget in enumerate(BUDGETS):components.append(dict(representation=name,dimension=dimension,arm=label,budget=budget,
                outside_view_loss_percent=100*float((1-coverage).mean()),inside_view_miss_percent=100*float((coverage-scores[label][:,j]).mean()),recall_percent=100*float(scores[label][:,j].mean())))
        case_checks.append(dict(case=key,independent_geometry=geometry,source_witnesses=witnesses,independent_projection_scalar_cells=projection_cells,
                                all_nested_routes_checked=NREF+Q,all_query_coverage_cells=Q*2,old_prefix_and_query_coordinates_bitexact=True,
                                independent_bootstrap_draws=draws,independent_cost_cells=cost_checks))
        write(out/'progress.json',dict(status='whole_depth_wide_audit',utc=now(),complete=len(case_checks),total=8))
    assert len(contrasts)==320 and len(costs)==64 and len(transitions)==96 and len(components)==120
    for name,rows in [('all-contrasts.csv',contrasts),('all-cohorts.csv',cohorts),('view-loss-components.csv',components),('all-transitions.csv',transitions)]:export(out/name,rows)
    write(out/'full-recipe-costs.json',costs);write(out/'case-checks.json',case_checks);write(out/'execution-resources.json',resources);write(out/'bindings.json',a.bindings)
    files={p.name:sha(p) for p in out.iterdir() if p.name in ['all-contrasts.csv','all-cohorts.csv','view-loss-components.csv','all-transitions.csv','full-recipe-costs.json','case-checks.json','execution-resources.json']}
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=8,contrasts=320,cohort_rows=len(cohorts),cost_records=64,transition_rows=96,
        independent_geometric_score_cells=sum(g['score_cells'] for c in case_checks for g in c['independent_geometry']),maximum_geometric_error=max(g['maximum_error'] for c in case_checks for g in c['independent_geometry']),
        independent_source_rows=sum(g['rows'] for c in case_checks for g in c['source_witnesses']),source_minimum_credit=min(g['minimum_credit'] for c in case_checks for g in c['source_witnesses']),
        independent_projection_scalar_cells=sum(c['independent_projection_scalar_cells'] for c in case_checks),independent_cost_cells=sum(c['independent_cost_cells'] for c in case_checks),
        verified_bindings=len(a.bindings),bindings_sha256=sha(out/'bindings.json'),files=files,artifact_bytes=bytes_guard(),fresh_query_access=False,new_fits=0,
        scope='All320frozen development contrasts and original40-contrast case families retained. Independent routing, source/placement witnesses, exact geometry and complete cost checks. No ranking, new inference family or production promotion.'))


if __name__=='__main__':
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):run()
