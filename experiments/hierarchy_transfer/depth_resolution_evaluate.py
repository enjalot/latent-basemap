"""Project fixed depth arms and evaluate every frozen development comparison."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from projection import project
from scaled_math import placement_check, timing_gate
from score_math import map_recall, audit
from followup_stats import analyze
from depth_resolution_math import PREFIX, PART16, N, Q, BUDGETS, SEED, Inputs, columns, contrasts, routed_scores, bytes_guard


def recipe_costs(a, key, dimension, source_record, map_record, flat_record,
                 baseline_record, parent_evaluation, local_seconds, flat_seconds):
    old=a.receipt(H/'large-maps-v1'/key)
    oldlocal=a.receipt(H/'backbone-hierarchy-maps-v1'/key/PART16)
    oldflat=a.receipt(H/'backbone-hierarchy-flat-v1'/key)
    parent=old['fits']['flat263long'];local16=[x['fit'] for x in oldlocal['fits']]
    local64=[x['fit'] for x in map_record['windows']]
    assert len(local16)==16 and len(local64)==64
    assert sum(x['row_epochs'] for x in local16)==sum(x['row_epochs'] for x in local64)==150*N
    parent_seconds=parent_evaluation['maps']['flat263-long']['projection_seconds']
    local16_seconds=baseline_record['fine_projection_seconds']
    specs={
        'fine16':([parent]+local16,1,1,1.5*N,local16_seconds),
        'fine64_route_only':([parent]+local16,1,1,1.5*N,local16_seconds),
        'fine64_refit':([parent]+local64,1,1,1.5*N,local_seconds),
        'policy16':([parent]+local16,2,2,2.5*N,parent_seconds+local16_seconds),
        'policy64':([parent]+local64,2,2,2.5*N,parent_seconds+local_seconds),
        'policy_three':([parent]+local16+local64,3,3,4*N,parent_seconds+local16_seconds+local_seconds),
        'flat413':([oldflat['fit']],1,1,N,baseline_record['flat_projection_seconds']),
        'flat563':([flat_record['fit']],1,1,N,flat_seconds)}
    result={}
    for label,(fits,levels,passes,support,seconds) in specs.items():
        route=int(label not in ['flat413','flat563'])
        result[label]=dict(fit_row_epochs=sum(x['row_epochs'] for x in fits),fit_calls=len(fits),
            fit_schedule_edge_checks=sum(x['directed_edges_after_pruning']*x['epochs'] for x in fits),
            recorded_fit_call_seconds=sum(x['seconds'] for x in fits),query_placement_passes=passes,
            recorded_full_panel_placement_seconds=seconds,reference_coordinate_levels=levels,
            support_coordinate_bytes=int(support)*dimension*4,
            reference_coordinate_route_bytes=N*(levels*dimension*4+route),query_coordinate_route_bytes=Q*(levels*dimension*4+route),
            route_bytes_per_reference=route,nested_child_route_implies_parent_route=label=='policy_three',
            original_fit_records= fits, isolated_source_search_seconds=None,isolated_end_to_end_wall_seconds=None,
            source_index_embedding_metadata_bytes=None,
            new_local_source_whole_case_seconds_nonadditive=source_record['seconds'] if label in ['fine64_refit','policy64','policy_three'] else None,
            scope='Inherited fits counted once per recipe. Fit-call and placement sums are recorded shared-host observations, not isolated deployment forecasts. Search indexes, source vectors, common IDs, metadata and view directories excluded from coordinate payload. Fine-only recipes still require the parent fit and global source search. Three-level one-byte route encodes the original16 ancestor.')
    for label,epochs,calls in [('policy16',413,17),('policy64',413,65),('policy_three',563,81),('flat413',413,1),('flat563',563,1)]:
        assert result[label]['fit_row_epochs']==epochs*N and result[label]['fit_calls']==calls
    return result


def one(name,dimension,output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):return inner(name,dimension,Path(output))


def inner(name,dimension,out):
    tick=time.monotonic();key=f'{name}-{dimension}d';root=out/key;root.mkdir();a=Inputs()
    source=H/(PREFIX+'source-v1')/key;sr=a.receipt(source)
    maps=H/(PREFIX+'maps-v1')/key;mr=a.receipt(maps)
    flat=H/(PREFIX+'flat-v1')/key;fr=a.receipt(flat)
    assert mr['source_receipt_sha256']==sha(source/'complete.json')
    old=H/'backbone-hierarchy-evaluation-v1'/key;oldr=a.receipt(old)
    large=H/'large-evaluation-v1'/key;lr=a.receipt(large)
    search=H/'large-source-search-v1'/name;gr=a.receipt(search)
    truthroot=H/'source-search-v1'/name;tr=a.receipt(truthroot)
    assert gr['unchanged_truth_receipt_sha256']==sha(truthroot/'complete.json')
    assert sr['original_global_source_receipt_sha256']==sha(search/'complete.json')
    assert sr['role_receipt_sha256']==gr['role_receipt_sha256']==sha(H/'evaluation-panels-v1'/name/'complete.json')
    truth=[a.array(truthroot,f,tr) for f in ['truth-indptr.i64.npy','truth-indices.i32.npy','truth-weights.f64.npy']]
    route16=a.array(old,'route.u8.npy',oldr);route64=a.array(source,'route64.u8.npy',sr)
    np.testing.assert_array_equal(route64//4,route16)
    original=a.array(old,'per-view-raw.f32.npy',oldr)
    scores={};witnesses={};coverages={}
    for label,route in [('fine16',route16),('fine64_route_only',route64)]:
        scores[label],coverages[label],witnesses[label]=routed_scores(original,route,truth)
    np.testing.assert_array_equal(scores['fine16'][:,:2],a.array(old,'fine263-recall.f64.npy',oldr))
    np.testing.assert_array_equal(coverages['fine16'],a.array(old,'source-route-coverage.f64.npy',oldr))
    fine64=np.empty((N+Q,dimension),np.float32);seen=np.zeros(N+Q,np.uint8)
    aligned_query64=np.empty((Q,dimension),np.float64);placement=[];local_seconds=0.
    for window in range(64):
        guard();part=source/f'w{window:02d}';wr=a.receipt(part)
        assert wr==sr['windows'][window] and mr['windows'][window]['graph_receipt_sha256']==sha(part/'complete.json')
        positions=a.array(part,'assigned-positions.i32.npy',wr)
        np.testing.assert_array_equal(positions,np.flatnonzero(route64==window))
        fixed=a.array(maps,f'w{window:02d}-raw.f32.npy',mr)
        nn=a.array(part,'nearest.i32.npy',wr);cos=a.array(part,'support-cosine.f64.npy',wr)
        chosen,expected,check=placement_check(fixed,nn,cos)
        start=time.monotonic()
        points=project(fixed,nn,cos,batch=256,parallel=True) if len(nn) else np.empty((0,dimension),np.float32)
        local_seconds+=time.monotonic()-start
        np.testing.assert_array_equal(points[chosen],expected)
        fine64[positions]=points;seen[positions]+=1
        qmask=positions>=N;qids=positions[qmask]-N;t=mr['windows'][window]['alignment']
        aligned_query64[qids]=t['scale']*points[qmask].astype(np.float64)@np.asarray(t['rotation'])+np.asarray(t['offset'])
        placement.append(dict(window=window,canary=check,production_witnesses_bitexact=True))
        write(root/'progress.json',dict(status='depth64_projection',utc=now(),complete=window+1,total=64))
    assert np.all(seen==1) and np.isfinite(fine64).all()
    scores['fine64_refit'],coverages['fine64_refit'],witnesses['fine64_refit']=routed_scores(fine64,route64,truth)
    np.testing.assert_array_equal(coverages['fine64_refit'],coverages['fine64_route_only'])
    assert np.all(coverages['fine64_refit']<=coverages['fine16']+1e-13)
    fixed=a.array(flat,'flat563.f32.npy',fr)
    nn=a.array(search,'nearest-support.i32.npy',gr);cos=a.array(search,'support-cosine.f64.npy',gr)
    chosen,expected,check=placement_check(fixed,nn,cos)
    def progress(done,total):write(root/'progress.json',dict(status='flat563_projection',utc=now(),complete=done,total=total))
    start=time.monotonic();flatpoints=project(fixed,nn,cos,batch=256,parallel=True,progress=progress);flat_seconds=time.monotonic()-start
    np.testing.assert_array_equal(flatpoints[chosen],expected)
    scores['flat563'],flat_ties=map_recall(flatpoints[:N],flatpoints[N:],*truth,workers=2,budgets=BUDGETS)
    witnesses['flat563']=audit(flatpoints[:N],flatpoints[N:],*truth,scores['flat563'],count=32,budgets=BUDGETS)
    parent_scores=a.array(large,'flat263-long-recall.f64.npy',lr)
    scores['flat413']=a.array(old,'flat413_long-recall.f64.npy',oldr)
    scores['policy16']=np.column_stack([scores['fine16'][:,0],parent_scores[:,1:]])
    np.testing.assert_array_equal(scores['policy16'],a.array(old,'backbone_fine15-recall.f64.npy',oldr))
    scores['policy64']=np.column_stack([scores['fine64_refit'][:,0],parent_scores[:,1:]])
    scores['policy_three']=np.column_stack([scores['fine64_refit'][:,0],scores['fine16'][:,1],parent_scores[:,2:]])
    delta=contrasts(scores);assert delta.shape==(Q,32)
    np.testing.assert_allclose((scores['fine64_route_only']-scores['fine16'])+(scores['fine64_refit']-scores['fine64_route_only']),
                               scores['fine64_refit']-scores['fine16'],rtol=0,atol=1e-15)
    for label,values in scores.items():np.save(root/f'{label}-recall.f64.npy',values)
    for f,values in [('per-view64-raw.f32.npy',fine64),('flat563-projected.f32.npy',flatpoints),
                     ('query-delta.f64.npy',delta),('source-coverage16.f64.npy',coverages['fine16']),('source-coverage64.f64.npy',coverages['fine64_refit'])]:np.save(root/f,values)
    inference=analyze(name,key,delta,columns(),SEED,root)
    for col,record in enumerate(inference['contrasts']):
        record['loss_fraction']=float(np.mean(delta[:,col]<-1e-13));record['gain_fraction']=float(np.mean(delta[:,col]>1e-13))
    # Coordinates align only after insertion. Transition distances use transforms
    # fitted to training rows; query quality never fits or chooses a transform.
    parent_points=a.array(large,'flat263-long-projected.f32.npy',lr)
    parentroot=H/'backbone-hierarchy-parents-v1'/key;pr=a.receipt(parentroot)
    parent=a.array(parentroot,'parent263.f32.npy',pr).astype(np.float64)
    radius=float(np.sqrt(np.mean(np.sum((parent-parent.mean(0))**2,axis=1))))
    oldmaps=H/'backbone-hierarchy-maps-v1'/key/PART16;om=a.receipt(oldmaps)
    aligned_query16=np.empty((Q,dimension),np.float64)
    for window in range(16):
        qids=np.flatnonzero(route16[N:]==window);t=om['fits'][window]['alignment']
        aligned_query16[qids]=t['scale']*original[N+qids].astype(np.float64)@np.asarray(t['rotation'])+np.asarray(t['offset'])
    shifts=np.column_stack([np.linalg.norm(aligned_query64-aligned_query16,axis=1)/radius,
                            np.linalg.norm(aligned_query16-parent_points[N:],axis=1)/radius,
                            np.linalg.norm(aligned_query64-parent_points[N:],axis=1)/radius])
    np.save(root/'query-level-shifts.f64.npy',shifts)
    transitions={}
    for label in ['policy16','policy64','policy_three']:
        change=np.diff(scores[label],axis=1)
        transitions[label]=[dict(from_budget=x,to_budget=y,mean_delta=float(change[:,j].mean()),
                                loss_fraction=float(np.mean(change[:,j]<-1e-13)),quantiles=np.quantile(change[:,j],[0,.05,.5,.95,1]).tolist())
                            for j,(x,y) in enumerate(zip(BUDGETS[:-1],BUDGETS[1:]))]
    costs=recipe_costs(a,key,dimension,sr,mr,fr,oldr,lr,local_seconds,flat_seconds)
    record=dict(status='complete',utc=now(),name=name,dimension=dimension,references=N,queries=Q,
        seconds=time.monotonic()-tick,inference=inference,transitions=transitions,full_recipe_costs=costs,
        score_means={label:values.mean(0).tolist() for label,values in scores.items()},
        source_coverage_means={label:float(value.mean()) for label,value in coverages.items()},
        source_coverage64_never_exceeds_coverage16=True,original16_scores_bitexact=True,
        ordered_decomposition_additive=True,placement=placement,flat_placement_canary=check,flat_ties=flat_ties,
        geometric_witnesses=witnesses,projection_seconds=dict(local64=local_seconds,flat563=flat_seconds),
        query_motion=dict(columns=['64_to16','16_to_parent','64_to_parent'],normalization='parent training RMS radius',
                          radius=radius,quantiles=np.quantile(shifts,[0,.1,.5,.9,.95,1],axis=0).tolist()),
        bindings=a.bindings,files={p.name:sha(p) for p in root.glob('*.npy')},fresh_roles_read=False,
        scope='All specified exploratory comparisons on original exposed queries. Refit given restriction changes support, graph, initialization context and optimization together; it is not an isolated optimizer effect. Policy transitions are discrete retrieval budgets, not continuous camera zoom. Cost matching is row-epochs only;65/81fits and2/3placements remain explicit.')
    write(root/'complete.json',record);bytes_guard()
    return dict(name=name,dimension=dimension,seconds=record['seconds'],receipt_sha256=sha(root/'complete.json'))


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/(PREFIX+'intent-v1.json'));write(out/'intent.json',intent)
    assert intent['contrasts']==columns()
    for stage in ['parents','source','maps','flat']:
        root=H/(PREFIX+stage+'-v1');t=read(root/'terminal.json')
        assert t['status']=='complete' and t['summary_sha256']==sha(root/'summary.json')
    cases=[(n,d) for n in intent['panels'] for d in intent['dimensions']]
    records=[one(*cases[0],str(out))]
    gate=timing_gate(records[0]['seconds'],sum(d/2 for _,d in cases[1:]),2,3600)
    write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate))
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,n,d,str(out)) for n,d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result());write(out/'progress.json',dict(status='depth_evaluation',utc=now(),complete=len(records),total=len(cases)))
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=records,
                                  specified_contrasts=256,first_case_timing_gate=gate,artifact_bytes=bytes_guard(),fresh_query_access=False))


if __name__=='__main__':run()
