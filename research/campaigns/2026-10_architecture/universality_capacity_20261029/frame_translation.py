"""Isolate the translation-removable component of seams in frozen charts."""
from .common import *
from . import hierarchy_overview_charts as parent, hierarchy_math as geometry, hierarchy_windows_v2 as spatial
from . import seam_taper as prior, frame_translation_math as math
from .jobs import spec,enqueue
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-frame-translations-v1.json'
QUAL=ROOT/'reports/hierarchy-frame-translations-qualification-v1.json'
EXPERIMENT='UC-B2-H10-frame-translations-v1'
POPULATIONS=prior.POPULATIONS
ARMS=('free','guarded')
MODELS=('free_all','guarded_all','free_window','guarded_window')
BANDWIDTH=.1


def directory(ds):return ROOT/'hierarchy'/ds/'frame-translations-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def score_seconds(pop,model):
    if model.endswith('_window'):return 600 if pop=='65536' else 2400
    return 300 if pop=='65536' else 600


def qualify():
    registry();rng=np.random.default_rng(301010)
    tree=spatial.make_tree(rng.normal(size=(4096,2)),4);edges,segments=math.adjacency(tree)
    planted=rng.normal(size=(16,2));planted-=planted.mean(0)
    a=np.zeros((len(edges),16));a[np.arange(len(edges)),edges[:,0]]=1;a[np.arange(len(edges)),edges[:,1]]=-1
    means=-a@planted
    free,_=math.offsets(edges,means,0.);assert np.allclose(free,planted,atol=1e-12,rtol=0)
    noisy=means+rng.normal(size=means.shape)*.2
    guarded,_=math.offsets(edges,noisy,1.)
    independent=np.linalg.lstsq(np.vstack([a/np.sqrt(len(edges)),np.eye(16)/4]),
        np.vstack([-noisy/np.sqrt(len(edges)),np.zeros((16,2))]),rcond=None)[0]
    assert np.allclose(guarded,independent,atol=1e-12,rtol=0)
    z=rng.normal(size=(512,2)).astype(np.float32);owner=spatial.route(z,tree,4)-16
    out=math.translate(z,owner,guarded)
    assert np.array_equal(out,math.translate(z[::-1],owner[::-1],guarded)[::-1])
    assert np.array_equal(out[:1],math.translate(z[:1],owner[:1],guarded))
    ix=np.r_[64:128,0:64,0];assert np.array_equal(out[ix],math.translate(z[ix],owner[ix],guarded.copy()))
    alt,edge,dist=math.nearest_adjacent(z,owner,edges,segments)
    assert np.array_equal(alt,math.nearest_adjacent(z[::-1],owner[::-1],edges,segments)[0][::-1])
    maximum=0.
    for label in range(16):
        base=z[owner==label].astype(np.float64);new=out[owner==label].astype(np.float64)
        if len(base)<2:continue
        before=np.linalg.norm(base-base[:1],axis=1);after=np.linalg.norm(new-new[:1],axis=1)
        maximum=max(maximum,float(np.max(np.abs(after-before))))
    assert maximum<5e-6
    exact=np.array([[0,0],[1,0],[0,1],[1,1]],np.float32);shift=math.translate(exact,np.zeros(4,np.int64),np.full((16,2),4.))
    assert np.array_equal(np.square(exact[:,None]-exact).sum(2),np.square(shift[:,None]-shift).sum(2))
    immutable(QUAL,dict(status='passed',registration=bind(REG),connected_adjacency_edges=len(edges),
        planted_free_offsets_recovered=True,guarded_offsets_match_independent_augmented_lstsq=True,
        integer_translation_distances_and_ties_exact=True,random_fp32_pair_distance_max_abs_change=maximum,
        order_singleton_mixed_duplicate_reload_exact=True,nearest_adjacent_selection_exact=True,
        scope='Numerical implementation fixtures only, not scientific replication or corpus evidence.',completed_utc=now()))


def prepare(ds):
    r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);inp=r['inputs'][ds]
    pre=read(checked(inp['preparation']));tree=dict(np.load(checked(pre['router'])))
    ids=tree['training_ids'];owner=tree['training_owner'];root=np.load(checked(read(checked(inp['global_fit']))['coordinates']))
    local=np.load(checked(read(checked(inp['local_fit']))['coordinates']));p=read(checked(inp['projection']))
    transforms=np.load(checked(p['transforms']));aligned=np.empty_like(local)
    for label in range(16):
        rows=np.flatnonzero(owner==label);aligned[rows]=(transforms['scale'][label]*local[rows].astype(np.float64)@transforms['rotation'][label]+transforms['translation'][label]).astype(np.float32)
    old=np.load(checked(p['arrays']))
    for role in ('queries','reference'):
        assert np.array_equal(geometry.interpolation(aligned,old[role+'_local_neighbors'],old[role+'_local_distances']),old[role+'_local_aligned'])
    edges,segments=math.adjacency(tree);roster=[]
    for (i,j),segment in zip(edges,segments):
        selected=[]
        for label in (i,j):
            rows=np.flatnonzero(owner==label);assert len(rows)>=128
            distance=math.segment_distance(root[rows].astype(np.float64),segment)
            selected.append(rows[np.lexsort((ids[rows],distance))[:128]])
        roster.append(np.r_[selected[0],selected[1]])
    roster=np.stack(roster);assert roster.shape==(len(edges),256)
    root64=root.astype(np.float64);computed_rms=float(np.sqrt(np.square(root64-root64.mean(0)).sum(1).mean()))
    rms=read(checked(inp['trajectory']))['root_rms'];assert rms>0 and np.isclose(rms,computed_rms,atol=1e-14,rtol=1e-14)
    ap=out/'aligned-training.npy';np.save(ap,aligned)
    rp=out/'training-roster.npz';np.savez_compressed(rp,edges=edges,segments=segments,training_positions=roster,
        training_ids=ids[roster],training_families=tree['training_families'][roster])
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,inherited=inp,
        aligned_training=bind(ap),roster=bind(rp),root_rms=rms,adjacent_pairs=len(edges),correspondence_incidences=int(roster.size),
        unique_training_points=int(len(np.unique(roster))),same_baseline_interpolation_exact=True,
        selection='128 points from each owner leaf nearest the shared overview boundary segment, Euclidean root distance and stable source-ID ties. Every positive-length adjacent edge included; no corner-only edge. Training support only.',
        scope='The same training point is independently inserted into both existing charts, excluding itself from source anchors. This does not add visible overlap membership or refit chart geometry.',completed_utc=now()))


def train(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic();r=registry();out=directory(ds);pre=read(out/'prepare.json');inp=pre['inherited']
    roster=np.load(checked(pre['roster']));edges=roster['edges'];rows=roster['training_positions'].reshape(-1)
    source,role,x=parent.atlas.support(ds);tree=np.load(checked(read(checked(inp['preparation']))['router']))
    assert parent.atlas.sha_bytes(x)==read(checked(inp['preparation']))['support_sha256']
    aligned=np.load(checked(pre['aligned_training']));before=parent.atlas.sha_bytes(aligned)
    labels=[np.repeat(edges[:,i],256) for i in (0,1)];pilot=np.linspace(0,len(rows)-1,min(512,len(rows)),dtype=np.int64)
    def lookup(ix):
        return [parent.atlas.local_search(x,np.ascontiguousarray(x[rows[ix]]),role.ids,np.ascontiguousarray(role.ids[rows[ix]]),tree['training_owner'],label[ix]) for label in labels]
    timings=[]
    for repeat in range(2):
        tick=time.monotonic();value=lookup(pilot);timings.append(time.monotonic()-tick)
        if repeat:
            for current,old in zip(value,previous):
                for a,b in zip(current,old):assert np.array_equal(a,b)
        previous=value
    forecast=4*timings[1]*len(rows)/len(pilot)+120
    immutable(out/'training-cost-admission.json',dict(status='admitted' if forecast<600-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),timing_role='Fixed512 training correspondences; both chart lookups',cold_seconds=timings[0],warm_seconds=timings[1],
        forecast_remaining_seconds=forecast,stage_seconds=600,created_utc=now()))
    assert forecast<600-(time.monotonic()-start)
    results=lookup(np.arange(len(rows)));coordinates=[geometry.interpolation(aligned,nn,dd).reshape(len(edges),256,2) for nn,dd in results]
    delta=coordinates[0].astype(np.float64)-coordinates[1].astype(np.float64);means=delta.mean(1)
    variance=np.square(delta-means[:,None]).sum(2).mean(1);baseline=np.square(delta).sum(2).mean(1)
    scales=pre['root_rms']**2;offsets={};summaries={};a=None
    for name,ridge in [('free',0.),('guarded',1.)]:
        t,a=math.offsets(edges,means,ridge);offsets[name]=t
        updated=delta+t[edges[:,0],None]-t[edges[:,1],None]
        mse=np.square(updated).sum(2).mean(1);penalty=ridge*np.square(t).sum(1).mean()
        assert mse.mean()+penalty<=baseline.mean()+1e-10
        assert mse.mean()>=variance.mean()-1e-10
        translated=math.translate(aligned,tree['training_owner'],t);shape=[]
        for label in range(16):
            left=aligned[tree['training_owner']==label].astype(np.float64);right=translated[tree['training_owner']==label].astype(np.float64)
            lc=left-left.mean(0);rc=right-right.mean(0)
            shape.append(dict(chart=label,offset_over_root_rms=(t[label]/pre['root_rms']).tolist(),
                before_rms=float(np.sqrt(np.square(lc).sum(1).mean())),after_rms=float(np.sqrt(np.square(rc).sum(1).mean())),
                before_covariance_eigenvalues=np.linalg.eigvalsh(lc.T@lc/len(lc)).tolist(),
                after_covariance_eigenvalues=np.linalg.eigvalsh(rc.T@rc/len(rc)).tolist()))
        summaries[name]=dict(ridge=ridge,training_edge_mean_squared_seam_over_root_rms2=float(mse.mean()/scales),
            root_anchor_penalty_over_root_rms2=float(penalty/scales),edge_mse_over_root_rms2=(mse/scales).tolist(),shape_checks=shape)
    assert before==parent.atlas.sha_bytes(aligned)
    op=out/'offsets.npz';np.savez_compressed(op,**offsets)
    cp=out/'training-correspondences.npz';np.savez_compressed(cp,coordinates=np.stack(coordinates),differences=delta,
        means=means,edge_irreducible_variance=variance,neighbors_i=results[0][0],distances_i=results[0][1],neighbors_j=results[1][0],distances_j=results[1][1])
    immutable(out/'fit.json',dict(status='complete',registration=bind(REG),dataset=ds,preparation=bind(out/'prepare.json'),offsets=bind(op),correspondences=bind(cp),
        training_baseline_mean_squared_seam_over_root_rms2=float(baseline.mean()/scales),
        independent_edge_translation_lower_bound_over_root_rms2=float(variance.mean()/scales),
        irreducible_training_fraction=float(variance.mean()/baseline.mean()) if baseline.mean()>0 else None,
        arms=summaries,coordinate_state_bytes=sum(v.nbytes for v in offsets.values()),source_verified_rows=source.verified_rows,
        scope='Exact quadratic optimum over chart translations at fixed rotations/scales/shapes. Edge-wise residual variance is a lower bound even with unrelated offsets for every pair. Remaining graph-cycle inconsistency and shape variation are separate; neither bounds all possible rigid or nonlinear frame changes.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def project(ds):
    start=time.monotonic();registry();out=directory(ds);pre=read(out/'prepare.json');fit=read(out/'fit.json');offset=np.load(checked(fit['offsets']))
    old=np.load(checked(read(checked(pre['inherited']['taper_projection']))['arrays']))
    arrays={k:old[k] for k in ('query_ids','query_positions','query_families','reference_ids','query_owner','reference_owner','query_boundary_margin','overview_margin','overview_last_margin')}
    timings={}
    for role in ('queries','reference'):
        owner=old['query_owner' if role=='queries' else 'reference_owner']
        for arm in ARMS:
            tick=time.monotonic();z=math.translate(old[role+'_aligned'],owner,offset[arm]);timings[role+'_'+arm]=time.monotonic()-tick;arrays[role+'_'+arm]=z
            if role=='queries':
                for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):assert np.array_equal(z[ix],math.translate(old[role+'_aligned'][ix],owner[ix],offset[arm]))
    path=out/'projection.npz';np.savez_compressed(path,**arrays);reload=np.load(path)
    for key,value in arrays.items():assert np.array_equal(value,reload[key])
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,fit=bind(out/'fit.json'),arrays=bind(path),
        parent_projection=pre['inherited']['taper_projection'],independent_arrival_checks=True,reload_exact=True,
        postplacement_seconds=timings,scope='FP64 fixed offset addition thenFP32 storage; same frozen owner and original aligned chart coordinate. Complete insertion performance is separately measured.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def dispatch(action,*args):
    from . import frame_translation_evaluate
    getattr(frame_translation_evaluate,action)(*args)


def register():
    from . import frame_translation_evaluate as evaluation,frame_translation_performance as performance,capacity_dimension,anchor_dimension
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    from datetime import datetime,timezone
    import shutil
    previous=prior.registry();inputs={}
    for ds in ('openalex','monet'):
        p=parent.directory(ds);h=prior.directory(ds)
        inputs[ds]={name:bind(path) for name,path in {'preparation':p/'prepare.json','projection':p/'projection.json',
            'global_fit':p/'global-fit.json','local_fit':p/'local-fit.json','taper_projection':h/'projection.json','trajectory':h/'trajectory.json'}.items()}
        inputs[ds]['baselines']={pop:{model:bind(h/(pop+'-'+model+'.json')) for model in ('aligned_all','aligned_window')} for pop in POPULATIONS}
        for value in inputs[ds]['baselines'].values():
            for b in value.values():assert read(checked(b))['status']=='complete'
    source_paths=list(dict.fromkeys([str(__file__),str(math.__file__),str(evaluation.__file__),str(performance.__file__),str(capacity_dimension.__file__),
        *[b['path'] for b in previous['sources']]]))
    jobs=[]
    def jobid(action,ds,args=()):return '34-frame-translation-'+action+'-'+ds+('-'+'-'.join(map(str,args)) if args else '')
    def draft(action,ds='shared',args=(),seconds=180,disk=.003,gpu=False,threads=2,outputs=(),deps=()):
        jobs.append(dict(id=jobid(action,ds,args),action=action,dataset=ds,args=list(args),seconds=seconds,disk=disk,gpu=gpu,threads=threads,
            outputs=list(map(str,outputs)),dependencies=list(deps)))
    archives=[ROOT/'archives'/f'{ds}-A4000000-w2048-d3-s42.json' for ds in inputs]
    draft('qualify',seconds=300,disk=.005,outputs=[QUAL],deps=[dict(path=str(p),status='complete') for p in archives])
    for ds in inputs:
        out=directory(ds)
        draft('prepare',ds,seconds=180,disk=.004,outputs=[out/'prepare.json'],deps=[dict(path=str(QUAL),status='passed')])
        draft('train',ds,seconds=600,disk=.02,gpu=True,threads=4,outputs=[out/'fit.json'],deps=[dict(path=str(out/'prepare.json'),status='complete')])
        draft('project',ds,seconds=180,disk=.015,outputs=[out/'projection.json'],deps=[dict(path=str(out/'fit.json'),status='complete')])
        draft('same_point',ds,seconds=600,disk=.006,gpu=True,threads=4,outputs=[out/'same-point.json'],deps=[dict(path=str(out/'fit.json'),status='complete')])
        draft('trajectory',ds,seconds=180,disk=.004,outputs=[out/'trajectory.json'],deps=[dict(path=str(out/'fit.json'),status='complete')])
        for pop in POPULATIONS:
            for model in MODELS:
                draft('score',ds,[pop,model],seconds=score_seconds(pop,model),outputs=[out/(pop+'-'+model+'.json')],deps=[dict(path=str(out/'projection.json'),status='complete')])
            draft('compare',ds,[pop],seconds=300,outputs=[out/(pop+'-contrasts.json')],
                deps=[dict(path=str(ROOT/'jobs'/jobid('score',ds,[pop,m])/'receipt.json')) for m in MODELS])
        draft('density',ds,seconds=300,outputs=[out/'density-contrasts.json'],
            deps=[dict(path=str(ROOT/'jobs'/jobid('score',ds,[p,m])/'receipt.json')) for p in POPULATIONS for m in MODELS])
        draft('movement',ds,seconds=180,outputs=[out/'movement.json'],deps=[dict(path=str(out/'projection.json'),status='complete')])
        draft('performance',ds,seconds=600,gpu=True,threads=4,outputs=[out/'performance.json'],deps=[dict(path=str(out/'projection.json'),status='complete')])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);cap=read(capacity_dimension.REG)['forecasts'];h9=read(anchor_dimension.REG)['forecasts']
        postpeak=cap['actual_campaign_gib']+2*.85+.2+.045+.15+.2
        peak=max(h9['combined_serial_peak_gib'],postpeak);assert peak<6
        assert shutil.disk_usage('/data').free/GIB-(peak-campaign_disk_used(ROOT)/GIB)>=60
        assert datetime.now(timezone.utc).timestamp()+8*3600<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parent=bind(prior.REG),sources=[bind(p) for p in source_paths],inputs=inputs,phase='larger_followup',
            question='How much seam disagreement is removable by fitting chart translations while keeping every local shape, scale, source anchor and owner fixed?',
            hypothesis='The failed taper deformed detail and introduced within-window motion. Some seam error may instead arise from inconsistent chart offsets. A frame-only fit can test that component without deformation; remaining paired residual variation bounds what translations alone can fix on its training roster.',
            design='Both datasets, existing H5 native2D overview and16overview-window charts. Keep learned coordinates and their existing training-only similarity alignment, source15 interpolation and hard ownership. No new layout fit, embedding, source relationship, membership halo or new observation collection. This is a frame diagnostic, not learned scale sharing or joint geometry training.',
            training_roster='Every leaf pair sharing a positive-length axis-aligned overview boundary; exclude corner-only contacts. Include128training rows per side closest to the boundary segment, stable source-ID ties. At most48edges/12288point incidences, otherwise stop. Same reserved65536support only. Insert each training point independently into both charts with self exclusion. The resulting two coordinates, not dev quality, define the correspondence target.',
            objective='For edge e=(i,j), d_e,p=z_i,p-z_j,p. Minimize mean_e mean_p ||d_e,p+t_i-t_j||²/Rroot² + lambda*mean_i||t_i||²/Rroot². Equal edge weighting,256incidences each. Two fixed structural arms: free lambda0 with sum_i t_i=0 gauge; guarded lambda1 anchored to the unchanged overview frame. Exact16-chart quadratic solve; no optimizer sweep or result-based lambda choice.',
            identifiability='Only translations can change. Internal Euclidean distances, area and covariance are invariant in real arithmetic; FP32 coordinate/rank/motion differences are explicitly measured. The edge-wise mean residual variance is a lower bound allowing independent translations for every pair; the gap to the globally consistent optimum captures remaining cycle incompatibility. It is not a bound over rotations, scale changes, nonlinear transports, alternative charts or novel memberships.',
            serving='Frozen root2D, source-anchor lookup, frozen overview owner, original aligned local interpolation, then a fixed owner offset. Each arrival is independent. New fitted offsets define a new map version; old chart training coordinates are preserved. Same-point alternate-chart evaluations are diagnostic extrapolations and do not grant visible overlap membership.',
            roles='Existing4096 exposed development and1024 calibration queries,clean65536/262144references and fixed65536targets under262144competition. All protected confirmation/reserve roles remain closed. Fitting uses only reservedtraining records. Reuse the original64training-endpoint/65sample path roster as synthetic diagnostic, not fresh confirmation or perceptual evidence.',
            evaluation='Full six-budget/zero/inverse-tail/source-excess/coverage/density profiles in both the explicit common frame with all candidates and owner-window candidates. Same-point nearest-adjacent and original-sibling seams, boundary cohorts, train variance/cycle decomposition, shape eigenvalues/RMS, sampled crossing/within-window path jumps and version movement. Exact identity/mass checks; conditional2000family intervals, descriptive tail quantiles. No continuous-path or all-population guarantee.',
            partial_analysis='After every scoring attempt reaches a terminal receipt, deterministic availability-only pairing retains all completed registered contrasts and explicitly lists missing profiles. No quality-based omission or cost escalation.',
            gates=previous['gates'],promotion='Not assessed; mean seam decrease alone is not a utility gate. No new perceptual threshold.',
            qualification='Connected rectangle adjacency, planted-offset recovery, independent augmented least-squares agreement, exact integer translation distances/ties and bounded FP32 roundoff, row-order/singleton/mixed/duplicate/reload invariance. Verify retained aligned query/reference interpolation bitwise before training. Same3D/2D exact rank machinery already qualified; no scientific replication.',
            performance='Two fresh600s leased workers. Complete existing embedding/PCA/root lookup/routing/local lookup/aligned interpolation/offset pipeline;1/32/256/1024requests,3warm observations, cold guarded first point. Support/frame/offset storage and all raw component costs retained. Shared host/order; no latency-tail claim. Encoder,map-neighbor ranking,network/render excluded.',
            stopping='One free and one guarded translation solve. Training600s with4xwarm512-training-correspondence lookup extrapolation+120; same-point600s with4xcal256 extrapolation+60. Window scores600/2400s and all-candidate300/600s with4xcal256+60. No automatic retry, roster trimming, cost escalation or parameter sweep. Within-chart sampled motion FP32 discrepancy must stay below1e-5 rootRMS. Cost-limited/invalid cells remain unresolved within scope.',
            forecasts=dict(**bounds,new_retained_gib_bound=.15,post_capacity_peak_gib=postpeak,combined_peak_gib=peak,
                capacity_storage=bind(capacity_dimension.REG),h9_storage=bind(anchor_dimension.REG),
                storage_dependency='Qualification waits for both width2048/native3D archives to finish. All later stages depend on qualification. No overlap with large fit scratch; earlier fit peak unchanged.',
                deadlines='All36hour/hour32fit/hour35numerical limits and8CPUh/.2GiB closeout reserve retained.'),stages=jobs))
        for d in jobs:
            action=d['action'];ds=d['dataset'];argv=[action] if ds=='shared' else [action,ds,*d['args']]
            module=MODULE+'.frame_translation'
            if action not in ('qualify','prepare','train','project'):argv=['dispatch',*argv]
            if action=='performance':module=MODULE+'.frame_translation_performance';argv=['run',ds]
            j=spec(d['id'],module,argv,threads=d['threads'],memory=8,seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],
                outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=source_paths,fit=action=='train',
                category='preparation' if action in ('qualify','prepare') else 'experiment')
            j['research_phase']='larger_followup';j['priority']=40
            if d['gpu']:j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            enqueue(j,d['dependencies'])
        immutable(ROOT/'audits/frame-translation-enrollment-v1.json',dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecasts=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
