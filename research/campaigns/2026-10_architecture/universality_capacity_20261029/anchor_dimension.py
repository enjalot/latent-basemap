"""Complete the dimension-by-arrival-objective factorial without refitting charts."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_detail as detail, hierarchy_math as geometry
from . import anchor_objective as original, anchor_dimension_kernel as kernel
from .jobs import spec, enqueue
import numpy as np
import sys, time

REG=ROOT/'registrations/hierarchy-anchor-dimension-v1.json'
QUAL=ROOT/'reports/hierarchy-anchor-dimension-qualification-v1.json'
EXPERIMENT='UC-B2-H9-anchor-dimension-v1'
PARTITIONS=('source',)
MODELS=('attraction',)
POPULATIONS=original.POPULATIONS
statistics=original.statistics
ORDER=('d2_barycenter','d2_attraction','d3_barycenter','d3_attraction')
CONTRASTS={
    'objective_2d':[-1,1,0,0], 'objective_3d':[0,0,-1,1],
    'dimension_barycenter':[-1,0,1,0], 'dimension_attraction':[0,-1,0,1],
    'dimension_objective_interaction':[1,-1,-1,1], 'combined_change':[-1,0,0,1]}


def directory(ds,partition='source'):
    assert partition=='source'
    return ROOT/'hierarchy'/ds/'anchor-dimension-source-v1'


def parent(ds,partition):
    assert partition=='source'
    return atlas.directory(ds)


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def score_seconds(pop):return 600 if pop=='65536' else 2400


def qualify():
    r=registry();a,b=r['kernel']['a'],r['kernel']['b'];rng=np.random.default_rng(301049)
    maximum=0.
    for dim in (2,3):
        for near in (False,True):
            positives=rng.normal(size=(15,dim));negative=rng.normal(size=(128,dim))
            weights=rng.random(15);weights/=weights.sum();y=positives[0]+(1e-5 if near else .3)
            loss,grad=kernel.loss_gradient(y,positives,weights,negative,a,b,0.)
            def independent(z):
                t=np.square(z-positives).sum(1)+1e-4
                return float((weights*np.log1p(a*t**b)).sum())
            assert abs(loss-independent(y))<1e-10
            witness=np.array([(independent(y+np.eye(dim)[i]*1e-6)-independent(y-np.eye(dim)[i]*1e-6))/2e-6 for i in range(dim)])
            maximum=max(maximum,float(np.max(np.abs(witness-grad))))
            assert np.allclose(witness,grad,atol=2e-5,rtol=1e-5)
        layout=rng.normal(size=(1024,dim)).astype(np.float32);owner=np.arange(48)%4
        candidates=np.stack([np.arange(i*256,i*256+143) for i in range(4)])
        neighbors=np.stack([rng.choice(np.arange(i*256,(i+1)*256),15,replace=False) for i in owner])
        distances=np.sort(rng.random((48,15)),axis=1).astype(np.float32);before=atlas.sha_bytes(layout)
        z,s=kernel.place(layout,neighbors,distances,owner,candidates,a,b,0.)
        if dim==2:
            old,oldstats=original.kernel.place(layout,neighbors,distances,owner,candidates,a,b,0.)
            assert np.array_equal(z,old) and np.array_equal(s,oldstats), '2D arithmetic changed'
        reverse,rs=kernel.place(layout,neighbors[::-1].copy(),distances[::-1].copy(),owner[::-1].copy(),candidates,a,b,0.)
        assert np.array_equal(z,reverse[::-1]) and np.array_equal(s,rs[::-1])
        one,_=kernel.place(layout,neighbors[:1],distances[:1],owner[:1],candidates,a,b,0.)
        ix=np.r_[24:48,0:24,0]
        mixed,_=kernel.place(layout.copy(),neighbors[ix],distances[ix],owner[ix],candidates.copy(),a,b,0.)
        assert np.array_equal(one,z[:1]) and np.array_equal(mixed,z[ix]) and before==atlas.sha_bytes(layout)
    inherited=read(checked(r['rank_qualification']));assert inherited['status']=='passed'
    immutable(QUAL,dict(status='passed',registration=bind(REG),independent_gradient_max_abs_error=maximum,
        original_2d_coordinates_and_optimizer_stats_bitwise_equal=True,three_dimensional_loss_descent=True,
        reverse_singleton_mixed_duplicate_reload_exact=True,training_coordinates_unchanged=True,
        inherited_exact_3d_rank_qualification=r['rank_qualification'],
        scope='Implementation fixtures only. No new fit/draw or scientific replication.',completed_utc=now()))


def prepare(ds,partition):
    r=registry();assert read(QUAL)['status']=='passed';out=directory(ds,partition);out.mkdir(parents=True,exist_ok=True)
    inp=r['inputs'][ds];router=np.load(checked(read(checked(inp['prepare']))['router']))
    layout=np.load(checked(read(checked(inp['local_fit']))['coordinates']));assert layout.shape==(65536,3)
    oldstate=np.load(checked(read(checked(inp['objective_2d_prepare']))['serving_state']))
    candidates=oldstate['negative_candidates'];rms=[]
    for label in range(16):
        z=layout[router['training_owner']==label].astype(np.float64)
        rms.append(float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())))
    assert min(rms)>0
    path=out/'serving-state.npz';np.savez_compressed(path,negative_candidates=candidates,chart_rms=np.asarray(rms))
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,partition=partition,
        inherited=inp,serving_state=bind(path),training_coordinates_sha256=atlas.sha_bytes(layout),
        negative_roster_role='Copied H7 roster for arithmetic/implementation parity only; zero repulsive strength.',completed_utc=now()))


def project(ds,partition):
    start=time.monotonic();r=registry();out=directory(ds,partition);pre=read(out/'prepare.json');inp=pre['inherited']
    old=np.load(checked(read(checked(inp['source_neighbors']))['arrays']))
    baseline=np.load(checked(read(checked(inp['projection']))['arrays']))
    state=np.load(checked(pre['serving_state']));layout=np.load(checked(read(checked(inp['local_fit']))['coordinates']))
    a,b=r['kernel']['a'],r['kernel']['b'];candidates=state['negative_candidates'];before=atlas.sha_bytes(layout)
    for key in ('query_ids','query_families','reference_ids','query_owner','reference_owner','query_boundary_margin'):
        assert np.array_equal(old[key],baseline[key]),key
    def place(role,ix):
        owner='query_owner' if role=='queries' else 'reference_owner'
        return kernel.place(layout,old[role+'_local_neighbors'][ix],old[role+'_local_distances'][ix],old[owner][ix],candidates,a,b,0.)
    observations=[]
    for repeat in range(2):
        tick=time.monotonic();z,s=place('queries',np.arange(4096,5120));observations.append(time.monotonic()-tick)
        if repeat:assert np.array_equal(z,previous[0]) and np.array_equal(s,previous[1])
        previous=(z,s)
    forecast=4*observations[1]*(262144+5120)/1024+240
    immutable(out/'projection-cost-admission.json',dict(status='admitted' if forecast<1500-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),calibration_queries=1024,cold_seconds=observations[0],warm_seconds=observations[1],
        forecast_remaining_seconds=forecast,stage_seconds=1500,created_utc=now()))
    assert forecast<1500-(time.monotonic()-start)
    arrays={k:old[k] for k in ('query_ids','query_families','reference_ids','query_owner','reference_owner','query_boundary_margin')}
    stats={}
    for role in ('queries','reference'):
        initial=geometry.interpolation(layout,old[role+'_local_neighbors'],old[role+'_local_distances'])
        assert np.array_equal(initial,baseline[role+'_local'])
        tick=time.monotonic();z,s=place(role,np.arange(len(initial)))
        arrays[role+'_attraction']=z;stats[role+'_attraction']=dict(**statistics(s),seconds=time.monotonic()-tick)
        if role=='queries':
            arrays['optimizer_attraction']=s
            for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
                observed,_=place(role,ix);assert np.array_equal(observed,z[ix])
    assert before==atlas.sha_bytes(layout)
    path=out/'projection.npz';np.savez_compressed(path,**arrays);loaded=np.load(path)
    for key,value in arrays.items():assert np.array_equal(loaded[key],value)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,partition=partition,dimensions=3,
        arrays=bind(path),preparation=bind(out/'prepare.json'),inherited_projection=inp['projection'],source_neighbor_projection=inp['source_neighbors'],
        optimizer_statistics=stats,baseline_interpolation_exact=True,training_coordinates_unchanged=True,
        reverse_singleton_mixed_duplicate_reload_exact=True,
        timing_scope='Placement against precomputed exact source neighbors. Complete source-search and retained2D-overview costs measured separately under a GPU lease.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def dispatch(action,*args):
    from . import anchor_dimension_evaluate
    getattr(anchor_dimension_evaluate,action)(*args)


def register():
    from . import anchor_dimension_evaluate as evaluation,anchor_dimension_performance as performance,capacity_dimension
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    from datetime import datetime,timezone
    import shutil
    h7=original.registry();h4=detail.registry();inputs={}
    for ds in ('openalex','monet'):
        p=atlas.directory(ds);d=detail.directory(ds);o=original.directory(ds,'source')
        inputs[ds]={name:bind(path) for name,path in {
            'prepare':p/'prepare.json','source_neighbors':p/'projection.json','overview_projection':p/'projection.json',
            'projection':d/'projection.json','local_fit':d/'local-fit.json','global_fit':p/'global-fit.json',
            'objective_2d_prepare':o/'prepare.json'}.items()}
        inputs[ds]['baseline_profiles']={pop:{
            'd2_barycenter':bind(p/(pop+'-local_window.json')),
            'd2_attraction':bind(o/(pop+'-attraction.json')),
            'd3_barycenter':bind(d/(pop+'-local_window.json'))} for pop in POPULATIONS}
        for rows in inputs[ds]['baseline_profiles'].values():
            for binding in rows.values():assert read(checked(binding))['status']=='complete'
    sources=list(dict.fromkeys([str(__file__),str(kernel.__file__),str(evaluation.__file__),str(performance.__file__),
        str(capacity_dimension.__file__),*[b['path'] for r in (h7,h4) for b in r['sources']]]))
    jobs=[]
    def draft(action,ds='shared',args=(),seconds=180,disk=.003,gpu=False,threads=2,outputs=(),deps=()):
        name='31-anchor-dimension-'+action+'-'+ds+('-'+'-'.join(map(str,args)) if args else '')
        jobs.append(dict(id=name,action=action,dataset=ds,args=list(args),seconds=seconds,disk=disk,gpu=gpu,threads=threads,
            outputs=list(map(str,outputs)),dependencies=list(deps)))
    draft('qualify',seconds=300,disk=.005,outputs=[QUAL])
    for ds in inputs:
        out=directory(ds)
        draft('prepare',ds,seconds=90,disk=.002,outputs=[out/'prepare.json'],deps=[dict(path=str(QUAL),status='passed')])
        draft('project',ds,seconds=1500,disk=.012,outputs=[out/'projection.json'],deps=[dict(path=str(out/'prepare.json'),status='complete')])
        for pop in POPULATIONS:
            score=out/(pop+'-attraction.json')
            draft('score',ds,[pop,'attraction'],seconds=score_seconds(pop),outputs=[score],deps=[dict(path=str(out/'projection.json'),status='complete')])
            draft('compare',ds,[pop],seconds=300,outputs=[out/(pop+'-factorial.json')],deps=[dict(path=str(score),status='complete')])
        draft('density',ds,outputs=[out/'density-contrasts.json'],deps=[dict(path=str(out/(pop+'-attraction.json')),status='complete') for pop in POPULATIONS])
        draft('movement',ds,outputs=[out/'movement.json'],deps=[dict(path=str(out/'projection.json'),status='complete')])
        draft('performance',ds,seconds=600,gpu=True,threads=4,outputs=[out/'performance.json'],deps=[dict(path=str(out/'projection.json'),status='complete')])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);cp=read(capacity_dimension.REG)['forecasts'];peak=cp['serial_peak_gib']+.045
        assert peak<6
        assert shutil.disk_usage('/data').free/GIB-(peak-campaign_disk_used(ROOT)/GIB)>=60
        assert datetime.now(timezone.utc).timestamp()+6*3600<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parent_registrations=[bind(original.REG),bind(detail.REG)],sources=[bind(p) for p in sources],inputs=inputs,
            kernel=h7['kernel'],rank_qualification=bind(detail.QUAL),
            question='Do native3D chart geometry and a better independent arrival objective combine, or improve the same errors?',
            hypothesis='Attraction-only placement improves unseen recovery in both2D partitions, and3D barycentric charts improve recovery. Their paired interaction distinguishes complementary gains from overlapping limitations, conditional on the existing fits.',
            controls='Source-tree16 windows only, fixed65536 training support, existing H1/H4 local charts, exact same source15 anchors/weights and overview2D. Reuse all three completed control cells. Only new3D attraction placement is computed. No refits, repulsion sweep, seed/draw replication or new source relationships.',
            optimizer='Same H7 attraction strength0, epsilon1e-4, a/b,FP32 barycenter initial,FP64 arithmetic,32iterations,clamp4,step.25,8halvings,Armijo1e-4,tolerance1e-10,FP32 loss allowance1e-6. Dimension-general kernel must match original2D coordinates and statistics exactly on qualification fixtures.',
            identifiability='Dimension changes inherited geometry and its scale/optimization stream. The fixed absolute optimizer recipe can therefore interact with scale; loss, gradient, stops and chart-normalized displacements remain reported. Interaction does not establish representation-only causality or optimizer convergence. Fitted coordinates remain unchanged; no new fitted-quality cell is needed for a placement-only intervention.',
            roles='Same exposed4096 development families,1024 calibration arrivals,65536/262144 clean references and fixed65536 targets under262144 competition. No new confirmation role or protected reserve.',
            model_order=ORDER,contrast_vectors=CONTRASTS,
            evaluation='Six-budget recovery/zeros/inverse-budget reachability/tails, source excess, identical coverage/exclusion and loaded candidates, original source-boundary cohorts and density/collisions. Paired family main effects and difference of differences; fixed-target competition separate from target changes. Chart-normalized version movement, fixed old coordinates, order/content/singleton/serialization checks.',
            uncertainty='Paired2000 family bootstrap conditional on the retained fits and exposed query role. Not fit/draw variability, simultaneous intervals, new confirmation or full-corpus evidence.',
            gates=h7['gates'],promotion='Not assessed',
            performance='Two fresh600second leased workers with unchanged2Doverview+3Ddetail and exact frozen support lookup. Existing-embedding/PCA/root lookup/route/local lookup/placement; batches1/32/256/1024,3warm observations. Cold first attraction request. Shared host/order, no latency-tail or causal speedup claim. Encoder/map-neighbor ranking/network/render excluded.',
            stopping='One dimension extension of the registered32iteration recipe. Qualification before outcomes; projection1500seconds with4xwarm1024 extrapolation+240. Scores600/2400seconds with4xcal256 extrapolation+60. No automatic retries, tuning or cost escalation. Missing/cost-limited cells unresolved, not family rejection.',
            forecasts=dict(**bounds,new_retained_gib_bound=.045,combined_serial_peak_gib=peak,storage_parent=bind(capacity_dimension.REG)),stages=jobs))
        for d in jobs:
            action=d['action'];ds=d['dataset'];args=d['args']
            module=MODULE+'.anchor_dimension';argv=[action] if ds=='shared' else [action,ds,'source',*args]
            if action not in ('qualify','prepare','project'):argv=['dispatch',*argv]
            if action=='performance':module=MODULE+'.anchor_dimension_performance';argv=['run',ds,'source']
            j=spec(d['id'],module,argv,threads=d['threads'],memory=8,seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],
                outputs=d['outputs'],card='U7',experiment=EXPERIMENT,registration=REG,sources=sources)
            j['research_phase']='larger_followup';j['priority']=34
            if d['gpu']:j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            enqueue(j,d['dependencies'])
        immutable(ROOT/'audits/anchor-dimension-enrollment-v1.json',dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecasts=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
