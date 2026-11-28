"""Frozen native maps: fitted support size versus insertion-anchor density."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_math as geometry
from . import hierarchy_fit as fit2, hierarchy_detail_fit as fit3
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import sources,observed_training
import numpy as np
import sys,time

REG=ROOT/'registrations/native-support-scale-v1.json'
EXPERIMENT='UC-B2-H6-native-support-v1'
SMALL=65536
LARGE=262144
TIERS=(1000000,4000000)
VARIANTS=('small','large_fixed_anchors','large_all_anchors')
MODELS=tuple(f'd{dim}_{variant}' for dim in (2,3) for variant in VARIANTS)
POPULATIONS=('1000000','4000000','4000000-fixed1000000','fitted_common65536')


def directory(ds):return ROOT/'hierarchy'/ds/'support-scale-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    for b in r['parents']:checked(b)
    return r


def support(ds):
    r=registry();s=sources.Source(ds);assert bind(s.role_path)==r['datasets'][ds]['roles']
    role=s.role('train_A_1000000',LARGE);x=role.materialize()
    assert x.shape==(LARGE,768) and np.isfinite(x).all()
    old=read(checked(r['inputs'][ds]['preparation']))
    assert atlas.sha_bytes(x[:SMALL])==old['support_sha256']
    return s,role,x


def fit_models(population):
    return [m for m in MODELS if population!='fitted_common65536' or 'fixed_anchors' not in m]


def seconds(population):
    return 300 if population=='fitted_common65536' else 600 if population=='1000000' else 900


def prepare(ds):
    start=time.monotonic();r=registry();s,role,x=support(ds);out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    ref=s.role('reference_clean',max(TIERS));components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r')
    family=components[role.rows];rf=components[ref.rows]
    q,pos,ev=atlas.query_pack(ds,atlas.registry())
    assert not np.intersect1d(family,rf).size and not np.intersect1d(family,q['families'][pos]).size
    assert not np.intersect1d(rf,q['families'][pos]).size
    old=read(checked(r['inputs'][ds]['preparation']));router=np.load(checked(old['router']))
    assert np.array_equal(role.ids[:SMALL],router['training_ids'])
    np.savez_compressed(out/'support-roles.npz',training_ids=role.ids,training_rows=role.rows,training_families=family)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,roles=bind(out/'support-roles.npz'),
        support_sha256=atlas.sha_bytes(x),old_support_prefix_sha256=atlas.sha_bytes(x[:SMALL]),
        reference_ids_canonical_sha256=atlas.sha_bytes(np.asarray(ref.ids,np.int64)),
        queries_canonical_sha256=atlas.sha_bytes(np.asarray(q['ids'][pos],np.int64)),
        source_bindings=s.source_bindings,source_pca_verified_rows=s.verified_rows,
        family_disjointness_verified=True,training_rows=LARGE,reference_rows=len(ref),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def graphs(ds):
    start=time.monotonic();registry();s,role,x=support(ds);out=directory(ds);pre=read(out/'prepare.json')
    assert atlas.sha_bytes(x)==pre['support_sha256'];ids=role.ids
    tick=time.monotonic();a,b=geometry.nearest(x[:256],x,ids[:256],ids);cold=time.monotonic()-tick
    tick=time.monotonic();c,d=geometry.nearest(x[:256],x,ids[:256],ids);warm=time.monotonic()-tick
    assert np.array_equal(a,c) and np.array_equal(b,d)
    forecast=4*warm*LARGE/256+120
    immutable(out/'graph-cost-admission.json',dict(status='admitted' if forecast<1800-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),cold_seconds=cold,warm_seconds=warm,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<1800-(time.monotonic()-start)
    nn=np.empty((LARGE,15),np.int32);dd=np.empty((LARGE,15),np.float32);nn[:256],dd[:256]=a,b
    nn[256:],dd[256:]=geometry.nearest(x[256:],x,ids[256:],ids)
    witness=geometry.check_search(x,x,ids,ids,nn,dd)
    rn,rd=geometry.nearest(np.ascontiguousarray(x[:32][::-1]),x,np.ascontiguousarray(ids[:32][::-1]),ids)
    assert np.array_equal(nn[:32],rn[::-1]) and np.array_equal(dd[:32],rd[::-1])
    p=out/'graphs.npz';np.savez_compressed(p,indices=nn,distances=dd)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),dataset=ds,graphs=bind(p),
        preparation=bind(out/'prepare.json'),witness=witness,reverse_exact=True,
        graph_scope='Exact cosine source15 among262144 reserved training rows. New support changes targets and work; no equal-work or pure-parameter-capacity claim.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def fit(ds,dim):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();dim=int(dim);assert dim in (2,3);registry();out=directory(ds)
    s,role,x=support(ds);pre=read(out/'prepare.json');assert atlas.sha_bytes(x)==pre['support_sha256']
    g=read(out/'graphs.json');arrays=np.load(checked(g['graphs']))
    helper=fit2 if dim==2 else fit3
    with threadpool_limits(limits=2):z,result=helper.fit_layout(x,arrays['indices'],arrays['distances'],out/f'fit-d{dim}')
    assert z.shape==(LARGE,dim)
    immutable(out/f'fit-d{dim}.json',dict(status='complete',registration=bind(REG),dataset=ds,dimension=dim,
        coordinates=result['coordinates'],native_receipt=bind(out/f'fit-d{dim}/fit.json'),graph=bind(out/'graphs.json'),
        training_rows=LARGE,source_sha256=pre['support_sha256'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def layouts(ds,r):
    out=directory(ds);result={};records={}
    for dim in (2,3):
        p=checked(r['inputs'][ds][f'small_d{dim}']);v=read(p)
        result[(dim,'small')]=np.load(checked(v['coordinates']));records[f'd{dim}_small']=bind(p)
        p=out/f'fit-d{dim}.json';v=read(p)
        result[(dim,'large')]=np.load(checked(v['coordinates']));records[f'd{dim}_large']=bind(p)
    a,b=[read(checked(read(checked(records[f'd{dim}_large']))['native_receipt'])) for dim in (2,3)]
    assert a['graph_nonzero_edges']==b['graph_nonzero_edges'] and a['fuzzy_weight_sum']==b['fuzzy_weight_sum']
    return result,records


def project(ds):
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019 import truth
    start=time.monotonic();r=registry();out=directory(ds)
    tick=time.monotonic();s,role,x=support(ds);load_support=time.monotonic()-tick
    pre=read(out/'prepare.json');assert atlas.sha_bytes(x)==pre['support_sha256']
    z,fit_records=layouts(ds,r);before={k:atlas.sha_bytes(v) for k,v in z.items()}
    q,pos,ev=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=q['ids'][pos]
    assert atlas.sha_bytes(np.asarray(qi,np.int64))==pre['queries_canonical_sha256']
    oldpr=read(checked(r['inputs'][ds]['projection']));old=np.load(checked(oldpr['arrays']))
    old3=np.load(checked(read(checked(r['inputs'][ds]['projection3d']))['arrays']))
    calibration={};warm_total=0.
    for count in (SMALL,LARGE):
        tick=time.monotonic();nn,dd=geometry.nearest(qx[4096:],x[:count],qi[4096:],role.ids[:count]);cold=time.monotonic()-tick
        tick=time.monotonic();wn,wd=geometry.nearest(qx[4096:],x[:count],qi[4096:],role.ids[:count]);warm=time.monotonic()-tick
        assert np.array_equal(nn,wn) and np.array_equal(dd,wd)
        rn,rd=geometry.nearest(np.ascontiguousarray(qx[4096:4128][::-1]),x[:count],np.ascontiguousarray(qi[4096:4128][::-1]),role.ids[:count])
        sn,sd=geometry.nearest(qx[4096:4097],x[:count],qi[4096:4097],role.ids[:count])
        assert np.array_equal(nn[:32],rn[::-1]) and np.array_equal(dd[:32],rd[::-1])
        assert np.array_equal(nn[:1],sn) and np.array_equal(dd[:1],sd)
        calibration[str(count)]=dict(cold_1024_anchor_seconds=cold,warm_1024_anchor_seconds=warm,
                                     reverse_singleton_exact=True,support_fp32_bytes=int(x[:count].nbytes))
        warm_total+=warm
    anchor_forecast=2*warm_total*(max(TIERS)+len(qx))/1024+240
    immutable(out/'anchor-cost-admission.json',dict(status='admitted' if anchor_forecast<4800-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),calibration=calibration,forecast_remaining_seconds=anchor_forecast,created_utc=now()))
    assert anchor_forecast<4800-(time.monotonic()-start)
    ref=s.role('reference_clean',max(TIERS));tick=time.monotonic();rx=ref.materialize();reference_load=time.monotonic()-tick
    ri=np.asarray(ref.ids,np.uint32);assert np.array_equal(ri,ref.ids)
    assert atlas.sha_bytes(np.asarray(ri,np.int64))==pre['reference_ids_canonical_sha256']
    # Full-reference calibration truth forecasts target construction, without
    # using any model's calibration quality to choose an arm or its parameters.
    tick=time.monotonic();pilot=build_truth_gpu(qx[4096:4352],rx,qi[4096:4352],ri,'cosine');truth_seconds=time.monotonic()-tick
    assert len(pilot['offsets'])==257
    forecast=anchor_forecast+2*truth_seconds*len(qx)/256*1.25+120
    immutable(out/'projection-cost-admission.json',dict(status='admitted' if forecast<4800-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),truth_calibration_rows=256,truth_calibration_seconds=truth_seconds,
        forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<4800-(time.monotonic()-start)
    arrays=dict(query_ids=np.asarray(qi,np.uint32),query_positions=pos,query_families=q['families'][pos],
                query_source_cohort=old['query_owner'],reference_ids=ri)
    times={}
    for name,v,ids in [('queries',qx,qi),('reference',rx,ri)]:
        times[name]={}
        for count in (SMALL,LARGE):
            tick=time.monotonic();nn,dd=geometry.nearest(v,x[:count],ids,role.ids[:count]);lookup=time.monotonic()-tick
            if count==SMALL:
                length=len(qx) if name=='queries' else LARGE
                assert np.array_equal(nn[:length],old[name+'_global_neighbors'])
                assert np.array_equal(dd[:length],old[name+'_global_distances'])
                variants=('small','large_fixed_anchors')
            else:variants=('large_all_anchors',)
            tick=time.monotonic()
            for variant in variants:
                for dim in (2,3):
                    layout=z[(dim,'small' if variant=='small' else 'large')]
                    value=geometry.interpolation(layout,nn,dd);key=f'{name}_d{dim}_{variant}';arrays[key]=value
                    if variant=='small':
                        original=old if dim==2 else old3;length=len(qx) if name=='queries' else LARGE
                        assert np.array_equal(value[:length],original[name+'_global'])
                    if name=='queries':
                        assert np.array_equal(value[:32],geometry.interpolation(layout,nn[:32][::-1],dd[:32][::-1])[::-1])
                        assert np.array_equal(value[:1],geometry.interpolation(layout,nn[:1],dd[:1]))
            times[name][str(count)]=dict(anchor_search_seconds=lookup,interpolation_seconds=time.monotonic()-tick)
            del nn,dd
    truths={}
    for tier in TIERS:
        tick=time.monotonic();tr=build_truth_gpu(qx,rx[:tier],qi,ri[:tier],'cosine');truth.save_truth(tr,out/f'truth-{tier}')
        truths[str(tier)]=dict(manifest=bind(out/f'truth-{tier}/truth.json'),seconds=time.monotonic()-tick)
    original=read(out/'truth-1000000/truth.json');fixed=out/'truth-fixed1000000-at4000000';fixed.mkdir()
    for p in (out/'truth-1000000').iterdir():
        if p.name!='truth.json':os.link(p,fixed/p.name)
    canonical=np.asarray(ri,np.int64)
    value=dict(original,reference_ids_sha256=truth.array_sha256(canonical),reference_ids_set_sha256=truth.array_sha256(np.sort(canonical)),
        source_reference_rows=1000000,scored_candidate_reference_rows=4000000,source_truth_manifest=truths['1000000']['manifest'],
        backend='fixed-target-rebinding-of-qualified-CUDA-truth')
    immutable(fixed/'truth.json',value)
    a,b=[observed_training.load_truth(p) for p in [out/'truth-1000000',fixed]]
    for key in ('offsets','ids','weights','cutoff','eligible_counts'):assert np.array_equal(a[key],b[key])
    assert all(before[k]==atlas.sha_bytes(v) for k,v in z.items())
    for key,p in fit_records.items():
        dim=int(key[1]);size='small' if key.endswith('small') else 'large'
        assert np.array_equal(z[(dim,size)],np.load(checked(read(checked(p))['coordinates'])))
    p=out/'projection.npz';np.savez_compressed(p,**arrays)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(p),fits=fit_records,
        preparation=bind(out/'prepare.json'),truths=truths,fixed_truth=bind(fixed/'truth.json'),
        support_loading_seconds=load_support,reference_loading_seconds=reference_load,calibration=calibration,placement_seconds=times,
        persistence=dict(original65536maps_exact_at_existing_queries_and262144references=True,reverse_singleton_exact=True,
                         frozen_support_and_reload_exact=True,independent_arrivals=True),
        cost_scope='Exhaustive source lookup includes its support transfer. Complete serving also needs source/PCA preparation and application loading. These1024-row timings are not p95 or a full singleton benchmark.',
        storage_scope='Only IDs, coordinates, target arrays and fitted geometry persist. Source embeddings and large anchor arrays remain RAM-only.',
        source_pca_verified_rows=s.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def dispatch(action,*args):
    from . import native_support_evaluate as evaluation
    getattr(evaluation,action)(*args)


def register():
    from . import native_support_evaluate as evaluation
    from .scheduler_v3 import admission_lock,charged_cpu_seconds
    parent=atlas.registry();inputs={}
    for ds in ('openalex','monet'):
        old=atlas.directory(ds);detail=ROOT/'hierarchy'/ds/'native3d-detail-v1'
        inputs[ds]=dict(preparation=bind(old/'prepare.json'),projection=bind(old/'projection.json'),
            projection3d=bind(detail/'projection.json'),small_d2=bind(old/'global-fit.json'),small_d3=bind(detail/'global-fit.json'),
            motivating_dimension_evidence=bind(detail/'262144-contrasts.json'))
    qualification=ROOT/'reports/hierarchy-native3d-detail-qualification-v1.json';assert read(qualification)['status']=='passed'
    sourcefiles=[__file__,evaluation.__file__,fit2.__file__,fit3.__file__]
    parents=[atlas.REG,ROOT/'registrations/hierarchy-native3d-detail-v1.json']
    for p in parents:sourcefiles += [b['path'] for b in read(p)['sources']]
    sourcefiles=list(dict.fromkeys(map(str,sourcefiles)))
    work=[(2,60,2,False),(2,1800,4,True),(4,1200,2,False),(2,4800,4,True),
          (12,600,2,False),(24,900,2,False),(8,300,2,False),(8,300,2,False),(2,180,2,False),(2,120,2,False)]
    newcpu=sum(n*(seconds+20)*(threads+1) for n,seconds,threads,gpu in work)/3600
    newgpu=sum(n*(seconds+20) for n,seconds,threads,gpu in work if gpu)/3600
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        s=read(p.parent/'spec.json');v=read(p);terminal.add(s['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        s=read(checked(read(p)['spec']))
        if s['id'] not in terminal:cpu+=(s['seconds']+20)*(s['threads']+1);gpu+=s['seconds']+20 if s['gpu'] else 0
    assert cpu/3600+newcpu<232 and gpu/3600+newgpu<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            phase='larger_followup',parents=[bind(p) for p in parents],sources=[bind(p) for p in sourcefiles],datasets=parent['datasets'],inputs=inputs,
            inherited_qualification=bind(qualification),initial_hierarchy_screen=bind(ROOT/'registrations/hierarchy-overview-charts-v1.json'),
            question='Does more fitted support, a denser insertion index, or output dimension extend useful persistent-map detail from1M to4M unseen points?',
            hypothesis='Native3D improves both global and local geometry in the initial two-space screen. Larger training support may improve geometry, while more insertion anchors may separately improve placement. Either can fail to overcome crowding at4M; such a scoped negative remains useful.',
            models=dict(small='Existing65536 native geometry and65536 source anchors',large_fixed_anchors='New262144 native geometry, insertion restricted to the original65536 anchors',large_all_anchors='Same new262144 geometry, all262144 anchors'),
            dimensions=[2,3],native_recipe='Same pinnedUMAP0.6, source15+self, min_dist0.1, spread1,200epochs, negative5, whole-support negative range, random initialization/seed42. The same large graph is supplied in2D/3D. Support changes graph targets and total edge work; no equal-work, identical-RNG-stream or pure-parameter-capacity claim.',
            roles='First262144 rows of reservedA1M support, with original65536 exact prefix. Same4096 exposed dev and1024 calibration queries. Clean1M/4M prefixes and fixed1M targets under4M competition. Fitted common panel is the original512 queries against original65536 training references, compared using direct fitted coordinates. No confirmation, sealed reserve, new data or embeddings.',
            persistence='Every variant is frozen after fitting. More training support makes a new map version and can move old fitted points; measure that after training-only alignment. Inserting arrivals never changes a variant or uses other arrivals as training anchors. Existing small-map coordinates must exactly match H1/H4 at all old query/reference rows.',
            profiles='Six budgets, zeros/tails, inverse budgets, source excess, coordinate density, original source-region cohorts and conditional paired2000-family intervals. Separate geometry-at-fixed-index, anchor-density-at-fixed-geometry and dimensional contrasts. Current and fixed targets stay separate; fixed-target competition must be monotone.',
            movement='Align large geometry to small geometry using only their common65536 training points, allowing similarity/reflection. Report support-version displacement and insertion-index displacement for unseen points normalized by the corresponding training RMS. These are map-version changes, not local seam measurements.',
            gates=dict(useful_B15_lower=.005,B2000_lower_guard=-.005,zero_B15_upper_guard=.01,interpretation='Exploratory margins, not promotion, family rejection or simultaneous inference.'),
            forecasts=dict(new_cpu_core_hours_bound=newcpu,new_gpu_stage_hours_bound=newgpu,
                campaign_cpu_core_hours_full_enrolled_bound=cpu/3600+newcpu,campaign_gpu_stage_hours_full_enrolled_bound=gpu/3600+newgpu,
                retained_disk_gib_bound=.75,reference_population=4000000,support_rows=LARGE,host_memory_projection_gib=32,
                scope='Larger follow-up after informative initial screens; the initial55CPU-hour allocation remains attached to H0–H5. All work shares240CPU/24GPU/6GiB global ceilings and deadline. Future dynamic jobs still need admission.'),
            stopping='One bounded attempt per cell. Graph1800s warm pilot; projection4800s anchor and full-reference calibration-truth forecast; fits1200s. Score fitted300s/1M600s/4M900s with4xpilot+60 admission. No shrinking rosters or unchanged retries. Fits finish byhour32 and numerical work byhour35. Resource limits leave unresolved comparisons.'))
        def add(ds,action,args,seconds,disk,outputs,deps=(),gpu=False,fit=False,threads=2,memory=8,priority=40):
            name='26-support-'+action+'-'+ds+('-'+'-'.join(map(str,args)) if args else '')
            argv=[action,ds,*map(str,args)] if action in ('prepare','graphs','fit','project') else ['dispatch',action,ds,*map(str,args)]
            j=spec(name,MODULE+'.native_support',argv,threads=threads,memory=memory,seconds=seconds,disk=disk,gpu=gpu,fit=fit,
                   outputs=outputs,card='U8',experiment=EXPERIMENT,registration=REG,sources=sourcefiles)
            j['priority']=priority;j['research_phase']='larger_followup'
            if gpu:j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j,deps)
        for ds in inputs:
            out=directory(ds)
            add(ds,'prepare',[],60,.006,[out/'prepare.json'])
            add(ds,'graphs',[],1800,.035,[out/'graphs.json'],[dict(path=str(out/'prepare.json'),status='complete')],gpu=True,threads=4,priority=26)
            for dim in (2,3):add(ds,'fit',[dim],1200,.01,[out/f'fit-d{dim}.json'],[dict(path=str(out/'graphs.json'),status='complete')],fit=True)
            add(ds,'project',[],4800,.25,[out/'projection.json'],[dict(path=str(out/f'fit-d{d}.json'),status='complete') for d in (2,3)],gpu=True,threads=4,memory=32,priority=35)
            for pop in POPULATIONS:
                for model in fit_models(pop):add(ds,'score',[pop,model],seconds(pop),.002,[out/(pop+'-'+model+'.json')],[dict(path=str(out/'projection.json'),status='complete')])
                add(ds,'compare',[pop],300,.002,[out/(pop+'-contrasts.json')],[dict(path=str(out/(pop+'-'+m+'.json')),status='complete') for m in fit_models(pop)])
            add(ds,'density',[],180,.002,[out/'density-contrasts.json'],[dict(path=str(out/(p+'-'+m+'.json')),status='complete') for p in POPULATIONS[:3] for m in MODELS])
            add(ds,'movement',[],120,.002,[out/'movement.json'],[dict(path=str(out/'projection.json'),status='complete')])
    print(json.dumps(dict(registration=str(REG),forecast=read(REG)['forecasts']),indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
