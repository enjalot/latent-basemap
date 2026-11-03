"""Matched 3D detail charts with an unchanged native 2D overview."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_math as geometry
from . import hierarchy_detail_fit as fitting, hierarchy_fit as original_fit
from .jobs import spec, enqueue
import inspect
import numpy as np
import sys
import time

REG = ROOT/'registrations/hierarchy-native3d-detail-v1.json'
QUAL = ROOT/'reports/hierarchy-native3d-detail-qualification-v1.json'
EXPERIMENT = 'UC-B2-H4-native3D-detail-v1'
POPULATIONS = ('fitted', '65536', '262144', '262144-fixed65536')
MODELS = ('root_all', 'local_window')


def directory(ds):
    return ROOT/'hierarchy'/ds/'native3d-detail-v1'


def registry():
    r = read(REG)
    for b in r['sources']: checked(b)
    checked(r['parent'])
    return r


def register():
    from . import hierarchy_detail_evaluate as evaluation
    from . import hierarchy_score_ids_v3 as canonical, hierarchy_seams as seams
    from .scheduler_v3 import admission_lock, charged_cpu_seconds
    expected = inspect.getsource(original_fit.fit_layout).replace('n_components=2', 'n_components=3').replace('z.shape==(len(x),2)', 'z.shape==(len(x),3)')
    assert inspect.getsource(fitting.fit_layout) == expected
    parent = atlas.registry()
    sources = [__file__, fitting.__file__, evaluation.__file__, canonical.__file__, seams.__file__]
    for p in (atlas.REG, canonical.REG, seams.REG):
        sources += [b['path'] for b in read(p)['sources']]
    sources = list(dict.fromkeys(map(str, sources)))
    inputs = {}
    for ds in ('openalex', 'monet'):
        out = atlas.directory(ds)
        inputs[ds] = {name: bind(out/(name+'.json')) for name in ('prepare', 'graphs', 'projection', 'global-fit', 'local-fit')}
        inputs[ds]['fixed_truth'] = bind(out/'truth-fixed65536-at-262144-id-v3/truth.json')
    # All bounds include the scheduler's extra controller thread and20seconds.
    cpu_bound = ((180+20)*3 + 4*(1200+20)*3 + 2*(120+20)*3 +
                 16*(1200+20)*3 + 8*(120+20)*3 + 2*(300+20)*5)/3600
    closed = pending = 0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        s = read(p.parent/'spec.json')
        if s['card'] in ('U7','U8'): closed += charged_cpu_seconds(read(p), p.parent)
    for p in (ROOT/'queue').glob('*.json'):
        s = read(checked(read(p)['spec']))
        if s['card'] in ('U7','U8') and not (ROOT/'jobs'/s['id']/'receipt.json').exists():
            pending += (s['seconds']+20)*(s['threads']+1)
    assert (closed+pending)/3600+cpu_bound < 55
    with admission_lock(ROOT):
        immutable(REG, dict(status='registered', experiment_id=EXPERIMENT, created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'), parent=bind(atlas.REG),
            sources=[bind(p) for p in sources], datasets=inputs,
            question='Does native3D local geometry improve reusable window detail and the fitted/unseen gap while keeping the native2D overview, source partition and insertion contract fixed?',
            motivation='Completed65k profiles show positive local-geometry effects in both spaces, with exclusion and insertion losses. Density and independent legacy transductive evidence leave useful3D local detail unresolved. This comparison is independent of pending262k scoring and coverage/sampler fits.',
            intervention='Only native output dimension2→3. Same65536 reserved training support, exact global/local source graphs,16source-PCA leaves, UMAP0.6/min_dist0.1/spread1/200epochs/negative5/whole-support negatives/random init/seed42. Newglobal3D is a matched dimensional control, not a replacement for the retained2D overview.',
            controls='Pair local3D with existing local2D at identical candidate owners and exact source15 interpolation anchors; pair global3D with existing global2D without filtering. Report their difference of dimension effects descriptively. Source targets and graph fuzzy weights are unchanged within each2D/3D pair. Random initialization shape and realized optimization stream differ; seed42 does not make these equal. Sameepochs is not equalFLOPs.',
            serving='Retained root2D overview is immutable. Arrivals independently receive a named local3D coordinate using frozen training anchors. Neither evaluation references nor other arriving queries participate in chart fitting or placement. No transductive-layout or one-global-distance claim for concatenated charts.',
            roles='SameH1 family-disjoint training support,4096exposed dev and1024calibration queries, clean65536/262144 reference prefixes. Fixed65536target truth is also scored with262144candidates. Fitted512support queries remain a separate descriptive population with self exclusion. No protected outcomes, new confirmation, seed or draw replication.',
            gates=dict(useful_B15_lower=.005, B2000_lower_guard=-.005, zero_B15_upper_guard=.01,
                       interpretation='Unchanged exploratory useful-frontier margins; not promotion or technique-family rejection.'),
            profiles='Six recovery budgets, conditional2000-family intervals, zero/tails, full-source coverage, inverse budgets, source excess, chart density/collisions, owner and boundary cohorts. Map-rank exactFP64. Fitted/unseen differences are not causal insertion estimates because populations differ.',
            seams='Training-only similarity alignment of local3D to global3D and separately to original2D overview embedded at z=0. Report all/boundary/last-split cohorts, root-child and same-point sibling disagreement, planar displacement and absolute height. Planar target is rank deficient: out-of-plane reflection is a chosen numerical gauge, not an identified shared axis. No retrospective movement threshold or continuous-pan claim.',
            performance='Record fit times and actual fuzzy work, reused-anchor interpolation costs and coordinate bytes. H3 full pipeline costs bind unchanged source/routing/anchor stages; reused anchors are an execution optimization, not a new low-latency serving measurement. Sibling lookup receives its own GPU accounting.',
            qualification=dict(path=str(QUAL), requirements=['Exact supplied graphs, deterministic3D fixture replay and initial-state equality', '3D exact restricted/unrestricted ranks against independent dense checks, ties/self exclusion', 'Reordered/singleton interpolation, rigid similarity alignment and frozen support checks']),
            source_review=dict(original=bind(original_fit.__file__), dimension_recipe=bind(fitting.__file__),
                               exact_function_diff='Only n_components=2→3 and expected coordinate shape2→3.'),
            forecast=dict(new_gpu_stage_hours_bound=600/3600, new_cpu_core_hours_full_bound=cpu_bound,
                          hierarchy_closed_and_pending_cpu_core_hours=(closed+pending)/3600,
                          hierarchy_total_bound=(closed+pending)/3600+cpu_bound,
                          hierarchy_cpu_envelope=55, new_retained_disk_gib_bound=.20,
                          fit_stage_seconds=1200, score_stage_seconds=1200, total_stage_count=33),
            stopping='One bounded attempt per new cell. Score calibration256 before4096dev;4xmeasured pilot extrapolation+60 must fit the1200second stage. Native fits finish by campaignhour32. Further failure, larger support or optimization changes require a new identity; no shrinkage or automatic sweep.'))
        def job(name, action, args, seconds, disk, outputs, deps=(), gpu=False, fit=False, threads=2, memory=8, priority=16):
            j = spec(name, MODULE+'.hierarchy_detail', [action,*args], threads=threads, memory=memory,
                     seconds=seconds, disk=disk, gpu=gpu, fit=fit, outputs=outputs, card='U8',
                     experiment=EXPERIMENT, registration=REG, sources=sources)
            j['priority']=priority
            if gpu: j['env']={'CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0'}
            enqueue(j, deps)
        job('19-detail3d-qualification','qualify',[],180,.004,[QUAL],priority=7)
        for ds in inputs:
            folder=directory(ds)
            for mode in ('global','local'):
                job(f'20-detail3d-fit-{ds}-{mode}','fit',[ds,mode],1200,.008,[folder/(mode+'-fit.json')],
                    [dict(path=str(QUAL),status='passed')],fit=True)
            job('21-detail3d-project-'+ds,'project',[ds],120,.014,[folder/'projection.json'],
                [dict(path=str(folder/(m+'-fit.json')),status='complete') for m in ('global','local')])
            for population in POPULATIONS:
                for model in MODELS:
                    job(f'22-detail3d-score-{ds}-{population}-{model}','score',[ds,population,model],1200,.004,
                        [folder/(population+'-'+model+'.json')],[dict(path=str(folder/'projection.json'),status='complete')])
                dependencies=[dict(path=str(p/(population+'-'+model+'.json')),status='complete')
                              for p in (folder,atlas.directory(ds)) for model in MODELS]
                job(f'23-detail3d-compare-{ds}-{population}','compare',[ds,population],120,.003,
                    [folder/(population+'-contrasts.json')],dependencies)
            job('24-detail3d-seams-'+ds,'movement',[ds],300,.003,[folder/'movement.json'],
                [dict(path=str(folder/'projection.json'),status='complete')],gpu=True,threads=4)
    print(json.dumps(dict(registration=str(REG), forecast=read(REG)['forecast']),indent=2))


def qualify():
    from . import hierarchy_detail_evaluate as evaluation
    registry()
    rng=np.random.default_rng(301041)
    x=rng.normal(size=(96,17)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    d=np.clip(1-x@x.T,0,2);np.fill_diagonal(d,np.inf)
    nn=np.argsort(d,axis=1,kind='stable')[:,:15].astype(np.int32);dist=np.take_along_axis(d,nn,axis=1)
    out=ROOT/'hierarchy/qualification/detail3d-v1'
    a,ra=fitting.fit_layout(x,nn,dist,out/'first',epochs=20)
    b,rb=fitting.fit_layout(x,nn,dist,out/'replay',epochs=20)
    assert np.array_equal(a,b) and ra['initialization'][0]['sha256']==rb['initialization'][0]['sha256']
    z=geometry.interpolation(a,nn,dist)
    assert np.array_equal(z,geometry.interpolation(a,nn[::-1],dist[::-1])[::-1])
    assert np.array_equal(z[:1],geometry.interpolation(a,nn[:1],dist[:1]))
    target=(a.astype(np.float64)*2+np.array([3,-1,7])).astype(np.float32)
    aligned,_=geometry.align_charts(a,target,np.zeros(len(a),np.int64))
    assert np.allclose(aligned,target,atol=5e-6,rtol=0)
    evidence=evaluation.qualify_ranks()
    immutable(QUAL,dict(status='passed',registration=bind(REG),completed_utc=now(),
        exact_native3d_fixture_replay=True,exact_initial_states=True,supplied_graph_used_exactly=True,
        rowwise_interpolation_reverse_singleton_exact=True,similarity_alignment_max_error=float(np.abs(aligned-target).max()),
        rank_qualification=evidence,scope='Numerical qualification only; not scientific replication.'))


def fit(ds,mode):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();r=registry();assert mode in ('global','local')
    assert read(QUAL)['status']=='passed'
    before=read(checked(r['datasets'][ds][mode+'-fit']))
    gr=read(checked(r['datasets'][ds]['graphs']));g=np.load(checked(gr['graphs']))
    prepared=read(checked(r['datasets'][ds]['prepare']));router=np.load(checked(prepared['router']))
    source,role,x=atlas.support(ds);assert atlas.sha_bytes(x)==prepared['support_sha256']
    owner=router['training_owner'];z=np.empty((len(x),3),np.float32);cells=[];out=directory(ds)
    for label in ([-1] if mode=='global' else range(16)):
        rows=np.arange(len(x)) if label==-1 else np.flatnonzero(owner==label)
        nn=g[mode+'_indices'][rows]
        if label!=-1:
            assert np.all(owner[nn]==label)
            inv=np.full(len(x),-1,np.int32);inv[rows]=np.arange(len(rows));nn=inv[nn]
            assert (nn>=0).all()
        folder=out/'fits'/mode/str(label)
        with threadpool_limits(limits=2): coords,receipt=fitting.fit_layout(x[rows],nn,g[mode+'_distances'][rows],folder)
        prior=read(checked(before['cells'][len(cells)]['receipt']))
        assert receipt['graph_nonzero_edges']==prior['graph_nonzero_edges']
        assert receipt['fuzzy_weight_sum']==prior['fuzzy_weight_sum']
        z[rows]=coords;cells.append(dict(label=int(label),receipt=bind(folder/'fit.json'),matched2d=before['cells'][len(cells)]['receipt']))
        write(out/(mode+'-fit-live.json'),dict(status='running',completed_charts=len(cells),updated_utc=now()))
    p=out/(mode+'-coordinates.npy');np.save(p,z)
    immutable(out/(mode+'-fit.json'),dict(status='complete',registration=bind(REG),dataset=ds,mode=mode,
        coordinates=bind(p),cells=cells,training_rows=len(x),dimensions=3,graph=r['datasets'][ds]['graphs'],
        matched2d=r['datasets'][ds][mode+'-fit'],exact_fuzzy_work_identity=True,
        elapsed_seconds=time.monotonic()-start,source_pca_verified_rows=source.verified_rows,completed_utc=now()))
    source.close()


def project(ds):
    start=time.monotonic();r=registry();out=directory(ds)
    prior=read(checked(r['datasets'][ds]['projection']));a=np.load(checked(prior['arrays']))
    fits={m:read(out/(m+'-fit.json')) for m in ('global','local')}
    layouts={m:np.load(checked(v['coordinates'])) for m,v in fits.items()}
    initial={m:atlas.sha_bytes(v) for m,v in layouts.items()}
    arrays={key:a[key] for key in ('query_ids','query_positions','query_families','query_owner','query_boundary_margin','reference_ids','reference_owner','training_owner')}
    costs={}
    for name in ('queries','reference'):
        costs[name]={}
        for mode in ('global','local'):
            tick=time.monotonic();nn=a[name+'_'+mode+'_neighbors'];dd=a[name+'_'+mode+'_distances']
            arrays[name+'_'+mode]=geometry.interpolation(layouts[mode],nn,dd)
            costs[name][mode+'_interpolation_seconds']=time.monotonic()-tick
            if name=='queries':
                assert np.array_equal(arrays[name+'_'+mode][:32],geometry.interpolation(layouts[mode],nn[:32][::-1],dd[:32][::-1])[::-1])
                assert np.array_equal(arrays[name+'_'+mode][:1],geometry.interpolation(layouts[mode],nn[:1],dd[:1]))
    assert all(initial[m]==atlas.sha_bytes(v) and np.array_equal(v,np.load(checked(fits[m]['coordinates']))) for m,v in layouts.items())
    p=out/'projection.npz';np.savez_compressed(p,**arrays)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(p),
        parent_projection=r['datasets'][ds]['projection'],fits={m:bind(out/(m+'-fit.json')) for m in fits},
        truths=prior['truths'],fixed_truth=r['datasets'][ds]['fixed_truth'],
        unchanged2d_overview=r['datasets'][ds]['global-fit'],interpolation_costs=costs,
        persistence=dict(support_and_reload_exact=True,reverse_singleton_exact=True,arrival_membership_independent=True),
        serving_cost_scope='Reuses original exact training-anchor results; source, routing and lookup costs remain charged through inherited H1/H3. These are interpolation-stage timings, not complete-request latency.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(*args):
    from .hierarchy_detail_evaluate import score as run
    run(*args)


def compare(*args):
    from .hierarchy_detail_evaluate import compare as run
    run(*args)


def movement(*args):
    from .hierarchy_detail_evaluate import movement as run
    run(*args)


if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
