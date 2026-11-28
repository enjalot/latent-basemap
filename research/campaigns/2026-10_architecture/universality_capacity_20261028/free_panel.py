"""Bounded transductive layout comparators on the existing alignment-fit panel."""
from .common import *
from .jobs import spec,enqueue
from . import multiscale_panel as ms,profiles,main_fits
import numpy as np
import sys,time

REG=ROOT/'registrations/U4-free-panel-geometry-v1.json'
UMAP=Path('/data/latent-basemap/parametric-umap06-site')
Q=1024
N=16384


def cells(ds):
    out=[dict(id=f'{ds}-free-d{d}',dataset=ds,kind='free',dimension=d) for d in [2,16]]
    out += [dict(id=f'{ds}-neural-n{n}-w{w}-d2',dataset=ds,kind='neural',dimension=2,training_n=n,width=w) for n,w in [(1000000,1024),(1000000,2048),(4000000,1024),(4000000,2048)]]
    out += [dict(id=f'{ds}-neural-n4000000-w1024-d16',dataset=ds,kind='neural',dimension=16,training_n=4000000,width=1024)]
    return out


def comparisons(ds):
    c=cells(ds);out=[dict(id=ds+'-free16-minus-free2',dataset=ds,before=c[0]['id'],after=c[1]['id'],interpretation='Native dimension within one transductive UMAP panel recipe; no fit-seed variance.')]
    for v in c[2:]:
        out.append(dict(id=v['id']+'-free-minus-neural',dataset=ds,before=v['id'],after=f"{ds}-free-d{v['dimension']}",interpretation='Fitted panel geometry minus an existing neural projection on the same panel. Different training information, objective and optimization; an attainable comparator, not isolated architecture or generalization.'))
    return out


def panel(ds):
    ep=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(ep);p=checked(er['alignment']['alignment_fit']);pack=np.load(p)
    x=pack['vectors'].astype(np.float64);ids=pack['ids'];assert x.shape==(N,768) and len(np.unique(ids))==N
    assert np.isfinite(x).all();norm=np.linalg.norm(x,axis=1);assert np.all(norm>0);x/=norm[:,None]
    rp=ROOT/'data'/ds/'roles.json';r=read(rp);role=r['records']['alignment_fit'];assert np.array_equal(ids,np.load(checked(role['ids'])))
    rows=np.load(checked(role['selector']));components=np.load(ROOT/'data'/ds/'components.u32.npy',mmap_mode='r');families=np.asarray(components[rows])
    return x,ids,families,dict(evaluation=bind(ep),roles=bind(rp),source_pack=bind(p),normalized_fp64_input_sha256=hashlib.sha256(x.tobytes()).hexdigest())


def nearest(d,ids,k=15):
    cutoff=np.partition(d,k-1)[k-1];assert np.isfinite(cutoff)
    candidates=np.flatnonzero(d<=cutoff);take=candidates[np.lexsort((ids[candidates],d[candidates]))[:k]]
    return take,cutoff,int(np.count_nonzero(d==cutoff))


def qualify():
    from experiments.benchmark_20261019 import metrics,truth
    ix,c,t=nearest(np.array([np.inf,.1,.1,.1,.2]),np.array([10,40,20,30,50]),2);assert np.array_equal(ix,[2,3]) and t==3
    ids=np.arange(31,dtype=np.int64);tr=dict(offsets=np.array([0,15]),ids=ids[1:16],weights=np.ones(15),query_ids_sha256=truth.array_sha256(ids[:1]),reference_ids_set_sha256=truth.array_sha256(ids),metric='fixture',backend='fixture')
    v=metrics.score_exact(np.zeros((1,2)),np.zeros((31,2)),ids[:1],ids,tr,scaled_fractions=metrics.SCALED_FRACTIONS)
    assert np.array_equal(v['recall'][0,:3],[.5,1.,1.]);assert np.array_equal(profiles.inverse_budgets(v)[0],np.ceil(30*profiles.TARGETS).astype(int))
    return dict(self_exclusion_and_stable_boundary_tie=True,flat_map_fractional_credit=True,tied_inverse_requirements=True)


def register():
    from experiments.benchmark_20261019 import methods,metrics,truth
    assert not REG.exists();sources=[__file__,ms.__file__,profiles.__file__,main_fits.__file__,methods.__file__,metrics.__file__,truth.__file__,UMAP/'umap/umap_.py',UMAP/'umap/layouts.py']
    roster=[c for ds in ['monet','openalex'] for c in cells(ds)];pairs=[c for ds in ['monet','openalex'] for c in comparisons(ds)]
    immutable(REG,dict(status='registered',experiment_id='UC-U4-free-panel-geometry-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in sources],
        question='What geometry can a bounded native free-coordinate layout attain on the same small source panel, and how does it compare with existing neural projections?',
        hypothesis='A better fitted2D layout would show that the tested neural projection is below an attainable panel geometry, without locating the cause in network capacity, targets or generalization. A native16D layout may show a separate output-dimension tradeoff. Weak fitted layouts would remain recipe-specific, not a theorem about dimensional impossibility.',
        roles='Use only the existing16384 alignment_fit source records for new transductive layouts. This is an explicitly fitted geometry comparator, including its1024query points; the role has already served transform fitting and timing diagnostics. Do not fit alignment_check, dev, clean references, any confirmation or predecessor protected role. Neural gradients/supports remain unchanged. The panel is not a new unseen-query evaluation of these free coordinates.',
        evidence_context='Core2D development and alignment-check scale results were exposed. This fixed roster is an exploratory U4 continuation, not an independent confirmation or a repair of old scores.',
        construction='Two shared source graphs: all16384rows, exact blocked FP64 cosine on renormalized canonical source vectors,15nonself neighbors with stable-ID cutoff selection; cast chosen distances toFP32 for the inherited UMAP adapter. A64row timing pilot gates a4x+90s forecast within600s; independent full-reference rowwise witnesses bound FP64 arithmetic differences by1e-12 and selected FP32 distance cast error by6e-8 over cosine range[0,2]. Retain cutoff tie counts and all graph IDs/distances. No new embedding/data collection.',
        fit_recipe=dict(method='pinnedUMAP0.6.0',dimensions=[2,16],seed=42,epochs=200,init='spectral',negative_sample_rate=5,negative_selection_range=1638,negative_range_basis='floor10percent of16384support',n_neighbors=16,min_dist=.1,spread=1.,metric='cosine',cpu_threads_reserved=4),
        cells=roster,comparisons=pairs,
        evaluation='Every cell: first1024 alignment_fit identities query all16383other panel records. Native FP64 squared map distance with ordered component summation; FP64 source cosine, full source/map boundary ties. Six standard fixed/fractional recovery budgets, tails/zero/coverage/severity, five inverse budgets, exact coordinate collision count and source/map15-radius rank association. RNX/QNX/trustworthiness/continuity at15/64/256/1024/4096 and distance-rank correlation. All endpoints retained; matched conditional family contrasts for the frozen pair roster.',
        controls='Inherited panel metric qualification plus self/tie/inverse fixtures. Exact roles/source packs, real optimizer initialization captured once, coordinates finite, source-graph arithmetic witnesses, profile B15 agrees with panel QNX15, all model comparisons use identical query/family/reference roles.',
        costs='New CPU graph construction, four native layout fits, scoring and reporting charged. No new GPU. Panel coordinates/graph are fitted state, not a reusable inference/index service or a fair total-information budget against pretrained neural functions. Full-catalog and out-of-sample utility remain separate.',
        storage_compatibility='Neural score cells depend on completed projection receipts and read only retained full-horizon alignment_fit arrays. No clean/serving reference array or prefix coordinate is opened. This preserves the frozen prefix-reference retirement consumer roster.',
        forecast=dict(source_jobs=2,each_source_seconds=600,fit_jobs=4,each_fit_seconds=1200,score_jobs=14,each_score_seconds=900,contrast_jobs=12,each_contrast_seconds=300,max_cpu_core_hours_with_controllers=22.5,new_gpu_hours=0,anticipated_retained_storage_gib=.10,maximum_per_job_storage_gib=.015,largest_job_ram_gib=8),
        stopping='One seed/recipe, no selected best layout or hyperparameter sweep. Failures block only their own cells; fixed neural panel profiles and other dimensions remain independent. A failed cost forecast remains unresolved. Ordinary fit/work cutoffs and campaign limits apply. Never count this fitted panel as confirming generalization, a catalog-density comparison, a universally attainable bound or completion of teacher/student learnability.',promotion='Not assessed.'))
    for ds in ['monet','openalex']:
        graphp=ROOT/'reports'/f'free-panel-graph-{ds}-v1.json'
        enqueue(spec('19w-free-panel-graph-'+ds,MODULE+'.free_panel',['graph',ds],threads=4,memory=4,seconds=600,disk=.01,outputs=[graphp],card='U4',experiment='UC-U4-free-panel-geometry-v1',registration=REG,sources=sources),[])
        for d in [2,16]:
            out=ROOT/'data'/ds/f'free-panel-d{d}-v1/fit.json'
            enqueue(spec(f'19x-free-panel-fit-{ds}-d{d}',MODULE+'.free_panel',['fit',ds,d],threads=4,memory=8,seconds=1200,disk=.015,fit=True,outputs=[out],card='U4',experiment='UC-U4-free-panel-geometry-v1',registration=REG,sources=sources),[dict(path=str(graphp),status='complete')])
        for c in cells(ds):
            deps=[dict(path=str(ROOT/'reports/multiscale-panel-qualification-v1.json'),status='qualified')]
            if c['kind']=='free':deps.append(dict(path=str(ROOT/'data'/ds/f"free-panel-d{c['dimension']}-v1/fit.json"),status='complete'))
            else:
                producer=dict(c,kind='initial' if c['dimension']==2 else 'dimension')
                deps.append(dict(path=str(ms.projection_receipt(producer)),status='complete'))
            enqueue(spec('19y-free-panel-score-'+c['id'],MODULE+'.free_panel',['score',c['id']],threads=2,memory=4,seconds=900,disk=.015,outputs=[ROOT/'reports'/f"free-panel-score-{c['id']}-v1.json"],card='U4',experiment='UC-U4-free-panel-geometry-v1',registration=REG,sources=sources),deps)
        for p in comparisons(ds):
            enqueue(spec('19z-free-panel-contrast-'+p['id'],MODULE+'.free_panel',['contrast',p['id']],threads=2,memory=4,seconds=300,disk=.005,outputs=[ROOT/'reports'/f"free-panel-contrast-{p['id']}-v1.json"],card='U4',experiment='UC-U4-free-panel-geometry-v1',registration=REG,sources=sources),[dict(path=str(ROOT/'reports'/f"free-panel-score-{p[k]}-v1.json"),status='complete') for k in ['before','after']])


def graph(ds):
    from threadpoolctl import threadpool_limits
    start=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    controls=qualify();x,ids,families,bindings=panel(ds);indices=np.empty((N,15),np.int32);distances=np.empty((N,15),np.float32);ties=np.empty(N,np.int32)
    with threadpool_limits(limits=4):
        pilot=None
        for begin in range(0,N,64):
            tick=time.monotonic();end=min(begin+64,N);d=np.clip(1-x[begin:end]@x.T,0,2);d[np.arange(end-begin),np.arange(begin,end)]=np.inf
            for j in range(end-begin):
                take,cut,tie=nearest(d[j],ids);indices[begin+j]=take;distances[begin+j]=d[j,take];ties[begin+j]=tie
            if begin==0:
                pilot=time.monotonic()-tick;forecast=4*pilot*N/64+90
                if forecast>600:
                    immutable(ROOT/'reports'/f'free-panel-graph-{ds}-v1.json',dict(status='inconclusive_cost',registration=bind(REG),dataset=ds,inputs=bindings,pilot_seconds=pilot,forecast_seconds=forecast,elapsed_seconds=time.monotonic()-start,completed_utc=now()));return
        maxerr=0.
        for i in [0,1,63,512,4095,8192,16383]:
            d=np.clip(1-x@x[i],0,2);d[i]=np.inf;cut=np.partition(d,14)[14]
            exact=np.clip(1-np.sum(x[indices[i]]*x[i],axis=1),0,2)
            assert np.max(exact)<=cut+1e-12
            # Distances are intentionally cast toFP32 for the native graph.
            assert np.max(np.abs(exact-distances[i]))<=6e-8
            maxerr=max(maxerr,float(np.max(np.abs(exact-np.clip(1-x[indices[i]]@x[i],0,2)))))
        assert maxerr<=1e-12
    out=ROOT/'data'/ds/'free-panel-graph-v1';out.mkdir(exist_ok=True);p=out/'neighbors.npz';np.savez_compressed(p,indices=indices,distances=distances,cutoff_tie_count=ties,ids=ids,families=families)
    immutable(ROOT/'reports'/f'free-panel-graph-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,inputs=bindings,arrays=bind(p),rows=N,neighbors=15,controls=controls,pilot_seconds=pilot,forecast_seconds=forecast,
        independent_witness_max_arithmetic_error=maxerr,training_graph_distance_cast='FP64cosine selected graph distances cast toFP32; max absolute cast witness error≤6e-8',cutoff_tied_rows=int(np.count_nonzero(ties>1)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def fit(ds,d):
    d=int(d);start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    sys.path.insert(0,str(UMAP));import umap,umap.umap_ as module
    from experiments.benchmark_20261019.methods import adapt_graph,umap_source_identity
    from scipy import sparse
    from threadpoolctl import threadpool_limits
    assert umap.__version__=='0.6.0';x,ids,families,bindings=panel(ds);gp=ROOT/'reports'/f'free-panel-graph-{ds}-v1.json';g=read(gp);assert g['status']=='complete' and g['inputs']==bindings
    a=np.load(checked(g['arrays']));assert np.array_equal(a['ids'],ids);xf=x.astype(np.float32);ki,kd,adapter=adapt_graph(xf,a['indices'],a['distances'],distance_kind='cosine',unit_norm_verified=True)
    out=ROOT/'data'/ds/f'free-panel-d{d}-v1';out.mkdir(exist_ok=True);initial=[];original=module.optimize_layout_euclidean
    def capture(*args,**kwargs):
        z=args[0] if args else kwargs['head_embedding'];p=out/f'initial-{len(initial)}.npy';np.save(p,z);initial.append(bind(p));return original(*args,**kwargs)
    reducer=umap.UMAP(n_components=d,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,negative_sample_rate=5,negative_selection_range=1638,random_state=42,transform_seed=42,n_epochs=200,init='spectral',n_jobs=4,low_memory=True,precomputed_knn=(ki,kd,None),verbose=True)
    module.optimize_layout_euclidean=capture;tick=time.monotonic()
    try:
        with threadpool_limits(limits=4):z=np.asarray(reducer.fit_transform(xf),dtype=np.float32)
    finally:module.optimize_layout_euclidean=original
    fit_seconds=time.monotonic()-tick;assert len(initial)==1 and z.shape==(N,d) and np.isfinite(z).all()
    np.save(out/'coordinates.npy',z);sparse.save_npz(out/'layout-graph.npz',reducer.graph_.tocsr(),compressed=False)
    immutable(out/'fit.json',dict(status='complete',registration=bind(REG),dataset=ds,dimension=d,inputs=bindings,source_graph=bind(gp),graph_adapter=adapter,parameters=dict(reg['fit_recipe'],dimension=d),actual_epochs=int(reducer.n_epochs),
        umap_source_identity=umap_source_identity(),initialization=initial,coordinates=bind(out/'coordinates.npy'),fuzzy_graph=bind(out/'layout-graph.npz'),fit_seconds=fit_seconds,
        serving_status='Transductive fitted panel coordinates only; no reusable model, insertion or catalog state.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(identity):
    from experiments.benchmark_20261019 import metrics,truth
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    controls=qualify();c=next(c for c in reg['cells'] if c['id']==identity);ds=c['dataset'];x,ids,families,bindings=panel(ds)
    if c['kind']=='free':
        fp=ROOT/'data'/ds/f"free-panel-d{c['dimension']}-v1/fit.json";f=read(fp);assert f['status']=='complete' and f['inputs']==bindings;z=np.load(checked(f['coordinates'])).astype(np.float64);projection=dict(fit=bind(fp),coordinates=f['coordinates'])
    else:
        p=ROOT/'data'/ds/(f"projections-n{c['training_n']}-v1" if c['dimension']==2 else 'dimension-projections-v1')/'complete.json';r=read(p);assert r['status']=='complete';model=r['models'][f"w{c['width']}-u650874"];z=np.load(checked(model['coordinates']['alignment_fit'])).astype(np.float64);projection=dict(projection=bind(p),coordinates=model['coordinates']['alignment_fit'],fit=model['fit'],model=model['model'])
    assert z.shape==(N,c['dimension']) and np.isfinite(z).all();offsets=[0];tids=[];weights=[];cutoffs=[];high=[];scale=[];rho=[];ties=[];map_radii=[]
    with threadpool_limits(limits=2):
        for i in range(Q):
            h=np.clip(1-x@x[i],0,2);h[i]=np.inf;cut=np.partition(h,14)[14];take=np.flatnonzero(h<=cut);w=np.ones(len(take));border=h[take]==cut;w[border]=(15-np.count_nonzero(h<cut))/np.count_nonzero(border)
            assert np.isclose(w.sum(),15,rtol=0,atol=1e-12);offsets.append(offsets[-1]+len(take));tids.append(ids[take]);weights.append(w);cutoffs.append(cut);high.append(h)
            keep=np.arange(N)!=i;low=metrics._map_distance(z[i],z)[keep];v,r,t,_=ms.compare_distances(h[keep],low,ms.KS);scale.append(v);rho.append(r);ties.append(t);map_radii.append(np.partition(low,14)[14])
        high=np.asarray(high);tr=dict(offsets=np.asarray(offsets,np.int64),ids=np.concatenate(tids),weights=np.concatenate(weights),cutoff=np.asarray(cutoffs),query_ids_sha256=truth.array_sha256(ids[:Q]),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)),metric='cosine',backend='numpy-cpu-fp64-rowwise-dot',distance_arithmetic='Canonical panel vectors renormalized inFP64; clipped1-minus-dot',tie_policy='Complete exactFP64source cutoff ties retained fractionally')
        a=metrics.score_exact(z[:Q],z,ids[:Q],ids,tr,scaled_fractions=metrics.SCALED_FRACTIONS)
        a['top15_source_distance_excess']=np.maximum(high[np.arange(Q)[:,None],a['map_top15_reference_positions']]-np.asarray(cutoffs)[:,None],0)
        a['inverse_budget']=profiles.inverse_budgets(a);a['query_ids']=ids[:Q];a['query_families']=families[:Q];scale=np.asarray(scale);rho=np.asarray(rho)
        assert np.allclose(a['recall'][:,0],scale[:,0,0],rtol=0,atol=1e-12) and np.allclose(a['coverage'],1,rtol=0,atol=1e-12)
        summary=metrics._summary(a);summary['zero_recovery_fraction']=(a['recall']==0).mean(0).tolist();summary['recall_uncertainty']=profiles.mean_intervals(a['recall'],families[:Q])
        summary['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],matrix_orientation='quantile_by_target',quantiles=np.quantile(a['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
        sz=z.astype(np.float32);sz[sz==0]=0;unique=len(np.unique(sz,axis=0));density_rho=float(spearmanr(cutoffs,map_radii).statistic) if np.ptp(map_radii)>0 and np.ptp(cutoffs)>0 else None
        scale_ci=profiles.mean_intervals(scale.reshape(Q,-1),families[:Q]);valid=np.isfinite(rho);rho_ci=profiles.mean_intervals(rho[valid,None],families[:Q][valid]) if valid.any() else None
    ap=ROOT/'reports'/f'free-panel-score-{identity}-v1.npz';payload={k:v for k,v in a.items() if isinstance(v,np.ndarray)};payload.update(scale_metrics=scale,rank_spearman=rho,boundary_tied=np.asarray(ties),source15_radius=np.asarray(cutoffs),map15_radius_squared=np.asarray(map_radii));np.savez_compressed(ap,**payload)
    immutable(ROOT/'reports'/f'free-panel-score-{identity}-v1.json',dict(status='complete',experiment_id=reg['experiment_id'],registration=bind(REG),cell=c,inputs=bindings,projection=projection,queries=Q,references=N,eligible_per_query=N-1,query_role='alignment_fit panel; transductively fitted for free layouts, absent from original neural training',
        per_query=bind(ap),profile=summary,ks=ms.KS.tolist(),scale_metric_order=['QNX','RNX','trustworthiness','continuity'],scale_estimates=scale_ci,rank_spearman=dict(defined_queries=int(valid.sum()),total_queries=Q,uncertainty=rho_ci),
        boundary_tied_query_fraction=np.asarray(ties).mean(0).tolist(),density=dict(unique_coordinate_rows=unique,coordinate_collision_fraction=1-unique/N,source_map15_radius_spearman=density_rho,scope='Exact coordinate equality and descriptive rank association on this small fixed panel'),controls=controls,
        validity='Exact source/query identities, complete boundary ties, self exclusion and B15/QNX15 agreement passed.',mechanism='Fitted panel attainability versus neural projection; information, objective and optimization budgets differ.',utility='Only the fixed16384panel. No unseen-query/free-layout service or catalog-density claim.',promotion='Not assessed.',uncertainty='Conditional2000query-family intervals for fixed fits/panel; no fitting, reference-draw or simultaneous coverage.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def contrast(identity):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    c=next(v for v in reg['comparisons'] if v['id']==identity);pp=[ROOT/'reports'/f"free-panel-score-{c[k]}-v1.json" for k in ['before','after']];rr=[read(p) for p in pp];a,b=[dict(np.load(checked(r['per_query']))) for r in rr]
    assert rr[0]['inputs']==rr[1]['inputs']
    for key in ['query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels']:assert np.array_equal(a[key],b[key])
    def values(v):return np.c_[v['recall'],(v['recall']==0).astype(float),v['inverse_budget'],v['top15_source_distance_excess'].mean(1)]
    names=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    with threadpool_limits(limits=2):
        quality=profiles.mean_intervals(values(b)-values(a),a['query_families']);scale=profiles.mean_intervals((b['scale_metrics']-a['scale_metrics']).reshape(Q,-1),a['query_families'])
    immutable(ROOT/'reports'/f'free-panel-contrast-{identity}-v1.json',dict(status='complete',registration=bind(REG),**c,endpoints=[bind(p) for p in pp],direction='after minus before',feature_order=names,quality_effects=quality,scale_effects=scale,ks=ms.KS.tolist(),scale_metric_order=rr[0]['scale_metric_order'],scope='Conditional paired family intervals on identical panel queries; transductive fitted geometry versus neural projection has different training information and objective, not a clean generalization/architecture effect.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
