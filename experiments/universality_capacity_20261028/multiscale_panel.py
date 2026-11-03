"""Small-panel neighborhood preservation with explicit tie and population semantics."""
from .common import *
from .jobs import spec,enqueue
from . import profiles
import numpy as np
import sys,time,itertools

REG=ROOT/'registrations/U0-multiscale-panel-v1.json'
KS=np.array([15,64,256,1024,4096],np.int64)
QUERIES=1024
REFERENCE=16384


def ranks_and_membership(distances,ks):
    """Expected ranks/membership under uniform ordering within each exact tie."""
    d=np.asarray(distances,np.float64);assert np.isfinite(d).all()
    order=np.argsort(d,kind='stable');ordered=d[order]
    starts=np.flatnonzero(np.r_[True,ordered[1:]!=ordered[:-1]])
    ends=np.r_[starts[1:],len(d)];sizes=ends-starts
    low=np.empty(len(d),np.float64);high=np.empty(len(d),np.float64)
    low[order]=np.repeat(starts+1,sizes);high[order]=np.repeat(ends,sizes)
    count=high-low+1;member=[];excess=[];boundary_tied=[]
    for k in ks:
        member.append(np.clip(k-low+1,0,count)/count)
        first=np.maximum(low,k+1);terms=np.maximum(high-first+1,0)
        excess.append(terms*(first+high-2*k)/(2*count))
        boundary_tied.append(bool(np.any((low<=k)&(high>k))))
    return np.asarray(member),np.asarray(excess),(low+high)/2,np.asarray(boundary_tied),int(np.sum(sizes[sizes>1]))


def compare_distances(source,map_distance,ks):
    n=len(source)+1;ks=np.asarray(ks,np.int64);assert np.all((ks>0)&(ks<n/2))
    hs,es,rs,ts,cs=ranks_and_membership(source,ks)
    hm,em,rm,tm,cm=ranks_and_membership(map_distance,ks)
    q=np.sum(hs*hm,axis=1)/ks
    r=((n-1)*q-ks)/(n-1-ks)
    normal=2/(ks*(2*n-3*ks-1))
    trust=1-normal*np.sum(hm*es,axis=1)
    continuity=1-normal*np.sum(hs*em,axis=1)
    assert np.all((trust>=-1e-12)&(trust<=1+1e-12)) and np.all((continuity>=-1e-12)&(continuity<=1+1e-12))
    a=rs-rs.mean();b=rm-rm.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    rho=float(a@b/den) if den>0 else np.nan
    return np.stack([q,r,trust,continuity],axis=1),rho,np.stack([ts,tm],axis=1),[cs,cm]


def brute_expectation(source,map_distance,k):
    """Independent enumeration oracle for small tied fixtures."""
    def orders(values):
        groups=[]
        for value in np.unique(values):groups.append(list(itertools.permutations(np.flatnonzero(values==value))))
        return [np.concatenate(p) for p in itertools.product(*groups)]
    result=[];n=len(source)+1
    for a in orders(np.asarray(source)):
        ra=np.empty(n-1,int);ra[a]=np.arange(1,n)
        for b in orders(np.asarray(map_distance)):
            rb=np.empty(n-1,int);rb[b]=np.arange(1,n)
            q=len(set(a[:k])&set(b[:k]))/k
            result.append([q,((n-1)*q-k)/(n-1-k),1-2*np.maximum(ra[b[:k]]-k,0).sum()/(k*(2*n-3*k-1)),
                1-2*np.maximum(rb[a[:k]]-k,0).sum()/(k*(2*n-3*k-1))])
    return np.mean(result,axis=0)


def qualify():
    started=time.monotonic();tests=[]
    fixtures=[([0,1,2,3,4],[0,1,2,3,4]),([0,1,2,3,4],[4,3,2,1,0]),
        ([0,0,1,2,2],[0,1,1,2,3]),([0,1,2,3,4],[0,0,0,0,0]),([0,0,0,0,0],[0,0,0,0,0])]
    for source,map_distance in fixtures:
        for k in [1,2]:
            got=compare_distances(source,map_distance,[k])[0][0];expected=brute_expectation(np.asarray(source),np.asarray(map_distance),k)
            assert np.allclose(got,expected,rtol=0,atol=2e-13),(got,expected)
            tests.append(dict(source=source,map_distance=map_distance,k=k,expected=expected.tolist(),actual=got.tolist()))
    identity=compare_distances(np.arange(99),np.arange(99),[1,15,30])[0];assert np.array_equal(identity,np.ones_like(identity))
    collapsed=compare_distances(np.arange(99),np.zeros(99),[1,15,30])[0];assert np.allclose(collapsed[:,1],0,atol=1e-14)
    rng=np.random.default_rng(271028);x=rng.normal(size=(31,5));z=x@rng.normal(size=(5,2));source=((x-x[0])**2).sum(1)[1:];mapped=((z-z[0])**2).sum(1)[1:]
    a=compare_distances(source,mapped,[5])[0][0];b=compare_distances(mapped,source,[5])[0][0]
    assert np.allclose(a[:2],b[:2]) and a[2]==b[3] and a[3]==b[2]
    from sklearn.manifold import trustworthiness
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    measured=measure(x,z,len(x),[5])[0][:,0]
    standard=[trustworthiness(x,z,n_neighbors=5),trustworthiness(z,x,n_neighbors=5)]
    assert np.allclose(measured[:,2:].mean(0),standard,rtol=0,atol=2e-13)
    immutable(ROOT/'reports/multiscale-panel-qualification-v1.json',dict(status='qualified',registration=bind(REG),tests=tests,
        exact_identity_passed=True,collapsed_map_RNX_zero=True,source_map_swap_exchanges_T_C=True,untied_sklearn_T_C_agreement=standard,
        tie_scope='Expected conventional metrics under independent uniform ordering inside exact source/map distance ties. Identical tied representations need not score1; collapsed RNX is0 rather than a stable-ID artifact.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def cell_records():
    result=[]
    for ds in ['monet','openalex']:
        for n in [1000000,4000000]:
            for w in [1024,2048]:
                result.append(dict(dataset=ds,training_n=n,width=w,dimension=2,updates=650874,kind='initial'))
        result += [dict(dataset=ds,training_n=1000000,width=2048,dimension=2,updates=323102,kind='initial'),
            dict(dataset=ds,training_n=1000000,width=4096,dimension=2,updates=323102,kind='large'),
            dict(dataset=ds,training_n=4000000,width=1024,dimension=16,updates=650874,kind='dimension')]
    for c in result:c['id']=f"{c['dataset']}-n{c['training_n']}-w{c['width']}-d{c['dimension']}-u{c['updates']}"
    return result


def projection_path(c):
    folder=f"projections-n{c['training_n']}-v1" if c['kind']=='initial' else c['kind']+'-projections-v1'
    return ROOT/'data'/c['dataset']/folder/'complete.json'


def projection_receipt(c):
    job=f"14b-project-{c['dataset']}-n{c['training_n']}" if c['kind']=='initial' else ('14c-large-project-' if c['kind']=='large' else '14b-d16-project-')+c['dataset']
    return ROOT/'jobs'/job/'receipt.json'


def inputs(c,role):
    ds=c['dataset'];er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');pack=np.load(checked(er['alignment'][role]))
    rp=projection_path(c);pr=read(rp);assert pr['status']=='complete';model=pr['models'][f"w{c['width']}-u{c['updates']}"]
    # Read exactly one alignment array. Prefix reference caches are not used.
    coord=checked(model['coordinates'][role]);z=np.load(coord).astype(np.float64)
    assert z.shape==(REFERENCE,c['dimension']);x=pack['vectors'].astype(np.float64);ids=pack['ids']
    assert x.shape==(REFERENCE,768) and len(np.unique(ids))==REFERENCE
    norms=np.linalg.norm(x,axis=1);assert np.all(norms>0);x/=norms[:,None]
    roles=read(ROOT/'data'/ds/'roles.json');rr=roles['records'][role]
    rid=np.load(checked(rr['ids']),mmap_mode='r');rows=np.load(checked(rr['selector']),mmap_mode='r')
    assert np.array_equal(ids,rid)
    components=np.load(ROOT/'data'/ds/'components.u32.npy',mmap_mode='r');families=np.asarray(components[rows])
    bindings=dict(projection=bind(rp),coordinates=bind(coord),source_pack=er['alignment'][role],fit=model['fit'],model=model['model'],roles=bind(ROOT/'data'/ds/'roles.json'))
    return x,z,ids,families,bindings


def measure(x,z,queries,ks=KS):
    out=[];rhos=[];ties=[];tied_rows=[]
    for i in range(queries):
        keep=np.arange(len(x))!=i
        high=np.clip(1-x@x[i],0,2)[keep]
        delta=z-z[i];low=np.einsum('ij,ij->i',delta,delta)[keep]
        values,rho,tie,count=compare_distances(high,low,ks)
        out.append(values);rhos.append(rho);ties.append(tie);tied_rows.append(count)
    return np.asarray(out),np.asarray(rhos),np.asarray(ties),np.asarray(tied_rows)


def pilot(ds):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    c=next(v for v in reg['cells'] if v['dataset']==ds and v['training_n']==1000000 and v['width']==1024)
    x,z,ids,families,bindings=inputs(c,'alignment_fit')
    t=time.monotonic();values=measure(x,z,64);seconds=time.monotonic()-t
    # Tiny independent source-cosine and map-distance arithmetic witnesses.
    import math
    maxerr=0.
    for i,j in [(0,15),(1,128),(32,8192),(63,16383)]:
        direct=1-math.fsum(float(a)*float(b) for a,b in zip(x[i],x[j]));got=float(1-x[j]@x[i]);maxerr=max(maxerr,abs(direct-got))
    assert maxerr<1e-12
    forecast=seconds*(QUERIES/64)*4+90
    status='qualified' if forecast<=840 else 'inconclusive_cost'
    immutable(ROOT/'reports'/f'multiscale-panel-pilot-{ds}-v1.json',dict(status=status,registration=bind(REG),dataset=ds,inputs=bindings,
        measured_queries=64,reference_count=REFERENCE,measured_seconds=seconds,forecast_seconds_with_4x_and_90s_margin=forecast,job_bound_seconds=900,
        numerical_witness_max_absolute_error=maxerr,pilot_quality_outcomes_not_used_for_selection=True,
        scope='Timing only on alignment-fit; all prespecified cells and scales remain. No new outcome-based tuning.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def run(identity):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    c=next(v for v in reg['cells'] if v['id']==identity)
    assert read(ROOT/'reports'/f"multiscale-panel-pilot-{c['dataset']}-v1.json")['status']=='qualified'
    x,z,ids,families,bindings=inputs(c,'alignment_check');values,rhos,ties,tied_rows=measure(x,z,QUERIES)
    arrays=ROOT/'reports'/f'multiscale-panel-{identity}-v1.npz'
    np.savez_compressed(arrays,metrics=values,rank_spearman=rhos,boundary_tied=ties,tied_reference_counts=tied_rows,query_ids=ids[:QUERIES],query_families=families[:QUERIES],ks=KS)
    flat=values.reshape(QUERIES,-1);uncertainty=profiles.mean_intervals(flat,families[:QUERIES]);valid=np.isfinite(rhos)
    correlation=dict(defined_queries=int(valid.sum()),total_queries=QUERIES,coverage=float(valid.mean()),
        uncertainty=profiles.mean_intervals(rhos[valid,None],families[:QUERIES][valid]) if valid.any() else None)
    immutable(ROOT/'reports'/f'multiscale-panel-{identity}-v1.json',dict(status='complete',registration=bind(REG),**c,inputs=bindings,
        queries=QUERIES,reference_count_including_query=REFERENCE,eligible_reference_count_per_query=REFERENCE-1,reference_policy='alignment_check within-panel, self ID excluded',
        metric_order=['QNX','RNX','trustworthiness','continuity'],column_order=[f'{metric}:K{k}' for k in KS for metric in ['QNX','RNX','trustworthiness','continuity']],ks=KS.tolist(),
        estimates=uncertainty,rank_spearman=correlation,boundary_tied_query_fraction=ties.mean(0).tolist(),tied_reference_count_quantiles=np.quantile(tied_rows,[0,.5,.9,1],axis=0).tolist(),
        per_query=bind(arrays),validity='Exact panel ranks, fractional boundary membership and independently checked tie expectations; original qualified FP32 projections, FP64 distance arithmetic.',
        mechanism='Matched-K neighborhood preservation across fixed scales, intrusion and omission rank penalties, and per-query all-reference distance-rank correlation.',
        utility='Only the16384-record alignment-check panel. K counts both source and map neighbors; this is not source-top15 recovery within a K-candidate catalog.',
        promotion='Not assessed. No gate or model selection is added.',
        uncertainty_scope='2000 query-family bootstrap replicates conditional on fixed models, this reference panel and query selection; reference/fit/draw variation and simultaneous coverage are not estimated.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def comparisons(cells):
    out=[]
    for ds in ['monet','openalex']:
        def cell(n,w,d=2,u=650874):return next(c['id'] for c in cells if c['dataset']==ds and (c['training_n'],c['width'],c['dimension'],c['updates'])==(n,w,d,u))
        for width in [1024,2048]:out.append(dict(dataset=ds,name=f'support-width{width}',before=cell(1000000,width),after=cell(4000000,width)))
        for n in [1000000,4000000]:out.append(dict(dataset=ds,name=f'width-support{n}',before=cell(n,1024),after=cell(n,2048)))
        out.append(dict(dataset=ds,name='native16D-small4M',before=cell(4000000,1024),after=cell(4000000,1024,16)))
        out.append(dict(dataset=ds,name='large-medium-Wshort1M',before=cell(1000000,2048,2,323102),after=cell(1000000,4096,2,323102)))
    return out


def contrast(ds,name):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    c=next(v for v in reg['contrasts'] if v['dataset']==ds and v['name']==name)
    paths=[ROOT/'reports'/f"multiscale-panel-{c[k]}-v1.json" for k in ['before','after']]
    records=[read(p) for p in paths];a,b=[np.load(checked(r['per_query'])) for r in records]
    assert all(np.array_equal(a[k],b[k]) for k in ['query_ids','query_families','ks'])
    assert records[0]['inputs']['source_pack']==records[1]['inputs']['source_pack']
    delta=b['metrics']-a['metrics'];valid=np.isfinite(a['rank_spearman'])&np.isfinite(b['rank_spearman'])
    immutable(ROOT/'reports'/f'multiscale-contrast-{ds}-{name}-v1.json',dict(status='complete',registration=bind(REG),**c,
        endpoints=[bind(p) for p in paths],direction='after minus before',column_order=records[0]['column_order'],ks=a['ks'].tolist(),
        estimates=profiles.mean_intervals(delta.reshape(len(delta),-1),a['query_families']),
        rank_spearman_change=dict(queries=int(valid.sum()),coverage=float(valid.mean()),uncertainty=profiles.mean_intervals((b['rank_spearman']-a['rank_spearman'])[valid,None],a['query_families'][valid]) if valid.any() else None),
        scope='Paired fixed-query/fixed-reference conditional family bootstrap; no fit/draw or simultaneous interval. All prespecified scales retained, no new promotion gate.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    import sklearn.manifold._t_sne as sklearn_source
    assert not REG.exists();cells=cell_records();pairs=comparisons(cells);sources=[__file__,profiles.__file__,sklearn_source.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U0-multiscale-panel-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in sources],cells=cells,contrasts=pairs,
        question='Do capacity, support and native dimension change neighborhood preservation at broader scales, or mainly the tight retrieval endpoint? Which direction of rank error changes?',
        evidence_context='Existing2D retrieval/geometry results are exposed. This is an explicitly exploratory completion of the plan small-panel RNX/trustworthiness/continuity diagnostic, not independent confirmation or a new promotion test.',
        population=dict(role='alignment_check',queries='First1024 identities of its frozen randomized order',reference_count=REFERENCE,self_exclusion='Same source ID only',family_scope='Original whole-family role separation retained; within-role family labels retained for conditional uncertainty'),
        scales=KS.tolist(),arithmetic='Source cosine after FP64 renormalization of qualified storedFP32 vectors; native map squared Euclidean inFP64. No new projection, display reduction, dataset or embedding. Same query/reference identities for every cell.',
        definitions='QNX(K)=expected intersection of source/map K-neighborhoods divided byK. RNX=((N-1)*QNX-K)/(N-1-K),N=16384. T/C use standard1-based rank-surplus normalization2/[K*(2N-3K-1)]. Exact ties are integrated analytically as independent uniform tie permutations; full-collapseRNX=0, identical tied spaces need not score1. Spearman uses midranks and reports defined-query coverage.',
        controls='Independent brute enumeration over source/map tie permutations; distinct identity; map collapse; source/map swap exchanges T/C; agreement with installed sklearn trustworthiness and reversed-space continuity on distinct fixtures. Separate64-query alignment-fit timing pilots with4x extrapolation plus90seconds; each main stage requires forecast<=840seconds under900second bound.',
        uncertainty='2000 conditional query-family bootstrap replicates, all scales/metrics retained. No simultaneous/fit/draw interval. No quality-selected cell, scale or checkpoint.',
        storage_compatibility='Only retained alignment arrays and existing source packs are read. No reference-clean/reference-serving prefix array is opened; reconstruction/retirement jobs are independent. Dependencies use completed projection-stage receipts, and original manifests remain immutable.',
        forecast=dict(qualification_seconds=600,pilot_each_seconds=600,pilots=2,main_jobs=len(cells),main_each_seconds=900,threads=2,host_gib=2,contrast_jobs=len(pairs),contrast_each_seconds=600,contrast_threads=1,each_disk_gib=.005,new_gpu_hours=0,total_cpu_core_hours_bound=16.,total_new_disk_gib_bound=.145),
        stopping='A measurement control or cost failure blocks only this diagnostic. Ordinary resource/deadline admission applies; unfinished models stay pending/unexecuted. No continuation or weakened tie/precision rule is automatic.',
        changed_training_or_existing_gates=False))
    qualify_path=ROOT/'reports/multiscale-panel-qualification-v1.json'
    enqueue(spec('19h-multiscale-qualification',MODULE+'.multiscale_panel',['qualify'],threads=2,memory=2,seconds=600,disk=.005,outputs=[qualify_path],card='U0',experiment='UC-U0-multiscale-panel-v1',registration=REG,sources=sources,category='preparation'),[])
    for ds in ['monet','openalex']:
        c=next(v for v in cells if v['dataset']==ds and v['training_n']==1000000 and v['width']==1024)
        pilot_path=ROOT/'reports'/f'multiscale-panel-pilot-{ds}-v1.json'
        enqueue(spec('19h-multiscale-pilot-'+ds,MODULE+'.multiscale_panel',['pilot',ds],threads=2,memory=2,seconds=600,disk=.005,outputs=[pilot_path],card='U0',experiment='UC-U0-multiscale-panel-v1',registration=REG,sources=sources,category='preparation'),
            [dict(path=str(qualify_path),status='qualified'),dict(path=str(projection_receipt(c)),status='complete')])
    for c in cells:
        enqueue(spec('19i-multiscale-'+c['id'],MODULE+'.multiscale_panel',['run',c['id']],threads=2,memory=2,seconds=900,disk=.005,
            outputs=[ROOT/'reports'/f"multiscale-panel-{c['id']}-v1.json"],card='U0',experiment='UC-U0-multiscale-panel-v1',registration=REG,sources=sources),
            [dict(path=str(ROOT/'reports'/f"multiscale-panel-pilot-{c['dataset']}-v1.json"),status='qualified'),dict(path=str(projection_receipt(c)),status='complete')])
    for c in pairs:
        enqueue(spec(f"19j-multiscale-contrast-{c['dataset']}-{c['name']}",MODULE+'.multiscale_panel',['contrast',c['dataset'],c['name']],threads=1,memory=2,seconds=600,disk=.005,
            outputs=[ROOT/'reports'/f"multiscale-contrast-{c['dataset']}-{c['name']}-v1.json"],card='U0',experiment='UC-U0-multiscale-panel-v1',registration=REG,sources=sources),
            [dict(path=str(ROOT/'reports'/f"multiscale-panel-{c[k]}-v1.json"),status='complete') for k in ['before','after']])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
