"""Bounded exact nearest-training-support diagnosis on frozen query roles."""
from .common import *
from .jobs import spec, enqueue
from . import sources, profiles, contrasts, cohort_profiles
import numpy as np
import sys, time

REG = ROOT/'registrations/U5-exact-support-distance-v1.json'
CELLS = contrasts.CELLS


def files():
    return [__file__, sources.__file__, profiles.__file__, contrasts.__file__, cohort_profiles.__file__,
            REPO/'experiments/benchmark_20261019/metrics.py']


def register():
    immutable(REG,dict(status='registered',created_utc=now(),experiment_id='UC-U5-exact-support-distance-v1',
        campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files()],
        motivated_by=bind(ROOT/'reports/cohort-profiles-monet-v1.json'),
        hypothesis='Source-centroid distance and exact nearest-training-support distance can order query difficulty differently. More support may reduce nearest distance without comparable gains in tight map recovery. Diagnose these associations before assigning a causal coverage explanation.',
        roster='Both existing spaces; all1024 frozen evaluation calibration queries and4096 development queries, against the frozen nested A1M/A4M training support. All four full-horizon2D capacity/support models. Existing development outcomes are exposed. No confirmation, replication, new data or new fit.',
        arithmetic='Exhaustive CPU FP64 cosine dot/norm on qualified canonical FP32 source vectors.20000 source rows per read and256 queries per GEMM. Retain nearest distance and stable-minimum-ID tie witness. Four independent rowwise full-support witnesses must have identical nearest IDs and distance discrepancy at most1e-12. No approximate search.',
        roles='Development and calibration families are disjoint from the prospective training union. Verify query/source ID exclusion and exact A1M prefix identity inside A4M. Full nested support uses the same distance arithmetic and must never increase the nearest distance.',
        cost_pilot='First256 frozen calibration queries against A1M, before new full-query nearest-support outcomes. Separately time source reads and distance/update work. Forecast4x source reads and4x20x query work with2x safety, plus120seconds. Full stage admitted only if forecast<=7200seconds; preserve roster if limited.',
        strata='For each support size, freeze quartile cuts from its1024 calibration nearest distances. Primary strata use A1M cuts and identical queries under all four models; A4M strata are a separate secondary readout. Retain all six retrieval budgets, recall tails, coverage, pooled top15 source-distance severity, inverse candidate budgets, zero fractions and paired capacity/support contrasts. No retuning of earlier gates or predictors.',
        uncertainty='2000 within-stratum query-family resamples shared across all model/contrast columns. Intervals are conditional on fixed fits, source support and thresholds, not simultaneous or fit/draw uncertainty. Spearman associations are descriptive point estimates without a new significance gate.',
        distinction='Exact nearest-source distance is distinct from coarse centroid distance, source-neighbor radius and intrinsic dimension. Associations do not identify a causal sampling effect, and different support-specific strata are not interchangeable populations.',
        resources=dict(each_pilot_threads=4,each_pilot_ram_gib=4,each_pilot_seconds=900,
            each_full_threads=4,each_full_ram_gib=8,each_full_seconds=7200,each_full_disk_gib=.02,
            each_profile_threads=2,each_profile_ram_gib=4,each_profile_seconds=1200,each_profile_disk_gib=.02,gpu_hours=0),
        stopping='Stop only the affected diagnostic on identity, arithmetic witness, nested-distance, forecast or resource failure. Changed methods require a new identity. No full-stage launch from a resource-limited pilot.'))
    for ds in ['openalex','monet']:
        pilot=ROOT/'reports'/f'support-distance-pilot-{ds}-v1.json'
        full=ROOT/'reports'/f'support-distance-{ds}-v1.json'
        score=ROOT/'reports'/f'support-distance-profiles-{ds}-v1.json'
        shared=dict(card='U5',experiment='UC-U5-exact-support-distance-v1',registration=REG,sources=files(),category='diagnostic')
        enqueue(spec('19d-support-distance-pilot-'+ds,MODULE+'.support_distance',['pilot',ds],
            threads=4,memory=4,seconds=900,disk=.005,outputs=[pilot],**shared),
            [dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')])
        enqueue(spec('19e-support-distance-full-'+ds,MODULE+'.support_distance',['full',ds],
            threads=4,memory=8,seconds=7200,disk=.02,outputs=[full],**shared),
            [dict(path=str(pilot),status='admitted')])
        enqueue(spec('19f-support-distance-profiles-'+ds,MODULE+'.support_distance',['score',ds],
            threads=2,memory=4,seconds=1200,disk=.02,outputs=[score],**shared),
            [dict(path=str(full),status='complete'),dict(path=str(ROOT/'reports'/f'cohort-profiles-{ds}-v1.json'),status='complete')])


def nearest_update(old_d, old_i, distance, ids):
    if not len(ids): return
    where=np.argmin(distance,axis=1);best=distance[np.arange(len(distance)),where]
    chosen=np.asarray(ids[where],np.int64).copy()
    tied=np.count_nonzero(distance==best[:,None],axis=1)>1
    for row in np.flatnonzero(tied): chosen[row]=np.min(ids[distance[row]==best[row]])
    replace=(best<old_d)|((best==old_d)&(chosen<old_i))
    old_d[replace]=best[replace];old_i[replace]=chosen[replace]


def fixture():
    # Nested support, complete cross-chunk nearest ties and stable ID choice.
    x=np.asarray([[1,0],[0,1],[1,0],[-1,0],[0,-1],[1,1]],np.float64)
    ids=np.asarray([30,20,10,40,50,60],np.int64);q=np.asarray([[1,0],[0,1],[1,-1]],np.float64)
    d=1-np.clip(q@x.T/(np.linalg.norm(q,axis=1)[:,None]*np.linalg.norm(x,axis=1)[None,:]),-1,1)
    results=[]
    for n in [2,6]:
        dd=np.full(len(q),np.inf);ii=np.full(len(q),np.iinfo(np.int64).max,np.int64)
        for a in range(0,n,2):nearest_update(dd,ii,d[:,a:min(a+2,n)],ids[a:min(a+2,n)])
        expected=d[:,:n].min(1)
        expected_i=np.asarray([ids[:n][d[row,:n]==expected[row]].min() for row in range(len(q))])
        assert np.array_equal(dd,expected) and np.array_equal(ii,expected_i)
        results.append(dd)
    assert np.all(results[1]<=results[0])
    return dict(nested_support=True,cross_chunk_nearest_ties=True,stable_minimum_id=True,exhaustive_oracle=True)


def query_pack(ds, pilot=False):
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);qp=np.load(checked(er['queries']))
    cal=np.arange(*er['query_ranges']['calibration']);dev=np.arange(*er['query_ranges']['dev'])
    assert len(cal)==1024 and len(dev)==4096
    pos=cal[:256] if pilot else np.r_[cal,dev]
    return erp,qp,pos


def scan(ds, pilot=False):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    controls=fixture();erp,qp,pos=query_pack(ds,pilot);q=np.asarray(qp['vectors'][pos],np.float64)
    qi=np.asarray(qp['ids'][pos],np.int64);qn=np.linalg.norm(q,axis=1);assert np.all(qn>0)
    source=sources.Source(ds);small=source.role('train_A_1000000')
    large=small if pilot else source.role('train_A_4000000')
    assert np.array_equal(small.rows,large.rows[:len(small)]) and np.array_equal(small.ids,large.ids[:len(small)])
    order=np.argsort(large.rows,kind='stable');qsort=np.sort(qi);witness_rows=np.unique(np.linspace(0,len(q)-1,4).astype(np.int64))
    dist=np.full((len(q),2),np.inf);ids=np.full((len(q),2),np.iinfo(np.int64).max,np.int64)
    wd=np.full((len(witness_rows),2),np.inf);wi=np.full((len(witness_rows),2),np.iinfo(np.int64).max,np.int64)
    read_s=0.;math_s=0.;digest=hashlib.sha256();out=ROOT/'data'/ds/'support-distance-v1';out.mkdir(exist_ok=True)
    with threadpool_limits(limits=4):
        for start in range(0,len(large),20000):
            a=time.monotonic();ix=order[start:start+20000];rid=np.asarray(large.ids[ix],np.int64);x32=large[ix]
            read_s+=time.monotonic()-a;a=time.monotonic()
            where=np.searchsorted(qsort,rid);assert not np.any((where<len(qsort))&(qsort[np.minimum(where,len(qsort)-1)]==rid))
            digest.update(large.rows[ix].tobytes());digest.update(x32.tobytes())
            x=x32.astype(np.float64);rn=np.linalg.norm(x,axis=1);assert np.all(rn>0) and np.isfinite(x).all()
            mask=ix<len(small)
            for begin in range(0,len(q),256):
                end=min(begin+256,len(q));d=1-np.clip((q[begin:end]@x.T)/(qn[begin:end,None]*rn[None,:]),-1,1)
                nearest_update(dist[begin:end,1],ids[begin:end,1],d,rid)
                if np.any(mask):nearest_update(dist[begin:end,0],ids[begin:end,0],d[:,mask],rid[mask])
            witness=1-np.clip(np.stack([np.sum(x*q[row],axis=1,dtype=np.float64)/(qn[row]*rn) for row in witness_rows]),-1,1)
            nearest_update(wd[:,1],wi[:,1],witness,rid)
            if np.any(mask):nearest_update(wd[:,0],wi[:,0],witness[:,mask],rid[mask])
            math_s+=time.monotonic()-a
            if start%200000==0:write(out/('pilot-live.json' if pilot else 'live.json'),dict(status='running',source_rows_completed=start+len(ix),source_rows_total=len(large),read_seconds=read_s,math_seconds=math_s,updated_utc=now()))
    assert np.isfinite(dist).all() and np.all(dist[:,1]<=dist[:,0])
    assert np.array_equal(ids[witness_rows],wi),'Independent full-support nearest-ID witness mismatch'
    difference=float(np.max(np.abs(dist[witness_rows]-wd)));assert difference<=1e-12
    arr=out/('pilot.npz' if pilot else 'nearest-support.npz')
    np.savez_compressed(arr,query_pack_positions=pos,query_ids=qi,families=qp['families'][pos],nearest_distance=dist,nearest_ids=ids)
    result=dict(status='complete',dataset=ds,registration=bind(REG),evaluation=bind(erp),roles=bind(source.role_path),arrays=bind(arr),
        support_sizes=[len(small),len(large)],query_count=len(q),source_rows=len(large),read_seconds=read_s,math_seconds=math_s,
        canonical_source_chunk_sha256=digest.hexdigest(),pca_verified_rows=source.verified_rows,
        controls=controls,full_support_witness_query_rows=witness_rows.tolist(),witness_nearest_ids_exact=True,max_witness_distance_delta=difference,
        nested_distance_monotonic=True,query_ids_disjoint_from_support=True,calibration_rows=256 if pilot else 1024,
        elapsed_seconds=time.monotonic()-t,completed_utc=now())
    source.close();return result


def pilot(ds):
    r=scan(ds,True)
    forecast=2*(4*r['read_seconds']+4*20*r['math_seconds'])+120
    r.update(status='admitted' if forecast<=7200 else 'resource_limited',full_scan_forecast_seconds=forecast,
        forecast_basis='2*(4*measured source read +4*20*measured distance/update work)+120seconds. Same256-query kernel; four times support and twenty times queries. Includes conservative duplicate nearest-update work in the pilot.')
    immutable(ROOT/'reports'/f'support-distance-pilot-{ds}-v1.json',r)


def full(ds):
    pp=ROOT/'reports'/f'support-distance-pilot-{ds}-v1.json';pilot=read(pp);assert pilot['status']=='admitted' and pilot['full_scan_forecast_seconds']<=7200
    r=scan(ds);r.update(pilot=bind(pp),validity='Qualified canonical source input, exhaustive FP64 nearest distance, nested roles and independent rowwise witnesses.',
        mechanism='Exact source-support distance; quality associations require the separate matched-profile stage.',utility='Diagnostic geometry only; no new fit or service policy.',promotion='Not assessed.')
    immutable(ROOT/'reports'/f'support-distance-{ds}-v1.json',r)


def score(ds):
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import metrics
    t=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    fp=ROOT/'reports'/f'support-distance-{ds}-v1.json';r=read(fp);a=np.load(checked(r['arrays']))
    cp=ROOT/'reports'/f'cohort-profiles-{ds}-v1.json';cohort=read(cp);c=np.load(checked(cohort['per_query']))
    assert np.array_equal(a['query_ids'][1024:],c['query_ids']) and np.array_equal(a['families'][1024:],c['families'])
    features=cohort['features_per_model'];stride=len(features);values=c['values'];families=c['families']
    assert values.shape==(4096,len(CELLS)*stride)
    shaped=values.reshape(len(values),len(CELLS),stride)
    names=list(contrasts.CONTRASTS);differences=np.concatenate([np.einsum('c,qcf->qf',contrasts.CONTRASTS[k],shaped) for k in names],axis=1)
    all_values=np.c_[values,differences];thresholds={};groups={};counts={};labels={}
    for j,n in enumerate(r['support_sizes']):
        cut=np.quantile(a['nearest_distance'][:1024,j],[.25,.5,.75]);thresholds[str(n)]=cut.tolist()
        lab=np.searchsorted(cut,a['nearest_distance'][1024:,j],side='right');labels[str(n)]=lab
        for k in range(4):
            name=f'support{n}_distance{k}';take=np.flatnonzero(lab==k);counts[name]=len(take)
            if len(take)>=30:groups[name]=take
    with threadpool_limits(limits=2):
        estimates={name:profiles.mean_intervals(all_values[ix],families[ix]) for name,ix in groups.items()}
        estimates['natural']=profiles.mean_intervals(all_values,families)
    _,model_arrays=contrasts.loaded([Path(b['path']) for b in cohort['profiles']])
    pos=a['query_pack_positions'][1024:]
    dev_ix=np.flatnonzero(np.isin(model_arrays[0]['query_pack_positions'],pos))
    assert np.array_equal(model_arrays[0]['query_ids'][dev_ix],c['query_ids'])
    full_profiles={}
    for name,ix in dict(groups,natural=np.arange(len(values))).items():
        full_profiles[name]={}
        for i,((n,w),arr) in enumerate(zip(CELLS,model_arrays)):
            sub=profiles.subset(arr,dev_ix[ix]);summary=metrics._summary(sub)
            summary['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist()
            summary['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],
                matrix_orientation='quantile_by_target',quantiles=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
            full_profiles[name][f'n{n}-w{w}']=summary
    cr=read(checked(cohort['source_regions']));sr=np.load(checked(cr['artifacts']))
    centroid=np.sqrt(sr['query_squared_distance'][pos]);correlations={}
    for j,n in enumerate(r['support_sizes']):
        x=a['nearest_distance'][1024:,j]
        correlations[str(n)]=dict(with_centroid_distance=float(spearmanr(x,centroid).statistic),
            with_model_B15={f'n{nn}-w{w}':float(spearmanr(x,shaped[:,i,0]).statistic) for i,(nn,w) in enumerate(CELLS)},
            scope='Descriptive Spearman coefficients; no interval or significance claim.')
    out=ROOT/'data'/ds/'support-distance-v1/quality-strata.npz';np.savez_compressed(out,query_ids=c['query_ids'],families=families,values=all_values,**{'support'+k:v for k,v in labels.items()})
    change=a['nearest_distance'][1024:,1]-a['nearest_distance'][1024:,0]
    immutable(ROOT/'reports'/f'support-distance-profiles-{ds}-v1.json',dict(status='complete',dataset=ds,registration=bind(REG),
        distances=bind(fp),cohort_profiles=bind(cp),per_query=bind(out),cells=CELLS,features_per_model=features,
        column_order='Four model blocks in cells order, followed by five paired-contrast blocks in contrast_order; each block uses features_per_model.',contrast_order=names,
        calibration_only_thresholds=thresholds,group_counts=counts,estimates=estimates,full_stratum_profiles=full_profiles,descriptive_correlations=correlations,
        dev_nearest_distance_quantiles={str(n):np.quantile(a['nearest_distance'][1024:,j],[0,.1,.5,.9,.99,1]).tolist() for j,n in enumerate(r['support_sizes'])},
        dev_support_distance_change=dict(mean=float(change.mean()),quantiles=np.quantile(change,[0,.1,.5,.9,.99,1]).tolist(),fraction_strictly_reduced=float(np.mean(change<0))),
        validity='Identical query IDs/families and completed full-horizon profiles; source-only calibration thresholds fixed before development strata.',
        mechanism='Observational exact-support geometry and capacity/support quality associations. No causal attribution or independent fit/draw estimate.',
        utility='All registered budgets, zero fractions and distance-severity means retained in common primary A1M strata and separate secondary A4M strata.',
        promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
