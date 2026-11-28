"""Scale-dependent source intrinsic-dimension covariates on fixed small panels."""
from .common import *
from .jobs import spec,enqueue
from . import profiles,contrasts,support_distance
import numpy as np
import sys,time

REG=ROOT/'registrations/U5-local-dimension-panels-v1.json'
KS=[15,64,256]
NS=[8192,16384]
PAPER='https://www.stat.berkeley.edu/~bickel/mldim.pdf'


def register():
    from experiments.benchmark_20261019 import metrics
    files=[__file__,profiles.__file__,contrasts.__file__,support_distance.__file__,metrics.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U5-local-dimension-panels-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        question='Does local source distance growth help describe query difficulty and heterogeneous capacity/support gains, and how sensitive is that diagnostic to neighborhood and reference-panel size?',
        hypothesis='Some poorly recovered queries may lie in locally more complex source neighborhoods. A weak or reversed association, or strong scale dependence, would limit this explanation. Association does not identify a required output dimension or sample count.',
        evidence_context='Core map, cohort and exact-support-distance development results were exposed. This is a new exploratory covariate diagnostic, with all spaces/scales/cells retained and no outcome-selected neighborhood size.',
        roster='Both core spaces; all1024 calibration plus4096 development queries. Source references are the first8192 and all16384 frozen calibration vectors. Stable-ID self exclusion applies. Development families are disjoint from calibration; calibration queries share the source panel and exclude self only. No confirmation outcomes or new source records.',
        method=dict(primary_source=PAPER,citation='Levina and Bickel, Maximum Likelihood Estimation of Intrinsic Dimension, NIPS2004, equation8.',
            estimator='m_k=(k-1)/sum_{j=1}^{k-1} log(T_k/T_j), separately at k15/64/256; use the original k-1 normalization, not a claim of finite-sample unbiasedness. No averaging across k or reference sizes.',
            distance='Exhaustive scipy cdist Euclidean distance between FP64-renormalized canonical FP32 source vectors. These are unit-sphere chord distances, not cosine distances or squared radii. Source-only16K-panel geometry is separate from the primary1M-reference target arithmetic.',
            degeneracy='If any of the required radii is zero/nonfinite or the log-ratio sum is nonpositive, mark that query/scale undefined. Do not drop zero-distance neighbors and redefine k. Report undefined coverage and exact kth-radius ties. No clipping of large finite dimension estimates.',
            scope='Local homogeneous-density/Poisson approximation; finite-panel, curvature, noise, boundary and scale effects may bias values. Treat estimates as explanatory covariates, not true corpus dimensions or lower bounds on every useful map.'),
        controls='Hand-calculated log-radius, radius-scaling and squared-radius factor controls; complete zero/tie degeneracy handling; conditioned radial Poisson-model simulations. For each real space, four fixed query witnesses recompute all reference distances by rowwise subtraction/norm; top256 radii must agree within1e-12. Verify reference/query stable IDs and calibration-source vector identity.',
        evaluation='Freeze quartile cutpoints from valid calibration estimates separately for each panel size/k, then apply to all4096development queries. Retain undefined/small groups and coverage. For groups with at least30queries, report full six-budget quality/tail/zero/coverage/severity/inverse profiles for all four full2D cells and paired support/width/interaction mean-feature changes with2000family intervals. Also report descriptive Spearman associations with exact A1M support distance and each map B15; no significance or causal claim.',
        resources=dict(feature_jobs=2,feature_seconds=1200,feature_threads=4,feature_memory_gib=4,feature_disk_gib=.02,
                       profile_jobs=2,profile_seconds=1200,profile_threads=2,profile_memory_gib=4,profile_disk_gib=.03,
                       maximum_cpu_core_hours_with_controllers=9.5,new_gpu_hours=0,new_storage_gib=.11),
        stopping='A source/role/kernel/finite-input or resource mismatch stops only the affected space. Undefined estimator cases remain a visible scientific limitation. No estimator/k/precision tuning from development outcomes. Full-population dimension, semantic coverage and causal sampling interventions remain unrun.',promotion='Not assessed.'))
    for ds in ['monet','openalex']:
        enqueue(spec('19s-local-dimension-'+ds,MODULE+'.local_dimension',['feature',ds],threads=4,memory=4,seconds=1200,disk=.02,
            outputs=[ROOT/'reports'/f'local-dimension-{ds}-v1.json'],card='U5',experiment='UC-U5-local-dimension-panels-v1',registration=REG,sources=files),
            [dict(path=str(ROOT/'data'/ds/'learning-panels-v2/complete.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')])
        enqueue(spec('19t-local-dimension-profiles-'+ds,MODULE+'.local_dimension',['score',ds],threads=2,memory=4,seconds=1200,disk=.03,
            outputs=[ROOT/'reports'/f'local-dimension-profiles-{ds}-v1.json'],card='U5',experiment='UC-U5-local-dimension-panels-v1',registration=REG,sources=files),
            [dict(path=str(ROOT/'reports'/f'local-dimension-{ds}-v1.json'),status='complete'),dict(path=str(ROOT/'reports'/f'support-distance-{ds}-v1.json'),status='complete')]+
            [dict(path=str(contrasts.score_path(ds,n,w,650874,'clean',1000000)),status='complete') for n,w in contrasts.CELLS])


def estimate(radii,ks=KS):
    rr=np.asarray(radii,np.float64);values=np.full((len(rr),len(ks)),np.nan);sums=np.full_like(values,np.nan);valid=np.zeros(values.shape,bool)
    for j,k in enumerate(ks):
        x=rr[:,:k];ok=np.isfinite(x).all(1)&(x[:,0]>0)&(x[:,-1]>0)
        ss=np.zeros(len(rr));ss[ok]=np.log(x[ok,-1,None]/x[ok,:-1]).sum(1)
        ok&=ss>0;sums[ok,j]=ss[ok];values[ok,j]=(k-1)/ss[ok];valid[:,j]=ok
    return values,sums,valid


def qualify():
    radii=np.exp(np.array([[-3.,-2.,-1.,0.]]));m,_,ok=estimate(radii,[4]);np.testing.assert_allclose(m,[[.5]],rtol=1e-14)
    np.testing.assert_allclose(estimate(radii*71,[4])[0],m,rtol=1e-14)
    np.testing.assert_allclose(estimate(radii**2,[4])[0],m/2,rtol=1e-14)
    for bad in [np.zeros((1,4)),np.ones((1,4)),np.array([[0.,1.,2.,3.]])]:assert not estimate(bad,[4])[2].any()
    rng=np.random.default_rng(271028);sim={}
    for dim in [2,8,16]:
        radius=np.sort(rng.uniform(size=(4096,63))**(1/dim),axis=1);radius=np.c_[radius,np.ones(len(radius))]
        v,_,ok=estimate(radius,[64]);ratio=float(v.mean()/dim);assert .95<ratio<1.08 and ok.all()
        sim[str(dim)]=dict(mean_estimate=float(v.mean()),expected_finite_k_mean=dim*63/62,
                          scope='Conditioned ideal radial model only; does not validate finite empirical-neighborhood bias.')
    return dict(hand_calculated_log_radius=True,scale_invariant=True,squared_radii_factor_two_detected=True,zero_and_flat_radii_undefined=True,conditioned_radial_controls=sim)


def feature(ds):
    from scipy.spatial.distance import cdist
    from threadpoolctl import threadpool_limits
    t=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    controls=qualify();erp,qp,pos=support_distance.query_pack(ds);lp=ROOT/'data'/ds/'learning-panels-v2/complete.json';panel=read(lp)['panels']['calibration']
    reference=np.load(checked(panel['vectors']));ri=np.load(checked(panel['ids']));query=qp['vectors'][pos];qi=qp['ids'][pos]
    assert reference.shape==(16384,768) and query.shape==(5120,768) and len(np.unique(ri))==len(ri)
    assert np.array_equal(qi[:1024],ri[:1024]) and np.array_equal(query[:1024],reference[:1024])
    assert not np.any(np.isin(qi[1024:],ri))
    reference=reference.astype(np.float64);query=query.astype(np.float64)
    reference/=np.linalg.norm(reference,axis=1,keepdims=True);query/=np.linalg.norm(query,axis=1,keepdims=True)
    assert np.isfinite(reference).all() and np.isfinite(query).all()
    shape=(len(query),len(NS),len(KS));lid=np.full(shape,np.nan);logs=np.full(shape,np.nan);valid=np.zeros(shape,bool)
    radius=np.empty(shape,np.float64);ties=np.zeros(shape,np.int64);zeros=np.zeros(shape[:2],np.int64);first=np.empty(shape[:2],np.float64)
    witnesses=np.unique(np.linspace(0,len(query)-1,4).astype(np.int64));witness=[];compute=time.monotonic()
    with threadpool_limits(limits=4):
        for begin in range(0,len(query),128):
            end=min(begin+128,len(query));dd=cdist(query[begin:end],reference,metric='euclidean');dd[qi[begin:end,None]==ri[None,:]]=np.inf
            for ni,n in enumerate(NS):
                d=dd[:,:n];rr=np.sort(np.partition(d,max(KS)-1,axis=1)[:,:max(KS)],axis=1)
                vv,ss,ok=estimate(rr);lid[begin:end,ni]=vv;logs[begin:end,ni]=ss;valid[begin:end,ni]=ok
                radius[begin:end,ni]=rr[:,np.asarray(KS)-1];first[begin:end,ni]=rr[:,0];zeros[begin:end,ni]=(d==0).sum(1)
                for ki,k in enumerate(KS):ties[begin:end,ni,ki]=(d==rr[:,k-1,None]).sum(1)
                for row in witnesses[(witnesses>=begin)&(witnesses<end)]:
                    direct=np.linalg.norm(reference[:n]-query[row],axis=1);direct[ri[:n]==qi[row]]=np.inf
                    expected=np.sort(np.partition(direct,max(KS)-1)[:max(KS)])
                    delta=float(np.max(np.abs(expected-rr[row-begin])));assert delta<=1e-12
                    assert int(np.count_nonzero(direct==0))==int(zeros[row,ni])
                    witness.append(dict(query_position=int(row),reference_rows=n,max_top256_radius_difference=delta,zero_count_exact=True))
    compute_seconds=time.monotonic()-compute;cuts={};distribution={};levels=[0,.1,.25,.5,.75,.9,.99,1]
    for ni,n in enumerate(NS):
        for ki,k in enumerate(KS):
            key=f'n{n}-k{k}';cal=lid[:1024,ni,ki];mask=valid[:1024,ni,ki];cuts[key]=np.quantile(cal[mask],[.25,.5,.75]).tolist() if np.count_nonzero(mask)>=30 else None
            distribution[key]={}
            for label,ix in [('calibration',np.arange(1024)),('dev',np.arange(1024,5120))]:
                good=valid[ix,ni,ki];values=lid[ix,ni,ki][good]
                distribution[key][label]=dict(queries=len(ix),defined_queries=int(good.sum()),defined_fraction=float(good.mean()),
                    quantile_levels=levels,dimension_estimate_quantiles=np.quantile(values,levels).tolist() if len(values) else None,
                    chord_radius_quantiles=np.quantile(radius[ix,ni,ki],levels).tolist(),
                    queries_with_zero_radius=int(np.count_nonzero(zeros[ix,ni])),queries_with_kth_radius_ties=int(np.count_nonzero(ties[ix,ni,ki]>1)),
                    maximum_kth_radius_tie=int(ties[ix,ni,ki].max()))
    ap=ROOT/'reports'/f'local-dimension-{ds}-v1.npz'
    np.savez_compressed(ap,query_ids=qi,query_pack_positions=pos,families=qp['families'][pos],reference_sizes=NS,ks=KS,
        dimension_estimates=lid,log_radius_sums=logs,defined=valid,kth_chord_radius=radius,kth_radius_ties=ties,zero_radius_counts=zeros,nearest_chord_radius=first)
    immutable(ROOT/'reports'/f'local-dimension-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,evaluation=bind(erp),reference_panel=bind(lp),
        reference_vectors=panel['vectors'],reference_ids=panel['ids'],arrays=bind(ap),ks=KS,reference_sizes=NS,calibration_quartile_cuts=cuts,distributions=distribution,
        controls=controls,full_reference_witnesses=witness,compute_seconds=compute_seconds,
        validity='Canonical stored vectors and role identity checked; stable-ID self exclusion and independent full-reference radius witnesses passed. Undefined estimator cases retained.',
        mechanism='Scale- and panel-dependent source geometry covariate; local-density assumptions and finite-sample bias remain unverified on real data.',
        utility='Diagnostic only; no model, reference truth or operating threshold changes.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


def score(ds):
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import metrics
    t=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    fp=ROOT/'reports'/f'local-dimension-{ds}-v1.json';f=read(fp);a=np.load(checked(f['arrays']));pos=a['query_pack_positions'][1024:];ids=a['query_ids'][1024:];families=a['families'][1024:]
    pp=[contrasts.score_path(ds,n,w,650874,'clean',1000000) for n,w in contrasts.CELLS];records,allarrays=contrasts.loaded(pp)
    arrays=[profiles.subset(v,pos) for v in allarrays]
    for v in arrays:assert np.array_equal(v['query_ids'],ids)
    dp=ROOT/'reports'/f'support-distance-{ds}-v1.json';distance=read(dp);d=np.load(checked(distance['arrays']))
    assert np.array_equal(d['query_ids'],a['query_ids']);nearest=d['nearest_distance'][1024:,distance['support_sizes'].index(1000000)]
    values=np.stack([contrasts.features(v) for v in arrays],axis=1);names=['recall:'+str(v) for v in arrays[0]['budget_labels']]+['zero:'+str(v) for v in arrays[0]['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    results={};labels={}
    def rho(x,y):
        v=float(spearmanr(x,y).statistic);return v if np.isfinite(v) else None
    with threadpool_limits(limits=2):
        for ni,n in enumerate(NS):
            for ki,k in enumerate(KS):
                key=f'n{n}-k{k}';cuts=f['calibration_quartile_cuts'][key];good=a['defined'][1024:,ni,ki];lid=a['dimension_estimates'][1024:,ni,ki]
                lab=np.full(len(pos),-1,np.int8)
                if cuts is not None:lab[good]=np.searchsorted(cuts,lid[good],side='right')
                labels[key]=lab;groups={}
                for level in [-1,0,1,2,3]:
                    ix=np.flatnonzero(lab==level);name='undefined_or_unstratified' if level<0 else f'quartile{level}'
                    entry=dict(queries=len(ix),query_fraction=len(ix)/len(pos),reported=len(ix)>=30)
                    if len(ix)>=30:
                        profile=[]
                        for j,v in enumerate(arrays):
                            sub=profiles.subset(v,ix);s=metrics._summary(sub);s['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist();s['recall_uncertainty']=profiles.mean_intervals(sub['recall'],families[ix])
                            s['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],quantiles=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
                            profile.append(dict(training_n=contrasts.CELLS[j][0],width=contrasts.CELLS[j][1],profile=s))
                        cn=list(contrasts.CONTRASTS);delta=np.stack([np.einsum('c,qcf->qf',np.asarray(contrasts.CONTRASTS[c]),values[ix]) for c in cn],axis=1)
                        ci=profiles.mean_intervals(delta.reshape(len(ix),-1),families[ix]);mean=np.asarray(ci['mean']).reshape(len(cn),-1);interval=np.asarray(ci['ci95_percentile']).reshape(len(cn),-1,2)
                        entry.update(models=profile,contrasts={c:{field:dict(mean_change=float(mean[j,l]),ci95_percentile=interval[j,l].tolist()) for l,field in enumerate(names)} for j,c in enumerate(cn)})
                    groups[name]=entry
                results[key]=dict(calibration_cuts=cuts,groups=groups,defined_dev_fraction=float(good.mean()),
                    source_support_distance_spearman=rho(lid[good],nearest[good]) if good.sum()>=30 else None,
                    model_B15_spearman=[rho(lid[good],v['recall'][good,0]) for v in arrays] if good.sum()>=30 else [None]*4)
    ap=ROOT/'reports'/f'local-dimension-strata-{ds}-v1.npz';np.savez_compressed(ap,query_ids=ids,families=families,query_pack_positions=pos,**labels)
    immutable(ROOT/'reports'/f'local-dimension-profiles-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,features=bind(fp),exact_support_distance=bind(dp),
        profile_inputs=[bind(p) for p in pp],cells=[dict(training_n=n,width=w) for n,w in contrasts.CELLS],strata=bind(ap),results=results,
        validity='Query/target/model identities paired; cutpoints use source-only calibration estimates. Undefined and under30query strata retained with counts.',
        mechanism='Observational geometry covariate; support distance, source density and changed targets remain competing explanations.',
        utility='Full stratified profiles and paired intervention changes, without a single selected estimator scale.',promotion='Not assessed.',
        uncertainty='Conditional2000query-family intervals within fixed source-defined strata and fits; descriptive correlations, no fit/reference-draw or simultaneous coverage.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
