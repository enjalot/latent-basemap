"""UNINSTALLED finite P4 uncertainty oracles; no dataset or GPU access."""
import math
import numpy as np
from . import p4_uncertainty_v2 as subject


def require(value,message):
    if not bool(value):raise AssertionError(message)


def run_fixture_suite():
    checks=[]
    x=np.array([0.,1.,1.,3.,4.,7.,8.,np.inf])
    counts=np.array([[1]*8,[2,0,0,1,0,0,0,5],[0,0,0,0,0,0,8,0]],np.int32)
    for p in (.1,.25,.5,.75,.9,.95,.99):
        observed=subject.higher(x,p,counts)
        oracle=np.array([np.sort(np.repeat(x,c))[math.ceil(p*7)] for c in counts])
        require(np.array_equal(observed,oracle),'Expanded higher quantile differs')
    require(np.isinf(subject.higher(x,.99)),'Infinite tail was dropped')
    checks.append('expanded_multiplicity_higher_quantiles_and_infinity')
    n=8;index=np.arange(n)
    profile=dict(recall=np.column_stack([((index+k)%8)/8 for k in range(6)]),
        source_excess=(index+1)/8,relation_loss=(index+2)/4)
    actual=subject.profile_statistics(profile,counts)
    for row,c in enumerate(counts):
        chosen=np.repeat(np.arange(n),c);r=profile['recall'][chosen]
        expected=np.r_[r.mean(0),(r==0).mean(0),profile['source_excess'][chosen].mean(),
            profile['relation_loss'][chosen].mean(),np.sort(profile['source_excess'][chosen])[math.ceil(.95*7)]]
        require(np.array_equal(actual[row],expected),'Expanded dyadic statistic oracle differs')
    checks.append('exact_expanded_six_budget_zero_excess_relation_statistics')
    heterogeneous=dict(recall=profile['recall'].copy(),source_excess=np.array([-1e-16,.13,.21,.38,.46,.57,.61,.82]),
        relation_loss=np.array([1e16,1.,1.,1.,1.,1.,1.,1.]))
    point_h=subject.profile_statistics(heterogeneous)[0]
    require(point_h[13]==math.fsum(float(v) for v in heterogeneous['relation_loss'])/8,
        'Point relation mean did not use exact declared fsum')
    weighted=subject.profile_statistics(heterogeneous,counts)
    for row,c in enumerate(counts):
        for column,key in [(12,'source_excess'),(13,'relation_loss')]:
            oracle=math.fsum(int(weight)*float(v) for weight,v in zip(c,heterogeneous[key]))/8
            require(abs(weighted[row,column]-oracle)<=1e-12*max(1.,abs(oracle)),
                'Declared bootstrap FP64 weighted reduction exceeds heterogeneous scalar oracle tolerance')
    undefined=dict(heterogeneous);undefined['relation_loss']=np.full(8,np.nan)
    require(np.isnan(subject.profile_statistics(undefined)[0,13]),'Undefined relation panel was silently repaired')
    require(np.isfinite(point_h[12]),'Signed source-excess roundoff was discarded')
    checks.append('fsum_point_weighted_bootstrap_signed_excess_and_unresolved_panel')
    B=subject.RESAMPLES;point=np.zeros(14);constant=np.broadcast_to(point,(B,14)).copy()
    result=subject.simultaneous_interval(point,constant,block_count=20)
    require(result['status']=='computed' and result['lower']==point.tolist() and result['upper']==point.tolist(),
        'All-constant block should be exact point')
    mismatch=constant.copy();mismatch[:,0]=1.
    require(subject.simultaneous_interval(point,mismatch,block_count=20)['status']=='unresolved','Mismatched constant accepted')
    tiny=constant.copy();tiny[::2,0]=1e-300
    require(subject.simultaneous_interval(point,tiny,block_count=20)['status']=='unresolved','Nonconstant zero SD accepted')
    invalid=constant.copy();invalid[-1,-1]=np.nan
    require(subject.simultaneous_interval(point,invalid,block_count=20)['status']=='unresolved','Nonfinite attempted row dropped')
    checks.append('all_constant_and_mismatch_underflow_nonfinite_block_gates')
    row=np.arange(B,dtype=np.int64)
    sample=np.column_stack((((row%17)-8)/8,((row%23)-11)/4))
    point2=np.array([.125,-.25]);interval=subject.simultaneous_interval(point2,sample,block_count=20)
    sd=[]
    for j in range(2):
        mean=math.fsum(float(v) for v in sample[:,j])/B
        sd.append(math.sqrt(math.fsum((float(v)-mean)**2 for v in sample[:,j])/(B-1)))
    maxima=np.array([max(abs(float(v[j])-point2[j])/sd[j] for j in range(2)) for v in sample])
    order=math.ceil((1-.025/20)*(B+1))-1;critical=float(np.sort(maxima)[order])
    require(interval['status']=='computed' and interval['critical_order_zero_based']==order,'Wrong B+1 critical order')
    require(max(abs(a-b) for a,b in zip(interval['sd'],sd))<1e-12 and abs(interval['critical']-critical)<1e-12,
        'Independent fsum/sorted interval oracle differs')
    require(subject.simultaneous_interval(point2,np.asfortranarray(sample),block_count=20)==interval,'Array-layout dependent interval')
    checks.append('heterogeneous_fsum_sorted_max_oracle_and_array_layout')
    sample14=np.column_stack([((row*(j+1))%(17+2*j)-(8+j))/(2.**(j%4)) for j in range(14)])
    point14=np.arange(14,dtype=np.float64)/32
    sd14=[]
    for j in range(14):
        mean=math.fsum(float(v) for v in sample14[:,j])/B
        sd14.append(math.sqrt(math.fsum((float(v)-mean)**2 for v in sample14[:,j])/(B-1)))
    maximum=np.max(np.abs(sample14-point14)/np.array(sd14),axis=1)
    for allocation in (10,20):
        interval=subject.simultaneous_interval(point14,sample14,block_count=allocation)
        index=min(B-1,math.ceil((1-.025/allocation)*(B+1))-1)
        require(interval['status']=='computed' and interval['critical_order_zero_based']==index
            and abs(interval['critical']-float(np.sort(maximum)[index]))<1e-12,'Complete14-endpoint/fallback max oracle differs')
    checks.append('complete14_endpoint_heterogeneous_max_and_both_allocations')
    point15=np.ones(15);a=np.ones((B,15));b=np.ones((B,15))
    relative=subject.relative_interval(point15,point15,a,b,block_count=20)
    require(relative['status']=='computed' and relative['lower']==[0.,0.],'Exact equal positive ratio failed')
    for endpoint in (13,14):
        for fault in ('zero_point','zero_resample','nan_candidate','infinite_control'):
            pp=point15.copy();aa=a.copy();bb=b.copy()
            if fault=='zero_point':pp[endpoint]=0.
            elif fault=='zero_resample':bb[-1,endpoint]=0.
            elif fault=='nan_candidate':aa[-1,endpoint]=np.nan
            else:bb[-1,endpoint]=np.inf
            bad=subject.relative_interval(point15,pp,aa,bb,block_count=20)
            require(bad['status']=='unresolved' and bad['qualification']['attempted_resamples']==B,
                'Whole two-endpoint denominator gate failed '+fault)
    checks.append('both_relative_endpoints_all_attempts_denominator_and_finiteness')
    aa=a.copy();bb=b.copy();pa=point15.copy();pb=point15.copy()
    aa[:,13]=1e308;bb[:,13]=1e-308;pa[13]=1e308;pb[13]=1e-308
    overflow=subject.relative_interval(pa,pb,aa,bb,block_count=10)
    require(overflow['status']=='unresolved' and overflow['qualification']['nonfinite_attempted_ratios'][0]==B,
        'Finite-positive ratio overflow was accepted or attempts dropped')
    for invalid in (0,1,19,True,20.):
        for denominator in (point15,np.zeros(15)):
            try:subject.relative_interval(point15,denominator,a,b,block_count=invalid)
            except ValueError:pass
            else:raise AssertionError('Unregistered relative allocation accepted before validity outcome')
    checks.append('finite_positive_ratio_overflow_and_early_allocation_gate')
    ids=np.arange(4096,dtype=np.int64);families=ids+10000
    first=subject.FamilyDraws(ids,families,batch_rows=1);second=subject.FamilyDraws(ids,families,batch_rows=2)
    it=first.batches();_,c0=next(it);_,c1=next(it);_,pair=next(second.batches())
    require(np.array_equal(np.concatenate((c0,c1)),pair),'Draw stream depends on chunk size')
    require(first.record()['draw_sha256']==second.record()['draw_sha256'],'Draw digest differs across chunk size')
    oracle=np.random.Generator(np.random.PCG64(subject.SEED))
    expected=np.vstack([np.bincount(oracle.integers(0,4096,size=4096,dtype=np.int64),minlength=4096) for _ in range(2)])
    require(np.array_equal(pair,expected),'Explicit replicate-major draw law differs')
    checks.append('two_replicate_prefix_draw_order_and_chunk_invariance_only')
    return dict(status='passed',groups=checks,full_interval_attempts=B,
        scope='Synthetic arithmetic only; two-draw generation prefix, not complete shared-stream cost or statistical coverage.')
