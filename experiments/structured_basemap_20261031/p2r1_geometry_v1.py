"""Original P2 R1 separate-query/reference fractional geometry diagnostics."""
import itertools, math
import numpy as np


KS=np.array([15,64,256,1024,4096],np.int64)


def membership_and_excess(distance,ks):
    # Expected uniform permutations within each complete exact-distance group.
    # The prospective registration names the P4 primitive as the same estimand;
    # this version accepts arbitrary separate query/reference populations.
    d=np.asarray(distance,np.float64)
    if d.ndim!=1 or not len(d) or not np.isfinite(d).all():raise ValueError('Nonempty finite eligible distance vector required')
    order=np.argsort(d,kind='stable');sorted_d=d[order];starts=np.flatnonzero(np.r_[True,sorted_d[1:]!=sorted_d[:-1]]);ends=np.r_[starts[1:],len(d)];sizes=ends-starts
    low=np.empty(len(d));high=np.empty(len(d));low[order]=np.repeat(starts+1,sizes);high[order]=np.repeat(ends,sizes);size=high-low+1;members=[];excess=[]
    for k in ks:
        members.append(np.clip(k-low+1,0,size)/size);first=np.maximum(low,k+1);terms=np.maximum(high-first+1,0);excess.append(terms*(first+high-2*k)/(2*size))
    return np.asarray(members),np.asarray(excess)


def row(source_distances,map_distances,ks=KS):
    ds=np.asarray(source_distances,np.float64);dm=np.asarray(map_distances,np.float64)
    if ds.shape!=dm.shape:raise ValueError('Identical eligible IDs/order required')
    hs,es=membership_and_excess(ds,ks);hm,em=membership_and_excess(dm,ks);M=len(ds);result=np.full((len(ks),4),np.nan);expanded=np.full((len(ks),6),np.nan)
    for j,K in enumerate(ks):
        if M<=2*K:continue
        q=math.fsum(float(v) for v in hs[j]*hm[j])/K;r=(M*q-K)/(M-K);normal=2/(K*(2*M+1-3*K))
        result[j]=[q,r,1-normal*math.fsum(float(v) for v in hm[j]*es[j]),1-normal*math.fsum(float(v) for v in hs[j]*em[j])]
        source=hs[j]>0;mapped=hm[j]>0;ns=int(source.sum());nm=int(mapped.sum());intersection=int((source&mapped).sum());union=int((source|mapped).sum());expanded[j]=[ns,nm,intersection,intersection/ns,intersection/nm,intersection/union]
    return dict(metrics=result,expanded=expanded,eligible_count=M,metric_order=['QNX','RNX','trustworthiness','continuity'],expanded_order=['source_size','map_size','intersection','intersection_over_source','intersection_over_map','jaccard'])


def qualify():
    # Independent exhaustive tie enumeration, not another closed-form formula.
    cases=[np.array(v,np.float64) for v in ([0,1,1,2,2],[1,1,1,1],[0,0,1,2,2,2])];records=[]
    for values in cases:
        groups=[np.flatnonzero(values==v).tolist() for v in sorted(set(values))];orders=list(itertools.product(*(list(itertools.permutations(g)) for g in groups)));ranks=[]
        for order in orders:
            rank=np.empty(len(values),np.int64);rank[np.array([v for group in order for v in group],np.int64)]=np.arange(1,len(values)+1);ranks.append(rank)
        ranks=np.asarray(ranks);ks=np.arange(1,len(values));h,e=membership_and_excess(values,ks);expected_h=np.asarray([(ranks<=K).mean(0) for K in ks]);expected_e=np.asarray([np.maximum(ranks-K,0).mean(0) for K in ks])
        if not np.allclose(h,expected_h,rtol=0,atol=1e-14) or not np.allclose(e,expected_e,rtol=0,atol=1e-14):raise AssertionError('Independent complete-tie enumeration differs')
        if not np.allclose(h.sum(1),ks,rtol=0,atol=1e-14):raise AssertionError('Fixed-K membership mass changed')
        records.append(dict(rows=len(values),permutations=len(ranks),all_K=True))
    a=np.array([0,1,1,2,2],np.float64);b=np.array([1,0,1,2,2],np.float64);r=row(a,b,np.array([1,2,3]));
    if not np.isnan(r['metrics'][2]).all():raise AssertionError('M<=2K must remain undefined')
    return dict(independent_tie_enumeration=records,undefined_domain_preserved=True)
