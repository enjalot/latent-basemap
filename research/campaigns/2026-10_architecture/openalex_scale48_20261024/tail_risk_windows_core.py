"""Source-only prices constrained by the mean of the two largest fold costs."""
import numpy as np
from . import worst_fold_windows_core as parent
from .worst_fold_windows_core import (splice_dense,splice_ragged,splice_scores,splice_routes,
    SHARED_SCORE_FIELDS,RAGGED_SCORE_FIELDS,PARENTS,folds,FOLD_COUNT,validate_inputs,at_price)

POLICIES=[dict(arm='halving_mass095',kind='control',parent=0,eligible=False),
    dict(arm='halving_mass098',kind='control',parent=1,eligible=False),
    dict(arm='crossfit195',kind='crossfit',target_ratio=1.95,eligible=False),
    dict(arm='worst195',kind='worst',target_ratio=1.95,eligible=False),
    dict(arm='tail2_195',kind='tail2',target_ratio=1.95,eligible=True),
    dict(arm='tail2_1975',kind='tail2',target_ratio=1.975,eligible=True)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]
TARGETS={a:12 for a in ARMS}


def tail_mean(ratios):
    a=np.asarray(ratios,np.float64)
    assert a.shape==(3,) and np.isfinite(a).all() and (a>=0).all()
    s=np.sort(a)
    return float((s[1]+s[2])/2.)


def choose(policy,utility95,utility98,requests95,requests98,bulk_requests,groups):
    if policy['kind']!='tail2':return parent.choose(policy,utility95,utility98,requests95,requests98,bulk_requests,groups)
    u0,u1,r0,r1,bulk=validate_inputs(utility95,utility98,requests95,requests98,bulk_requests);g=np.asarray(groups)
    assert g.shape==u0.shape;f=folds(g);assert set(f)==set(range(FOLD_COUNT))
    target=policy['target_ratio'];assert np.isfinite(target) and target>0
    du=u1-u0;dr=r1-r0;choices=np.zeros(len(g),bool);records=[]
    for label in range(FOLD_COUNT):
        evaluation=f==label;calibration=~evaluation;labels=[v for v in range(FOLD_COUNT) if v!=label]
        masks=[f==v for v in labels];denominators=[int(bulk[m].sum()) for m in masks]
        assert evaluation.any() and all(m.any() for m in masks)
        base_ratios=[float(r0[m].sum()/d) for m,d in zip(masks,denominators)]
        floor=tail_mean(base_ratios);feasible=floor<=target
        positive=calibration&(dr>0)&(du>0)
        grid=np.r_[0.,np.unique(np.nextafter(du[positive]/dr[positive],np.inf))]
        def ratios_at(price):
            chosen=at_price(du,dr,price);requests=np.where(chosen,r1,r0)
            return [float(requests[m].sum()/d) for m,d in zip(masks,denominators)]
        predecessor=None
        if feasible:
            lo,hi=0,len(grid)-1
            assert tail_mean(ratios_at(float(grid[hi])))<=target
            while lo<hi:
                mid=(lo+hi)//2
                if tail_mean(ratios_at(float(grid[mid])))<=target:hi=mid
                else:lo=mid+1
            price=float(grid[lo]);predecessor=None if lo==0 else tail_mean(ratios_at(float(grid[lo-1])))
            assert predecessor is None or predecessor>target
        else:price=None
        chosen=at_price(du,dr,price);choices[evaluation]=chosen[evaluation]
        requests=np.where(chosen,r1,r0);ratios=ratios_at(price);risk=tail_mean(ratios)
        assert not feasible or risk<=target
        scenarios=[]
        for other,mask,denominator,ratio,base_ratio in zip(labels,masks,denominators,ratios,base_ratios):
            scenarios.append(dict(calibration_fold=other,queries=int(mask.sum()),families=len(set(g[mask].tolist())),
                baseline_requests=int(r0[mask].sum()),baseline_request_ratio=base_ratio,bulk_requests=denominator,
                envelope_requests=int(requests[mask].sum()),envelope_request_ratio=ratio,
                individually_below_target=bool(ratio<=target)))
        disjoint=not bool(set(g[calibration].tolist())&set(g[evaluation].tolist()));assert disjoint
        records.append(dict(fold=label,price=price,feasible=bool(feasible),target_ratio=float(target),
            pooled_capacity_at_target_diagnostic=float(target*int(bulk[calibration].sum())),baseline_requests=int(r0[calibration].sum()),
            baseline_tail_mean=floor,selected_requests=int(requests[calibration].sum()),
            selected_ratio=float(requests[calibration].sum()/bulk[calibration].sum()),candidate_price_count=len(grid),
            predecessor_requests=None,predecessor_tail_mean=predecessor,scenarios=scenarios,
            tail_mean_calibration_request_ratio=risk,worst_calibration_request_ratio=max(ratios),
            risk='CVaR confidence1/3 of three equally weighted calibration-fold request ratios',
            calibration_queries=int(calibration.sum()),evaluation_queries=int(evaluation.sum()),
            calibration_families=len(set(g[calibration].tolist())),evaluation_families=len(set(g[evaluation].tolist())),family_disjoint=disjoint,
            evaluation_requests=int(requests[evaluation].sum()),evaluation_request_ratio=float(requests[evaluation].sum()/bulk[evaluation].sum()),
            reason='Minimal source-only price satisfying the mean of the largest two of three calibration-fold ratios; infeasible95% risk floor stays explicit with only zero-cost positive-utility upgrades.'))
    return choices,dict(kind='tail2',folds=f,calibrations=records)
