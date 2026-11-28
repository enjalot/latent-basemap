"""Source-only calibration of a discrete window request price on other families."""
import hashlib
import numpy as np
from .rate_distortion_windows_core import splice_dense,splice_ragged,splice_scores,splice_routes,SHARED_SCORE_FIELDS,RAGGED_SCORE_FIELDS,PARENTS

POLICIES=[dict(arm='halving_mass095',kind='control',parent=0,eligible=False),
    dict(arm='halving_mass098',kind='control',parent=1,eligible=False),
    dict(arm='crossfit195',kind='crossfit',target_ratio=1.95,eligible=True),
    dict(arm='crossfit1975',kind='crossfit',target_ratio=1.975,eligible=True),
    dict(arm='crossfit200',kind='crossfit',target_ratio=2.,eligible=True),
    dict(arm='batch195',kind='batch',target_ratio=1.95,eligible=False)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]
TARGETS={a:12 for a in ARMS}
FOLD_PREFIX='r60-source-request-calibration-v1:'
FOLD_COUNT=4


def folds(groups):
    g=np.asarray(groups);assert g.ndim==1 and len(g)>0
    values=np.array([int.from_bytes(hashlib.sha256((FOLD_PREFIX+str(v)).encode('utf-8')).digest()[:8],'big')%FOLD_COUNT for v in g],np.int64)
    return values


def validate_inputs(utility95,utility98,requests95,requests98,bulk_requests):
    u0,u1=np.asarray(utility95,np.float64),np.asarray(utility98,np.float64)
    r0,r1,bulk=np.asarray(requests95),np.asarray(requests98),np.asarray(bulk_requests)
    assert u0.ndim==1 and len(u0)>0 and all(a.shape==u0.shape for a in [u1,r0,r1,bulk])
    assert np.isfinite(u0).all() and np.isfinite(u1).all() and (u1>=u0).all()
    assert all(np.issubdtype(a.dtype,np.integer) for a in [r0,r1,bulk])
    assert (r0>=0).all() and (r1>=r0).all() and (bulk>0).all()
    return u0,u1,r0,r1,bulk


def at_price(du,dr,price):
    du,dr=np.asarray(du,np.float64),np.asarray(dr);assert du.shape==dr.shape and (du>=0).all() and (dr>=0).all()
    if price is None:return (du>0)&(dr==0)
    assert np.isfinite(price) and price>=0
    return du>np.float64(price)*dr


def calibrate(utility95,utility98,requests95,requests98,bulk_requests,target):
    u0,u1,r0,r1,bulk=validate_inputs(utility95,utility98,requests95,requests98,bulk_requests)
    assert np.isfinite(target) and target>0;du=u1-u0;dr=r1-r0
    capacity=float(np.float64(target)*int(bulk.sum()));base=int(r0.sum())
    if base>capacity:
        return dict(price=None,feasible=False,target_ratio=float(target),capacity=capacity,baseline_requests=base,
            selected_requests=base,selected_ratio=float(base/bulk.sum()),candidate_price_count=0,predecessor_requests=None,
            reason='The95% baseline already exceeds the calibration request target; retain its cost floor and only zero-cost positive-utility upgrades.')
    positive=(dr>0)&(du>0)
    prices=np.r_[0.,np.unique(np.nextafter(du[positive]/dr[positive],np.inf))]
    def cost(price):return int(np.where(at_price(du,dr,float(price)),r1,r0).sum())
    assert cost(prices[-1])<=capacity
    lo,hi=0,len(prices)-1
    while lo<hi:
        mid=(lo+hi)//2
        if cost(prices[mid])<=capacity:hi=mid
        else:lo=mid+1
    selected=cost(prices[lo]);previous=None if lo==0 else cost(prices[lo-1])
    assert selected<=capacity and (previous is None or previous>capacity)
    return dict(price=float(prices[lo]),feasible=True,target_ratio=float(target),capacity=capacity,baseline_requests=base,
        selected_requests=selected,selected_ratio=float(selected/bulk.sum()),candidate_price_count=len(prices),predecessor_requests=previous,
        reason='Smallest feasible price from zero and the next representable FP64 value above every positive calibration gain/request breakpoint; exact gain comparison retained.')


def choose(policy,utility95,utility98,requests95,requests98,bulk_requests,groups):
    u0,u1,r0,r1,bulk=validate_inputs(utility95,utility98,requests95,requests98,bulk_requests);g=np.asarray(groups)
    assert g.shape==u0.shape;f=folds(g);du=u1-u0;dr=r1-r0
    if policy['kind']=='control':return np.full(len(g),bool(policy['parent']),bool),dict(kind='control',folds=f,calibrations=[])
    assert policy['kind'] in ['crossfit','batch'];choices=np.zeros(len(g),bool);seen=np.zeros(len(g),bool);records=[]
    labels=range(FOLD_COUNT) if policy['kind']=='crossfit' else [-1]
    for label in labels:
        evaluation=f==label if label>=0 else np.ones(len(g),bool)
        calibration=~evaluation if label>=0 else evaluation.copy()
        assert evaluation.any() and calibration.any()
        record=calibrate(u0[calibration],u1[calibration],r0[calibration],r1[calibration],bulk[calibration],policy['target_ratio'])
        choices[evaluation]=at_price(du[evaluation],dr[evaluation],record['price']);seen[evaluation]=True
        disjoint=not bool(set(g[calibration].tolist())&set(g[evaluation].tolist()))
        if label>=0:assert disjoint
        records.append(dict(record,fold=int(label),calibration_queries=int(calibration.sum()),evaluation_queries=int(evaluation.sum()),
            calibration_families=len(set(g[calibration].tolist())),evaluation_families=len(set(g[evaluation].tolist())),
            family_disjoint=disjoint,evaluation_requests=int(np.where(choices[evaluation],r1[evaluation],r0[evaluation]).sum()),
            evaluation_request_ratio=float(np.where(choices[evaluation],r1[evaluation],r0[evaluation]).sum()/bulk[evaluation].sum())))
    assert seen.all()
    return choices,dict(kind=policy['kind'],folds=f,calibrations=records)
