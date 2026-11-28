"""Finite-scenario request constraints using the frozen R60 family folds."""
import numpy as np
from . import shadow_price_windows_core as parent
from .shadow_price_windows_core import (splice_dense,splice_ragged,splice_scores,splice_routes,
    SHARED_SCORE_FIELDS,RAGGED_SCORE_FIELDS,PARENTS,folds,FOLD_COUNT,validate_inputs,at_price,calibrate)

POLICIES=[dict(arm='halving_mass095',kind='control',parent=0,eligible=False),
    dict(arm='halving_mass098',kind='control',parent=1,eligible=False),
    dict(arm='crossfit195',kind='crossfit',target_ratio=1.95,eligible=False),
    dict(arm='worst195',kind='worst',target_ratio=1.95,eligible=True),
    dict(arm='worst190',kind='worst',target_ratio=1.90,eligible=True),
    dict(arm='worst185',kind='worst',target_ratio=1.85,eligible=False)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]
TARGETS={a:12 for a in ARMS}


def choose(policy,utility95,utility98,requests95,requests98,bulk_requests,groups):
    if policy['kind']!='worst':return parent.choose(policy,utility95,utility98,requests95,requests98,bulk_requests,groups)
    u0,u1,r0,r1,bulk=validate_inputs(utility95,utility98,requests95,requests98,bulk_requests);g=np.asarray(groups)
    assert g.shape==u0.shape;f=folds(g);assert set(f)==set(range(FOLD_COUNT))
    target=policy['target_ratio'];assert np.isfinite(target) and target>0
    du=u1-u0;dr=r1-r0;choices=np.zeros(len(g),bool);records=[]
    for label in range(FOLD_COUNT):
        evaluation=f==label;calibration=~evaluation;scenarios=[]
        assert evaluation.any() and calibration.any()
        for other in range(FOLD_COUNT):
            if other==label:continue
            keep=f==other;record=calibrate(u0[keep],u1[keep],r0[keep],r1[keep],bulk[keep],target)
            scenarios.append(dict(record,calibration_fold=other,queries=int(keep.sum()),families=len(set(g[keep].tolist()))))
        feasible=all(v['feasible'] for v in scenarios)
        price=max(v['price'] for v in scenarios) if feasible else None
        chosen=at_price(du,dr,price);choices[evaluation]=chosen[evaluation]
        for v in scenarios:
            keep=f==v['calibration_fold'];requests=int(np.where(chosen[keep],r1[keep],r0[keep]).sum())
            v.update(envelope_requests=requests,envelope_request_ratio=float(requests/bulk[keep].sum()))
            if feasible:assert requests<=v['capacity']
        disjoint=not bool(set(g[calibration].tolist())&set(g[evaluation].tolist()));assert disjoint
        positive=calibration&(dr>0)&(du>0);grid=np.r_[0.,np.unique(np.nextafter(du[positive]/dr[positive],np.inf))]
        chosen_requests=np.where(chosen,r1,r0)
        records.append(dict(fold=label,price=price,feasible=feasible,target_ratio=float(target),
            capacity=float(target*int(bulk[calibration].sum())),baseline_requests=int(r0[calibration].sum()),
            selected_requests=int(chosen_requests[calibration].sum()),selected_ratio=float(chosen_requests[calibration].sum()/bulk[calibration].sum()),
            candidate_price_count=len(grid),predecessor_requests=None,scenarios=scenarios,
            worst_calibration_request_ratio=max(v['envelope_request_ratio'] for v in scenarios),
            calibration_queries=int(calibration.sum()),evaluation_queries=int(evaluation.sum()),
            calibration_families=len(set(g[calibration].tolist())),evaluation_families=len(set(g[evaluation].tolist())),family_disjoint=disjoint,
            evaluation_requests=int(chosen_requests[evaluation].sum()),evaluation_request_ratio=float(chosen_requests[evaluation].sum()/bulk[evaluation].sum()),
            reason='Maximum minimal source-only price over the three other family folds; infeasible95% floor stays explicit and admits only zero-cost positive-utility upgrades.'))
    return choices,dict(kind='worst',folds=f,calibrations=records)
