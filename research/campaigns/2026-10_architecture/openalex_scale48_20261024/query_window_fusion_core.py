"""R47: exact restricted retrieval from one or two frozen query placements."""
import numpy as np
from experiments.benchmark_20261019 import metrics

POLICIES=[dict(arm='fourstart_fine075_replay',kind='distance',placements=['four_start'],window='fine075',eligible=False),
    dict(arm='halving_owner_replay',kind='distance',placements=['halving8to4'],window='owner',eligible=False),
    dict(arm='halving_fine075',kind='distance',placements=['halving8to4'],window='fine075',eligible=True),
    dict(arm='uniform8_fine075',kind='distance',placements=['uniform8'],window='fine075',eligible=False),
    dict(arm='rrf60_four_halving',kind='rrf',placements=['four_start','halving8to4'],window='fine075',k=60.,eligible=True),
    dict(arm='best_rank_four_halving',kind='minimum_midrank',placements=['four_start','halving8to4'],window='fine075',eligible=False)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={p['arm']:(None if p['window']=='owner' else 12) for p in POLICIES}
TOP_FIELDS={'retrieval_top15_reference_positions':'map_top15_reference_positions','retrieval_top15_order_key':'map_top15_distance_squared'}


def midranks(distance):
    distance=np.asarray(distance,np.float64)
    assert distance.ndim==1 and len(distance)>0 and np.isfinite(distance).all() and (distance>=0).all()
    _,inverse,counts=np.unique(distance,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-counts+(counts+1)/2)[inverse]


def ordering(policy,queries,coordinates):
    coordinates=np.asarray(coordinates,np.float64);queries=np.asarray(queries,np.float64)
    assert coordinates.ndim==queries.ndim==2 and coordinates.shape[1]==queries.shape[1]
    assert np.isfinite(queries).all() and np.isfinite(coordinates).all()
    if policy['kind']=='distance':
        assert len(queries)==1
        return metrics._map_distance(queries[0],coordinates)
    assert len(queries)==2
    a,b=[midranks(metrics._map_distance(q,coordinates)) for q in queries]
    if policy['kind']=='rrf':
        assert policy['k']==60.
        return -(1/(policy['k']+a)+1/(policy['k']+b))
    assert policy['kind']=='minimum_midrank'
    return np.minimum(a,b)


def score_view(policy,queries,coordinates,positions,reference_ids,truth_positions,weights,query_id):
    """Generic ordering keys stay separate from squared map distances."""
    positions=np.asarray(positions);coordinates=np.asarray(coordinates,np.float64)
    reference_ids=np.asarray(reference_ids);truth_positions=np.asarray(truth_positions);weights=np.asarray(weights,np.float64)
    assert positions.ndim==1 and positions.dtype.kind in 'iu' and len(np.unique(positions))==len(positions)
    assert len(positions)==len(coordinates) and (positions>=0).all() and (positions<len(reference_ids)).all()
    assert reference_ids.ndim==1 and reference_ids.dtype.kind in 'iu'
    assert truth_positions.shape==weights.shape and truth_positions.dtype.kind in 'iu'
    assert len(np.unique(truth_positions))==len(truth_positions) and (truth_positions>=0).all() and (truth_positions<len(reference_ids)).all()
    assert np.isfinite(weights).all() and (weights>0).all() and abs(weights.sum()-15)<1e-10
    assert not np.any(reference_ids[truth_positions]==query_id)
    valid=reference_ids[positions]!=query_id;positions=positions[valid];coordinates=coordinates[valid]
    assert len(positions)>=15
    key=ordering(policy,queries,coordinates);assert key.shape==(len(positions),) and np.isfinite(key).all()
    order=np.argsort(positions,kind='stable');sorted_positions=positions[order]
    lookup=np.searchsorted(sorted_positions,truth_positions)
    eligible=(lookup<len(positions))&(sorted_positions[np.minimum(lookup,len(positions)-1)]==truth_positions)
    strict=np.full(len(weights),-1,np.int64);ties=np.zeros(len(weights),np.int64)
    if eligible.any():
        truth_key=key[order[lookup[eligible]]]
        strict[eligible]=np.count_nonzero(key[:,None]<truth_key[None,:],axis=0)
        ties[eligible]=np.count_nonzero(key[:,None]==truth_key[None,:],axis=0)
    n=len(reference_ids)-int(np.any(reference_ids==query_id))
    requested=np.array([*metrics.PRIMARY_BUDGETS,*[metrics._half_up(n*f) for f in metrics.SCALED_FRACTIONS]],np.int64)
    budgets=np.minimum(requested,len(positions));coverage=float(weights[eligible].sum()/15)
    recall=np.zeros(len(budgets));conditional=np.full(len(budgets),np.nan)
    if eligible.any():
        for j,budget in enumerate(budgets):
            credit=np.clip((budget-strict[eligible])/ties[eligible],0.,1.)
            recall[j]=np.dot(weights[eligible],credit)/15
            if coverage>0:conditional[j]=recall[j]/coverage
    assert (recall>=0).all() and (recall<=coverage+1e-12).all()
    cutoff=np.partition(key,14)[14];candidate=np.flatnonzero(key<=cutoff)
    selected=candidate[np.lexsort((reference_ids[positions[candidate]],key[candidate]))][:15]
    return dict(recall=recall,conditional_recall=conditional,coverage=coverage,requested_budget=requested,actual_budget=budgets,
        eligible_reference_count=len(positions),full_reference_count_after_self_exclusion=n,
        rank_strictly_closer=strict,rank_tie_count=ties,retrieval_top15_reference_positions=positions[selected],retrieval_top15_order_key=key[selected])
