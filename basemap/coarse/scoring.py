"""Global coarse recall, far-neighbor tails and paired family intervals."""
import hashlib
import numpy as np
from .rank import exact_map_rank_tree
from .inverse import inverse_mass_thresholds
from .protocol import _validate_truth
BUDGET_LABELS=['B15','B250','B2000','R0.01%','R0.1%','R1%','R10%']
METRICS=BUDGET_LABELS+['tail10%','severe_tail10%']

def score_coordinates(qm,rm,qi,ri,truth,allow_float64=False):
    rank=exact_map_rank_tree(qm,rm,qi,ri,truth,allow_float64=allow_float64)
    o,ids,w=_validate_truth(truth,qi,ri)
    counts=len(ri)-np.isin(qi,ri).astype(np.int64)
    assert np.array_equal(counts,truth['eligible_counts'])
    budgets=np.minimum(counts[:,None],np.c_[np.tile([15,250,2000],(len(qi),1)),np.floor(counts[:,None]*np.array([.0001,.001,.01,.1])+.5).astype(np.int64)])
    s=rank['rank_strictly_closer'];t=rank['rank_tie_count'];recall=np.empty(budgets.shape,np.float64)
    for i in range(len(qi)):
        a,b=o[i:i+2];credit=np.clip((budgets[i,:,None]-s[a:b])/t[a:b],0,1)
        recall[i]=np.sum(credit*w[None,a:b],axis=1)/15
    profile=dict(truth_offsets=o,truth_weights=w,rank_strictly_closer=s,rank_tie_count=t,eligible_reference_count=counts)
    inverse=inverse_mass_thresholds(profile,np.array([13.5]))['inverse_budgets'][:,0]
    tail=1-recall[:,-1]
    arrays=dict(**profile,query_ids=np.asarray(qi,np.int64),truth_ids=ids,actual_budget=budgets,recall=recall[:,:6],recall10=recall[:,-1],tail10=tail,severe_tail10=(tail>.5).astype(float),inverse90=inverse,inverse90_fraction=inverse/counts,map_top15_reference_ids=np.asarray(ri)[rank['map_top15_reference_positions']],map_top15_distance_squared=rank['map_top15_distance_squared'])
    return arrays,rank['dispatch']

def metric_matrix(arrays):
    return np.c_[arrays['recall'],arrays['recall10'],arrays['tail10'],arrays['severe_tail10']]

def paired_intervals(matrix,families,dataset):
    fam,order=np.unique(np.asarray(families),return_index=True)
    assert len(fam)==4096 and matrix.shape[0]==4096
    matrix=np.asarray(matrix,np.float64)[order]
    rng=np.random.Generator(np.random.PCG64(20261166+(dataset=='monet')))
    samples=np.empty((8192,matrix.shape[1]),np.float64);h=hashlib.sha256()
    for first in range(0,8192,64):
        draw=rng.integers(0,4096,size=(64,4096),dtype=np.int64);h.update(draw.astype('<i8').tobytes())
        counts=np.stack([np.bincount(x,minlength=4096) for x in draw]).astype(np.float64)
        samples[first:first+64]=counts@matrix/4096
    return matrix.mean(0),np.sort(samples,axis=0)[[204,7987]],samples,h.hexdigest()
