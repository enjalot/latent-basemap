"""Complete source/map tie credit plus exhaustive distance witnesses."""
import numpy as np
from scipy.spatial import cKDTree

BUDGETS=[15,250,2000,16000]


def map_recall(reference,queries,offsets,source_ids,source_mass,workers=4,budgets=BUDGETS):
    reference=np.asarray(reference,np.float64);queries=np.asarray(queries,np.float64)
    tree=cKDTree(reference);distance,_=tree.query(queries,k=budgets,workers=workers)
    result=np.empty((len(queries),len(budgets)),np.float64);diagnostics=[]
    for bi,budget in enumerate(budgets):
        boundary=distance[:,bi];tolerance=8*np.finfo(np.float64).eps*np.maximum(1,boundary)
        inner=boundary-tolerance;outer=boundary+tolerance
        inside=tree.query_ball_point(queries,np.maximum(inner,0),return_length=True,workers=workers);inside[inner<0]=0
        total=tree.query_ball_point(queries,outer,return_length=True,workers=workers);tied=total-inside
        assert np.all(inside<=budget) and np.all(total>=budget) and np.all(tied>0)
        boundary_weight=(budget-inside)/tied
        for q in range(len(queries)):
            lo,hi=offsets[q:q+2];d=np.linalg.norm(reference[source_ids[lo:hi]]-queries[q],axis=1)
            credit=np.where(d<=inner[q],1.,np.where(d<=outer[q],boundary_weight[q],0.))
            result[q,bi]=np.dot(source_mass[lo:hi],credit)/15
        diagnostics.append({'budget':budget,'queries_with_ties':int((tied>1).sum()),'largest_tie':int(tied.max())})
    assert result.min()>=-1e-12 and result.max()<=1+1e-12
    return result,diagnostics


def audit(reference,queries,offsets,indices,weights,scores,count=32,budgets=BUDGETS):
    reference=np.asarray(reference,np.float64);queries=np.asarray(queries,np.float64)
    chosen=np.unique(np.linspace(0,len(queries)-1,count).astype(int));error=0
    for q in chosen:
        distances=np.sqrt(np.sum((reference-queries[q])**2,axis=1));lo,hi=offsets[q:q+2]
        oracle=[]
        for budget in budgets:
            cut=np.partition(distances,budget-1)[budget-1];eps=8*np.finfo(float).eps*max(1,cut)
            below=int(np.sum(distances<=cut-eps)) if cut-eps>=0 else 0
            within=int(np.sum(distances<=cut+eps));border=(budget-below)/(within-below)
            values=distances[indices[lo:hi]]
            credit=np.where(values<=cut-eps,1.,np.where(values<=cut+eps,border,0.))
            oracle.append(sum(float(a)*float(b) for a,b in zip(credit,weights[lo:hi]))/15)
        error=max(error,float(np.max(abs(np.asarray(oracle)-scores[q]))))
        np.testing.assert_allclose(scores[q],oracle,atol=1e-13,rtol=0)
    return {'witnesses':chosen.tolist(),'max_recall_difference':error,'oracle':'fulldistanceFP64partitionandscalarweightedcredit'}
