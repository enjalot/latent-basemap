"""Finite personalized diffusion sweeps as unequal-size window candidates."""
import numpy as np
from .atlas_partition_v2 import graph,metis
from .joint_adaptive_core import diagnostics


def diffuse(a,seed,steps=128,alpha=.9):
    degree=np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    assert (degree>0).all()
    restart=np.zeros(len(degree));restart[seed]=1.
    value=restart.copy()
    for _ in range(steps):value=(1-alpha)*restart+alpha*(a@(value/degree))
    assert np.isfinite(value).all() and abs(value.sum()-1)<1e-12
    residual=float(np.abs(value-((1-alpha)*restart+alpha*(a@(value/degree)))).sum())
    return value/degree,residual


def choose(indices,parent,rule):
    a=graph(indices[:,1:16]);n=len(indices)
    original,cut=metis(a,2,seed=20261024+parent)
    best=original;bestcut=cut
    accepted,diagnostic=diagnostics(indices,original,**rule)
    def utility(labels):
        c=np.bincount(labels,minlength=2)
        return int(2*c[0]*c[1])
    score=utility(original) if accepted else -1
    source='metis';attempted=1;passing=int(accepted);residuals=[]
    degree=np.asarray(a.sum(axis=1)).ravel()
    seed=int(np.argmax(degree))
    sizes=np.unique(np.r_[np.round(n*np.arange(.10,.901,.05)).astype(int),rule['minimum'],n-rule['minimum']])
    sizes=sizes[(sizes>=rule['minimum'])&(sizes<=n-rule['minimum'])]
    for s in range(2):
        rank,residual=diffuse(a,seed);residuals.append(residual)
        order=np.lexsort((np.arange(n),-rank))
        for count in sizes:
            labels=np.ones(n,np.int32);labels[order[:count]]=0
            ok,diag=diagnostics(indices,labels,**rule);attempted+=1;passing+=int(ok)
            objective=utility(labels)
            if ok and objective>score:
                best=labels;score=objective;source=f'diffusion-seed{s}-count{count}'
                bestcut=int(np.sum(a.data*(labels[np.repeat(np.arange(n),np.diff(a.indptr))]!=labels[a.indices]))//2)
        seed=int(order[-1])
    return best,bestcut,dict(selected=source,attempted=attempted,passing=passing,
        finite_diffusion_steps=128,alpha=.9,residual_l1=residuals,source_only_loading_utility=score)
