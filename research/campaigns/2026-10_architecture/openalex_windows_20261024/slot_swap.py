"""Sparse graph matching by exact positive-gain swaps inside immutable tiles."""
from .common import *
import numpy as np
from numba import njit
import time
import sys


@njit(cache=True)
def edge_weight(indptr,indices,weights,a,b):
    lo=indptr[a];hi=indptr[a+1]
    while lo<hi:
        mid=(lo+hi)//2
        if indices[mid]<b:lo=mid+1
        else:hi=mid
    if lo<indptr[a+1] and indices[lo]==b:return weights[lo]
    return 0.


@njit(cache=True)
def position_after(node,a,b,perm):
    if node==a:return perm[b]
    if node==b:return perm[a]
    return perm[node]


@njit(cache=True)
def gain(a,b,perm,source,inptr,incoming,bptr,bids,bweights):
    change=0.
    for src in (a,b):
        for dst in source[src]:
            if dst<0:continue
            before=edge_weight(bptr,bids,bweights,perm[src],perm[dst])
            after=edge_weight(bptr,bids,bweights,position_after(src,a,b,perm),position_after(dst,a,b,perm))
            change+=after-before
    for dst in (a,b):
        for ix in range(inptr[dst],inptr[dst+1]):
            src=incoming[ix]
            if src==a or src==b:continue
            change+=edge_weight(bptr,bids,bweights,perm[src],position_after(dst,a,b,perm))-edge_weight(bptr,bids,bweights,perm[src],perm[dst])
    return change


@njit(cache=True)
def objective(perm,source,bptr,bids,bweights):
    total=0.
    for src in range(len(perm)):
        for dst in source[src]:
            if dst>=0:total+=edge_weight(bptr,bids,bweights,perm[src],perm[dst])
    return total


@njit(cache=True)
def optimize(source,inptr,incoming,bptr,bids,bweights,candidates,proposals,seed,semantic):
    np.random.seed(seed);n=len(source);perm=np.arange(n);inverse=np.arange(n)
    original=objective(perm,source,bptr,bids,bweights);total_gain=0.;accepted=0;zero=0
    for step in range(proposals):
        a=np.random.randint(n)
        if semantic and np.random.random()<.8:
            neighbor=source[a,np.random.randint(source.shape[1])]
            if neighbor<0:continue
            b=inverse[candidates[perm[neighbor],np.random.randint(candidates.shape[1])]]
        else:
            b=inverse[candidates[perm[a],np.random.randint(candidates.shape[1])]]
        if a==b:continue
        delta=gain(a,b,perm,source,inptr,incoming,bptr,bids,bweights)
        if delta>1e-10 or (abs(delta)<1e-10 and np.random.random()<.05):
            pa=perm[a];pb=perm[b];perm[a]=pb;perm[b]=pa;inverse[pa]=b;inverse[pb]=a
            total_gain+=delta;accepted+=int(delta>1e-10);zero+=int(abs(delta)<1e-10)
    final=objective(perm,source,bptr,bids,bweights)
    assert abs(final-original-total_gain)<1e-5 and final>=original-1e-8
    return perm,original,final,accepted,zero


def topology(z,source):
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    z=np.asarray(z,np.float64);n=len(z);tree=cKDTree(z)
    _,nearest=tree.query(z,k=min(66,n),workers=1)
    candidates=np.empty((n,min(64,n-1)),np.int32);offset=[0];allids=[];allweights=[];tied=0
    for row in range(n):
        near=nearest[row];near=near[near!=row]
        delta=z[near]-z[row];distance=delta[:,0]**2
        for d in range(1,z.shape[1]):distance+=delta[:,d]**2
        order=np.lexsort((near,distance));candidates[row]=near[order[:candidates.shape[1]]]
        cutoff=np.sort(distance)[14]
        selected=np.asarray(tree.query_ball_point(z[row],np.sqrt(cutoff)*(1+1e-12)+1e-12),np.int32)
        selected=selected[selected!=row];delta=z[selected]-z[row]
        d2=delta[:,0]**2
        for d in range(1,z.shape[1]):d2+=delta[:,d]**2
        keep=d2<=cutoff;selected=selected[keep];d2=d2[keep];strict=d2<cutoff;equal=d2==cutoff
        assert strict.sum()<15 and strict.sum()+equal.sum()>=15
        weight=np.where(strict,1.,(15-strict.sum())/equal.sum());order=np.argsort(selected)
        assert abs(weight.sum()-15)<1e-10
        tied+=int(equal.sum()>1);allids.extend(selected[order]);allweights.extend(weight[order]);offset.append(len(allids))
    valid=source>=0;src=np.broadcast_to(np.arange(n)[:,None],source.shape)[valid];dst=source[valid]
    reverse=csr_matrix((np.ones(len(src)),(dst,src)),shape=(n,n));reverse.sort_indices()
    return np.asarray(offset,np.int64),np.asarray(allids,np.int32),np.asarray(allweights,np.float64),reverse.indptr.astype(np.int64),reverse.indices.astype(np.int32),candidates,tied


def qualify():
    from scipy.sparse import csr_matrix
    rng=np.random.default_rng(23);n=48;z=rng.normal(size=(n,2));source=np.stack([rng.choice(np.delete(np.arange(n),i),8,replace=False) for i in range(n)]).astype(np.int32)
    bp,bi,bw,ip,ii,candidates,tied=topology(z,source)
    dense=csr_matrix((bw,bi,bp),shape=(n,n)).toarray();a=np.zeros((n,n));a[np.repeat(np.arange(n),8),source.ravel()]=1
    perm=rng.permutation(n)
    def full(p):return float((a*dense[p[:,None],p[None,:]]).sum())
    errors=[]
    for _ in range(200):
        left,right=rng.choice(n,2,replace=False);new=perm.copy();new[left],new[right]=new[right],new[left]
        predicted=gain(left,right,perm,source,ip,ii,bp,bi,bw);errors.append(abs(predicted-(full(new)-full(perm))))
    assert max(errors)<1e-10
    p,before,after,accepted,zero=optimize(source,ip,ii,bp,bi,bw,candidates,5000,42,True)
    assert after>=before and abs(after-full(p))<1e-10
    # An explicit repeated-position fixture verifies fractional cutoff-tie weights.
    tied_z=np.zeros((32,2));tied_source=np.stack([np.delete(np.arange(32),i)[:8] for i in range(32)]).astype(np.int32)
    tbp,tbi,tbw,*_=topology(tied_z,tied_source)
    np.testing.assert_allclose(tbw,15/31,atol=0,rtol=0)
    write(ROOT/'reports/slot-swap-qualification-v1.json',dict(status='passed',full_dense_swap_gain_max_error=max(errors),
        monotone_objective=True,fractional_map_cutoff_ties=True,fixture_source_score_before=before,fixture_source_score_after=after,
        source=bind(Path(__file__)),completed_utc=now()))
    print('SLOT SWAPS QUALIFIED',before,after,flush=True)


if __name__=='__main__':qualify()
