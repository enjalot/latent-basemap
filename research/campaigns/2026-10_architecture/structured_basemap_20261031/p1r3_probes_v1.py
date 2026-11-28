"""Canonical original R3 tree initialization and frozen rank8 PCA probes."""
import math,time
import numpy as np
from numba import njit


def initialize_tree(z,ids,left,right,ordinals):
    n=len(z);nodes=[np.arange(n,dtype=np.int64)];weight=np.zeros((15,32),np.float32);bias=np.zeros(15,np.float32);records=[]
    for node in range(15):
        rows=nodes[node];s=np.zeros(32,np.float64)
        for first in range(0,len(rows),4096):s+=np.sum(z[rows[first:first+4096]].astype(np.float64),axis=0,dtype=np.float64)
        mean=s/len(rows);variance=np.zeros(32,np.float64)
        for first in range(0,len(rows),4096):
            delta=z[rows[first:first+4096]].astype(np.float64)-mean;variance+=np.sum(delta*delta,axis=0,dtype=np.float64)
        variance/=len(rows);axis=int(np.argmax(variance));order=np.lexsort((ids[rows],z[rows,axis]));ordered=rows[order];value=z[ordered,axis];gaps=np.flatnonzero(value[:-1]!=value[1:])
        if not len(gaps):raise FloatingPointError('No between-distinct split on registered maximum-variance axis')
        imbalance=np.abs(2*(gaps+1)-len(rows));eligible=gaps[imbalance==imbalance.min()];thresholds=[]
        for at in eligible:
            low=value[at];high=value[at+1];threshold=np.float32((np.float64(low)+np.float64(high))*.5)
            if threshold>=high:threshold=np.nextafter(high,np.float32(-np.inf))
            if not low<=threshold<high:raise FloatingPointError('Stored split threshold cannot separate adjacent values')
            thresholds.append(threshold)
        threshold=min(thresholds);go_right=np.add(z[rows,axis],np.float32(-threshold),dtype=np.float32)>0;lo=rows[~go_right];hi=rows[go_right];nodes.extend((lo,hi));weight[node,axis]=1;bias[node]=-threshold
        records.append(dict(node=node,axis=axis,variance=variance.tolist(),threshold=float(threshold),left_rows=len(lo),right_rows=len(hi),child_quarter_qualified=min(len(lo),len(hi))>=.25*len(rows)))
    path=np.empty((n,4),np.int64)
    for node in range(1,31):path[nodes[node],int(math.log2(node+1))-1]=node
    positive_anchors=np.zeros(16,np.int64)
    for leaf in range(15,31):
        eligible=(path[left[ordinals],3]==leaf)&(path[right[ordinals],3]==leaf);positive_anchors[leaf-15]=len(np.unique(left[ordinals[eligible]]))
    return weight,bias,path,dict(splits=records,leaf_positive_anchors=positive_anchors.tolist(),qualified=bool(all(r['child_quarter_qualified'] for r in records) and np.all(positive_anchors>=2048)))


def source_u(t):
    u=np.asarray(t,dtype=np.float64).copy();norm=u[:,0]*u[:,0]
    for col in range(1,64):norm=norm+u[:,col]*u[:,col]
    norm=np.sqrt(norm);zero=norm==0;norm[zero]=1;u/=norm[:,None];return u,int(zero.sum())


def fit(u,weights):
    from .owner_p1r3_source_v1 import canonical_eigenbasis
    means=np.empty((16,64),np.float64);basis=np.empty((16,64,8),np.float64);mass=np.zeros(16,np.float64);sums=np.zeros((16,64),np.float64);cov=np.zeros((16,64,64),np.float64);start=time.monotonic()
    for first in range(0,len(u),4096):
        w=weights[first:first+4096].astype(np.float64);x=u[first:first+4096];mass+=w.sum(0,dtype=np.float64);sums+=w.T@x
    if np.any(mass<=0):raise FloatingPointError('Empty probe leaf')
    means=sums/mass[:,None]
    for first in range(0,len(u),4096):
        w=weights[first:first+4096].astype(np.float64);x=u[first:first+4096]
        for leaf in range(16):
            centered=x-means[leaf];cov[leaf]+=centered.T@(centered*w[:,leaf,None])
    records=[]
    for leaf in range(16):
        values,vectors,ties=canonical_eigenbasis(cov[leaf]/mass[leaf],np);basis[leaf]=vectors[:,:8];orth=float(np.linalg.norm(basis[leaf].T@basis[leaf]-np.eye(8)));records.append(dict(leaf=leaf+15,mass=float(mass[leaf]),minimum_eigenvalue=float(values[-1]),rank8_gap=float(values[7]-values[8]),orthogonality_F=orth,exact_ties=ties,qualified=bool(mass[leaf]>=1e-4*len(u) and values[-1]>=-1e-10 and orth<=1e-8)))
    return means.astype(np.float32),basis.astype(np.float32),dict(leaves=records,qualified=all(r['qualified'] for r in records),fit_seconds=time.monotonic()-start),means,basis


@njit(cache=False,fastmath=False,parallel=False)
def residuals(u,means,basis):
    result=np.empty((len(u),16),np.float64)
    for row in range(len(u)):
        for leaf in range(16):
            difference=np.empty(64,np.float64);projection=np.zeros(8,np.float64)
            for col in range(64):difference[col]=u[row,col]-np.float64(means[leaf,col])
            for axis in range(8):
                for col in range(64):projection[axis]+=difference[col]*np.float64(basis[leaf,col,axis])
            squared=0.
            for col in range(64):
                reconstructed=0.
                for axis in range(8):reconstructed+=projection[axis]*np.float64(basis[leaf,col,axis])
                error=difference[col]-reconstructed;squared+=error*error
            result[row,leaf]=squared/4.
    return result
