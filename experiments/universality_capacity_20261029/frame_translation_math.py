"""Fixed chart offsets: exact quadratic fitting, no scale or shape freedom."""
import numpy as np


def adjacency(tree):
    lower=np.asarray(tree['lower'][16:32],np.float64);upper=np.asarray(tree['upper'][16:32],np.float64)
    edges=[];segments=[]
    for i in range(16):
        for j in range(i+1,16):
            for axis in range(2):
                cut=None
                if np.isfinite(upper[i,axis]) and upper[i,axis]==lower[j,axis]:cut=upper[i,axis]
                if np.isfinite(upper[j,axis]) and upper[j,axis]==lower[i,axis]:cut=upper[j,axis]
                other=1-axis;lo=max(lower[i,other],lower[j,other]);hi=min(upper[i,other],upper[j,other])
                if cut is not None and lo<hi:
                    edges.append((i,j));segments.append((axis,cut,lo,hi))
    assert 15<=len(edges)<=48
    return np.asarray(edges,np.int64),np.asarray(segments,np.float64)


def segment_distance(z,segment):
    axis=int(segment[0]);cut,lo,hi=segment[1:];other=1-axis
    return np.square(z[:,axis]-cut)+np.square(np.maximum(np.maximum(lo-z[:,other],z[:,other]-hi),0))


def offsets(edges,means,ridge):
    """Min mean_e ||mean(z_i-z_j)+t_i-t_j||² + ridge*mean_l||t_l||²."""
    edges=np.asarray(edges,np.int64);means=np.asarray(means,np.float64);n=16
    a=np.zeros((len(edges),n));a[np.arange(len(edges)),edges[:,0]]=1;a[np.arange(len(edges)),edges[:,1]]=-1
    lap=a.T@a/len(edges);rhs=-a.T@means/len(edges)
    assert np.linalg.matrix_rank(lap,tol=1e-10)==n-1,'Disconnected chart adjacency'
    if ridge:
        t=np.linalg.solve(lap+float(ridge)/n*np.eye(n),rhs)
        residual=(lap+float(ridge)/n*np.eye(n))@t-rhs
    else:
        kkt=np.block([[lap,np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
        solution=np.linalg.solve(kkt,np.vstack([rhs,np.zeros((1,2))]));t=solution[:n]
        residual=lap@t+solution[n]-rhs
    assert np.isfinite(t).all() and np.max(np.abs(residual))<1e-10 and np.max(np.abs(t.mean(0)))<1e-10
    return t,a


def translate(z,owner,offset):
    return (np.asarray(z,np.float64)+np.asarray(offset,np.float64)[np.asarray(owner,np.int64)]).astype(np.float32)


def nearest_adjacent(z,owner,edges,segments):
    z=np.asarray(z,np.float64);owner=np.asarray(owner,np.int64);out=np.full(len(z),-1,np.int64)
    best=np.full(len(z),np.inf);edge_index=np.full(len(z),-1,np.int64)
    # Sorted edge iteration resolves exact segment-distance ties deterministically.
    for e,((i,j),segment) in enumerate(zip(edges,segments)):
        eligible=(owner==i)|(owner==j);distance=segment_distance(z,segment);use=eligible&(distance<best)
        out[use]=np.where(owner[use]==i,j,i);best[use]=distance[use];edge_index[use]=e
    assert (out>=0).all() and np.all(out!=owner)
    return out,edge_index,best
