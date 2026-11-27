"""Source reconstruction weights and bounded displacement transfer.

The weight solve follows Saul/Roweis2003; displacement transfer and both
movement bounds are local adaptations, not a reproduction of spectral LLE.
"""
import numpy as np


def normalize_source(values):
    result=np.array(values,dtype=np.float32)
    result/=np.linalg.norm(result,axis=1,keepdims=True)
    if not np.isfinite(result).all():raise ValueError('Invalid source normalization')
    return result


def reconstruction_weights(query,neighbors,delta=.1):
    q=np.asarray(query,dtype=np.float64);x=np.asarray(neighbors,dtype=np.float64)
    assert q.ndim==2 and x.ndim==3 and q.shape==(x.shape[0],x.shape[2])
    assert np.isfinite(q).all() and np.isfinite(x).all() and delta>0
    z=x-q[:,None,:]
    gram=z@z.transpose(0,2,1)
    k=x.shape[1];trace=np.trace(gram,axis1=1,axis2=2)
    flat=trace==0
    penalty=(delta**2/k)*trace
    gram[:,np.arange(k),np.arange(k)]+=penalty[:,None]
    gram[flat]=np.eye(k)
    solved=np.linalg.solve(gram,np.ones((len(q),k,1),dtype=np.float64))[:,:,0]
    sums=solved.sum(axis=1,keepdims=True)
    if np.any(sums<=0) or not np.isfinite(solved).all():raise ArithmeticError('Invalid constrained solve')
    weights=solved/sums
    weights[flat]=1./k
    assert np.max(abs(weights.sum(axis=1)-1))<1e-12
    return weights,{'zero_trace_rows':int(flat.sum()),'negative_weights':int((weights<0).sum()),
        'max_l1':float(abs(weights).sum(axis=1).max()),'regularization':penalty}


def kkt_weights(query,neighbors,delta=.1):
    """Independent augmented constrained minimization, one query at a time."""
    rows=[]
    for q,x in zip(query,neighbors):
        z=np.asarray(x,dtype=np.float64)-np.asarray(q,dtype=np.float64)
        k=len(z);gram=np.array([[np.dot(a,b) for b in z] for a in z])
        trace=float(np.trace(gram))
        if trace==0:
            rows.append(np.full(k,1./k));continue
        gram+=np.eye(k)*(delta**2/k)*trace
        system=np.zeros((k+1,k+1));system[:k,:k]=2*gram
        system[k,:k]=system[:k,k]=1
        target=np.zeros(k+1);target[-1]=1
        rows.append(np.linalg.solve(system,target)[:k])
    return np.asarray(rows)


def displacement_from_weights(base,movements,nearest,similarity,weights,cap=2.):
    assert base.dtype==np.float32 and base.ndim==2
    changes=np.asarray(movements[nearest],dtype=np.float64)
    sim=np.asarray(similarity,dtype=np.float64)
    soft=np.exp((sim-sim.max(axis=1,keepdims=True))/.05)
    soft/=soft.sum(axis=1,keepdims=True)
    # Relative coordinates stabilize both constant movement and near cancellation.
    origin=changes[:,0,:]
    relative=changes-origin[:,None,:]
    mean_relative=np.sum(soft[:,:,None]*relative,axis=1)
    translation=origin+mean_relative
    correction=np.sum(weights[:,:,None]*relative,axis=1)-mean_relative
    centered=relative-mean_relative[:,None,:]
    sigma=np.sqrt(np.sum(soft*np.sum(centered*centered,axis=2),axis=1))
    limit=cap*sigma
    before=np.linalg.norm(correction,axis=1)
    active=before>limit
    correction[active]*=(limit[active]/before[active])[:,None]
    out=(base.astype(np.float64)+translation+correction).astype(np.float32)
    zero=np.all(changes==0,axis=(1,2))
    out[zero]=base[zero]
    return out,{'correction_before':before,'correction_after':np.linalg.norm(correction,axis=1),
        'correction_limit':limit,'correction_clipped':active,'translation':translation}
