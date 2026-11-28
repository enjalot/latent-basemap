"""Inherited heldout alignment and exact panel-neighbor operations."""
import numpy as np
from scipy.spatial import cKDTree
from experiments.universality_capacity_20261028 import measurement


def neighbors(x,ids):
    tree=cKDTree(x);d,ix=tree.query(x,k=17,workers=1);out=[]
    for i in range(len(x)):
        radius=float(np.nextafter(d[i,-1],np.inf));c=np.asarray(tree.query_ball_point(x[i],radius),np.int64);c=c[c!=i]
        dist=np.sum((x[c].astype(np.float64)-x[i].astype(np.float64))**2,axis=1)
        order=np.lexsort((ids[c],dist));out.append(c[order[:15]])
    return np.asarray(out)


def geometry(af,bf,ac,bc,ids):
    fit=measurement.similarity_fit(af,bf);check=measurement.alignment_check(ac,bc,fit)
    na,nb=neighbors(ac,ids),neighbors(bc,ids)
    overlap=np.asarray([len(np.intersect1d(x,y))/15 for x,y in zip(na,nb)])
    return fit,check,overlap
