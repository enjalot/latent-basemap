import numpy as np
from scipy.spatial.distance import cdist

def neighbors_from_distances(d,k=5):
 out=np.empty((len(d),k),np.int32);values=np.empty((len(d),k),np.float64)
 for i,row in enumerate(d):
  threshold=np.partition(row,k-1)[k-1];pool=np.flatnonzero(row<=threshold);take=pool[np.lexsort((pool,row[pool]))[:k]];out[i]=take;values[i]=row[take]
 return out,values

def exact_incoming(ref,q,k=5):
 # FP64 pairwise arithmetic does not depend on request batching or other queries.
 return neighbors_from_distances(cdist(q,ref,'sqeuclidean'),k)

def vote(idx,dist,y,parent_map):
 leaf=np.empty(len(idx),np.int32);parent=np.empty(len(idx),np.int32);lc=np.empty(len(idx));pc=np.empty(len(idx))
 for i,nn in enumerate(idx):
  for labels,out,confidence in [(y[nn],leaf,lc),(parent_map[y[nn]],parent,pc)]:
   count=np.bincount(labels);winners=np.flatnonzero(count==count.max());out[i]=next(int(a) for a in labels if a in winners);confidence[i]=count[out[i]]/len(nn)
 return dict(leaf=leaf,parent=parent,leaf_confidence=lc,parent_confidence=pc,radius=dist[:,-1])

def accepted(conf,radius,cut):return (conf>cut['confidence'])|((conf==cut['confidence'])&(radius<=cut['radius']))

def policy(v,parent_map,cuts):
 leafok=accepted(v['leaf_confidence'],v['radius'],cuts['leaf80']);parentok=accepted(v['parent_confidence'],v['radius'],cuts['parent80']);level=np.where(leafok,2,np.where(parentok,1,0)).astype('i1');leaf=np.where(leafok,v['leaf'],-1);parent=np.where(leafok,parent_map[v['leaf']],np.where(parentok,v['parent'],-1));return dict(level=level,leaf=leaf,parent=parent)
