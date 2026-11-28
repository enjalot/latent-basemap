"""Mass-15 truth, identity and deterministic FP64 distance conventions."""
import hashlib
import json
import numpy as np
from pathlib import Path
from .io import read,sha

def array_sha256(array):
    a=np.ascontiguousarray(array);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(json.dumps(a.shape).encode());h.update(memoryview(a).cast('B'));return h.hexdigest()
def _map_distance(query,refs):
    delta=np.asarray(refs,np.float64)-np.asarray(query,np.float64)[None,:]
    d=delta[:,0]*delta[:,0]
    for axis in range(1,delta.shape[1]):d=d+delta[:,axis]*delta[:,axis]
    return d
def _validate_truth(truth,query_ids,ref_ids,k=15):
    qi=np.asarray(query_ids,np.int64);ri=np.asarray(ref_ids,np.int64)
    o=np.asarray(truth['offsets']);ids=np.asarray(truth['ids']);w=np.asarray(truth['weights'])
    assert o.dtype==ids.dtype==np.int64 and w.dtype==np.float64
    assert o.shape==(len(qi)+1,) and o[0]==0 and o[-1]==len(ids)==len(w) and np.all(np.diff(o)>0)
    assert np.isfinite(w).all() and np.all((w>0)&(w<=1)) and len(np.unique(ri))==len(ri)
    assert truth['query_ids_sha256']==array_sha256(qi)
    assert truth['reference_ids_set_sha256']==array_sha256(np.sort(ri))
    for i in range(len(qi)):
        a,b=o[i:i+2];assert abs(w[a:b].sum()-k)<1e-10
        assert len(np.unique(ids[a:b]))==b-a and np.all(ids[a:b]!=qi[i])
    return o,ids,w
def load_truth(folder):
    folder=Path(folder);t=read(folder/'truth.json')
    for name,key in [('offsets.i64.npy','offsets'),('ids.i64.npy','ids'),('weights.f64.npy','weights'),('eligible-counts.i64.npy','eligible_counts'),('source-cutoff.f32.npy','cutoff')]:
        assert sha(folder/name)==t['files_sha256'][name],name;t[key]=np.load(folder/name)
    return t
