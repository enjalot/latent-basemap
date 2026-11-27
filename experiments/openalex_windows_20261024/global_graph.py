"""Adapt the already-qualified exact panel graph to the one-window control."""
from .common import *
import numpy as np


def run():
    partition='oa-2000000-N2-common-v3-kd1';p=ROOT/'partitions'/partition/'partition.json'
    assert read(p)['realized_leaves']==1
    folder=ROOT/'data/legacy255k';knn=np.load(folder/'knn50.i32.npy');sim=np.load(folder/'knn50.f32.npy')
    rows=np.arange(len(knn),dtype=np.int32)
    indices=np.column_stack((rows,knn));dist=np.column_stack((np.zeros(len(rows),np.float32),np.maximum(0,1-sim)))
    out=ROOT/'data/local-graphs'/partition;out.mkdir(parents=True)
    f=out/'leaf0000.npz';np.savez(f,rows=rows,indices=indices,distances=dist)
    write(out/'complete.json',dict(status='complete',partition=bind(p),files=[bind(f)],
        source_graph=bind(folder/'graph.json'),metric='reused exhaustive cosine graph; self plus50, sufficient for uniform15 affinity',completed_utc=now()))


if __name__=='__main__':run()
