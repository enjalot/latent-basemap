"""Brute-force witness for the directed-edge sweep used in adaptive splitting."""
from .common import *
from .refine import best_cut
import numpy as np


def run():
    rng=np.random.default_rng(43);n=1024
    labels=np.repeat(np.arange(4),256);y=rng.normal(scale=.2,size=(n,2))+np.column_stack((labels*2,labels%2))
    knn=np.empty((n,15),np.int32)
    for i in range(n):
        choices=np.flatnonzero((labels==labels[i])&(np.arange(n)!=i));knn[i]=rng.choice(choices,15,replace=False)
    rows=np.arange(n);node_of=np.zeros(n,np.int32);got=best_cut(y,rows,knn,node_of,0)
    assert got is not None
    oracle=[]
    for axis in range(2):
        order=np.argsort(y[:,axis],kind='stable')
        for j in range(255,n-256):
            threshold=float((y[order[j],axis]+y[order[j+1],axis])/2)
            side=y[:,axis]<threshold;nl=int(side.sum());nr=n-nl;cross=side[:,None]!=side[knn]
            cut=int(cross.sum());lc=int(((~cross)&side[:,None]).sum());rc=int(((~cross)&(~side[:,None])).sum())
            coverage=min(lc/(15*nl),rc/(15*nr));retained=1-cut/(n*15);balance=min(nl,nr)/n
            if coverage>=.65 and retained>=.9 and balance>=.2:
                oracle.append((cut/(15*min(nl,nr))+.05*(.5-balance),axis,threshold,nl,nr,cut,coverage,retained))
    best=min(oracle)
    assert got['axis']==best[1] and got['threshold']==best[2]
    np.testing.assert_allclose([got[k] for k in ['score','left_rows','right_rows','cut_edges','min_child_global_coverage','retained_parent_edges']],
                              [best[i] for i in [0,3,4,5,6,7]],rtol=0,atol=1e-14)
    write(ROOT/'reports/adaptive-sweep-qualification-v1.json',dict(status='passed',chosen=got,
        brute_force_feasible_cuts=len(oracle),source=bind(Path(__file__)),sweep_source=bind(Path(__file__).with_name('refine.py')),completed_utc=now()))


if __name__=='__main__':run()
