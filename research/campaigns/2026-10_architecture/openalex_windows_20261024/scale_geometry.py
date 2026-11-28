"""Training-only rectangular windows and deterministic routing with overflow tiles."""
from .common import *
from .partition import rectangular
import numpy as np
import sys
import time


class Rectangles:
    def __init__(self,partition):
        self.record=read(partition) if isinstance(partition,(str,Path)) else partition
        nodes=self.record['geometry']['nodes'];self.nodes=nodes
        self.axis=np.array([n.get('axis',0) for n in nodes],np.int32)
        self.threshold=np.array([n.get('threshold',0) for n in nodes],np.float64)
        self.children=np.array([n.get('children',[0,0]) for n in nodes],np.int32)
        self.leaf=np.array([-1 if n['leaf_owner'] is None else n['leaf_owner'] for n in nodes],np.int32)
        self.lo=np.load(self.record['lower']['path']);self.hi=np.load(self.record['upper']['path'])
        self.rootlo=np.array(nodes[0]['lo']);self.roothi=np.array(nodes[0]['hi']);self.width=self.roothi-self.rootlo
        self.depth=max(n['depth'] for n in nodes)+1

    def route(self,base):
        x=np.asarray(base,dtype=np.float64);n,d=x.shape
        outer=np.floor((x-self.rootlo)/self.width).astype(np.int64);core=np.all(outer==0,axis=1)
        node=np.zeros(n,np.int32)
        for _ in range(self.depth):
            active=core&(self.leaf[node]<0)
            if not active.any():break
            take=np.flatnonzero(active);current=node[take]
            side=x[take,self.axis[current]]>=self.threshold[current]
            node[take]=self.children[current,side.astype(int)]
        assert (self.leaf[node[core]]>=0).all()
        owner=np.column_stack((np.ones(n,np.int64),outer))
        lo=self.rootlo+outer*self.width;hi=lo+self.width
        if core.any():
            label=self.leaf[node[core]];owner[core]=0;owner[core,1]=label
            lo[core]=self.lo[label];hi[core]=self.hi[label]
        # Insertion emits FP32: choose exactly the representable half-open interior.
        lf=lo.astype(np.float32);lf=np.where(lf.astype(np.float64)<lo,np.nextafter(lf,np.float32(np.inf)),lf)
        hf=hi.astype(np.float32);hf=np.where(hf.astype(np.float64)<hi,np.nextafter(hf,np.float32(np.inf)),hf)
        up=np.nextafter(hf,np.float32(-np.inf))
        assert np.all((base>=lf)&(base<=up))
        return owner,lf,up

    def audit(self,base,coords):
        owner,lo,up=self.route(base);new,_,_=self.route(coords)
        return dict(rows=len(base),finite=bool(np.isfinite(coords).all()),ownership_violations=int(np.any(owner!=new,axis=1).sum()),
            outside_original_bounds=int(np.any((coords<lo)|(coords>up),axis=1).sum()),overflow_rows=int((owner[:,0]!=0).sum()))


def run(dimension='2',method='adaptive',budget='256'):
    start=time.monotonic();dimension=int(dimension);budget=int(budget)
    assert method in ('adaptive','graph','kd')
    reg=ROOT/'registrations/actual2m-window-preparation-v1.json';assert read(reg)['status']=='registered'
    m=read(ROOT/'data/scale2m/manifest.json');record=m['parents'][str(dimension)]
    y=np.asarray(np.load(record['roles']['train_2m']['path']),dtype=np.float64)
    knn=np.load(m['source_graph']['indices']['path'],mmap_mode='r')
    owner,lo,hi,extra=rectangular(y,knn,method,budget)
    name=f'scale2m-N{dimension}-{method}{budget}';out=ROOT/'partitions'/name;out.mkdir()
    for fn,a in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi)]:np.save(out/fn,a)
    count=np.bincount(owner);coverage=(owner[knn]==owner[:,None]).mean(axis=1)
    rec=dict(status='complete',name=name,dataset='openalex-denseon',training_rows=2000000,dimension=dimension,
        method=method,requested_leaves=budget,realized_leaves=len(count),parent=record['receipt'],
        owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),
        geometry=extra,training_source_graph=m['source_graph'],
        training_graph_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        occupancy_quantiles=np.quantile(count,[0,.05,.5,.95,1]).tolist(),
        routing='frozen rectangle tree; outside-root points use immutable Cartesian overflow tiles and empty-training identity fallback',
        selection_roles=['train_2m'],registration=bind(reg),source=bind(Path(__file__)),completed_utc=now())
    write(out/'partition.json',rec);geo=Rectangles(rec)
    routed,_,_=geo.route(y.astype(np.float32));np.testing.assert_array_equal(routed[:,1],owner);assert not routed[:,0].any()
    role_diagnostics={}
    for role in ['dev_queries','ref_heldout']:
        base=np.load(record['roles'][role]['path'],mmap_mode='r');r,_,_=geo.route(base)
        ix=np.load(m['anchors'][role]['neighbors']['path'],mmap_mode='r')
        a=np.all(routed[ix]==r[:,None,:],axis=2).mean(axis=1)
        role_diagnostics[role]=dict(rows=len(base),retained_exact_training_anchor_fraction=float(a.mean()),
            anchor_coverage_quantiles=np.quantile(a,[0,.05,.5,.95,1]).tolist(),empty_positive_fraction=float((a==0).mean()),overflow_rows=int((r[:,0]!=0).sum()))
    write(out/'routing-review.json',dict(status='passed',partition=bind(out/'partition.json'),training_owner_replay_exact=True,
        exact_training_anchor_diagnostics=role_diagnostics,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SCALE GEOMETRY',name,'leaves',len(count),'training coverage',coverage.mean(),'dev',role_diagnostics['dev_queries'],flush=True)


if __name__=='__main__':run(*sys.argv[1:])
