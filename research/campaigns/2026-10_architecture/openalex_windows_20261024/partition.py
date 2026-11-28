"""Frozen geometric owners selected without development retrieval outcomes."""
from .common import *
import heapq
import sys
import time
import numpy as np


def rectangular(y, knn, method, budget=128):
    n,d=y.shape; pad=np.maximum(np.ptp(y,axis=0)*.01,1e-3)
    lower=y.min(axis=0)-pad; upper=y.max(axis=0)+pad
    nodes=[dict(rows=np.arange(n),lo=lower,hi=upper,depth=0,parent=-1)]
    pending=[(-n,0)]; leaves={0}; decisions=[]
    node_of=np.zeros(n,np.int32)
    while pending and len(leaves)<budget:
        _,index=heapq.heappop(pending); node=nodes[index]; rows=node['rows']
        if len(rows)<512 or node['depth']>=12: continue
        targets=knn[rows,:15]; inside=node_of[targets]==index
        src=np.repeat(rows,15)[inside.ravel()]; dst=targets.ravel()[inside.ravel()]
        candidates=[]
        axes=[int(np.argmax(np.ptp(y[rows],axis=0)))] if method=='kd' else list(range(d))
        for axis in axes:
            quantiles=[.5] if method=='kd' else np.linspace(.2,.8,17)
            thresholds=np.unique(np.quantile(y[rows,axis],quantiles))
            for threshold in thresholds:
                left=y[rows,axis]<threshold; nl=int(left.sum()); nr=len(rows)-nl
                if min(nl,nr)<128:continue
                crossing=(y[src,axis]<threshold)!=(y[dst,axis]<threshold)
                cut=int(crossing.sum()); balance=min(nl,nr)/len(rows)
                lc=int(np.sum((~crossing)&(y[src,axis]<threshold)))
                rc=len(src)-cut-lc
                global_min=min(lc/(nl*15),rc/(nr*15))
                relative=1-cut/max(len(src),1)
                score=cut/(15*min(nl,nr))+.05*(.5-balance)
                candidates.append((score,int(axis),float(threshold),nl,nr,cut,global_min,relative))
        if not candidates:continue
        candidates.sort()
        accepted=candidates if method!='adaptive' else [c for c in candidates if c[6]>=.70 and c[7]>=.90]
        if not accepted:
            decisions.append(dict(node=index,rows=len(rows),accepted=False,best_cut=list(candidates[0])))
            continue
        best=accepted[0]; _,axis,threshold,nl,nr,cut,global_min,relative=best
        left=y[rows,axis]<threshold; child_indices=[]
        for mask,is_left in [(left,True),(~left,False)]:
            child_rows=rows[mask]; lo=node['lo'].copy();hi=node['hi'].copy()
            if is_left:hi[axis]=threshold
            else:lo[axis]=threshold
            child_index=len(nodes);child_indices.append(child_index)
            nodes.append(dict(rows=child_rows,lo=lo,hi=hi,depth=node['depth']+1,parent=index))
            node_of[child_rows]=child_index;leaves.add(child_index)
            heapq.heappush(pending,(-len(child_rows),child_index))
        leaves.remove(index);node.update(axis=axis,threshold=threshold,children=child_indices)
        decisions.append(dict(node=index,rows=len(rows),accepted=True,chosen_cut=list(best)))
    leaves=sorted(leaves);owner=np.empty(n,np.int32)
    lo=[];hi=[]
    for owner_id,index in enumerate(leaves):
        owner[nodes[index]['rows']]=owner_id;lo.append(nodes[index]['lo']);hi.append(nodes[index]['hi'])
    serial=[]
    for i,node in enumerate(nodes):
        serial.append({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in node.items() if k!='rows'}|
                      dict(population=len(node['rows']),leaf_owner=leaves.index(i) if i in leaves else None))
    return owner,np.asarray(lo),np.asarray(hi),dict(nodes=serial,decisions=decisions,
        adaptive_gate=dict(min_child_global_source15_coverage=.70,min_retained_parent_internal_edges=.90) if method=='adaptive' else None)


def build(parent_key,method,budget='128'):
    start=time.monotonic();budget=int(budget);data=ROOT/'data/legacy255k'
    y=np.asarray(np.load(data/f'{parent_key}.npy'),dtype=np.float64)
    knn=np.load(data/'knn50.i32.npy',mmap_mode='r')
    assert read(data/'graph.json')['status']=='complete'
    name=f'{parent_key}-{method}{budget}';out=ROOT/'partitions'/name;assert not out.exists();out.mkdir()
    if method=='kmeans':
        from sklearn.cluster import MiniBatchKMeans
        model=MiniBatchKMeans(budget,random_state=42,n_init=3,batch_size=8192,max_iter=150).fit(y)
        centers=model.cluster_centers_;owner=model.predict(y).astype(np.int32)
        lo=np.array([y[owner==k].min(axis=0) for k in range(budget)])
        hi=np.array([y[owner==k].max(axis=0) for k in range(budget)])
        extra=dict(centers=centers.tolist(),cell_type='Voronoi control; not rectangular tiles')
    else:
        assert method in ('kd','graph','adaptive')
        owner,lo,hi,extra=rectangular(y,knn,method,budget)
        extra['cell_type']='disjoint half-open rectangles' if y.shape[1]==2 else 'disjoint half-open rectangular voxels'
    assert np.all((y>=lo[owner])&(y<=hi[owner]))
    counts=np.bincount(owner);coverage=(owner[knn[:,:15]]==owner[:,None]).mean(axis=1)
    refs=np.bincount(owner[:250000],minlength=len(counts)); qowner=owner[250000:]
    off=np.load(LEGACY/'validation/source-truth/offsets.u64.npy')
    ix=np.load(LEGACY/'validation/source-truth/reference_indices.u32.npy')
    mass=np.load(LEGACY/'validation/source-truth/mass.f64.npy')
    sourceq=np.repeat(np.arange(5000),np.diff(off).astype(np.int64))
    qcov=np.bincount(sourceq,weights=mass*(owner[ix]==qowner[sourceq]),minlength=5000)/15
    for filename,a in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi),
                       ('source15_coverage.f64.npy',coverage),('query_coverage.f64.npy',qcov)]:np.save(out/filename,a)
    write(out/'partition.json',dict(status='complete',name=name,parent=bind(data/f'{parent_key}.json'),
        method=method,requested_leaves=budget,realized_leaves=len(counts),dimension=y.shape[1],
        selection_roles='transductive panel geometry and its fitted source graph; no retrieval outcomes',
        graph=bind(data/'graph.json'),owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),
        occupancy_quantiles=np.quantile(counts,[0,.05,.5,.95,1]).tolist(),
        all_source15_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qcov.mean()),quantiles=np.quantile(qcov,[0,.05,.5,.95,1]).tolist()),
        query_loaded_reference_count=dict(mean=float(refs[qowner].mean()),quantiles=np.quantile(refs[qowner],[0,.05,.5,.95,1]).tolist()),
        geometry=extra,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(name,'leaves',len(counts),'query coverage',qcov.mean(),'load',refs[qowner].mean(),flush=True)


if __name__=='__main__':build(*sys.argv[1:])
