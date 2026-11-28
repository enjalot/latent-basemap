"""Recursive graph-owned rectangles with mean and lower-tail coverage certificates."""
from .common import *
from .atlas_partition import graph,metis
import numpy as np
import heapq
import sys
import time


def lower_tail(values,fraction=.1):
    values=np.asarray(values,np.float64);mass=fraction*len(values);whole=int(np.floor(mass))
    ordered=np.partition(values,whole)
    return float((ordered[:whole].sum()+(mass-whole)*ordered[whole])/mass)


def hierarchy(y,knn,mean_gate,tail_floor,budget=64,min_child=1024):
    n,d=y.shape;a=graph(knn);pad=np.maximum(np.ptp(y,axis=0)*.01,1e-3)
    nodes=[dict(rows=np.arange(n),lo=y.min(axis=0)-pad,hi=y.max(axis=0)+pad,parent=-1,depth=0)]
    pending=[(-n,0)];leaves={0};decisions=[]
    while pending and len(leaves)<budget:
        _,index=heapq.heappop(pending);node=nodes[index];rows=node['rows']
        if len(rows)<2*min_child or node['depth']>=12:continue
        lookup=np.full(n,-1,np.int32);lookup[rows]=np.arange(len(rows));targets=lookup[knn[rows]];inside=targets>=0
        sub=a[rows][:,rows].tocsr();candidates=[];rejected=[]
        for offset in [0,1,2]:
            seed=42+31*index+offset;side,cut=metis(sub,2,seed)
            counts=np.bincount(side,minlength=2)
            if counts.min()<min_child:continue
            keep=inside&(side[np.maximum(targets,0)]==side[:,None]);coverage=keep.mean(axis=1)
            means=[float(coverage[side==s].mean()) for s in [0,1]];tails=[lower_tail(coverage[side==s]) for s in [0,1]]
            relative=float(keep.sum()/max(inside.sum(),1));accepted=min(means)>=mean_gate and min(tails)>=tail_floor and relative>=.90
            detail=dict(seed=seed,cut=cut,populations=counts.tolist(),child_mean_coverage=means,child_bottom10_mean_coverage=tails,retained_parent_edges=relative)
            if accepted:candidates.append(((cut,-min(tails),abs(counts[0]-counts[1]),seed),side,detail))
            else:rejected.append(detail)
        if not candidates:
            decisions.append(dict(node=index,rows=len(rows),accepted=False,proposals=rejected));continue
        candidates.sort(key=lambda c:c[0]);_,side,detail=candidates[0]
        axis=int(np.argmax(node['hi']-node['lo']));left=side==0
        if y[rows[left],axis].mean()>y[rows[~left],axis].mean():left=~left
        fraction=float(left.mean());threshold=float(node['lo'][axis]+fraction*(node['hi'][axis]-node['lo'][axis]))
        children=[]
        for mask,is_left in [(left,True),(~left,False)]:
            selected=rows[mask];lo=node['lo'].copy();hi=node['hi'].copy()
            if is_left:hi[axis]=threshold
            else:lo[axis]=threshold
            child=len(nodes);children.append(child);nodes.append(dict(rows=selected,lo=lo,hi=hi,parent=index,depth=node['depth']+1))
            leaves.add(child);heapq.heappush(pending,(-len(selected),child))
        leaves.remove(index);node.update(axis=axis,threshold=threshold,children=children)
        decisions.append(dict(node=index,rows=len(rows),accepted=True,chosen=detail))
    leaves=sorted(leaves);owner=np.empty(n,np.int32);lo=[];hi=[]
    for label,index in enumerate(leaves):owner[nodes[index]['rows']]=label;lo.append(nodes[index]['lo']);hi.append(nodes[index]['hi'])
    serial=[]
    for index,node in enumerate(nodes):
        serial.append({key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in node.items() if key!='rows'}|
            dict(population=len(node['rows']),leaf_owner=leaves.index(index) if index in leaves else None))
    return owner,np.asarray(lo),np.asarray(hi),dict(nodes=serial,decisions=decisions,
        cell_type='recursive source-graph owners assigned fixed half-open rectangles before local layout',new_coarse_atlas=True,
        gates=dict(min_child_mean_coverage=mean_gate,min_child_bottom10_mean_coverage=tail_floor,min_parent_edge_retention=.90),
        tail_measure='Fractional empirical lower-tail mean overexactly10%of rows; equivalent to1-CVaR90of lost-neighbor fraction')


def qualify():
    rng=np.random.default_rng(8);v=rng.random(101);ordered=np.sort(v)
    assert abs(lower_tail(v)-(ordered[:10].sum()+.1*ordered[10])/10.1)<1e-12
    knn=np.stack([np.array([j for j in range((i//16)*16,(i//16+1)*16) if j!=i]) for i in range(64)])
    owner,lo,hi,geometry=hierarchy(rng.normal(size=(64,2)),knn,.75,.2,64,8)
    assert len(np.unique(owner))==4 and all(len(np.unique(owner[i:i+16]))==1 for i in range(0,64,16))
    assert (owner[knn]==owner[:,None]).all()
    area=np.prod(hi-lo,axis=1);np.testing.assert_allclose(area/area.sum(),np.bincount(owner)/64,atol=1e-12)
    write(ROOT/'reports/graph-hierarchy-qualification-v1.json',dict(status='passed',fractional_tail_mean_scalar_replay=True,
        disconnected_cliques_stop_before_invalid_split=True,all_source_neighbors_retained=True,population_area_exact=True,
        source=bind(Path(__file__)),completed_utc=now()))
    print('GRAPH HIERARCHY QUALIFIED',flush=True)


def run(mean='75',tail='20'):
    start=time.monotonic();mean=int(mean);tail=int(tail);regp=ROOT/'registrations/round8-v1.json';reg=read(regp)
    assert [mean,tail] in reg['hierarchy_cases'];assert read(ROOT/'reports/graph-hierarchy-qualification-v1.json')['status']=='passed'
    data=ROOT/'data/legacy255k';key='oa-2000000-N2-common-v3';y=np.asarray(np.load(data/f'{key}.npy'),np.float64)
    knn=np.asarray(np.load(data/'knn50.i32.npy',mmap_mode='r')[:,:15]);owner,lo,hi,extra=hierarchy(y,knn,mean/100,tail/100)
    coverage=(owner[knn]==owner[:,None]).mean(axis=1);counts=np.bincount(owner);k=len(counts)
    per_leaf=[dict(owner=i,mean=float(coverage[owner==i].mean()),bottom10_mean=lower_tail(coverage[owner==i])) for i in range(k)]
    assert all(r['mean']>=mean/100-1e-12 and r['bottom10_mean']>=tail/100-1e-12 for r in per_leaf)
    off=np.load(LEGACY/'validation/source-truth/offsets.u64.npy');ix=np.load(LEGACY/'validation/source-truth/reference_indices.u32.npy');mass=np.load(LEGACY/'validation/source-truth/mass.f64.npy')
    sourceq=np.repeat(np.arange(5000),np.diff(off).astype(int));qo=owner[250000:];refs=np.bincount(owner[:250000],minlength=k)
    qc=np.bincount(sourceq,weights=mass*(owner[ix]==qo[sourceq]),minlength=5000)/15
    name=f'{key}-graphhier-m{mean}-t{tail}-b64';out=ROOT/'partitions'/name;out.mkdir()
    for fn,arr in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi),('source15_coverage.f64.npy',coverage),('query_coverage.f64.npy',qc)]:np.save(out/fn,arr)
    p=dict(status='complete',name=name,parent=bind(data/f'{key}.json'),method='graphhier',requested_leaves=64,realized_leaves=k,dimension=2,
        selection_roles='transductive fitted source graph; no retrieval outcomes',graph=bind(data/'graph.json'),
        owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),geometry=extra,
        occupancy_quantiles=np.quantile(counts,[0,.05,.5,.95,1]).tolist(),all_source15_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qc.mean()),quantiles=np.quantile(qc,[0,.05,.5,.95,1]).tolist(),bottom10_mean=lower_tail(qc)),
        query_loaded_reference_count=dict(mean=float(refs[qo].mean()),quantiles=np.quantile(refs[qo],[0,.05,.5,.95,1]).tolist()),
        final_leaf_certificates=per_leaf,source=bind(Path(__file__)),registration=bind(regp),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(out/'partition.json',p)
    from .train import pack
    world,transforms=pack(y,p,owner);control=name+'-coarse-control';folder=ROOT/'fits'/control;folder.mkdir();np.save(folder/'coordinates.f64.npy',world)
    write(folder/'fit.json',dict(status='complete',name=control,partition=bind(out/'partition.json'),coordinates=bind(folder/'coordinates.f64.npy'),
        engine='coarse_graph_hierarchy_control',transforms=transforms,source=bind(Path(__file__)),registration=bind(regp),completed_utc=now()))
    print('GRAPH HIERARCHY',name,k,qc.mean(),lower_tail(qc),refs[qo].mean(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
