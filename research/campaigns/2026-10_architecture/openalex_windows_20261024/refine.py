"""Coverage-gated Cartesian children chosen after a fixed parent relayout."""
from .common import *
import heapq
import sys
import time
import numpy as np


def best_cut(y,rows,knn,node_of,node_id,min_coverage=.65,min_retained=.90):
    targets=knn[rows,:15];inside=node_of[targets]==node_id
    src=np.repeat(rows,15)[inside.ravel()];dst=targets.ravel()[inside.ravel()]
    if not len(src):return None
    n=len(rows);position=np.empty(len(y),np.int32);candidates=[]
    for axis in range(y.shape[1]):
        order=rows[np.argsort(y[rows,axis],kind='stable')];position[order]=np.arange(n)
        a,b=position[src],position[dst];forward=a<b;low=np.minimum(a,b);high=np.maximum(a,b)
        def cross(mask):
            diff=np.bincount(low[mask],minlength=n+1)-np.bincount(high[mask],minlength=n+1)
            return np.cumsum(diff)[:-2]
        lr=cross(forward);rl=cross(~forward);cut=lr+rl
        degree=np.bincount(a,minlength=n);left_degree=np.cumsum(degree)[:-1]
        nl=np.arange(1,n);nr=n-nl
        lc=(left_degree-lr)/(15*nl);rc=(len(src)-left_degree-rl)/(15*nr)
        coverage=np.minimum(lc,rc);retained=1-cut/len(src);balance=np.minimum(nl,nr)/n
        distinct=y[order[:-1],axis]<y[order[1:],axis]
        valid=(nl>=256)&(nr>=256)&(balance>=.2)&distinct&(coverage>=min_coverage)&(retained>=min_retained)
        score=cut/(15*np.minimum(nl,nr))+.05*(.5-balance)
        if not valid.any():continue
        best=int(np.argmin(np.where(valid,score,np.inf)))
        threshold=float(y[order[best],axis]+(y[order[best+1],axis]-y[order[best],axis])/2)
        # If midpoint rounds to its left endpoint, the upper endpoint still defines the same half-open cut.
        if threshold<=y[order[best],axis]:threshold=float(y[order[best+1],axis])
        candidates.append(dict(score=float(score[best]),axis=axis,threshold=threshold,
            left_rows=int(nl[best]),right_rows=int(nr[best]),cut_edges=int(cut[best]),
            min_child_global_coverage=float(coverage[best]),retained_parent_edges=float(retained[best])))
    return min(candidates,key=lambda c:(c['score'],c['axis'],c['threshold'])) if candidates else None


def rank_residual(y,owner,knn):
    from scipy.spatial import cKDTree
    tree=cKDTree(y);residual=np.empty(len(y),np.float64)
    for first in range(0,len(y),8192):
        last=min(first+8192,len(y));_,nearest=tree.query(y[first:last],k=16,workers=4)
        for i,row in enumerate(range(first,last)):
            near=nearest[i][nearest[i]!=row][:15]
            truth=knn[row,:15];within=owner[truth]==owner[row]
            residual[row]=np.sum(within&~np.isin(truth,near))/15
    return residual


def run(parent_name,policy,budget='64'):
    start=time.monotonic();budget=int(budget);assert policy in ('error','occupancy')
    registration=ROOT/'registrations/round2-refinement-selection-v1.json';reg=read(registration)
    assert parent_name==reg['parent_name'] and budget in reg['leaf_budgets']
    fitp=ROOT/'fits'/parent_name/'fit.json';fit=read(fitp);p=read(fit['partition']['path'])
    assert p['method']=='adaptive'
    y=np.load(fit['coordinates']['path']);coarse_owner=np.load(p['owner']['path']);knn=np.load(ROOT/'data/legacy255k/knn50.i32.npy',mmap_mode='r')
    residual=rank_residual(y,coarse_owner,knn)
    nodes=[dict(node) for node in p['geometry']['nodes']]
    leaves=set();pending=[];node_of=np.empty(len(y),np.int32);child_counts=np.ones(p['realized_leaves'],np.int32)
    for index,node in enumerate(nodes):
        node['lo']=np.array(node['lo']);node['hi']=np.array(node['hi'])
        node['refinement_depth']=0
        if node['leaf_owner'] is not None:
            rows=np.flatnonzero(coarse_owner==node['leaf_owner']);node['rows']=rows;node['ancestor_owner']=node['leaf_owner']
            node_of[rows]=index;leaves.add(index)
            priority=float(residual[rows].sum()) if policy=='error' else len(rows)
            heapq.heappush(pending,(-priority,index))
    decisions=[]
    while pending and len(leaves)<budget:
        priority,index=heapq.heappop(pending);node=nodes[index];rows=node['rows'];ancestor=node['ancestor_owner']
        if len(rows)<512 or node['refinement_depth']>=3 or child_counts[ancestor]>=8:continue
        cut=best_cut(y,rows,knn,node_of,index)
        if cut is None:
            decisions.append(dict(node=index,accepted=False,rows=len(rows),reason='no cut passes coverage gates'))
            continue
        axis=cut['axis'];threshold=cut['threshold'];left=y[rows,axis]<threshold
        assert int(left.sum())==cut['left_rows'];children=[]
        for mask,is_left in [(left,True),(~left,False)]:
            cr=rows[mask];lo=node['lo'].copy();hi=node['hi'].copy()
            if is_left:hi[axis]=threshold
            else:lo[axis]=threshold
            child=len(nodes);children.append(child)
            nodes.append(dict(rows=cr,lo=lo,hi=hi,depth=node['depth']+1,parent=index,leaf_owner=None,
                refinement_depth=node['refinement_depth']+1,ancestor_owner=ancestor))
            node_of[cr]=child;leaves.add(child)
            cost=float(residual[cr].sum()) if policy=='error' else len(cr);heapq.heappush(pending,(-cost,child))
        node.update(axis=axis,threshold=threshold,children=children,leaf_owner=None)
        leaves.remove(index);child_counts[ancestor]+=1
        decisions.append(dict(node=index,accepted=True,rows=len(rows),priority=-priority,cut=cut))
    leaves=sorted(leaves);owner=np.empty(len(y),np.int32);lo=[];hi=[];ancestor=[]
    for k,index in enumerate(leaves):
        node=nodes[index];owner[node['rows']]=k;node['leaf_owner']=k
        lo.append(node['lo']);hi.append(node['hi']);ancestor.append(node['ancestor_owner'])
    lo=np.asarray(lo);hi=np.asarray(hi);ancestor=np.asarray(ancestor,np.int32)
    np.testing.assert_array_equal(ancestor[owner],coarse_owner)
    assert np.all((y>=lo[owner])&(y<hi[owner]))
    name=parent_name+f'-{policy}{budget}';out=ROOT/'partitions'/name;out.mkdir()
    coverage=(owner[knn[:,:15]]==owner[:,None]).mean(axis=1)
    off=np.load(LEGACY/'validation/source-truth/offsets.u64.npy');ix=np.load(LEGACY/'validation/source-truth/reference_indices.u32.npy');mass=np.load(LEGACY/'validation/source-truth/mass.f64.npy')
    qidx=np.repeat(np.arange(5000),np.diff(off).astype(int));qowner=owner[250000:]
    qcov=np.bincount(qidx,weights=mass*(owner[ix]==qowner[qidx]),minlength=5000)/15
    counts=np.bincount(owner);refs=np.bincount(owner[:250000],minlength=len(counts))
    for fn,a in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi),('ancestor.i32.npy',ancestor),
                 ('source15_coverage.f64.npy',coverage),('query_coverage.f64.npy',qcov),('training_rank_residual.f64.npy',residual)]:np.save(out/fn,a)
    serialized=[]
    for node in nodes:
        serialized.append({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in node.items() if k!='rows'})
    write(out/'partition.json',dict(status='complete',name=name,parent=bind(fitp),parent_partition=fit['partition'],
        method=policy+'_refine',requested_leaves=budget,realized_leaves=len(counts),dimension=y.shape[1],
        selection_roles='transductive fitted graph and fitted-node rank residual; all evaluation queries participate and no fresh inference is claimed',
        owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),ancestor=bind(out/'ancestor.i32.npy'),
        occupancy_quantiles=np.quantile(counts,[0,.05,.5,.95,1]).tolist(),
        all_source15_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qcov.mean()),quantiles=np.quantile(qcov,[0,.05,.5,.95,1]).tolist()),
        query_loaded_reference_count=dict(mean=float(refs[qowner].mean()),quantiles=np.quantile(refs[qowner],[0,.05,.5,.95,1]).tolist()),
        geometry=dict(nodes=serialized,decisions=decisions,cell_type='nested disjoint half-open rectangles',
            criterion='exact axis sweep over internal directed source edges; child mean global coverage>=.65; parent internal retention>=.90; min256 rows',
            priority=policy,ancestor_preserved=True),registration=bind(registration),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('REFINED',name,len(counts),qcov.mean(),refs[qowner].mean(),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
