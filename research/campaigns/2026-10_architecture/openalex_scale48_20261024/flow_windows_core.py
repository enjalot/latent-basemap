"""Prototype of a size-bounded flow corridor around a METIS source-graph cut.

Inspired by Sanders and Schulz (2011), section 4.1. This uses one deterministic
corridor and contracts its fixed complement into two terminals. It is not the
KaFFPa package, adaptive corridor expansion or most-balanced-minimum-cut search.
"""
from collections import deque
import types
import itertools
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from . import adaptive_reference_core as hierarchy


def edge_rows(a): return np.repeat(np.arange(a.shape[0]),np.diff(a.indptr))


def cut(a,labels):
    return int(a.data[labels[edge_rows(a)]!=labels[a.indices]].sum())//2


def corridor(a,labels,cap):
    counts=np.bincount(labels,minlength=2); rows=edge_rows(a)
    crossing=labels[rows]!=labels[a.indices]
    external=np.bincount(rows,weights=a.data*crossing,minlength=len(labels))
    degree=np.asarray(a.sum(axis=1)).ravel(); gain=2*external-degree
    chosen=[]
    for side in [0,1]:
        quota=int(cap-counts[1-side]); assert quota>=0
        boundary=np.flatnonzero((labels==side)&(external>0))
        seeds=boundary[np.lexsort((boundary,-gain[boundary]))]
        waiting=deque(seeds.tolist()); seen=np.zeros(len(labels),bool);seen[seeds]=True
        take=[]
        while waiting and len(take)<quota:
            i=waiting.popleft();take.append(i)
            for j in a.indices[a.indptr[i]:a.indptr[i+1]]:
                if labels[j]==side and not seen[j]: seen[j]=True;waiting.append(int(j))
        chosen.extend(take)
    return np.sort(np.asarray(chosen,np.int32))


def constrained_minimum(a,labels,free,method='dinic'):
    n=len(labels);free=np.asarray(free,np.int32);m=len(free);source,sink=m,m+1
    assert len(np.unique(free))==m and ((free>=0)&(free<n)).all()
    mapping=np.where(labels==0,source,sink);mapping[free]=np.arange(m)
    rows=edge_rows(a)
    capacity=csr_matrix((a.data.astype(np.int64),(mapping[rows],mapping[a.indices])),shape=(m+2,m+2))
    capacity.setdiag(0);capacity.eliminate_zeros();capacity.sort_indices()
    assert capacity.data.sum()<np.iinfo(np.int32).max
    flow=maximum_flow(capacity,source,sink,method=method)
    assert (flow.flow+flow.flow.T).nnz==0
    divergence=np.asarray(flow.flow.sum(axis=1)).ravel()
    expected=np.zeros(m+2,np.int64);expected[source]=flow.flow_value;expected[sink]=-flow.flow_value
    np.testing.assert_array_equal(divergence,expected)
    residual=capacity-flow.flow;residual.eliminate_zeros();assert (residual.data>0).all()
    reached=breadth_first_order(residual,source,directed=True,return_predecessors=False)
    assert sink not in reached
    source_side=np.zeros(m+2,bool);source_side[reached]=True
    result=labels.copy();result[free]=np.where(source_side[:m],0,1)
    actual=cut(a,result);assert actual==flow.flow_value
    fixed=np.ones(n,bool);fixed[free]=False;np.testing.assert_array_equal(result[fixed],labels[fixed])
    return result,actual,dict(flow_value=int(flow.flow_value),free_vertices=m,
        contracted_vertices=m+2,contracted_directed_edges=capacity.nnz,
        fixed_population=np.bincount(labels[fixed],minlength=2).tolist(),method=method)


def refine(a,labels,minimum):
    a=a.copy();a.sort_indices();labels=np.asarray(labels,np.int32)
    assert a.shape==(len(labels),len(labels)) and (a-a.T).nnz==0 and not a.diagonal().any()
    assert (a.data>0).all() and np.array_equal(a.data,np.floor(a.data))
    assert set(labels.tolist())=={0,1}
    n=len(labels);counts=np.bincount(labels,minlength=2);before=cut(a,labels)
    cap=min(n-minimum,int(np.ceil(n*1.15/2)))
    detail=dict(initial_cut=before,maximum_population=cap,minimum_population=minimum,
        initial_population=counts.tolist(),rounds=1)
    if counts.min()<minimum or counts.max()>cap:
        return labels.copy(),before,dict(detail,status='initial_population_outside_bounds',strict_improvement=False)
    free=corridor(a,labels,cap)
    fixed_counts=counts-np.bincount(labels[free],minlength=2)
    assert (fixed_counts>=n-cap).all() and (fixed_counts>=minimum).all()
    candidate,after,flow=constrained_minimum(a,labels,free)
    result_counts=np.bincount(candidate,minlength=2)
    assert result_counts.min()>=minimum and result_counts.max()<=cap and after<=before
    improved=after<before
    # A tied optimum must not silently change an otherwise accepted partition.
    if not improved: candidate=labels.copy()
    return candidate,after,dict(detail,status='complete',flow=flow,strict_improvement=improved,
        final_cut=after,final_population=np.bincount(candidate,minlength=2).tolist(),
        changed_vertices=int((candidate!=labels).sum()))


def proposals(world,indices,lo,hi,rule,seed):
    records={}
    def adapter(a,parts,seed=42):
        assert parts==2
        labels,original_cut=hierarchy.metis(a,parts,seed=seed)
        try:
            result,new_cut,detail=refine(a,labels,rule['minimum'])
            assert detail['initial_cut']==original_cut and seed not in records
        except AssertionError as exc:
            raise RuntimeError('Flow refinement contract failed') from exc
        records[seed]=detail
        return result,new_cut
    namespace=dict(hierarchy.proposals.__globals__,metis=adapter)
    function=types.FunctionType(hierarchy.proposals.__code__,namespace,hierarchy.proposals.__name__,
        hierarchy.proposals.__defaults__,hierarchy.proposals.__closure__)
    nodes,options=function(world,indices,lo,hi,rule,seed)
    for i,node in enumerate(nodes):
        if seed+i in records:node['flow_corridor_proposal']=records[seed+i]
    return nodes,options


def qualify():
    from .common import ROOT,Path,bind,immutable,now
    from experiments.openalex_windows_20261024.atlas_partition_v2 import VENDOR
    rng=np.random.default_rng(1325);witnesses=[]
    for n in [6,8,10]:
        for case in range(4):
            upper=np.triu(rng.integers(0,4,(n,n)),1);a=csr_matrix(upper+upper.T)
            labels=np.r_[np.zeros(n//2,np.int32),np.ones(n-n//2,np.int32)]
            free=np.arange(1,n-1,dtype=np.int32)
            result,actual,detail=constrained_minimum(a,labels,free)
            values=[]
            for assignment in itertools.product([0,1],repeat=len(free)):
                candidate=labels.copy();candidate[free]=assignment
                scalar=sum(int(a[i,j])*int(candidate[i]!=candidate[j]) for i in range(n) for j in range(i+1,n))
                values.append(scalar)
            assert actual==min(values)
            other,other_cut,_=constrained_minimum(a,labels,free,method='edmonds_karp');assert other_cut==actual
            replay,replay_cut,replay_detail=constrained_minimum(a,labels,free)
            np.testing.assert_array_equal(replay,result);assert replay_cut==actual and replay_detail==detail
            refined,new_cut,refinement=refine(a,labels,2)
            cap=refinement['maximum_population'];selected=corridor(a,labels,cap)
            for assignment in itertools.product([0,1],repeat=len(selected)):
                candidate=labels.copy();candidate[selected]=assignment
                count=np.bincount(candidate,minlength=2);assert count.min()>=2 and count.max()<=cap
            assert new_cut<=cut(a,labels)
            if new_cut==cut(a,labels):np.testing.assert_array_equal(refined,labels)
            witnesses.append(dict(n=n,case=case,enumerated_assignments=len(values),minimum_cut=actual,
                both_flow_algorithms_agree=True,deterministic_replay=True,every_corridor_assignment_balanced=True))
    # Strict improvement: two misplaced vertices can be corrected together.
    n=20;dense=np.zeros((n,n),np.int32);dense[:10,:10]=1;dense[10:,10:]=1;np.fill_diagonal(dense,0)
    a=csr_matrix(dense);labels=np.r_[np.zeros(10,np.int32),np.ones(10,np.int32)];labels[[0,10]]=1-labels[[0,10]]
    result,after,detail=refine(a,labels,4)
    assert detail['initial_cut']==18 and after==0 and detail['changed_vertices']==2
    # A zero-cut tie replays the original labels exactly, including source/sink asymmetry.
    result,after,detail=refine(a,np.r_[np.ones(10,np.int32),np.zeros(10,np.int32)],4)
    assert after==0 and not detail['strict_improvement']
    np.testing.assert_array_equal(result,np.r_[np.ones(10,np.int32),np.zeros(10,np.int32)])
    n=128;rows=np.arange(n)
    neighbors=np.stack([np.r_[i,np.delete(np.arange(i//16*16,(i//16+1)*16),i%16),rows[rows//16!=i//16]] for i in rows]).astype(np.int32)
    world=rng.uniform(.1,.9,(n,2));rule=dict(max_depth=2,minimum=16,retention=.9,tail=.5)
    nodes,options=proposals(world,neighbors,np.zeros(2),np.ones(2),rule,42)
    baseline,baseline_options=hierarchy.proposals(world,neighbors,np.zeros(2),np.ones(2),rule,42)
    assert len(nodes)==7 and options==baseline_options
    for node,old in zip(nodes,baseline):
        for key in ['rows','coordinates','source_recall','lower','upper']:np.testing.assert_array_equal(node[key],old[key])
    for option in options:
        leaves=[nodes[j] for j in option['leaves']]
        np.testing.assert_array_equal(np.sort(np.concatenate([node['rows'] for node in leaves])),rows)
        np.testing.assert_allclose(sum(np.prod(node['upper']-node['lower']) for node in leaves),1,atol=1e-14,rtol=0)
        for node in leaves: assert ((node['coordinates']>=node['lower'])&(node['coordinates']<node['upper'])).all()
    path=ROOT/'reports/flow-windows-qualification-v1.json'
    immutable(path,dict(status='passed',core=bind(Path(__file__)),hierarchy=bind(Path(hierarchy.__file__)),
        vendor=[bind(p) for p in sorted(VENDOR.rglob('*')) if p.is_file() and p.suffix in ['.py','.so']],
        exhaustive_cut_witnesses=witnesses,flow_conservation_and_cut_equality=True,
        positive_group_move_fixture=dict(before=18,after=0,changed=2),tie_keeps_original_labels=True,
        recursive_zero_cut_baseline_bitwise_replay=True,recursive_nodes=len(nodes),every_basis_has_exact_rows_area_and_containment=True,
        source_data_read=False,registered_scientific_round=False,
        literature='https://arxiv.org/pdf/1012.0006',
        adaptation='One deterministic gain-ordered boundary BFS corridor, at most the inherited 15% size imbalance, fixed complement contracted into terminals; exact Dinic min-cut, strict edge-cut improvement only. No adaptive corridor growth, most-balanced-cut search or KaFFPa execution.',
        completed_utc=now()))
    print('Flow corridor prototype qualified; no source-data run admitted')


if __name__=='__main__':qualify()
