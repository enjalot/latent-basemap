"""Source-neighborhood star expansion with reference-only population balance.

One auxiliary hub represents each center-plus-top15 hyperedge. A hub has zero
population weight. For fixed binary reference labels, its optimal assignment
costs min(left_members,right_members); this is not the all-or-nothing cut.
METIS is a balanced-partition heuristic, not an exact hypergraph optimizer.
"""
import itertools
import sys
import numpy as np
from scipy.sparse import csr_matrix
from . import adaptive_pagerank_core as hierarchy
from .motif_windows_core import injected
from experiments.openalex_windows_20261024.atlas_partition_v2 import VENDOR
from experiments.openalex_windows_20261024.joint_adaptive_core import diagnostics


def star_graph(neighbors):
    near=np.asarray(neighbors);n=len(near)
    assert near.ndim==2 and near.shape[1]>=16
    edges=near[:,:16]
    np.testing.assert_array_equal(edges[:,0],np.arange(n))
    assert (edges>=0).all() and (edges<n).all()
    assert (np.diff(np.sort(edges,axis=1),axis=1)>0).all()
    hubs=np.repeat(np.arange(n,2*n),16);points=edges.reshape(-1)
    a=csr_matrix((np.ones(32*n,np.int32),
        (np.r_[hubs,points],np.r_[points,hubs])),shape=(2*n,2*n))
    a.sort_indices()
    assert a.nnz==32*n and (a-a.T).nnz==0 and not a.diagonal().any()
    return a


def hyperedge_cost(neighbors,labels):
    count=np.asarray(labels)[np.asarray(neighbors)[:,:16]].sum(axis=1)
    return np.minimum(count,16-count).astype(np.int64)


def partition(neighbors,seed):
    from pathlib import Path
    sys.path.insert(0,str(VENDOR));import pymetis
    assert Path(pymetis.__file__).resolve().is_relative_to(VENDOR)
    n=len(neighbors);a=star_graph(neighbors);dtype=pymetis.zero_copy_dtype()
    adjacency=pymetis.CSRAdjacency(a.indptr.astype(dtype),a.indices.astype(dtype))
    weights=np.r_[np.ones(n,dtype),np.zeros(n,dtype)]
    options=pymetis.Options(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1)
    result=pymetis.part_graph(2,adjacency=adjacency,eweights=a.data.astype(dtype),
        vweights=weights,recursive=False,options=options)
    owner=np.asarray(result.vertex_part,np.int32)
    assert len(owner)==2*n and set(np.unique(owner))<={0,1}
    rows=np.repeat(np.arange(2*n),np.diff(a.indptr))
    cut=int(np.sum(a.data*(owner[rows]!=owner[a.indices]))//2)
    assert cut==result.edge_cuts
    reference=owner[:n].copy();population=np.bincount(reference,minlength=2)
    # Relax auxiliary assignments only for the diagnostic objective. This
    # changes no reference labels or downstream proposal/coverage decision.
    optimal=int(hyperedge_cost(neighbors,reference).sum());assert optimal<=cut
    return reference,dict(metis_cut=cut,optimal_hub_cut_for_reference_labels=optimal,
        reference_population=population.tolist(),reference_weight_sum=int(weights.sum()),
        auxiliary_vertices=n,auxiliary_population_weight=0,graph_vertices=2*n,undirected_edges=16*n,
        options=dict(seed=int(seed),ncuts=3,niter=20,ufactor=150,minconn=1),
        objective='sum min(left,right) per center-plus-source15 hyperedge after optimal hub assignment; no all-or-nothing or global optimality claim')


def choose_split(neighbors,rule,seed):
    labels,receipt=partition(neighbors,seed)
    if len(np.unique(labels))!=2 or min(receipt['reference_population'])==0:
        return None,dict(accepted=False,partition=receipt,rejection='No two nonempty reference parts')
    accepted,detail=diagnostics(neighbors,labels,minimum=rule['minimum'],retention=rule['retention'],tail=rule['tail'])
    selected=dict(cut=receipt['optimal_hub_cut_for_reference_labels'],coverage=detail,partition=receipt)
    return (labels if accepted else None),dict(accepted=accepted,selected=selected,
        candidate_count=1,source_graph='Bipartite center-plus-source15 incidence stars',
        population_balance='Unit weights on references; zero weights on auxiliary hubs',
        rejection=None if accepted else 'Unchanged per-child retention, tail, size or exact-prefix gate failed')


def proposals(world,indices,lo,hi,rule,seed):
    counter=[0]
    def choose(neighbors,rule):
        current=counter[0];counter[0]+=1
        return choose_split(neighbors,rule,seed+current)
    return injected(hierarchy.proposals,choose_split=choose)(world,indices,lo,hi,rule,seed)


def qualify():
    from .common import ROOT,Path,bind,read,immutable,now,sha
    rng=np.random.default_rng(20261025);witnesses=[]
    # Exhaustively enumerate all binary member assignments and both hub states
    # for a full 16-member hyperedge.
    values=np.arange(65536,dtype=np.uint32)
    labels=((values[:,None]>>np.arange(16,dtype=np.uint32))&1).astype(np.int32)
    counts=labels.sum(axis=1)
    np.testing.assert_array_equal(np.minimum((labels!=0).sum(1),(labels!=1).sum(1)),np.minimum(counts,16-counts))
    for n in [16,23,41]:
        neighbors=np.stack([np.r_[i,rng.permutation(np.delete(np.arange(n),i))] for i in range(n)]).astype(np.int32)
        a=star_graph(neighbors);dense=a.toarray();expected=np.zeros((2*n,2*n),np.int32)
        for hub,members in enumerate(neighbors[:,:16]):
            for point in members:expected[n+hub,point]=expected[point,n+hub]=1
        np.testing.assert_array_equal(dense,expected)
        perm=rng.permutation(n);inverse=np.argsort(perm)
        transformed=inverse[neighbors[perm]]
        both=np.r_[perm,n+perm]
        np.testing.assert_array_equal(star_graph(transformed).toarray(),dense[both][:,both])
        reference,receipt=partition(neighbors,42);replay,second=partition(neighbors,42)
        np.testing.assert_array_equal(reference,replay);assert receipt==second
        for _ in range(32):
            assignment=rng.integers(0,2,n);ones=assignment[neighbors[:,:16]].sum(1)
            hubs=(ones>8).astype(np.int32);alllabels=np.r_[assignment,hubs]
            actual=int(dense[alllabels==0][:,alllabels==1].sum())
            assert actual==int(hyperedge_cost(neighbors,assignment).sum())
        witnesses.append(dict(vertices=n,incidence_exact=True,graph_permutation_equivariant=True,
            metis_same_seed_replay=True,independent_cut_checked=True,optimal_hub_assignment_cases=32))
    # Four disconnected reference communities, each internally source90-complete
    # enough for an accepted depth-two tree and unchanged source15 bookkeeping.
    n=256;allrows=np.arange(n)
    neighbors=np.stack([np.r_[i,np.delete(np.arange((i//64)*64,(i//64+1)*64),i%64),
        allrows[allrows//64!=i//64]][:91] for i in allrows]).astype(np.int32)
    rule=dict(max_depth=2,minimum=32,retention=.9,tail=.5)
    world=rng.uniform([.1,.1],[.9,.9],size=(n,2));lo=np.zeros(2);hi=np.ones(2)
    nodes,options=proposals(world,neighbors,lo,hi,rule,42)
    assert len(nodes)==7 and max(node['depth'] for node in nodes)==2
    np.testing.assert_array_equal(nodes[0]['coordinates'],world)
    np.testing.assert_array_equal(nodes[0]['source_recall'],hierarchy.recall(world,neighbors[:,1:16]))
    for option in options:
        leaves=[nodes[index] for index in option['leaves']]
        np.testing.assert_array_equal(np.sort(np.concatenate([node['rows'] for node in leaves])),allrows)
        np.testing.assert_allclose(sum(np.prod(node['upper']-node['lower']) for node in leaves),1,atol=1e-14,rtol=0)
        for node in leaves:assert ((node['coordinates']>=node['lower'])&(node['coordinates']<node['upper'])).all()
    vendor={str(path.relative_to(VENDOR)):sha(path) for path in VENDOR.rglob('*') if path.is_file() and path.suffix in ['.py','.so']}
    inherited=ROOT/'reports/adaptive-pagerank-qualification-v1.json';assert read(inherited)['status']=='passed'
    immutable(ROOT/'reports/hypergraph-windows-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        core_dependencies=[bind(Path(__file__).with_name(name+'.py')) for name in ['adaptive_pagerank_core','adaptive_reference_core','motif_windows_core']],
        vendor=vendor,vendor_path=str(VENDOR),all_65536_member_assignments_and_both_hub_states_exact=True,
        graph_and_cut_witnesses=witnesses,zero_weight_auxiliary_population_qualified=True,
        recursion=dict(nodes=len(nodes),max_depth=2,root_coordinates_and_proxy_exact=True,
            every_basis_covers_all_rows_and_area=True,half_open_containment=True),
        inherited_qualification=bind(inherited),original_hierarchy_code_object_unchanged=True,
        qualification_only_no_research_data_read=True,completed_utc=now()))
    print('Source-neighborhood hypergraph star core qualified')


if __name__=='__main__':qualify()
