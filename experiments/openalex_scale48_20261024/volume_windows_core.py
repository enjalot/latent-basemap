"""Prototype communication-volume cuts for fixed-owner source windows.

METIS volume counts distinct remote domains per boundary vertex. With two
parts and unit vertex sizes this is the number of boundary vertices, rather
than the number of cut edges. This is not a measured query-loading objective.
"""
import sys
import types
from pathlib import Path
import numpy as np
from . import adaptive_reference_core as hierarchy
from experiments.openalex_windows_20261024.atlas_partition_v2 import VENDOR


def volume(a, labels):
    labels=np.asarray(labels)
    assert labels.shape==(a.shape[0],)
    return sum(len(set(labels[a.indices[a.indptr[i]:a.indptr[i+1]]].tolist())-{int(labels[i])})
               for i in range(len(labels)))


def partition(a, parts, seed=42):
    sys.path.insert(0,str(VENDOR)); import pymetis
    assert Path(pymetis.__file__).resolve().is_relative_to(VENDOR)
    assert a.shape[0]==a.shape[1] and (a-a.T).nnz==0 and not a.diagonal().any()
    assert np.isfinite(a.data).all() and (a.data>0).all() and np.array_equal(a.data,np.floor(a.data))
    a=a.copy(); a.sort_indices(); dtype=pymetis.zero_copy_dtype()
    options=pymetis.Options(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1,objtype=pymetis.ObjType.VOL)
    result=pymetis.part_graph(parts,adjacency=pymetis.CSRAdjacency(a.indptr.astype(dtype),a.indices.astype(dtype)),
        recursive=False,options=options)
    labels=np.asarray(result.vertex_part,np.int32)
    assert len(np.unique(labels))==parts and labels.min()==0 and labels.max()==parts-1
    actual=volume(a,labels); assert actual==result.edge_cuts
    rows=np.repeat(np.arange(len(labels)),np.diff(a.indptr)); crossing=labels[rows]!=labels[a.indices]
    weighted_cut=int(a.data[crossing].sum())//2; binary_cut=int(crossing.sum())//2
    counts=np.bincount(labels,minlength=parts)
    assert counts.max()<=np.ceil(len(labels)/parts*1.15) and counts.min()>0
    detail=dict(objective='unit-vertex total communication volume',communication_volume=actual,
        boundary_vertices=int(np.unique(rows[crossing]).size),binary_edge_cut=binary_cut,
        original_weighted_edge_cut=weighted_cut,populations=counts.tolist(),
        options=dict(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1,objtype='VOL',recursive=False),
        graph='Unweighted symmetric support of the original source15 graph; original directed multiplicity is retained only for the independent cut diagnostic.',
        vertex_size=1,vertex_capacity_weight=1)
    if parts==2: assert actual==detail['boundary_vertices']
    return labels,weighted_cut,detail


def proposals(world,indices,lo,hi,rule,seed):
    records={}
    def adapter(a,parts,seed=42):
        labels,cut,detail=partition(a,parts,seed)
        assert seed not in records; records[seed]=detail
        return labels,cut
    namespace=dict(hierarchy.proposals.__globals__); namespace['metis']=adapter
    function=types.FunctionType(hierarchy.proposals.__code__,namespace,hierarchy.proposals.__name__,
        hierarchy.proposals.__defaults__,hierarchy.proposals.__closure__)
    nodes,options=function(world,indices,lo,hi,rule,seed)
    for index,node in enumerate(nodes):
        if seed+index in records: node['communication_volume_proposal']=records[seed+index]
    return nodes,options


def qualify():
    from .common import ROOT,bind,read,immutable,now
    from scipy.sparse import csr_matrix
    import itertools
    rng=np.random.default_rng(25); checks=[]
    # Exhaustive definition check on arbitrary multiway labels, independent
    # from the METIS proposal quality (for which no optimality is asserted).
    a=np.array([[0,1,1,0,0],[1,0,1,1,0],[1,1,0,0,1],[0,1,0,0,1],[0,0,1,1,0]])
    graph=csr_matrix(a)
    for labels in itertools.product(range(3),repeat=5):
        expected=sum(sum(any(a[i,j] and labels[j]==part for j in range(5))
                         for part in range(3) if part!=labels[i]) for i in range(5))
        assert volume(graph,np.array(labels))==expected
    fixtures=[]
    for kind in ['ring','random','four_cliques']:
        n=64; dense=np.zeros((n,n),np.int32)
        if kind=='ring':
            for i in range(n):
                for d in [1,2,5]:dense[i,(i+d)%n]=dense[(i+d)%n,i]=1
        elif kind=='random':
            upper=np.triu(rng.random((n,n))<.15,1); dense=(upper|upper.T).astype(np.int32)
        else:
            for start in range(0,n,16):dense[start:start+16,start:start+16]=1
            np.fill_diagonal(dense,0)
        fixtures.append((kind,csr_matrix(dense)))
    for kind,graph in fixtures:
        for parts in [2,4]:
            labels,cut,detail=partition(graph,parts)
            scalar=sum(int(labels[i]!=labels[j])*int(graph[i,j]) for i in range(64) for j in range(i+1,64))
            assert cut==scalar
            again,again_cut,again_detail=partition(graph,parts)
            np.testing.assert_array_equal(labels,again); assert cut==again_cut and detail==again_detail
            permutation=rng.permutation(64); inverse=np.argsort(permutation)
            assert volume(graph,labels)==volume(graph[permutation][:,permutation],labels[permutation])
            if kind=='four_cliques':
                assert detail['communication_volume']==0 and cut==0
                assert all(len(np.unique(labels[i:i+16]))==1 for i in range(0,64,16))
            checks.append(dict(fixture=kind,parts=parts,objective=detail['communication_volume'],
                independent_edge_cut=scalar,deterministic_replay=True))
    # Multiple edge incidences do not alter this unit-volume objective.
    graph=fixtures[0][1]; a,_,ad=partition(graph,2); b,_,bd=partition(graph*7,2)
    np.testing.assert_array_equal(a,b); assert ad['communication_volume']==bd['communication_volume']
    assert bd['original_weighted_edge_cut']==7*ad['original_weighted_edge_cut']
    # Reuse the qualified recursion, exact source prefixes, packing and
    # quantized allocator interface, injecting only the partition proposal.
    n=128; rows=np.arange(n)
    neighbors=np.stack([np.r_[i,np.delete(np.arange(i//16*16,(i//16+1)*16),i%16),rows[rows//16!=i//16]] for i in rows]).astype(np.int32)
    world=rng.uniform(.1,.9,(n,2));rule=dict(max_depth=2,minimum=16,retention=.9,tail=.5)
    nodes,options=proposals(world,neighbors,np.zeros(2),np.ones(2),rule,42)
    assert len(nodes)==7 and max(node['depth'] for node in nodes)==2
    np.testing.assert_array_equal(nodes[0]['coordinates'],world)
    np.testing.assert_array_equal(nodes[0]['source_recall'],hierarchy.recall(world,neighbors[:,1:16]))
    for node in nodes:
        if node['children']:
            assert node['communication_volume_proposal']['communication_volume']==0
        assert ((node['coordinates']>=node['lower'])&(node['coordinates']<node['upper'])).all()
    for option in options:
        leaves=[nodes[j] for j in option['leaves']]
        np.testing.assert_array_equal(np.sort(np.concatenate([node['rows'] for node in leaves])),rows)
        np.testing.assert_allclose(sum(np.prod(node['upper']-node['lower']) for node in leaves),1,rtol=0,atol=1e-14)
    vendor=[bind(p) for p in sorted(VENDOR.rglob('*')) if p.is_file() and p.suffix in ['.py','.so']]
    output=ROOT/'reports/volume-windows-qualification-v1.json'
    immutable(output,dict(status='passed',core=bind(Path(__file__)),hierarchy=bind(Path(hierarchy.__file__)),
        vendor=vendor,exhaustive_three_way_definition_cases=3**5,metis_fixtures=checks,
        weighted_multiplicity_does_not_change_unit_volume=True,recursive_nodes=len(nodes),recursive_max_depth=2,
        exact_root_coordinates_and_source_proxy=True,every_basis_covers_all_rows_and_root_area=True,
        half_open_containment=True,source_data_read=False,registered_scientific_round=False,
        definition='METIS manual section 5.7 totalv with unit vertex sizes. Its result.edge_cuts field contains the selected objective, which is independently verified as communication volume; the original weighted edge cut is recomputed separately.',
        literature='https://karypis.github.io/glaros/files/sw/metis/manual.pdf',completed_utc=now()))
    print('Communication-volume prototype qualified; no source-data run admitted')


if __name__=='__main__':qualify()
