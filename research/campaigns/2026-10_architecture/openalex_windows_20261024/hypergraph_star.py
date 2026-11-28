"""Neighborhood hyperedges represented by a weighted bipartite star graph."""
from .common import *
from .atlas_partition import VENDOR, floorplan
import numpy as np
import sys
import time


def partition_star(knn, parts, seed=42):
    from scipy.sparse import csr_matrix
    sys.path.insert(0,str(VENDOR));import pymetis
    assert Path(pymetis.__file__).resolve().is_relative_to(VENDOR)
    n,k=knn.shape
    members=np.c_[np.arange(n),knn]
    assert not (knn==np.arange(n)[:,None]).any()
    assert all(len(np.unique(row))==k+1 for row in members)
    left=members.ravel();right=np.repeat(np.arange(n)+n,k+1)
    a=csr_matrix((np.ones(2*len(left),np.int32),(np.r_[left,right],np.r_[right,left])),shape=(2*n,2*n))
    a.sort_indices();assert a.nnz==2*n*(k+1) and not (a!=a.T).nnz
    dtype=pymetis.zero_copy_dtype()
    # Auxiliary hyperedge nodes consume no tile capacity. Original points do.
    vweights=np.r_[np.ones(n,np.int32),np.zeros(n,np.int32)].astype(dtype)
    options=pymetis.Options(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1)
    result=pymetis.part_graph(parts,adjacency=pymetis.CSRAdjacency(a.indptr.astype(dtype),a.indices.astype(dtype)),
        vweights=vweights,eweights=a.data.astype(dtype),recursive=False,options=options)
    labels=np.asarray(result.vertex_part,np.int32);owner=labels[:n];aux=labels[n:]
    cut=int((owner[members]!=aux[:,None]).sum())
    assert cut==result.edge_cuts and len(np.unique(owner))==parts
    count=np.bincount(owner,minlength=parts)
    assert count.max()<=np.ceil(n/parts*1.15) and count.min()>0
    # With original labels fixed, the best auxiliary label is the majority.
    frequencies=np.zeros((n,parts),np.uint8 if k<255 else np.int32)
    for j in range(k+1):np.add.at(frequencies,(np.arange(n),owner[members[:,j]]),1)
    optimal_aux=frequencies.argmax(axis=1).astype(np.int32)
    optimal_cut=int((k+1-frequencies.max(axis=1)).sum())
    assert optimal_cut<=cut
    detail=dict(metis_star_cut=cut,best_auxiliary_star_cut_for_fixed_point_owners=optimal_cut,
        split_hyperedges=int((frequencies.max(axis=1)<k+1).sum()),auxiliary_labels_changed=int((optimal_aux!=aux).sum()),
        objective='Sum of incidences outside each hyperedge auxiliary owner; after auxiliary-only minimization, sum(size minus largest within-owner membership). This is not the cut-net or connectivity objective.',
        original_vertex_weight=1,auxiliary_vertex_weight=0,original_population_balance_checked=True,
        options=dict(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1))
    return owner,aux,detail


def qualify():
    knn=np.stack([[j for j in range(i//16*16,(i//16+1)*16) if j!=i]for i in range(64)])
    owner,aux,detail=partition_star(knn,4)
    assert detail['metis_star_cut']==0 and np.all(np.bincount(owner)==16)
    assert all(len(np.unique(owner[i:i+16]))==1 for i in range(0,64,16))
    rng=np.random.default_rng(27)
    knn=np.stack([rng.choice(np.delete(np.arange(64),i),7,replace=False)for i in range(64)])
    owner,aux,mixed=partition_star(knn,4)
    scalar=sum(int(owner[j]!=aux[i]) for i,row in enumerate(knn) for j in [i,*row])
    assert scalar==mixed['metis_star_cut']
    optimal=sum(min(sum(owner[j]!=label for j in [i,*row])for label in range(4))for i,row in enumerate(knn))
    assert optimal==mixed['best_auxiliary_star_cut_for_fixed_point_owners']
    vendor={str(p.relative_to(VENDOR)):sha(p)for p in VENDOR.rglob('*')if p.is_file()and p.suffix in('.py','.so')}
    write(ROOT/'reports/round27-star-qualification-v1.json',dict(status='passed',
        zero_weight_auxiliary_capacity_fixture=True,disconnected_cliques_exact=True,
        independent_scalar_incidence_cut=True,exhaustive_auxiliary_minimization_replay=True,
        connected_fixture=mixed,vendor=vendor,source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round27-v1.json'),completed_utc=now()))
    print('HYPERGRAPH STAR QUALIFIED',flush=True)


def run(parts='64',seed='42'):
    start=time.monotonic();parts=int(parts);seed=int(seed)
    rp=ROOT/'registrations/round27-v1.json';reg=read(rp);assert parts in reg['parts']and seed==42
    qp=ROOT/'reports/round27-star-qualification-v1.json';q=read(qp);assert q['status']=='passed'
    for rel,digest in q['vendor'].items():assert sha(VENDOR/rel)==digest
    data=ROOT/'data/legacy255k';parent='oa-2000000-N2-common-v3'
    y=np.asarray(np.load(data/f'{parent}.npy'),np.float64)
    knn=np.asarray(np.load(data/'knn50.i32.npy',mmap_mode='r')[:,:15])
    owner,aux,detail=partition_star(knn,parts,seed);lo,hi,geometry=floorplan(y,owner)
    count=np.bincount(owner);coverage=(owner[knn]==owner[:,None]).mean(axis=1)
    refs=np.bincount(owner[:250000],minlength=parts);qo=owner[250000:]
    truth=LEGACY/'validation/source-truth'
    off=np.load(truth/'offsets.u64.npy');ix=np.load(truth/'reference_indices.u32.npy');mass=np.load(truth/'mass.f64.npy')
    sourceq=np.repeat(np.arange(5000),np.diff(off).astype(int))
    qc=np.bincount(sourceq,weights=mass*(owner[ix]==qo[sourceq]),minlength=5000)/15
    name=f'{parent}-hyperstar{parts}-s{seed}';out=ROOT/'partitions'/name;out.mkdir()
    for fn,a in [('owner.i32.npy',owner),('auxiliary_owner.i32.npy',aux),('lower.f64.npy',lo),('upper.f64.npy',hi),('query_coverage.f64.npy',qc)]:np.save(out/fn,a)
    p=dict(status='complete',name=name,parent=bind(data/f'{parent}.json'),method='hyperstar',requested_leaves=parts,realized_leaves=parts,
        dimension=2,selection_roles='Full transductive source graph; no retrieval outcomes',graph=bind(data/'graph.json'),
        owner=bind(out/'owner.i32.npy'),auxiliary_owner=bind(out/'auxiliary_owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),
        occupancy_quantiles=np.quantile(count,[0,.05,.5,.95,1]).tolist(),
        all_source15_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qc.mean()),quantiles=np.quantile(qc,[0,.05,.5,.95,1]).tolist()),
        query_loaded_reference_count=dict(mean=float(refs[qo].mean()),quantiles=np.quantile(refs[qo],[0,.05,.5,.95,1]).tolist()),
        geometry=geometry,star_objective=detail,
        frozen_owner_contract='New coarse atlas assigned before local fitting; not refinement of previous neural rectangles.',
        qualification=bind(qp),source=bind(Path(__file__)),registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(out/'partition.json',p)
    from .train import pack
    world,transforms=pack(y,p,owner);folder=ROOT/'fits'/(name+'-coarse-control');folder.mkdir()
    np.save(folder/'coordinates.f64.npy',world)
    write(folder/'fit.json',dict(status='complete',name=name+'-coarse-control',partition=bind(out/'partition.json'),
        coordinates=bind(folder/'coordinates.f64.npy'),engine='coarse_hyperstar_control',optimization_steps=0,transforms=transforms,
        source=bind(Path(__file__)),registration=bind(rp),completed_utc=now()))
    print('HYPERGRAPH STAR',parts,qc.mean(),refs[qo].mean(),detail,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
