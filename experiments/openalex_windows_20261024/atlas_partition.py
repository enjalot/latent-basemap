"""Graph-first ownership and fixed rectangular floorplans, inspired by circuit placement."""
from .common import *
import numpy as np
import sys
import time

VENDOR=ROOT/'vendor/pymetis'


def graph(knn):
    from scipy.sparse import csr_matrix
    n=len(knn);k=knn.shape[1]
    a=csr_matrix((np.ones(n*k,np.int32),(np.repeat(np.arange(n),k),knn.ravel())),shape=(n,n))
    a=a+a.T;a.setdiag(0);a.eliminate_zeros();a.sort_indices()
    return a


def metis(a,parts,seed=42):
    sys.path.insert(0,str(VENDOR));import pymetis
    assert Path(pymetis.__file__).resolve().is_relative_to(VENDOR)
    dtype=pymetis.zero_copy_dtype()
    adjacency=pymetis.CSRAdjacency(a.indptr.astype(dtype),a.indices.astype(dtype))
    options=pymetis.Options(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1)
    result=pymetis.part_graph(parts,adjacency=adjacency,eweights=a.data.astype(dtype),recursive=False,options=options)
    owner=np.asarray(result.vertex_part,np.int32)
    cut=int(np.sum(a.data*(owner[np.repeat(np.arange(len(owner)),np.diff(a.indptr))]!=owner[a.indices]))//2)
    assert cut==result.edge_cuts and len(np.unique(owner))==parts
    return owner,cut


def floorplan(y,owner):
    count=np.bincount(owner);k=len(count);center=np.stack([y[owner==i].mean(axis=0,dtype=np.float64) for i in range(k)])
    pad=np.maximum(np.ptp(y,axis=0)*.01,1e-3);rootlo=y.min(axis=0)-pad;roothi=y.max(axis=0)+pad
    lower=np.empty((k,y.shape[1]));upper=np.empty_like(lower);nodes=[]
    def descend(groups,lo,hi,parent=-1,depth=0):
        ix=len(nodes);node=dict(lo=lo.tolist(),hi=hi.tolist(),parent=parent,depth=depth,
            population=int(count[groups].sum()),leaf_owner=None);nodes.append(node)
        if len(groups)==1:
            label=int(groups[0]);lower[label]=lo;upper[label]=hi;node['leaf_owner']=label
        else:
            axis=int(np.argmax(hi-lo));groups=groups[np.lexsort((groups,center[groups,axis]))]
            cumulative=np.cumsum(count[groups]);split=int(np.argmin(abs(cumulative[:-1]-cumulative[-1]/2)))+1
            fraction=cumulative[split-1]/cumulative[-1];threshold=float(lo[axis]+fraction*(hi[axis]-lo[axis]))
            lh=hi.copy();rl=lo.copy();lh[axis]=threshold;rl[axis]=threshold
            a=descend(groups[:split],lo.copy(),lh,ix,depth+1);b=descend(groups[split:],rl,hi.copy(),ix,depth+1)
            node.update(axis=axis,threshold=threshold,children=[a,b])
        return ix
    descend(np.arange(k),rootlo,roothi)
    return lower,upper,dict(nodes=nodes,cell_type='disjoint half-open rectangles allocated before local fitting',
        ownership='source graph membership frozen first; rectangle tree routes exported coordinates, not original neural coordinates',
        floorplan='recursive longest-axis split of parent-map community centroids; rectangle area proportional to group population',
        community_centroids=center.tolist(),new_coarse_atlas=True)


def qualify():
    # Four disconnected equal cliques: a zero-cut balanced solution is unambiguous
    # up to label permutation; also independently check the weighted cut receipt.
    knn=np.stack([np.array([j for j in range((i//16)*16,(i//16+1)*16) if j!=i]) for i in range(64)])
    a=graph(knn);owner,cut=metis(a,4)
    assert cut==0 and all(len(np.unique(owner[i:i+16]))==1 for i in range(0,64,16))
    rng=np.random.default_rng(7);y=rng.normal(size=(64,2));lo,hi,geometry=floorplan(y,owner)
    from .train import pack
    temp=ROOT/'data/atlas-fixture';temp.mkdir(exist_ok=True)
    np.save(temp/'lo.npy',lo);np.save(temp/'hi.npy',hi)
    p=dict(lower=bind(temp/'lo.npy'),upper=bind(temp/'hi.npy'),geometry=geometry)
    world,transforms=pack(y,p,owner)
    assert np.all((world>=lo[owner])&(world<hi[owner]))
    # Every rectangular leaf occupies exactly its population share of the root.
    area=np.prod(hi-lo,axis=1);np.testing.assert_allclose(area/area.sum(),np.bincount(owner)/len(owner),rtol=1e-13,atol=1e-13)
    vendor={str(p.relative_to(VENDOR)):sha(p) for p in VENDOR.rglob('*') if p.is_file() and p.suffix in ('.py','.so')}
    write(ROOT/'reports/atlas-qualification-v1.json',dict(status='passed',disconnected_clique_partition_exact=True,
        independent_weighted_cut_replay=True,area_proportional_floorplan=True,contained_local_export=True,
        vendor=vendor,source=bind(Path(__file__)),completed_utc=now()))
    print('ATLAS QUALIFIED',flush=True)


def run(parts='64',seed='42'):
    start=time.monotonic();parts=int(parts);seed=int(seed)
    regp=ROOT/'registrations/round4-v1.json';reg=read(regp);assert parts in reg['parts']
    qual=read(ROOT/'reports/atlas-qualification-v1.json');assert qual['status']=='passed'
    for rel,expected in qual['vendor'].items():assert sha(VENDOR/rel)==expected
    data=ROOT/'data/legacy255k';key='oa-2000000-N2-common-v3'
    y=np.asarray(np.load(data/f'{key}.npy'),np.float64);knn=np.asarray(np.load(data/'knn50.i32.npy',mmap_mode='r')[:,:15])
    a=graph(knn);owner,cut=metis(a,parts,seed);lo,hi,geometry=floorplan(y,owner)
    count=np.bincount(owner);coverage=(owner[knn]==owner[:,None]).mean(axis=1)
    refs=np.bincount(owner[:250000],minlength=parts);qo=owner[250000:]
    off=np.load(LEGACY/'validation/source-truth/offsets.u64.npy');ix=np.load(LEGACY/'validation/source-truth/reference_indices.u32.npy')
    mass=np.load(LEGACY/'validation/source-truth/mass.f64.npy');sourceq=np.repeat(np.arange(5000),np.diff(off).astype(int))
    qc=np.bincount(sourceq,weights=mass*(owner[ix]==qo[sourceq]),minlength=5000)/15
    name=f'{key}-metis{parts}-s{seed}';out=ROOT/'partitions'/name;out.mkdir()
    for fn,arr in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi),('source15_coverage.f64.npy',coverage),('query_coverage.f64.npy',qc)]:np.save(out/fn,arr)
    p=dict(status='complete',name=name,parent=bind(data/f'{key}.json'),method='metis',requested_leaves=parts,realized_leaves=parts,
        dimension=2,selection_roles='full transductive source graph; no retrieval outcomes',graph=bind(data/'graph.json'),
        owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),
        occupancy_quantiles=np.quantile(count,[0,.05,.5,.95,1]).tolist(),
        all_source15_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qc.mean()),quantiles=np.quantile(qc,[0,.05,.5,.95,1]).tolist()),
        query_loaded_reference_count=dict(mean=float(refs[qo].mean()),quantiles=np.quantile(refs[qo],[0,.05,.5,.95,1]).tolist()),
        geometry=geometry,cut_weight=cut,undirected_weight=int(a.data.sum()//2),options=dict(seed=seed,ncuts=3,niter=20,ufactor=150,minconn=1),
        frozen_owner_contract='This is a new coarse atlas; ownership is assigned before local layout. It is not a refinement that preserves the former neural-map rectangles.',
        deployment_requirement='Independent unseen owner routing must be qualified using training-support anchors; transductive graph membership is not an unseen router.',
        qualification=bind(ROOT/'reports/atlas-qualification-v1.json'),source=bind(Path(__file__)),registration=bind(regp),
        elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(out/'partition.json',p)
    # Match ownership and floorplan while retaining the neural within-owner ranks.
    from .train import pack
    world,transforms=pack(y,p,owner);control=name+'-coarse-control';folder=ROOT/'fits'/control;folder.mkdir()
    np.save(folder/'coordinates.f64.npy',world)
    write(folder/'fit.json',dict(status='complete',name=control,partition=bind(out/'partition.json'),coordinates=bind(folder/'coordinates.f64.npy'),
        engine='coarse_atlas_control',optimization_steps=0,transforms=transforms,source=bind(Path(__file__)),completed_utc=now()))
    print('GRAPH ATLAS',name,'coverage',qc.mean(),'load',refs[qo].mean(),'cut',cut,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
