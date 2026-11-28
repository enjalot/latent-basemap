"""One pinned native-layout recipe for a global support and sixteen charts."""
from .common import *
from . import hierarchy_atlas as atlas
import numpy as np
import sys
import time


def fit_layout(x, nn, distance, out, epochs=200):
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import umap
    import umap.umap_ as module
    import numba
    from experiments.benchmark_20261019.methods import adapt_graph,umap_source_identity
    assert umap.__version__=='0.6.0'
    numba.set_num_threads(2)
    ki,kd,adapter=adapt_graph(x,nn,distance,distance_kind='cosine',unit_norm_verified=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    captures=[];original=module.optimize_layout_euclidean
    def capture(*args,**kwargs):
        initial=args[0] if args else kwargs['head_embedding']
        p=out/('initial-'+str(len(captures))+'.npy');np.save(p,initial);captures.append(bind(p))
        return original(*args,**kwargs)
    reducer=umap.UMAP(n_components=2,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,
        negative_sample_rate=5,negative_selection_range=len(x),random_state=42,transform_seed=42,
        n_epochs=epochs,init='random',n_jobs=2,force_approximation_algorithm=True,
        low_memory=True,precomputed_knn=(ki,kd,None),verbose=False)
    t=time.monotonic();module.optimize_layout_euclidean=capture
    try:z=np.asarray(reducer.fit_transform(x),np.float32)
    finally:module.optimize_layout_euclidean=original
    assert np.array_equal(reducer._knn_indices,ki) and np.array_equal(reducer._knn_dists,kd)
    assert len(captures)==1 and z.shape==(len(x),2) and np.isfinite(z).all()
    p=out/'coordinates.npy';np.save(p,z)
    result=dict(status='complete',coordinates=bind(p),initialization=captures,
        graph_adapter=adapter,graph_nonzero_edges=int(reducer.graph_.nnz),
        fuzzy_weight_sum=float(reducer.graph_.sum()),epochs=epochs,
        negative_selection_range=len(x),source_identity=umap_source_identity(),
        rows=len(x),fit_seconds=time.monotonic()-t,completed_utc=now())
    immutable(out/'fit.json',result)
    return z,result


def qualify():
    atlas.registry();rng=np.random.default_rng(291030)
    x=rng.normal(size=(96,17)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    d=np.clip(1-x@x.T,0,2);np.fill_diagonal(d,np.inf)
    nn=np.argsort(d,axis=1,kind='stable')[:,:15].astype(np.int32)
    dist=np.take_along_axis(d,nn,axis=1)
    out=ROOT/'hierarchy/qualification'
    a,ra=fit_layout(x,nn,dist,out/'first',epochs=20)
    b,rb=fit_layout(x,nn,dist,out/'replay',epochs=20)
    assert np.array_equal(a,b)
    assert ra['initialization'][0]['sha256']==rb['initialization'][0]['sha256']
    immutable(ROOT/'reports/hierarchy-atlas-fit-qualification-v1.json',dict(status='complete',
        registration=bind(atlas.REG),completed_utc=now(),exact_replay=True,
        initial_states_equal=True,supplied_neighbors_used_exactly=True,
        note='Deterministic execution fixture, not a scientific seed replicate.'))


def run(ds,mode):
    from threadpoolctl import threadpool_limits
    assert mode in ['global','local'];start=time.monotonic();r=atlas.registry()
    out=atlas.directory(ds);gr=read(out/'graphs.json');assert gr['status']=='complete'
    g=np.load(checked(gr['graphs']));s,role,x=atlas.support(ds)
    prepared=read(out/'prepare.json');assert atlas.sha_bytes(x)==prepared['support_sha256']
    router=np.load(checked(prepared['router']));owner=router['training_owner']
    z=np.empty((len(x),2),np.float32);cells=[]
    for label in ([-1] if mode=='global' else range(16)):
        rows=np.arange(len(x)) if label==-1 else np.flatnonzero(owner==label)
        nn=g[mode+'_indices'][rows]
        if label!=-1:
            assert np.all(owner[nn]==label)
            inv=np.full(len(x),-1,np.int32);inv[rows]=np.arange(len(rows));nn=inv[nn]
            assert (nn>=0).all()
        folder=out/'fits'/mode/str(label)
        with threadpool_limits(limits=2):
            coords,receipt=fit_layout(x[rows],nn,g[mode+'_distances'][rows],folder)
        z[rows]=coords;cells.append(dict(label=int(label),receipt=bind(folder/'fit.json')))
        write(out/(mode+'-fit-live.json'),dict(status='running',completed_charts=len(cells),updated_utc=now()))
    p=out/(mode+'-coordinates.npy');np.save(p,z)
    immutable(out/(mode+'-fit.json'),dict(status='complete',experiment_id=r['experiment_id'],
        registration=bind(atlas.REG),dataset=ds,mode=mode,coordinates=bind(p),cells=cells,
        graph=bind(out/'graphs.json'),preparation=bind(out/'prepare.json'),
        training_support_rows=len(x),source_pca_verified_rows=s.verified_rows,
        fit_scope='Only the reserved65536 training rows. No dev/calibration/reference coordinates participate in layout fitting.',
        work_scope='Same200-epoch native recipe; actual fuzzy edge counts/weights and per-chart fit times retained. Total edge work differs with the graph; no equal-total-work capacity claim.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
