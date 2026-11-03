"""Matched native 3D recipe; the two dimension constants differ from H1."""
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
    reducer=umap.UMAP(n_components=3,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,
        negative_sample_rate=5,negative_selection_range=len(x),random_state=42,transform_seed=42,
        n_epochs=epochs,init='random',n_jobs=2,force_approximation_algorithm=True,
        low_memory=True,precomputed_knn=(ki,kd,None),verbose=False)
    t=time.monotonic();module.optimize_layout_euclidean=capture
    try:z=np.asarray(reducer.fit_transform(x),np.float32)
    finally:module.optimize_layout_euclidean=original
    assert np.array_equal(reducer._knn_indices,ki) and np.array_equal(reducer._knn_dists,kd)
    assert len(captures)==1 and z.shape==(len(x),3) and np.isfinite(z).all()
    p=out/'coordinates.npy';np.save(p,z)
    result=dict(status='complete',coordinates=bind(p),initialization=captures,
        graph_adapter=adapter,graph_nonzero_edges=int(reducer.graph_.nnz),
        fuzzy_weight_sum=float(reducer.graph_.sum()),epochs=epochs,
        negative_selection_range=len(x),source_identity=umap_source_identity(),
        rows=len(x),fit_seconds=time.monotonic()-t,completed_utc=now())
    immutable(out/'fit.json',result)
    return z,result

