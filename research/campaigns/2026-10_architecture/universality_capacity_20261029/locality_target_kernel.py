"""H33 bounded64 source selection and degree-specific native fuzzy graphs."""
from .common import *
from . import local_support as teacher
import numpy as np
import sys,time

def nearest64(q,r,qi,ri,k=64):
    """Same exhaustive FP32 distances/order as H1; avoid sorting every distance."""
    import torch
    from experiments.benchmark_20261019.truth_gpu import _cuda_distance
    from basemap.run_controller import require_active_lease
    require_active_lease();assert k==64
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,r=np.asarray(q,np.float32),np.asarray(r,np.float32)
    qi,ri=np.asarray(qi,np.int64),np.asarray(ri,np.int64)
    assert len(np.unique(ri))==len(ri) and len(r)>k
    order=np.argsort(ri,kind='stable')
    ref=torch.as_tensor(np.ascontiguousarray(r[order]),device='cuda')
    ids=torch.as_tensor(np.ascontiguousarray(ri[order]),device='cuda')
    norm=torch.linalg.vector_norm(ref,dim=1).clamp_min(1e-30)
    padded=torch.zeros((256,q.shape[1]),device='cuda',dtype=torch.float32)
    output=np.empty((len(q),k),np.int32);distances=np.empty((len(q),k),np.float32)
    for begin in range(0,len(q),256):
        n=min(256,len(q)-begin)
        padded.zero_();padded[:n]=torch.as_tensor(q[begin:begin+n],device='cuda')
        qnorm=torch.linalg.vector_norm(padded,dim=1).clamp_min(1e-30)
        d=_cuda_distance(torch,padded,ref,'cosine',qnorm,norm)[:n]
        d.masked_fill_(torch.as_tensor(qi[begin:begin+n],device='cuda')[:,None]==ids[None,:],torch.inf)
        values,selected=torch.topk(d,k,dim=1,largest=False,sorted=True)
        cutoff=values[:,-1];assert bool(torch.isfinite(cutoff).all())
        ties=(d==cutoff[:,None]).sum(1);needed=(values==cutoff[:,None]).sum(1)
        ambiguous=torch.nonzero(ties>needed).flatten().cpu().tolist()
        for row in ambiguous:
            # Reference columns already follow stable IDs. Nonzero returns
            # every cutoff tie in that order, including ties omitted by topk.
            strict=selected[row][values[row]<cutoff[row]]
            boundary=torch.nonzero(d[row]==cutoff[row]).flatten()
            selected[row]=torch.cat((strict,boundary[:k-len(strict)]))
        # Restore lexicographic (distance, stable ID) ordering, including
        # interior distance ties, over only the selected64 entries.
        selected=torch.sort(selected,dim=1).values
        local=torch.argsort(torch.gather(d,1,selected),dim=1,stable=True)
        selected=torch.gather(selected,1,local);ds=torch.gather(d,1,selected)
        assert bool(torch.isfinite(ds).all())
        output[begin:begin+n]=order[selected.cpu().numpy()]
        distances[begin:begin+n]=ds.cpu().numpy()
    return output,distances


def native_modules():
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import umap
    import umap.umap_ as module
    import numba
    assert umap.__version__=='0.6.0';numba.set_num_threads(2)
    return umap,module


def sparse_identity(graph):
    from experiments.benchmark_20261019.truth import array_sha256
    g=graph.tocsr(copy=True);g.sort_indices()
    return dict(shape=list(g.shape),indptr=array_sha256(g.indptr),indices=array_sha256(g.indices),data=array_sha256(g.data),
        nonzero_edges=int(g.nnz),weight_sum=float(g.sum()))


def adapted(nn,dd):
    nn,dd=np.asarray(nn,np.int32),np.asarray(dd,np.float32);n,k=nn.shape
    assert dd.shape==nn.shape and k in (15,64) and np.isfinite(dd).all() and (dd>=0).all()
    assert not np.any(nn==np.arange(n)[:,None]) and (nn>=0).all() and (nn<n).all()
    assert not np.any(np.diff(np.sort(nn,axis=1),axis=1)==0)
    assert np.all(np.diff(dd,axis=1)>=-2e-6)
    return np.c_[np.arange(n,dtype=np.int32),nn],np.c_[np.zeros(n,np.float32),dd]


def fuzzy_graph(nn,dd,degree):
    """Standard UMAP smooth-kNN per degree group; complete fuzzy union."""
    from scipy import sparse
    _,module=native_modules();ki,kd=adapted(nn,dd);degree=np.asarray(degree,np.int32)
    assert degree.shape==(len(nn),) and (degree>=15).all() and (degree<=nn.shape[1]).all()
    sigma=np.empty(len(nn),np.float32);rho=np.empty(len(nn),np.float32)
    for count in np.unique(degree):
        rows=np.flatnonzero(degree==count)
        sigma[rows],rho[rows]=module.smooth_knn_dist(np.ascontiguousarray(kd[rows,:count+1]),float(count+1),local_connectivity=1.)
    keep=np.arange(ki.shape[1])[None,:]<=degree[:,None]
    masked=np.where(keep,ki,-1).astype(np.int32);dist=np.where(keep,kd,0).astype(np.float32)
    row,col,val,_=module.compute_membership_strengths(masked,dist,sigma,rho,False)
    graph=sparse.coo_matrix((val,(row,col)),shape=(len(nn),len(nn)));graph.eliminate_zeros()
    trans=graph.transpose();product=graph.multiply(trans);graph+=trans-product;graph.eliminate_zeros()
    assert np.isfinite(graph.data).all() and (graph.data>=0).all() and (graph.data<=1+1e-7).all()
    return graph,sigma,rho


def fit_layout(x,nn,dd,degree,custom,epochs=200):
    """Save no redundant per-leaf arrays; caller retains whole fitted atlas."""
    umap,module=native_modules();ki,kd=adapted(nn,dd);captures=[];before=[];original=module.optimize_layout_euclidean
    graph,sigma,rho=fuzzy_graph(nn,dd,degree)
    target_identity=sparse_identity(graph)
    class FixedGraphUMAP(umap.UMAP):
        def _fit_embed_data(self,X,n_epochs,init,random_state,**kwargs):
            if custom:
                self.graph_=graph.copy();self._sigmas=sigma.copy();self._rhos=rho.copy()
            else:
                assert sparse_identity(self.graph_)==target_identity
            before.append(sparse_identity(self.graph_))
            return super()._fit_embed_data(X,n_epochs,init,random_state,**kwargs)
    def capture(*args,**kwargs):
        initial=args[0] if args else kwargs['head_embedding'];captures.append(np.array(initial,copy=True))
        return original(*args,**kwargs)
    reducer=FixedGraphUMAP(n_components=3,n_neighbors=nn.shape[1]+1,metric='cosine',min_dist=.1,spread=1.,
        negative_sample_rate=5,negative_selection_range=len(x),random_state=42,transform_seed=42,n_epochs=epochs,
        init='random',n_jobs=2,force_approximation_algorithm=True,low_memory=True,precomputed_knn=(ki,kd,None),verbose=False)
    started=time.monotonic();module.optimize_layout_euclidean=capture
    try:z=np.asarray(reducer.fit_transform(x),np.float32)
    finally:module.optimize_layout_euclidean=original
    assert np.array_equal(reducer._knn_indices,ki) and np.array_equal(reducer._knn_dists,kd)
    assert len(captures)==1 and len(before)==1 and z.shape==(len(x),3) and np.isfinite(z).all()
    from scipy.sparse.csgraph import connected_components
    components,labels=connected_components(graph,directed=False);sizes=np.bincount(labels)
    return z,captures[0],dict(target_graph=target_identity,optimizer_input_graph=before[0],postfit_graph=sparse_identity(reducer.graph_),
        components=int(components),largest_component_fraction=float(sizes.max()/len(x)),
        directed_degrees=np.bincount(np.asarray(degree,np.int64),minlength=65).tolist(),
        fuzzy_degree_quantiles=np.quantile(np.asarray(graph.getnnz(axis=1)),[0,.1,.5,.9,.99,1]).tolist(),
        sigma_quantiles=np.quantile(sigma,[0,.1,.5,.9,.99,1]).tolist(),rho_quantiles=np.quantile(rho,[0,.1,.5,.9,.99,1]).tolist(),
        weight_quantiles=np.quantile(graph.data,[0,.1,.5,.9,.99,1]).tolist(),
        epochs=epochs,negative_selection_range=len(x),fit_seconds=time.monotonic()-started)
