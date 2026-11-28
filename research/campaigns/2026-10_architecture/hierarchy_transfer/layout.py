"""Frozen optimizer adapter; explicit settings shared by every dataset."""
import sys
import time
import numpy as np
from common import C, guard

VENDOR = C / 'window-umap-source-v1'
sys.path.insert(0, str(VENDOR))
from umap import layouts
from umap.umap_ import fuzzy_simplicial_set, make_epochs_per_sample, find_ab_params


def graph_from_neighbors(nn, cosine, seed):
    seed=int(seed)%(2**32)
    n = len(nn)
    index = np.column_stack([np.arange(n, dtype=np.int32), nn[:, :14]]).astype(np.int32)
    distance = np.column_stack([np.zeros(n, np.float32), np.maximum(0,1-cosine[:, :14]).astype(np.float32)])
    graph, sigma, rho = fuzzy_simplicial_set(np.zeros((n,1),np.float32),15,np.random.RandomState(seed),
        'cosine',{},index,distance,False,1.,1.,True,False,False)[:3]
    graph=graph.tocsr();graph.sum_duplicates();graph.sort_indices()
    return graph,sigma,rho


def fit(initial, graph, epochs, seed):
    requested_seed=int(seed);seed=requested_seed%(2**32)
    guard();tick=time.monotonic();points=np.array(initial,dtype=np.float32,order='C',copy=True)
    graph=graph.copy().tocsr();graph.sort_indices()
    graph.data[graph.data<graph.data.max()/float(epochs if epochs>10 else 200)]=0
    graph.eliminate_zeros();eps=make_epochs_per_sample(graph.data,epochs)
    rng=np.random.RandomState(seed);state=rng.randint(np.iinfo(np.int32).min+1,np.iinfo(np.int32).max-1,3).astype(np.int64)
    a,b=find_ab_params(1.,.1);n=len(points)
    result=layouts.optimize_layout_euclidean(points,points,None,None,epochs,n,eps,a,b,state,
        gamma=1.,initial_alpha=1.,negative_sample_rate=60.,parallel=False,verbose=False,
        move_other=False,csr_indptr=graph.indptr,csr_indices=graph.indices,csr_data=graph.data,
        optimizer='adam',good_initialization=False,random_state=rng,
        negative_selection_range=n,negative_sample_scale=1.,exclude_graph_neighbors=False,
        negative_sample_scale_adaptation_samples=0,densmap=False)
    assert result is points and np.isfinite(points).all()
    return points,{'seconds':time.monotonic()-tick,'rows':n,'epochs':epochs,'row_epochs':n*epochs,
        'directed_edges_after_pruning':graph.nnz,'requested_seed':requested_seed,'seed':seed,'negative_sample_rate':60,
        'negative_range':n,'negative_scale':1,'adaptation_samples':0,'optimizer':'frozenUMAPAdam'}


def partition(points, children=16):
    blocks=[np.arange(len(points),dtype=np.int32)]
    while len(blocks)<children:
        next_blocks=[]
        for block in blocks:
            axis=int(np.argmax(np.var(points[block],axis=0)))
            order=np.lexsort((block,points[block,axis]));half=len(block)//2
            next_blocks.extend([block[order[:half]],block[order[half:]]])
        blocks=next_blocks
    owner=np.empty(len(points),np.int16)
    windows=[]
    for k,core in enumerate(blocks):
        owner[core]=k;center=points[core].mean(0,dtype=np.float64)
        distances=np.sum((points.astype(np.float64)-center)**2,axis=1)
        distances[core]=np.inf
        halo=np.lexsort((np.arange(len(points)),distances))[:len(core)//2]
        ids=np.concatenate([core,halo]).astype(np.int32)
        assert len(np.unique(ids))==len(ids)
        windows.append({'core':core,'ids':ids,'center':center})
    return owner,windows


def similarity(points, target):
    source=np.asarray(points,np.float64);target=np.asarray(target,np.float64)
    a=source.mean(0);b=target.mean(0);u=source-a;v=target-b
    left,s,right=np.linalg.svd(u.T@v,full_matrices=False);rotation=left@right
    scale=float(s.sum()/np.sum(u*u));offset=b-scale*a@rotation
    return scale*source@rotation+offset,{'scale':scale,'rotation':rotation.tolist(),'offset':offset.tolist()}
