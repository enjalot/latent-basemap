"""Training-only graph-atlas layouts; preserve new frozen coarse owners."""
from .common import *
import multiprocessing as mp
import time
import sys
import numpy as np

VENDOR=LEGACY/'research/fidelity-20261017/window-umap-source-v1'


def task(args):
    graph_file,parent_file,engine,seed=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        t=time.monotonic();g=np.load(graph_file);rows=g['rows'];idx=g['indices'];dist=g['distances'];n=len(rows)
        y=np.asarray(np.load(parent_file,mmap_mode='r')[rows],np.float64);z=y-y.mean(axis=0)
        if engine=='umap60':
            sys.path.insert(0,str(VENDOR));import umap
            assert Path(umap.__file__).resolve().parent==VENDOR/'umap'
            manifest=read(ROOT/'data/scale2m/manifest.json');gather=read(manifest['gather_receipt']['path'])
            x=np.asarray(np.load(gather['output']['path'],mmap_mode='r')[rows],np.float32)
            x/=np.linalg.norm(x,axis=1,keepdims=True)
            kwargs=dict(n_components=y.shape[1],n_neighbors=15,metric='cosine',n_epochs=300,
                init=(z/max(abs(z).max(),1e-8)*10).astype(np.float32),random_state=seed,n_jobs=1,
                min_dist=.1,spread=1.,learning_rate=1.,low_memory=True,set_op_mix_ratio=1.,
                local_connectivity=1.,repulsion_strength=1.,negative_sample_rate=60,unique=False,densmap=False,
                compatibility_layout=False,optimizer='adam',negative_selection_range=200000,
                negative_sample_scale=None,exclude_graph_neighbors=False,negative_sample_scale_adaptation_samples=128,verbose=False)
            model=umap.UMAP(**kwargs,precomputed_knn=(idx[:,:15].copy(),dist[:,:15].copy(),None))
            result=np.asarray(model.fit_transform(x),np.float32)
        else:
            assert engine in ('tsne15','tsne15_heavy')
            from scipy.sparse import csr_matrix
            from openTSNE import TSNEEmbedding,affinity
            neighbor=idx[:,1:16];ii=np.repeat(np.arange(n),neighbor.shape[1])
            a=csr_matrix((np.ones(len(ii)),(ii,neighbor.ravel())),shape=(n,n));a=a+a.T
            aff=affinity.PrecomputedAffinities(a,normalize=True)
            initial=z/max(z[:,0].std(),1e-8)*1e-4
            model=TSNEEmbedding(initial,aff,n_jobs=1,random_state=seed,
                dof=.7 if engine=='tsne15_heavy' else 1.,negative_gradient_method='fft' if y.shape[1]==2 else 'bh')
            model=model.optimize(250,exaggeration=12,momentum=.5)
            result=np.asarray(model.optimize(750,momentum=.8),np.float32)
        assert result.shape==y.shape and np.isfinite(result).all()
        return rows,result,time.monotonic()-t


def run(partition,engine,seed='42'):
    seed=int(seed);start=time.monotonic()
    reg=read(ROOT/'registrations/actual2m-strong-layouts-v1.json');assert engine in reg['engines']
    pf=ROOT/'partitions'/partition/'partition.json';p=read(pf)
    graph=ROOT/'data/local-graphs'/partition/'complete.json';g=read(graph);assert g['status']=='complete'
    parent_file=read(ROOT/'data/scale2m/manifest.json')['parents'][str(p['dimension'])]['roles']['train_2m']['path']
    name=f'{partition}-{engine}-s{seed}';out=ROOT/'fits'/name;assert not out.exists();out.mkdir()
    jobs=[(f['path'],parent_file,engine,seed+i) for i,f in enumerate(g['files'])]
    shape=np.load(parent_file,mmap_mode='r').shape;local=np.zeros(shape,np.float32);touched=np.zeros(shape[0],bool);cost=[]
    with mp.get_context('spawn').Pool(4) as pool:
        for i,(rows,z,seconds) in enumerate(pool.imap_unordered(task,jobs,chunksize=1)):
            assert not touched[rows].any();local[rows]=z;touched[rows]=True;cost.append(seconds)
            if i%8==0:print(engine,partition,'complete',i+1,'of',len(jobs),flush=True)
    assert touched.all()
    from .train import pack
    owner=np.load(p['owner']['path']);world,transforms=pack(local,p,owner)
    world=world.astype(np.float32)
    from .scale_geometry import Rectangles
    coarse_path=pf.parent/'coarse-parent.json'
    coarse=read(coarse_path);coarse_base=np.load(coarse['roles']['train_2m']['coordinates']['path'],mmap_mode='r')
    audit=Rectangles(p).audit(coarse_base,world)
    assert audit['ownership_violations']==audit['outside_original_bounds']==0 and audit['finite']
    np.save(out/'local.f32.npy',local);np.save(out/'coordinates.f32.npy',world)
    import importlib.metadata as metadata
    write(out/'fit.json',dict(status='complete',name=name,partition=bind(pf),coordinates=bind(out/'coordinates.f32.npy'),
        coarse_parent=bind(coarse_path),local=bind(out/'local.f32.npy'),engine=engine,seed=seed,local_graph=bind(graph),
        epochs=300 if engine=='umap60' else None,tsne_updates=1000 if engine!='umap60' else None,
        worker_seconds=float(sum(cost)),worker_seconds_quantiles=np.quantile(cost,[0,.5,1]).tolist(),
        containment=audit,training_rows=2000000,dimension=p['dimension'],selection_roles=['train_2m'],
        transforms=transforms,parameters=int(np.prod(shape)),elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)),registration=bind(ROOT/'registrations/actual2m-strong-layouts-v1.json'),
        environment={k:metadata.version(k) for k in ['numpy','scipy','openTSNE','numba']},completed_utc=now()))
    print('CPU FIT COMPLETE',name,time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
