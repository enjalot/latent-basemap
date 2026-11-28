"""Independent CPU UMAP anchors on the same new one-million supports."""
from .common import *
from .jobs import spec,enqueue
from . import sources,main_fits
import numpy as np
import sys,time

REG=ROOT/'registrations/U1-native-anchors-v1.json'


def register():
    from experiments.benchmark_20261019 import methods
    inputs=[__file__,sources.__file__,main_fits.__file__,methods.__file__,
            '/data/latent-basemap/parametric-umap06-site/umap/umap_.py',
            '/data/latent-basemap/parametric-umap06-site/umap/layouts.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U1-native-anchors-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],
        question='What fitted layout does the pinned nonparametric method achieve on the identical A/1M graph in each space? Insertion and whole serving costs must be evaluated separately before comparing reusable projector utility.',
        cells=[dict(dataset=ds,stream='A',n=1000000,seed=42) for ds in ['openalex','monet']],
        recipe=dict(method='U2-d',version='0.6.0',epochs=200,negative_sample_rate=5,
                    negative_selection_range=100000,window_basis='10 percent of support, following the completed Scale Explained wider-window reference',
                    init='spectral',dimensions=2,n_neighbors=16,min_dist=.1,spread=1.,metric='cosine'),
        controls='Same qualified graph and whole normalized input SHA as neural A/1M. Capture actual optimizer initialization. One seed per space; not the full U1 crossed block. A future seed replicate must demonstrate actual changed initialization/execution.',
        forecast=dict(cpu_threads=8,per_fit_wall_bound_hours=6,per_fit_host_gib=24,per_fit_disk_gib=.5),
        limits='Coordinates and fuzzy graph alone are not a complete reusable query service. Source support/search and frozen insertion must be bound and charged separately. No promotion or confirmation.'))
    for c in read(REG)['cells']:
        ds=c['dataset'];out=SECONDARY/'native'/f'{ds}-A1000000-s42'
        j=spec(f'09-native-{ds}-A1M-s42',MODULE+'.native_fits',['run',ds],threads=8,memory=24,
            seconds=21600,disk=.5,fit=True,outputs=[out/'fit.json'],card='U1',experiment='UC-U1-native-anchors-v1',
            registration=REG,sources=inputs)
        j['disk_by_volume_gib']={'/data':.5}
        enqueue(j,[dict(path=str(main_fits.graph_dir(ds,1000000)/'fuzzy.json'),status='complete')])


def run(ds):
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    from experiments.benchmark_20261019.methods import adapt_graph,recipe,umap_source_identity
    import umap,umap.umap_ as module
    from scipy import sparse
    p=r['recipe'];assert umap.__version__=='0.6.0'
    source=sources.Source(ds);role=source.role('train_A_1000000');x=role.materialize()
    folder=main_fits.graph_dir(ds,1000000);g=read(folder/'graph.json');assert g['status']=='complete'
    assert hashlib.sha256(memoryview(x).cast('B')).hexdigest()==g['normalized_input_sha256']
    indices=np.load(checked(g['graph_ids']));distances=np.load(checked(g['graph_distances']))
    ki,kd,adapter=adapt_graph(x,indices,distances,distance_kind='cosine',unit_norm_verified=True)
    out=SECONDARY/'native'/f'{ds}-A1000000-s42';out.mkdir(parents=True,exist_ok=True)
    initial=[];original=module.optimize_layout_euclidean
    def capture(*args,**kwargs):
        z=args[0] if args else kwargs['head_embedding'];path=out/f'initial-{len(initial)}.npy';np.save(path,z)
        initial.append(bind(path));return original(*args,**kwargs)
    reducer=umap.UMAP(n_components=2,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,
        negative_sample_rate=5,negative_selection_range=p['negative_selection_range'],
        random_state=42,transform_seed=42,n_epochs=200,init='spectral',n_jobs=8,
        low_memory=True,precomputed_knn=(ki,kd,None),verbose=True)
    fit_start=time.monotonic();module.optimize_layout_euclidean=capture
    try:z=np.asarray(reducer.fit_transform(x),dtype=np.float32)
    finally:module.optimize_layout_euclidean=original
    fit_seconds=time.monotonic()-fit_start
    assert len(initial)==1 and z.shape==(1000000,2) and np.isfinite(z).all()
    np.save(out/'coordinates.npy',z);sparse.save_npz(out/'layout-graph.npz',reducer.graph_.tocsr(),compressed=False)
    immutable(out/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        dataset=ds,training_role=source.roles['records'][role.name],graph=bind(folder/'graph.json'),
        input_sha256=g['normalized_input_sha256'],parameters=p,umap_source_identity=umap_source_identity(),
        graph_adapter=adapter,initialization=initial,coordinates=bind(out/'coordinates.npy'),fuzzy_graph=bind(out/'layout-graph.npz'),
        actual_epochs=int(reducer.n_epochs),fit_seconds=fit_seconds,elapsed_seconds=time.monotonic()-t,
        serving_status='Fitted layout only. Insertion/source-search and total serving state remain separate pending work.',
        completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
