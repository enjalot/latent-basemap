"""New support-specific graphs; inherited qualified build/rerank/edge semantics."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import numpy as np
import sys,time

REG=ROOT/'registrations/U0-support-graphs-v4.json'


def register():
    from experiments.benchmark_20261019 import graph,fuzzy_edges
    from basemap import graph_validation
    bindings=[__file__,Path(__file__).with_name('canonical_input.py'),sources.__file__,graph.__file__,fuzzy_edges.__file__,graph_validation.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U0-support-graphs-v4',source=bind(__file__),campaign=bind(ROOT/'campaign.json'),created_utc=now(),
        memory_repair='The prior 4M attempts exceeded their 32 GiB per-job RAM reservations before graph completion. Reserve 64 GiB within the unchanged 96 GiB aggregate cap; unchanged support, graph algorithm and quality gates. No scientific outcome exists from those attempts.',
        repair='ThecuVSenvironmentusesNumPy2.0.2andfails16116/20000frozenPCAdigests. CanonicalNumPy2.4readerexecutesinitsoriginalneuralenvironmentandtransfersFP32inputsbyte-for-byteviaanonymoussharedRAMtotheunchangedcuVSbuilder. Allrowsdigest-checked;nochangedPCA,nodiskgather.',
        questions=['Qualify graph fidelity for each new support before capacityfits.','Audit changing locality/degree/radii as n changes; no trainedmodel outcome used.'],
        roles={ds:bind(ROOT/'data'/ds/'roles.json') for ds in ['openalex','monet']},
        cells=[dict(dataset=ds,stream='A',nominal_n=n) for ds in ['openalex','monet'] for n in [4000000]],
        graph=dict(k=15,candidate_degree=64,intermediate_degree=128,max_iterations=20,termination_threshold=.001,
            algorithm='pinnedcuVSNNDescentdefaultinitialization; noindependentgraphseedreplicate',audit_seed=271028,audit_queries=256,mean_recall_gate=.95,p10_recall_gate=.90),
        controls='FullsupportexhaustiveFP32cosinequalification with completeboundaryties on256fixedsourcequeries. Source graph reranked on unitFP32data; self/duplicate IDs excluded. Fuzzy graph uses pinnedUMAP0.6devfuzzy_simplicial_set with15neighbors+self andseed42.',
        identity='All normalizedRAMinputbytes, orderedselector/IDs, completegraphfiles and pinnedbuilder sources bound. No4Mgraphprefix substitution for1Mgraph. No diskembeddinggather.',
        forecast=dict(gpu_stage_hours_bound=2.7,cpu_core_hours_bound=24,ram_gib=64,total_graph_disk_gib=4.8,volume='/data'),
        stop='Source/gatefailure blocks only thatsupport. One separately registered highercandidate-degree repair if needed, no changedqualitythreshold.'))
    for cell in read(REG)['cells']:
        ds,n=cell['dataset'],cell['nominal_n'];base=SECONDARY/'graphs'/f'{ds}-A-{n}-v4'
        j=spec(f'04d-graph-{ds}-{n}-v4',MODULE+'.graphs_v4',['build',ds,n],python='/data/latent-basemap/cuml-env/bin/python',threads=4,memory=64,seconds=2400,gpu=True,disk=.6 if n==1000000 else 1.8,
            outputs=[base/'graph.json'],card='U0',experiment='UC-U0-support-graphs-v4',registration=REG,sources=bindings,category='preparation')
        j['disk_by_volume_gib']={'/data':j['disk_gib']};j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(j,[dict(path=str(ROOT/'reports'/f'reader-{ds}-v1.json'),status='complete')])
        j=spec(f'05d-fuzzy-{ds}-{n}-v4',MODULE+'.graphs_v4',['fuzzy',ds,n],threads=4,memory=24,seconds=1800,disk=.4 if n==1000000 else 1.3,
            outputs=[base/'fuzzy.json'],card='U0',experiment='UC-U0-support-graphs-v4',registration=REG,sources=bindings,category='preparation')
        j['disk_by_volume_gib']={'/data':j['disk_gib']}
        enqueue(j,[dict(path=str(base/'graph.json'),status='complete')])


def build(ds,n):
    n=int(n);r=read(REG);checked(r['source']);t=time.monotonic()
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import cupy as cp
    from cuvs.neighbors import nn_descent
    from experiments.benchmark_20261019.graph import _exact_sample_gpu
    from basemap.graph_validation import data_fingerprint
    cp.get_default_memory_pool().set_limit(size=29*GIB)
    s=sources.Source(ds);assert bind(s.role_path)==r['roles'][ds];role=s.role(f'train_A_{n}')
    from .canonical_input import prepare
    load_start=time.monotonic();x_cpu,shared_region,canonical_receipt=prepare(ds,role.name,len(role));load_seconds=time.monotonic()-load_start;actual=len(x_cpu)
    input_sha=hashlib.sha256(memoryview(x_cpu).cast('B')).hexdigest();fingerprint=data_fingerprint(x_cpu)
    x=cp.asarray(x_cpu);x/=cp.linalg.norm(x,axis=1,keepdims=True)
    p=r['graph'];params=nn_descent.IndexParams(metric='sqeuclidean',graph_degree=p['candidate_degree'],intermediate_graph_degree=p['intermediate_degree'],max_iterations=p['max_iterations'],termination_threshold=p['termination_threshold'])
    q=time.monotonic();index=nn_descent.build(params,x);cp.cuda.Stream.null.synchronize();build_seconds=time.monotonic()-q
    raw=cp.asarray(index.graph);ids=np.empty((actual,15),np.int32);dist=np.empty((actual,15),np.float32);q=time.monotonic()
    for begin in range(0,actual,256):
        end=min(begin+256,actual);cand=raw[begin:end].astype(cp.int64);valid=(cand>=0)&(cand<actual);cand=cp.where(valid,cand,0)
        sim=cp.einsum('bkd,bd->bk',x[cand],x[begin:end]);order=cp.argsort(cand,axis=1);ci=cp.take_along_axis(cand,order,axis=1)
        repeated=cp.zeros(ci.shape,dtype=cp.bool_);repeated[:,1:]=ci[:,1:]==ci[:,:-1];repeated |= ci==cp.arange(begin,end)[:,None]
        si=cp.take_along_axis(sim,order,axis=1);si[repeated|~cp.take_along_axis(valid,order,axis=1)]=-cp.inf
        take=cp.argsort(si,axis=1)[:,-15:][:,::-1];chosen=cp.take_along_axis(si,take,axis=1)
        assert bool(cp.isfinite(chosen).all())
        ids[begin:end]=cp.asnumpy(cp.take_along_axis(ci,take,axis=1));dist[begin:end]=cp.asnumpy(1-cp.clip(chosen,-1,1))
    rerank_seconds=time.monotonic()-q
    probes=np.sort(np.random.default_rng(p['audit_seed']).choice(actual,p['audit_queries'],replace=False)).astype(np.int32)
    audit=_exact_sample_gpu(cp,x,ids,probes,15)
    good=audit['mean_recall_at_15']>=p['mean_recall_gate'] and audit['p10_recall_at_15']>=p['p10_recall_gate']
    assert not np.any(ids==np.arange(actual)[:,None]);assert not np.any(np.diff(np.sort(ids,axis=1),axis=1)==0)
    folder=SECONDARY/'graphs'/f'{ds}-A-{n}-v4';folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'knn_indices.npy',ids);np.save(folder/'knn_cosine_distances.npy',dist);np.save(folder/'audit_query_rows.npy',probes)
    import importlib.metadata
    immutable(folder/'graph.json',dict(status='complete' if good else 'quality_gate_failed',experiment_id=r['experiment_id'],registration=bind(REG),
        dataset=ds,nominal_n=n,actual_n=actual,roles=bind(s.role_path),training_role=s.roles['records'][role.name],
        normalized_input_sha256=input_sha,normalized_input_fingerprint=fingerprint[1],normalized_input_fingerprint_n=len(fingerprint[0]),
        source_bindings=canonical_receipt['source_bindings'],source_pca_verified_rows=canonical_receipt['pca_verified_rows'],canonical_input=canonical_receipt,
        graph_ids=bind(folder/'knn_indices.npy'),graph_distances=bind(folder/'knn_cosine_distances.npy'),audit_rows=bind(folder/'audit_query_rows.npy'),
        qualification=audit,gate_passed=good,mean_radius=float(dist[:,-1].mean()),radius_quantiles=np.quantile(dist[:,-1],[0,.1,.5,.9,.99,1]).tolist(),
        cuvs_version=importlib.metadata.version('cuvs-cu12'),parameters=p,load_seconds=load_seconds,build_seconds=build_seconds,rerank_seconds=rerank_seconds,
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    s.close()
    if not good:raise RuntimeError('Source graph fidelity gate failed; no dependent fit is admitted.')


def fuzzy(ds,n):
    n=int(n);r=read(REG);checked(r['source']);t=time.monotonic();folder=SECONDARY/'graphs'/f'{ds}-A-{n}-v4';g=read(folder/'graph.json');assert g['status']=='complete'
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import umap
    from umap.umap_ import fuzzy_simplicial_set
    from experiments.benchmark_20261019.methods import umap_source_identity
    ids=np.load(checked(g['graph_ids']));dist=np.load(checked(g['graph_distances']));actual=len(ids)
    ki=np.empty((actual,16),np.int64);kd=np.empty((actual,16),np.float32)
    ki[:,0]=np.arange(actual);ki[:,1:]=ids;kd[:,0]=0;kd[:,1:]=dist
    f,_,_=fuzzy_simplicial_set(X=np.empty((actual,1),np.float32),n_neighbors=16,random_state=42,metric='euclidean',knn_indices=ki,knn_dists=kd)
    coo=f.tocoo();assert coo.nnz>0 and np.isfinite(coo.data).all()
    edges=folder/'fuzzy_edges.npz';np.savez(edges,sources=coo.row.astype(np.int32),targets=coo.col.astype(np.int32),weights=coo.data.astype(np.float32),n_nodes=np.int64(actual))
    manifest=dict(schema='graph_manifest.v1',n_nodes=actual,n_edges=int(coo.nnz),data_len=actual,
        data_fingerprint=g['normalized_input_fingerprint'],data_fingerprint_n=g['normalized_input_fingerprint_n'],
        normalized_input_full_sha256=g['normalized_input_sha256'],graph_sha256=sha(edges),graph_bytes=edges.stat().st_size,
        role_binding=g['training_role'],graph_receipt=bind(folder/'graph.json'))
    immutable(folder/'fuzzy_edges.manifest.json',manifest)
    degree=np.bincount(coo.row,minlength=actual)
    from scipy.sparse.csgraph import connected_components
    component_n,_=connected_components(f,directed=False)
    immutable(folder/'fuzzy.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),graph=bind(folder/'graph.json'),
        edges=bind(edges),manifest=bind(folder/'fuzzy_edges.manifest.json'),rows=actual,edge_count=int(coo.nnz),
        degree_quantiles=np.quantile(degree,[0,.1,.5,.9,.99,1]).tolist(),connected_components=int(component_n),weight_quantiles=np.quantile(coo.data,[0,.1,.5,.9,.99,1]).tolist(),
        umap_version=umap.__version__,umap_source_identity=umap_source_identity(),elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
