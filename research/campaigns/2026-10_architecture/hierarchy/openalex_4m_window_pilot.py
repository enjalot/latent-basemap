"""Training-only test of coherent4M windows; separate from query quality."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from openalex_window_pilot import score, parameters, similarity, umap, VENDOR

OUT = H / 'openalex-4m-window-pilot-v1'
GRAPHS = H / 'openalex-4m-window-graphs-pilot-v1'
WINDOWS = [0,16,32,48,64,80,96,112]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def one(spec):
    d,w=spec;check();tick=time.monotonic();key=f'{d}d-w{w:03d}';dest=OUT/key;dest.mkdir()
    folder=GRAPHS/key;record=read(folder/'complete.json');assert record['graph_gate_passed']
    for name,digest in record['files'].items():checked(folder/name,digest)
    rows=np.load(folder/'anchor_indices.u32.npy')
    frame=read(C/f'support4m-projection-v1/complete-{d}d.json')
    native=np.load(C/f'support4m-projection-v1/native-{d}d.f32.npy',mmap_mode='r')[rows].astype(np.float64)
    raw=np.load(C/f'support4m-refinement-v2/fits/{d}d/i{50 if d==2 else 200:05d}/anchors.f64.npy',mmap_mode='r')[rows]
    parent=raw/frame['scale']+np.asarray(frame['mean_native_coordinates'])
    data=np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')[rows]
    knn=np.load(folder/'neighbors-with-self.i32.npy')[:,:15].copy();dd=np.load(folder/'cosdist-with-self.f32.npy')[:,:15].copy()
    centered=parent-parent.mean(0);initial=(centered/abs(centered).max()*10).astype(np.float32)
    kwargs=parameters(d,w,initial);kwargs['negative_sample_rate']=60
    begin=time.monotonic()
    with threadpool_limits(limits=4):
        model=umap.UMAP(**kwargs,precomputed_knn=(knn.copy(),dd.copy(),None));local=np.asarray(model.fit_transform(data),np.float32)
    fit_seconds=time.monotonic()-begin
    np.testing.assert_array_equal(model._knn_indices,knn);np.testing.assert_array_equal(model._knn_dists,dd)
    center=np.load(C/f'hierarchical-preflight-v1/centers-{d}d.f64.npy')[w]
    radius=np.linalg.norm(native-center,axis=1);aligned,transform=similarity(local,parent,np.exp(-(radius/np.median(radius))**2))
    taper=np.maximum(0.,1-(radius/radius.max())**2)**2;tapered=parent+taper[:,None]*(aligned-parent)
    query=np.sort(np.random.default_rng(2026101900+d*128+w).choice(len(rows),128,replace=False))
    global_graph=np.load(C/'support4m-graph-v1/graph/neighbors.u32.npy',mmap_mode='r')
    values={name:score(points,rows,query,knn,global_graph) for name,points in [('native',native),('strong_parent',parent),('hard',aligned),('taper',tapered)]}
    for name,array in [('local.f32.npy',local),('aligned.f64.npy',aligned),('tapered.f64.npy',tapered),('taper.f64.npy',taper),
                       ('query_local.u32.npy',query.astype(np.uint32)),('query_anchor_indices.u32.npy',rows[query])]:np.save(dest/name,array)
    for name,array in values.items():np.save(dest/f'{name}-scores.f64.npy',array)
    result={'status':'complete','utc':now(),'dimension':d,'window':w,'rows':len(rows),'epochs':200,'negative_sample_rate':60,
            'fit_seconds':fit_seconds,'seconds':time.monotonic()-tick,'alignment':transform,
            'graph_receipt_sha256':sha(folder/'complete.json'),'means':{name:array.mean(0).tolist() for name,array in values.items()},
            'files':{p.name:sha(p) for p in dest.glob('*.npy')},'candidate_query_quality_computed':False,'final_test_queries_used':False}
    write(dest/'complete.json',result);return result


def run():
    tick=time.monotonic();plan=read(H/'openalex-4m-window-pilot-intent-v1.json');write(OUT/'contract.json',plan)
    for path,digest in plan['input_sha256'].items():check();checked(path,digest)
    assert read(GRAPHS/'summary.json')['all_graphs_qualified']
    for name,digest in read(VENDOR/'manifest.json').items():checked(VENDOR/name,digest)
    records=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,(d,w)) for d in [2,3] for w in WINDOWS]
        for future in as_completed(futures):
            records.append(future.result());write(OUT/'progress.json',{'status':'training_coherent4M_local_windows','utc':now(),'completed':len(records),'total':16,'seconds':time.monotonic()-tick})
    dimensions={}
    for d in [2,3]:
        means={name:np.mean([r['means'][name] for r in records if r['dimension']==d],axis=0) for name in ['native','strong_parent','hard','taper']}
        gates={}
        for name in ['hard','taper']:
            delta=means[name]-means['strong_parent'];gates[name]={'difference':delta.tolist(),'admit_full_followup':bool(delta[1]>=.005 and delta[3]>=-.01)}
        dimensions[str(d)]={'means':{k:v.tolist() for k,v in means.items()},'training_only_gates':gates}
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'dimensions':dimensions,'regions':records,
          'scope':'128training witnesses per window;4M stored global-source top15 membership,within-window map ranks. No unseen-query or full-map quality claim.',
          'metrics':['local_graph_B14','global_source_B15_within_window','global_source_B250_within_window','global_source_B2000_within_window','source15_containment'],
          'candidate_query_quality_computed':False,'final_test_queries_used':False})


if __name__=='__main__':run()
