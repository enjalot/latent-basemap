"""Read-only bindings for training-only actual2M and existing large truth panels."""
from .common import *
import numpy as np
import time


def run():
    start=time.monotonic();ds='openalex-denseon';catalog=read(PRIOR/'registrations/source-catalog-v1.json')[ds]
    assert bind(catalog['role_manifest']['path'])==catalog['role_manifest']
    spec=read(catalog['parent_spec']['path']);fuzzy=Path(spec['edges_path']);graph=fuzzy.parent.parent/'graph'
    receipt=read(graph/'graph_receipt.json');gather=read(spec['gather_receipt_path'])
    knn=np.load(graph/'knn_indices.npy',mmap_mode='r');dist=np.load(graph/'knn_cosine_distances.npy',mmap_mode='r')
    assert knn.shape==(2000000,15) and dist.shape==knn.shape
    assert np.all(knn<2000000) and not np.any(knn==np.arange(2000000)[:,None])
    fr=read(fuzzy.parent/'fuzzy_receipt.json')
    assert sha(graph/'knn_indices.npy')==fr['knn_indices_sha256']
    assert sha(graph/'knn_cosine_distances.npy')==fr['knn_cosine_distances_sha256']
    parents={}
    for d in [2,3]:
        p=PRIOR/'fits'/f'{ds}-2000000-N{d}-s42-parent/fit_receipt.json';fit=read(p)
        assert fit['status']=='complete'
        roles={}
        for role in ['train_2m','dev_queries','ref_heldout','proj_8m']:
            rec=fit['inference_roles'][role]['coordinates'];assert bind(rec['path'])==rec
            a=np.load(rec['path'],mmap_mode='r');expected=dict(train_2m=2000000,dev_queries=4096,ref_heldout=1000000,proj_8m=8000000)[role]
            assert a.shape==(expected,d) and np.isfinite(a).all();roles[role]=rec
        parents[str(d)]=dict(receipt=bind(p),roles=roles)
    anchors={}
    for role in ['dev_queries','ref_heldout','proj_8m']:
        p=PRIOR/'anchors-2m'/ds/f'{role}.json';d=read(p)
        assert d['status']=='complete' and bind(d['neighbors']['path'])==d['neighbors']
        anchors[role]=dict(receipt=bind(p),neighbors=d['neighbors'])
    truths={}
    for panel in ['heldout-1000000','projection-8000000','mixed-10000000']:
        folder=(PRIOR/'truth'/ds/panel).resolve();p=folder/'review.json';r=read(p);assert r['status']=='passed'
        assert bind(folder/'truth.json')==r['metadata'];truths[panel]=dict(review=bind(p),truth=bind(folder/'truth.json'))
    out=ROOT/'data/scale2m';out.mkdir()
    write(out/'manifest.json',dict(status='passed',rows=2000000,parents=parents,role_manifest=catalog['role_manifest'],
        source_graph=dict(receipt=bind(graph/'graph_receipt.json'),indices=bind(graph/'knn_indices.npy'),distances=bind(graph/'knn_cosine_distances.npy'),
            scope='accepted approximate source graph for fitting and partition geometry; not new evaluation truth'),
        gather_receipt=bind(spec['gather_receipt_path']),anchors=anchors,truths=truths,
        read_only_existing_assets=True,protected_roles_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('actual2M, exact insertion anchors, and8M/10M truth bindings passed',flush=True)


if __name__=='__main__':run()
