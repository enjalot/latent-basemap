"""Actual nested small supports with fresh qualified source graphs."""
from __future__ import annotations
import sys
import numpy as np
from .common import *
from .sources import catalog,Source,DATASETS
from .jobs import spec
from .queue import enqueue

def prepare():
    for dataset in DATASETS:
        source=Source(dataset)
        full=ROOT/'data'/dataset/'train-prefix262144.f32.npy'
        for n in (65536,262144):
            out=ROOT/'data'/dataset/str(n);out.mkdir(exist_ok=True)
            xp=full if n==262144 else out/'train.f32.npy'
            if n==65536:np.save(xp,np.load(full,mmap_mode='r')[:n],allow_pickle=False)
            rows,ids,*_=source.arrays('train_2m')
            np.save(out/'source_rows.npy',rows[:n],allow_pickle=False)
            np.save(out/'stable_ids.npy',ids[:n],allow_pickle=False)
            binding=dict(rows=n,vectors=bind(xp),ordered_ids_sha256=sha(out/'stable_ids.npy'),
                store_rows_sha256=sha(out/'source_rows.npy'),role_manifest=source.record['role_manifest'],
                subset_rule='exact prefix of allowed original train_2m order',normalized=True)
            immutable(out/'support.json',binding)
            graph_spec=dict(dataset=f'{dataset}-prefix{n}',output_dir=str(out/'graph'),
                inputs=dict(train_vectors=str(xp)),k=15,candidate_degree=64,audit_queries=256,
                gate_mean_recall=.95,gate_p10_recall=.90,source_manifest_id=source.manifest['manifest_id'],
                role_identity={k:binding[k] for k in ('ordered_ids_sha256','store_rows_sha256')})
            gp=ROOT/'specs'/f'{dataset}-{n}-graph.json';immutable(gp,graph_spec)
            j=dict(id=f'{dataset}-{n}-graph-v1',argv=['/data/latent-basemap/cuml-env/bin/python',
                str(REPO/'experiments/benchmark_20261019/graph.py'),str(gp)],gpu=True,is_fit=False,
                seconds=300,threads=4,memory_gib=10,disk_gib=.06,expected_outputs=[str(out/'graph/graph_receipt.json')])
            jp=ROOT/'specs'/f"{j['id']}.job.json";immutable(jp,j)
            enqueue(jp,priority=20 if n==65536 else 80)
            fp=spec(f'{dataset}-{n}-fuzzy-v1','experiments.tile_zoom_20261022.small_support',
                ['fuzzy',dataset,n],seconds=180,threads=4,memory=7,disk=.12,outputs=[out/'fuzzy/fuzzy_edges.npz.manifest.json'])
            enqueue(fp,dependencies=[out/'graph/graph_receipt.json'],priority=20)
            if n==65536:
                pp=spec(f'{dataset}-{n}-N2-s42-parent-v1','experiments.tile_zoom_20261022.small_parent',
                    [dataset,n,2,42],gpu=True,fit=True,seconds=600,memory=12,disk=.15,
                    outputs=[ROOT/'fits'/f'{dataset}-{n}-N2-s42-parent/fit_receipt.json'])
                enqueue(pp,dependencies=[out/'fuzzy/fuzzy_edges.npz.manifest.json'],priority=30)
        source.close()
    write(ROOT/'reports/small-support-prepared-v1.json',dict(status='complete',completed_utc=now()))

def fuzzy(dataset,n):
    n=int(n);out=ROOT/'data'/dataset/str(n)
    base=read(catalog()[dataset]['parent_spec']['path'])
    from experiments.benchmark_20261019.parametric_fit import directory_sha
    assert directory_sha(Path(base['umap_vendor_site']))==base['umap_vendor_site_sha256']
    sys.path.insert(0,base['umap_vendor_site'])
    from experiments.benchmark_20261019.fuzzy_edges import run
    fp=ROOT/'specs'/f'{dataset}-{n}-fuzzy.json'
    immutable(fp,dict(output_dir=str(out/'fuzzy'),graph_dir=str(out/'graph'),seed=42))
    receipt=run(str(fp));assert receipt['status']=='complete',receipt
    from basemap.graph_validation import graph_manifest
    binding=read(out/'support.json');x=np.load(binding['vectors']['path'],mmap_mode='r')
    edges=out/'fuzzy/fuzzy_edges.npz'
    with np.load(edges) as e:
        m=graph_manifest(e['sources'],e['targets'],n,X=x,extra=dict(graph_sha256=sha(edges),
            graph_bytes=edges.stat().st_size,support=bind(out/'support.json'),
            source_vector_file=binding['vectors']))
    write(str(edges)+'.manifest.json',m)

if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='fuzzy':fuzzy(*sys.argv[2:])
    else:prepare()
