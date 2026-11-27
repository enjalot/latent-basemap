"""Per-population exhaustive source truth with independent full-role witnesses."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import time
import numpy as np
from .common import *
from .sources import Source
from experiments.benchmark_20261019 import truth_roles
from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
from experiments.benchmark_20261019.truth import save_truth,array_sha256

def population(source,panel):
    if panel.startswith('projection-'):
        count=int(panel.split('-')[1]);assert count in (1000000,2000000,4000000,8000000)
        rows,ids,*_=source.arrays('proj_8m');return rows[:count],ids[:count]
    if panel.startswith('heldout-'):
        count=int(panel.split('-')[1]);assert count in (65536,262144,1000000)
        rows,ids,*_=source.arrays('ref_heldout');return rows[:count],ids[:count]
    if panel=='mixed-10000000':
        t=source.arrays('train_2m');p=source.arrays('proj_8m')
        return np.concatenate((t[0],p[0])),np.concatenate((t[1],p[1]))
    raise ValueError(panel)

def run(dataset,panel):
    from basemap.run_controller import require_active_lease
    require_active_lease()
    t=time.monotonic();source=Source(dataset)
    assert read(ROOT/'reports/source-preflight-v1.json')['status']=='passed'
    qr,qi,*_=source.arrays('dev_queries');q=source.vectors('dev_queries')
    rows,ids=population(source,panel)
    ordered_rows_hash=array_sha256(np.asarray(rows));ordered_ids_hash=array_sha256(np.asarray(ids))
    assert not np.isin(qi,ids).any()
    physical_rows,physical_ids=truth_roles._physical_reference_order(rows,ids)
    print('staging',dataset,panel,len(rows),flush=True)
    staged,staging=truth_roles._stage_reference_vectors(source.store,physical_rows,max_bytes=16*1024**3,chunk_rows=8192)
    assert staged is not None
    print('searching',staging['seconds'],flush=True)
    truth=build_truth_gpu(q,staged,qi,physical_ids,'cosine',k=15,query_batch=128,
        reference_chunk_rows=131072,max_resident_reference_bytes=0,
        audit_query_count=4,global_audit_query_count=4)
    assert truth['cuda_receipt']['global_scalar_witnesses']['passed']
    truth.update(schema='tile-zoom-exact-source-truth-v1',dataset_id=dataset,
        query_role='dev_queries',query_count=4096,reference_panel=panel,reference_count=len(ids),
        role_manifest=source.record['role_manifest'],ordered_reference_selector_sha256=ordered_rows_hash,
        ordered_reference_ids_sha256=ordered_ids_hash,physical_reference_selector_sha256=array_sha256(physical_rows),
        source_store=source.store_binding,staging=staging,source_truth_shared_across_models=True,
        test_roles_opened=False,query_order_sha256=array_sha256(np.asarray(qi,np.int64)),
        runner_source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-t)
    out=ROOT/'truth'/dataset/panel
    assert not out.exists();out.mkdir(parents=True)
    receipt=save_truth(truth,out)
    write(out/'complete.json',dict(status='complete',metadata=bind(out/'truth.json'),
        full_scalar_witnesses_passed=True,query_count=4096,reference_count=len(ids),
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close();print('truth complete',dataset,panel,time.monotonic()-t,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
