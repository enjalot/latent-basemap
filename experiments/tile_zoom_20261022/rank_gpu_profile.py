"""Bounded performance and bitwise-array qualification; no quality selection."""
import sys
import time
import numpy as np
from .common import *
from .rank_gpu_vector import RankCache
from .project import parent_path,coordinates
from .score import load_ids,panel_coordinates,select_truth
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import build_truth
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel

KEYS=('rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared')

def setup():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.85)

def compare(a,b):
    for key in KEYS:np.testing.assert_array_equal(a[key],b[key],err_msg=key)

def real(ds,dimension,count):
    pp=parent_path(ds,2000000,dimension);fit=read(pp);panel='projection-8000000'
    qp=ROOT/'scores'/pp.parent.name/'z0'/panel/'summary.json';saved=read(qp)
    selected=np.linspace(0,4095,count,dtype=np.int64)
    metadata,arrays=_load_truth_panel(ROOT/'truth'/ds/panel)
    qi=load_ids(ds,'dev_queries')[selected];q=coordinates(fit,'dev_queries')[selected]
    refs,ri=panel_coordinates(fit,ds,panel,0);truth=select_truth(metadata,arrays,selected,qi)
    t=time.monotonic();cache=RankCache(refs,ri);ranks=cache.ranks(q,qi,truth);seconds=time.monotonic()-t
    take=np.concatenate([np.arange(arrays['offsets'][i],arrays['offsets'][i+1]) for i in selected])
    expected={k:np.load(saved['arrays'][k]['path'])[take if k.startswith('rank_') else selected] for k in KEYS}
    compare(ranks,expected)
    return dict(dataset=ds,dimension=dimension,queries=count,references=len(ri),seconds_including_cache=seconds,
        expected_saved_score=bind(qp),all_rank_tie_top15_arrays_bitwise_equal=True,query_rows=selected.tolist(),
        backend_receipt=ranks['cuda_receipt'])

def canary():
    setup();rng=np.random.default_rng(20261022);cases=[]
    for dim in (2,3):
        ri=rng.permutation(np.arange(111,dtype=np.int64));qi=np.array([0,4,8,112,114,116,118,120,122])
        rm=rng.integers(-2,3,(111,dim)).astype(np.float32);qm=rng.integers(-2,3,(9,dim)).astype(np.float32)
        # Deliberate source-cutoff ties, map collisions, self identity,
        # noncontiguous reference IDs and fewer than 15 eligible references.
        truth=build_truth(np.zeros((9,4),np.float32),np.zeros((111,4),np.float32),qi,ri,'squared_l2')
        cache=RankCache(rm,ri,chunk_rows=31,query_batch=4)
        for label,mask in [('all',None),('half',ri%2==0),('few',ri<5),('empty',ri<0)]:
            rank=cache.ranks(qm,qi,truth,mask)
            cpu=metrics.score_exact(qm,rm,qi,ri,truth,eligible_ref_mask=mask)
            compare(rank,cpu)
            result=metrics.score_exact(qm,rm,qi,ri,truth,eligible_ref_mask=mask,rank_result=rank)
            for k in ('recall','coverage','eligible_reference_count','actual_budget'):
                np.testing.assert_array_equal(cpu[k],result[k])
            cases.append(dict(dimension=dim,eligibility=label,bitwise_equal=True))
        del cache
    result=real('openalex-denseon',2,64)
    write(ROOT/'reports/vector-rank-canary-v1.json',dict(status='passed',synthetic_cases=cases,real=result,
        source=bind(Path(__file__).with_name('rank_gpu_vector.py')),completed_utc=now()))
    print(result,flush=True)

def full(ds,dimension):
    setup();dimension=int(dimension);result=real(ds,dimension,4096)
    write(ROOT/'reports'/f'vector-rank-full-{ds}-N{dimension}-v1.json',dict(status='passed',result=result,
        source=bind(Path(__file__).with_name('rank_gpu_vector.py')),completed_utc=now()))
    print(result,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='canary':canary()
    elif sys.argv[1]=='full':full(*sys.argv[2:])
