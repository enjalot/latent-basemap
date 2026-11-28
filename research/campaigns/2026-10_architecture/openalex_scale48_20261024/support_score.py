"""Exact global retrieval for independent queries placed against frozen 2M support."""
from .common import *
import numpy as np
import sys
import time
from experiments.benchmark_20261019 import metrics
from experiments.openalex_windows_20261024.gpu_rank_v2 import exact_map_rank
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256
from experiments.tile_zoom_round2_20261022.score import load_ids,select_truth


def placed(name,method,role,count):
    root=ROOT/'placements'/name/method
    # A single smaller panel or contiguous one-million-row shards, never overlapping.
    single=root/f'{role}.00000000-{count}.json'
    if single.exists():parts=[read(single)]
    elif role=='proj_8m' and (root/f'{role}.00000000-8000000.json').exists():parts=[read(root/f'{role}.00000000-8000000.json')]
    else:parts=[read(root/f'{role}.{i:08d}-{min(1000000,count-i)}.json') for i in range(0,count,1000000)]
    arrays=[]
    for r in parts:
        assert r['status']=='complete' and r['bitwise_independent_requests']
        assert bind(r['coordinates']['path'])==r['coordinates'];arrays.append(np.load(r['coordinates']['path'],mmap_mode='r'))
    a=arrays[0] if len(arrays)==1 else np.concatenate(arrays)
    assert len(a)>=count
    return a[:count],[r['coordinates'] for r in parts]


def run(name,method,panel):
    start=time.monotonic()
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp);m=fit['training_rows'];assert m in (2000000,4000000)
    assert fit['fitted_rows']==m and not fit['query_interactions']
    qi=load_ids('openalex-denseon','dev_queries');selection=np.arange(4096)
    q,qbindings=placed(name,method,'dev_queries',4096)
    if panel.startswith('heldout-'):
        n=int(panel.split('-')[1]);refs,rbindings=placed(name,method,'ref_heldout',n)
        ri=load_ids('openalex-denseon','ref_heldout')[:n]
    elif panel.startswith('projection-'):
        n=int(panel.split('-')[1]);refs,rbindings=placed(name,method,'proj_8m',n);ri=load_ids('openalex-denseon','proj_8m')[:n]
    else:
        assert panel=='mixed-10000000' and m==2000000
        proj,pbindings=placed(name,method,'proj_8m',8000000)
        tc=np.load(fit['coordinates']['path'],mmap_mode='r');assert bind(fit['coordinates']['path'])==fit['coordinates']
        refs=np.concatenate((tc,proj));rbindings=[fit['coordinates'],*pbindings]
        ri=np.r_[load_ids('openalex-denseon','train_2m'),load_ids('openalex-denseon','proj_8m')]
    tp=(PRIOR/'truth/openalex-denseon'/panel).resolve();review=read(tp/'review.json');assert review['status']=='passed'
    metadata,arrays=_load_truth_panel(tp);assert bind(tp/'truth.json')==review['metadata']
    assert len(ri)==metadata['reference_count'] and len(qi)==len(q)==4096
    truth=select_truth(metadata,arrays,selection,qi)
    qualification_path=WINDOW/'reports/gpu-rank-qualification-v2.json'
    qualification=read(qualification_path);assert qualification['status']=='passed'
    assert bind(REPO/'experiments/openalex_windows_20261024/gpu_rank_v2.py')==qualification['core']
    ranks=exact_map_rank(q,refs,qi,ri,truth,k=15)
    identity=dict(dataset='openalex-denseon',model=name,placement=method,training_rows=m,
        reference_panel=panel,query_role='dev_queries',query_ids_sha256=array_sha256(np.asarray(qi,np.int64)),
        reference_ids_set_sha256=array_sha256(np.sort(np.asarray(ri,np.int64))),fit=bind(fp),truth=bind(tp/'truth.json'))
    result=metrics.score_exact(q,refs,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS,
        k=15,rank_result=ranks,comparison_identity=identity)
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order];witnesses=np.linspace(0,4095,6,dtype=int)
    for row in witnesses:
        distance=np.zeros(len(refs),np.float64)
        for col in range(q.shape[1]):
            delta=np.asarray(refs[:,col],np.float64)-np.float64(q[row,col]);distance+=delta*delta
        a,b=truth['offsets'][row:row+2];positions=order[np.searchsorted(sorted_ids,truth['ids'][a:b])]
        for ix,pos in enumerate(positions):
            assert int((distance<distance[pos]).sum())==result['rank_strictly_closer'][a+ix]
            assert int((distance==distance[pos]).sum())==result['rank_tie_count'][a+ix]
        cutoff=np.partition(distance,14)[14];eligible=np.flatnonzero(distance<=cutoff)
        top=eligible[np.lexsort((ri[eligible],distance[eligible]))][:15]
        np.testing.assert_array_equal(ri[top],result['map_top15_reference_ids'][row])
    out=ROOT/'scale-scores'/name/method/panel;assert not out.exists();out.mkdir(parents=True)
    records={}
    for key,value in result.items():
        if isinstance(value,np.ndarray):
            path=out/f'{key}.npy';np.save(path,value);records[key]=bind(path)
    write(out/'summary.json',dict(status='complete',identity=identity,arrays=records,score=metrics._summary(result),
        rank_backend=ranks['backend'],rank_backend_receipt=ranks['cuda_receipt'],rank_qualification=bind(qualification_path),
        global_recall=result['recall'].mean(axis=0).tolist(),query_count=4096,reference_count=len(refs),
        query_coordinates=qbindings,reference_coordinates=rbindings,full_reference_scalar_witnesses=witnesses.tolist(),
        scalar_ranks_and_top15_passed=True,global_eligibility=True,coverage_equals_one=bool((result['coverage']==1).all()),
        mode='Exposed benchmark development; queries and external references excluded from actual support fitting',
        sealed_test_opened=False,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SCALE SCORE',name,method,panel,result['recall'].mean(axis=0).tolist(),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
