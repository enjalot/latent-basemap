"""Exact global retrieval for joint transductive tile relayout, explicitly separated from insertion."""
from .common import *
import numpy as np
import sys
import time
from experiments.benchmark_20261019 import metrics
from .gpu_rank_v2 import exact_map_rank
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256
from experiments.tile_zoom_round2_20261022.score import load_ids,select_truth


def run(method):
    panel='projection-8000000'
    start=time.monotonic()
    registration=ROOT/'registrations/round62-v1.json'
    reg=read(registration)
    name=reg['name'];assert method in reg['query_methods']
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp)
    assert not fit['all_evaluated_queries_fitted'] and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    binding=fit['coordinates'];assert bind(binding['path'])==binding
    world=np.load(binding['path'],mmap_mode='r');n=fit['reference_count']
    assert len(world)==n
    qp=ROOT/'placements'/name/method/'dev_queries.00000000-4096.json';placement=read(qp)
    assert placement['bitwise_independent_requests'] and placement['fit']==bind(fp)
    qb=placement['coordinates'];assert bind(qb['path'])==qb
    q=np.load(qb['path']);refs=world
    qbindings=[qb];rbindings=[binding]
    qi=load_ids('openalex-denseon','dev_queries');ri=load_ids('openalex-denseon',fit['reference_role'])
    selection=np.arange(4096)
    tp=(PRIOR/'truth/openalex-denseon'/panel).resolve();review=read(tp/'review.json');assert review['status']=='passed'
    metadata,arrays=_load_truth_panel(tp);assert bind(tp/'truth.json')==review['metadata']
    assert len(ri)==metadata['reference_count'] and len(qi)==len(q)==4096
    truth=select_truth(metadata,arrays,selection,qi)
    qualification_path=ROOT/'reports/gpu-rank-qualification-v2.json'
    qualification=read(qualification_path);assert qualification['status']=='passed'
    assert bind(Path(__file__).with_name('gpu_rank_v2.py'))==qualification['core']
    ranks=exact_map_rank(q,refs,qi,ri,truth,k=15)
    identity=dict(dataset='openalex-denseon',model=name,placement=method,training_rows=fit['fitted_rows'],all_evaluated_queries_fitted=False,condition='reference_fitted_query_independent',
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
        mode='All 8M references fitted; all 4096 queries excluded from reference fitting and inserted independently. Distinct from frozen2M support insertion and joint query/reference fitting.',
        query_interactions=False,all_evaluated_queries_fitted=False,registration=bind(registration),
        sealed_test_opened=False,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SCALE SCORE',name,method,panel,result['recall'].mean(axis=0).tolist(),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
