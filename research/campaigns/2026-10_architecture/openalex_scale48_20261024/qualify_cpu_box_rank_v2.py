"""Independent exhaustive and real saved-GPU qualification for CPU box ranks."""
from .common import *
from . import cpu_box_rank_v2 as core, benchmark_scores as original
from .public_source import Source
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import time

QUAL=ROOT/'reports/cpu-box-rank-qualification-v1.json'
KEYS=['rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared']


def sliced_truth(score,selected,qi,ri):
    arrays={k:np.load(v['path'],mmap_mode='r') for k,v in score['arrays'].items()}
    spans=[np.arange(arrays['truth_offsets'][i],arrays['truth_offsets'][i+1]) for i in selected];indices=np.concatenate(spans)
    truth=dict(offsets=np.r_[0,np.cumsum([len(v) for v in spans])].astype(np.int64),ids=np.asarray(arrays['truth_ids'][indices]),
        weights=np.asarray(arrays['truth_weights'][indices]),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
    return truth,arrays,indices


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);start=time.monotonic();assert not QUAL.exists();rng=np.random.default_rng(20261026)
    cases=0;bounds=0
    for dims in [2,3]:
        for scale in [1e-37,1e-10,1.,1e10,1e37]:
            for size in [64,127,513,2049]:
                for variant in ['normal','duplicates','nextafter','collapsed']:
                    r=(rng.uniform(-1,1,(size,dims))*scale).astype(np.float32)
                    if variant=='duplicates':r[::3]=r[1]
                    if variant=='nextafter':r[:]=np.nextafter(np.full_like(r,scale),np.zeros_like(r));r[::2]=np.float32(scale)
                    if variant=='collapsed':r[:]=r[0]
                    q=(rng.uniform(-1,1,(12,dims))*scale).astype(np.float32);q[:4]=r[:4]
                    ri=rng.permutation(np.arange(size,dtype=np.int64)*3+100);qi=np.r_[ri[:4],np.arange(8,dtype=np.int64)+10000000]
                    ids=[rng.choice(ri[ri!=qid],size=21,replace=False) for qid in qi]
                    truth=dict(offsets=np.arange(13,dtype=np.int64)*21,ids=np.concatenate(ids),weights=np.full(12*21,15/21,np.float64),
                        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
                    actual=core.exact_map_rank_tree(q,r,qi,ri,truth)
                    expected=metrics.score_exact(q,r,qi,ri,truth,chunk_rows=37,scaled_fractions=metrics.SCALED_FRACTIONS)
                    for key in KEYS:np.testing.assert_array_equal(actual[key],expected[key])
                    result=metrics.score_exact(q,r,qi,ri,truth,rank_result=actual,scaled_fractions=metrics.SCALED_FRACTIONS)
                    for key in ['recall','coverage','map_top15_reference_ids','requested_budget','actual_budget']:np.testing.assert_array_equal(result[key],expected[key])
                    lo=r.min(axis=0).astype(np.float64);hi=r.max(axis=0).astype(np.float64)
                    for query in q:
                        low,high=core._distance_bounds(query.astype(np.float64),lo,hi);d=metrics._map_distance(query,r)
                        assert np.all(low<=d) and np.all(d<=high);bounds+=1
                    cases+=1
    print('Synthetic exhaustive qualification',cases,'cases;',bounds,'boxes',flush=True)
    source=Source('minilm-mix');records=[];selected=np.unique(np.r_[np.linspace(0,4095,32,dtype=np.int64),0,1,2,15,63,511,2048,4095])
    for method in ['N2','U2-d']:
        maps,_=original.coordinates('minilm-mix',method)
        for role in ['dev_queries','train_512k']:
            qi=np.asarray(source.arrays(role)[1][selected],np.int64)
            query=np.asarray(maps['dev_queries' if role=='dev_queries' else 'train_4m'][0][selected])
            for panel,components in original.PANELS.items():
                sp=ROOT/'benchmark-scores/minilm-mix'/method/role/panel/'summary.json';score=read(sp)
                refs=np.concatenate([maps[r][0] for r in components]);ri=np.concatenate([np.asarray(source.arrays(r)[1],np.int64) for r in components])
                truth,arrays,indices=sliced_truth(score,selected,qi,ri);tick=time.monotonic()
                ranks=core.exact_map_rank_tree(query,refs,qi,ri,truth)
                for key in KEYS:np.testing.assert_array_equal(ranks[key],arrays[key][indices if key in KEYS[:2] else selected])
                result=metrics.score_exact(query,refs,qi,ri,truth,rank_result=ranks,scaled_fractions=metrics.SCALED_FRACTIONS)
                for key in ['recall','coverage','map_top15_reference_ids','requested_budget','actual_budget']:np.testing.assert_array_equal(result[key],arrays[key][selected])
                records.append(dict(method=method,role=role,panel=panel,queries=len(selected),references=len(ri),saved_score=bind(sp),
                    dispatch=ranks['dispatch'],exact_GPU_replay=True,wall_seconds=time.monotonic()-tick))
                print('GPU replay',method,role,panel,records[-1]['wall_seconds'],flush=True)
    source.close()
    immutable(QUAL,dict(status='passed',source=bind(__file__),core=bind(core.__file__),scorer=bind(metrics.__file__),
        synthetic_exhaustive_cases=cases,synthetic_query_rows=cases*12,interval_enclosure_checks=bounds,
        scales=[1e-37,1e-10,1.,1e10,1e37],dimensions=[2,3],variants=['normal','duplicates','nextafter','collapsed'],
        self_exclusion_and_fractional_truth_weights_checked=True,rank_counts_ties_top15_FP64_distances_and_all6_budget_arrays_exact=True,
        actual_saved_GPU_replays=records,selected_queries=selected.tolist(),no_GPU_used=True,no_queue_mutated=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('CPU box rank qualified',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
