"""Full 4096-query/12M-reference replay before CPU box-rank admission."""
from .common import *
from . import cpu_box_rank_v2 as core, benchmark_scores as original
from .public_source import Source
from .qualify_cpu_box_rank_v2 import QUAL, KEYS, sliced_truth
from experiments.benchmark_20261019 import metrics
import numpy as np
import time

OUT=ROOT/'reports/cpu-box-rank-full-qualification-v1.json'


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);start=time.monotonic();qualification=read(QUAL)
    assert qualification['status']=='passed' and qualification['core']==bind(core.__file__) and not OUT.exists()
    source=Source('minilm-mix');maps,_=original.coordinates('minilm-mix','N2');selected=np.arange(4096,dtype=np.int64)
    qi=np.asarray(source.arrays('dev_queries')[1][:4096],np.int64);query=np.asarray(maps['dev_queries'][0][:4096])
    roles=original.PANELS['3x-train-4m'];refs=np.concatenate([maps[r][0] for r in roles]);ri=np.concatenate([np.asarray(source.arrays(r)[1],np.int64) for r in roles])
    path=ROOT/'benchmark-scores/minilm-mix/N2/dev_queries/3x-train-4m/summary.json';score=read(path)
    truth,arrays,indices=sliced_truth(score,selected,qi,ri);tick=time.monotonic();ranks=core.exact_map_rank_tree(query,refs,qi,ri,truth)
    rank_seconds=time.monotonic()-tick
    for key in KEYS:np.testing.assert_array_equal(ranks[key],arrays[key][indices if key in KEYS[:2] else selected])
    result=metrics.score_exact(query,refs,qi,ri,truth,rank_result=ranks,scaled_fractions=metrics.SCALED_FRACTIONS)
    for key in ['recall','coverage','map_top15_reference_ids','requested_budget','actual_budget']:np.testing.assert_array_equal(result[key],arrays[key][selected])
    source.close();immutable(OUT,dict(status='passed',source=bind(__file__),core=bind(core.__file__),qualification=bind(QUAL),saved_GPU_score=bind(path),
        queries=4096,references=12000000,all_rank_counts_ties_top15_positions_FP64_distances_and_six_budgets_exact=True,
        dispatch=ranks['dispatch'],rank_seconds=rank_seconds,elapsed_seconds=time.monotonic()-start,no_GPU_used=True,no_production_output_written=True,completed_utc=now()))
    print('Full4096-by12M CPU box replay passed',rank_seconds,'rank seconds;',time.monotonic()-start,'total',flush=True)


if __name__=='__main__':run()
