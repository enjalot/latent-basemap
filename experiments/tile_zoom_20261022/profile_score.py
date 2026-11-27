"""Performance-only exact-rank dispatch qualification on fixed query rows."""
import time
import numpy as np
from .common import *
from .project import parent_key,parent_path,coordinates
from .score import load_ids,panel_coordinates,select_truth
from experiments.benchmark_20261019 import map_rank_tree
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel

def main():
    reports=[]
    for dataset in ('openalex-denseon','monet-dino-pca768'):
        fit=read(parent_path(dataset,2000000));panel='projection-8000000'
        metadata,arrays=_load_truth_panel(ROOT/'truth'/dataset/panel)
        selected=np.linspace(0,4095,64,dtype=np.int64);qi=load_ids(dataset,'dev_queries')[selected]
        q=coordinates(fit,'dev_queries')[selected];refs,ri=panel_coordinates(fit,dataset,panel,0)
        truth=select_truth(metadata,arrays,selected,qi)
        values={};timing={}
        for fraction in (.5,.05):
            t=time.monotonic()
            values[fraction]=map_rank_tree.exact_map_rank_tree(q,refs,qi,ri,truth,
                dense_candidate_fraction=fraction,dense_chunk_rows=65536)
            timing[str(fraction)]=time.monotonic()-t
        same=[]
        for key,a in values[.5].items():
            if isinstance(a,np.ndarray):
                np.testing.assert_array_equal(a,values[.05][key]);same.append(key)
        reports.append(dict(dataset=dataset,queries=64,query_rows=selected.tolist(),references=len(ri),
            seconds=timing,all_numerical_arrays_bitwise_equal=True,arrays_compared=same))
    write(ROOT/'reports/exact-rank-dispatch-profile-v1.json',dict(status='passed',results=reports,
        quality_outcomes_reported=False,algorithm='same exact FP64 map ranks, different conservative dense-fallback threshold',
        scorer=bind(REPO/'experiments/benchmark_20261019/map_rank_tree.py'),completed_utc=now()))
    print(reports)

if __name__=='__main__':main()
