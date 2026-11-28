"""Ownership-based viewport eligibility, separate from global geometric scores."""
from __future__ import annotations
import sys
import time
import numpy as np
from .common import *
from .project import coordinates,parent_path
from .score import load_ids,panel_coordinates,select_truth
from .tiles import grid_from_training,numpy_owner
from experiments.benchmark_20261019 import metrics,map_rank_tree
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel

def run(key,dataset,panel,level):
    level=int(level);start=time.monotonic()
    fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp);assert fit['status']=='complete'
    score_level=0 if 'coordinates' in fit['inference_roles']['dev_queries'] else level
    original=read(ROOT/'scores'/key/f'z{score_level}'/panel/'summary.json')
    assert original['status']=='complete'
    selection=np.load(original['query_selection']['path'])
    n=fit['binding']['train_rows'];dimension=fit['binding']['dimension']
    parent=read(parent_path(dataset,n,dimension));grid=fit.get('grid') or grid_from_training(coordinates(parent,'train_2m'))
    q=coordinates(fit,'dev_queries',level)[selection];qi=load_ids(dataset,'dev_queries')[selection]
    refs,ri=panel_coordinates(fit,dataset,panel,level)
    baseq=coordinates(parent,'dev_queries')[selection];baser,_=panel_coordinates(parent,dataset,panel,0)
    qo=numpy_owner(baseq,grid,level or 3);ro=numpy_owner(baser,grid,level or 3)
    metadata,arrays=_load_truth_panel(ROOT/'truth'/dataset/panel)
    cells=np.unique(qo,axis=0);panels={}
    for radius,label in [(0,'own_tile'),(1,'neighbor_tiles')]:
        recall=np.zeros((len(q),6));coverage=np.zeros(len(q));eligible=np.zeros(len(q),np.int64)
        actual=np.zeros((len(q),6));rank_miss=np.zeros((len(q),6));rank_strict=np.full(len(arrays['ids']),-1,np.int64)
        for cell in cells:
            group=np.flatnonzero(np.all(qo==cell,axis=1))
            mask=np.all(np.abs(ro-cell)<=radius,axis=1)
            truth=select_truth(metadata,arrays,selection[group],qi[group])
            ranks=map_rank_tree.exact_map_rank_tree(q[group],refs,qi[group],ri,truth,eligible_ref_mask=mask)
            result=metrics.score_exact(q[group],refs,qi[group],ri,truth,budgets=metrics.PRIMARY_BUDGETS,
                scaled_fractions=metrics.SCALED_FRACTIONS,rank_result=ranks,eligible_ref_mask=mask)
            recall[group]=result['recall'];coverage[group]=result['coverage']
            eligible[group]=result['eligible_reference_count'];actual[group]=result['actual_budget']
            rank_miss[group]=result['coverage'][:,None]-result['recall']
        excluded=1-coverage
        np.testing.assert_allclose(1-recall,excluded[:,None]+rank_miss,atol=1e-14,rtol=0)
        output=ROOT/'views'/key/f'z{level}'/panel/label;assert not output.exists();output.mkdir(parents=True)
        records={}
        for name,value in dict(recall=recall,coverage=coverage,eligible_reference_count=eligible,actual_budget=actual,
            excluded_truth=excluded,eligible_truth_missed=rank_miss,query_selection=selection).items():
            p=output/f'{name}.npy';np.save(p,value,allow_pickle=False);records[name]=bind(p)
        panels[label]=dict(radius=radius,arrays=records,mean_recall=recall.mean(axis=0).tolist(),
            mean_coverage=float(coverage.mean()),coverage_quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist(),
            mean_eligible_count=float(eligible.mean()),mean_excluded_truth=float(excluded.mean()),
            mean_eligible_truth_missed=rank_miss.mean(axis=0).tolist(),
            conditional_recall_mass_weighted=(recall.sum(axis=0)/coverage.sum()).tolist() if coverage.sum() else None)
    write(ROOT/'views'/key/f'z{level}'/panel/'summary.json',dict(status='complete',parent=bind(parent_path(dataset,n,dimension)),
        fit=bind(fp),global_score=bind(ROOT/'scores'/key/f'z{score_level}'/panel/'summary.json'),grid=grid,
        identity_policy='owner from frozen overview; no moving-coordinate rerouting; one output per stable ID',
        source_truth_unchanged=True,coverage_ranking_decomposition_replayed=True,panels=panels,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('viewport analysis complete',key,level,panel,[(k,v['mean_coverage']) for k,v in panels.items()])

if __name__=='__main__':run(*sys.argv[1:])
