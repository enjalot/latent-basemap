"""Optional qualified GPU implementation of the unchanged viewport metric."""
import sys
import time
import numpy as np
from .common import *
from .project import coordinates,parent_path
from .score import load_ids,panel_coordinates,select_truth
from .tiles import grid_from_training,numpy_owner
from .rank_gpu_vector import RankCache
from .rank_gpu_profile import setup
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel

def calculate(key,dataset,panel,level):
    setup();start=time.monotonic();level=int(level)
    fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp);assert fit['status']=='complete'
    score_level=0 if 'coordinates' in fit['inference_roles']['dev_queries'] else level
    scorep=ROOT/'scores'/key/f'z{score_level}'/panel/'summary.json';original=read(scorep)
    assert original['status']=='complete';selection=np.load(original['query_selection']['path'])
    n=fit['binding']['train_rows'];d=fit['binding']['dimension'];pp=parent_path(dataset,n,d);parent=read(pp)
    grid=fit.get('grid') or grid_from_training(coordinates(parent,'train_2m'))
    q=coordinates(fit,'dev_queries',level)[selection];qi=load_ids(dataset,'dev_queries')[selection]
    refs,ri=panel_coordinates(fit,dataset,panel,level)
    baseq=coordinates(parent,'dev_queries')[selection];baser,_=panel_coordinates(parent,dataset,panel,0)
    qo=numpy_owner(baseq,grid,level or 3);ro=numpy_owner(baser,grid,level or 3)
    metadata,arrays=_load_truth_panel(ROOT/'truth'/dataset/panel)
    cells=np.unique(qo,axis=0);cache=RankCache(refs,ri);panels={}
    for radius,label in ((0,'own_tile'),(1,'neighbor_tiles')):
        recall=np.zeros((len(q),6));coverage=np.zeros(len(q));eligible=np.zeros(len(q),np.int64)
        actual=np.zeros((len(q),6));rank_miss=np.zeros((len(q),6))
        for cell in cells:
            group=np.flatnonzero(np.all(qo==cell,axis=1));mask=np.all(np.abs(ro-cell)<=radius,axis=1)
            truth=select_truth(metadata,arrays,selection[group],qi[group])
            ranks=cache.ranks(q[group],qi[group],truth,mask)
            result=metrics.score_exact(q[group],refs,qi[group],ri,truth,budgets=metrics.PRIMARY_BUDGETS,
                scaled_fractions=metrics.SCALED_FRACTIONS,rank_result=ranks,eligible_ref_mask=mask)
            recall[group]=result['recall'];coverage[group]=result['coverage']
            eligible[group]=result['eligible_reference_count'];actual[group]=result['actual_budget']
            rank_miss[group]=result['coverage'][:,None]-result['recall']
        excluded=1-coverage
        np.testing.assert_allclose(1-recall,excluded[:,None]+rank_miss,atol=1e-14,rtol=0)
        panels[label]=dict(radius=radius,arrays=dict(recall=recall,coverage=coverage,
            eligible_reference_count=eligible,actual_budget=actual,excluded_truth=excluded,
            eligible_truth_missed=rank_miss,query_selection=selection),mean_recall=recall.mean(0).tolist(),
            mean_coverage=float(coverage.mean()),coverage_quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist(),
            mean_eligible_count=float(eligible.mean()),mean_excluded_truth=float(excluded.mean()),
            mean_eligible_truth_missed=rank_miss.mean(0).tolist(),
            conditional_recall_mass_weighted=(recall.sum(0)/coverage.sum()).tolist() if coverage.sum() else None)
        print('GPU view policy complete',key,panel,level,label,flush=True)
    return dict(status='complete',parent=bind(pp),fit=bind(fp),global_score=bind(scorep),grid=grid,
        identity_policy='owner from frozen overview; no moving-coordinate rerouting; one output per stable ID',
        source_truth_unchanged=True,coverage_ranking_decomposition_replayed=True,panels=panels,
        backend='vector-stable-sort-cuda',backend_source=bind(Path(__file__).with_name('rank_gpu_vector.py')),
        elapsed_seconds=time.monotonic()-start,completed_utc=now())

def qualify():
    ds='monet-dino-pca768';key=f'{ds}-2000000-N2-ghost-s42';panel='projection-8000000';z=3
    p=ROOT/'views'/key/f'z{z}'/panel/'summary.json';old=read(p)
    result=calculate(key,ds,panel,z);checked=[]
    for label,values in result['panels'].items():
        for name,array in values['arrays'].items():
            bound=old['panels'][label]['arrays'][name];assert bind(bound['path'])==bound
            np.testing.assert_array_equal(array,np.load(bound['path']),err_msg=label+' '+name)
            checked.append(label+'/'+name)
    write(ROOT/'reports/vector-rank-viewport-v1.json',dict(status='passed',queries=4096,references=8000000,
        policy_count=2,all_saved_arrays_bitwise_equal=True,arrays_checked=checked,
        CPU_score=bind(p),GPU_seconds=result['elapsed_seconds'],CPU_seconds=old['elapsed_seconds'],
        backend_source=result['backend_source'],completed_utc=now()))

def run(key,dataset,panel,level):
    adoption=ROOT/'reports/vector-rank-adoption-v1.json';assert read(adoption)['status']=='passed'
    result=calculate(key,dataset,panel,level)
    out=ROOT/'views'/key/f'z{int(level)}'/panel;assert not out.exists();out.mkdir(parents=True)
    for label,values in result['panels'].items():
        folder=out/label;folder.mkdir();records={}
        for name,array in values['arrays'].items():
            p=folder/f'{name}.npy';np.save(p,array,allow_pickle=False);records[name]=bind(p)
        values['arrays']=records
    result['backend_adoption']=bind(adoption);write(out/'summary.json',result)

if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    elif sys.argv[1]=='run':run(*sys.argv[2:])
