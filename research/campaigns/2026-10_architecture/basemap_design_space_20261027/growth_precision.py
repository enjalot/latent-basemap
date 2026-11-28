"""One frozen additional-development panel to resolve conditional growth precision."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/growth-additional-development-v1.json'
ROSTER=ROOT/'reports/growth-additional-roster-v1.json'
TRUTH=ROOT/'reports/growth-additional-truth-v1.json'
OUT=ROOT/'reports/growth-additional-development-v1.json'
FOLDER=ROOT/'data/growth-additional-v1'


def register():
    from . import growth_scale_prepare,scale_models,code_learning_screen
    from experiments.benchmark_20261019 import metrics,truth,truth_gpu,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import public_source,recall_budget_core,cpu_box_rank_v2
    from experiments.scale_explained_20261026 import map_score,rank_f64
    original=ROOT/'reports/growth-scale-comparison-v1.json';assert read(original)['status']=='complete'
    immutable(REG,dict(status='registered',experiment_id='BDS-P6-additional-development-precision-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),original=bind(original),
        preparation=bind(ROOT/'reports/growth-scale-preparation-v1.json'),neural=bind(ROOT/'reports/growth-scale-parent-projection-v1.json'),hard_fit=bind(ROOT/'fits/growth-scale-hard-v1/fit.json'),
        existing_truth=bind(ROOT/'reports/growth-scale-truth-v1.json'),source_view=bind(growth_scale_prepare.__file__),setup=bind(scale_models.__file__),uncertainty=bind(code_learning_screen.__file__),
        metric=bind(metrics.__file__),truth_source=bind(truth.__file__),gpu_truth=bind(truth_gpu.__file__),truth_loader=bind(density_curve_score_v4.__file__),reader=bind(public_source.__file__),
        inverse=bind(recall_budget_core.__file__),map_score=bind(map_score.__file__),ranker=bind(rank_f64.__file__),tree_core=bind(cpu_box_rank_v2.__file__),
        reason='Near4M hard-anchor new B15 gain is+.00990 with99.1667% interval[.00443,.01549], crossing the fixed useful.005 margin. Exact old immobility and old noninferiority hold. Additional query-family precision has value without fitting or parameter changes.',
        roster='2048 old and2048 new family representatives, uniformly sampled without replacement from eligible training families using seed20261027101; exclude all1024 families scored in the main near4M comparison. Select first manifest-position representative within each family. Freeze hashes/roles before source truth or map outcomes.',
        role='Additional development within the already fitted coordinate population, selected after the original development result. This is not an independent-confirmation or unseen-projector claim, and does not overwrite/pool with the original512+512 primary result. Other historical training exposures are not claimed absent. No predecessor fresh/reserve roles opened.',
        candidates='Exactly frozen final hard262144 coordinates and frozen-neural insertion, same3999942 eligible references and self exclusion. No fit, target, calibration, anchor or checkpoint change; no global/soft re-selection on this panel.',
        gates='Carry the original.005 new B15 useful margin, -.005 old B15 allowance and99.166667% intervals into this separately identified population. Old immobility remains exact. All six budgets, zero/inverse tails, coverage, source excess and frozen-source-density cohorts retained. Main primary remains its original result.',
        stopping='One fixed additional panel. No further precision expansion or candidate adjustment within this continuation, including if inconclusive. Report populations separately; no promotion.',
        forecast=dict(roster_cpu_wall_seconds=120,truth_gpu_hard_seconds=900,score_cpu_hard_seconds_each=600,report_cpu_seconds=120,cpu_threads=2,gpu_threads=4,new_storage_gib=.06,
            measured_prior1024_query_truth_seconds=read(ROOT/'reports/growth-scale-truth-v1.json')['elapsed_seconds'],expected_gpu_seconds_under=400,max_gpu_stage_hours=.25,max_cpu_core_hours=1.8)))
    sources=[__file__,growth_scale_prepare.__file__,scale_models.__file__,code_learning_screen.__file__,metrics.__file__,truth.__file__,truth_gpu.__file__,density_curve_score_v4.__file__,public_source.__file__,recall_budget_core.__file__,map_score.__file__,rank_f64.__file__,cpu_box_rank_v2.__file__,Path(__file__).with_name('common.py')]
    common=dict(card='P6',experiment='BDS-P6-additional-development-precision-v1',registration=REG,sources=sources,category='followup')
    enqueue(spec('growth-additional-roster-v1',MODULE+'.growth_precision',['roster'],threads=2,memory=6,seconds=120,disk=.02,outputs=[ROSTER],**common))
    job=spec('growth-additional-truth-v1',MODULE+'.growth_precision',['truth'],threads=4,memory=12,seconds=900,gpu=True,disk=.01,outputs=[TRUTH],**common)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(ROSTER),status='complete')])
    for arm in ['neural','hard']:
        enqueue(spec('growth-additional-score-'+arm+'-v1',MODULE+'.growth_precision',['score',arm],threads=2,memory=8,seconds=600,disk=.015,outputs=[FOLDER/(arm+'.json')],**common),dependencies=[dict(path=str(TRUTH),status='complete')])
    enqueue(spec('growth-additional-report-v1',MODULE+'.growth_precision',['report'],threads=2,memory=5,seconds=120,disk=.01,outputs=[OUT],**common),dependencies=[dict(path=str(FOLDER/(a+'.json')),status='complete') for a in ['neural','hard']])


def roster():
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);checked(r['source']);p=read(checked(r['preparation']));a=p['artifacts'];components=np.load(checked(a['components']));old=np.load(checked(a['oldmask']));prior=np.load(checked(a['query_positions']))
    previous=np.unique(components[prior]);rng=np.random.default_rng(20261027101);chosen=[]
    for mask in [old,~old]:
        eligible=np.flatnonzero(mask&~np.isin(components,previous));families,first=np.unique(components[eligible],return_index=True);pick=rng.choice(len(first),2048,replace=False);chosen.append(eligible[first[pick]])
    qp=np.concatenate(chosen);assert len(np.unique(components[qp]))==4096 and not np.intersect1d(components[qp],previous).size
    source=Source('openalex-denseon');positions=np.load(checked(a['positions']));q=source.vectors('train_4m',positions[qp],normalize=False);source.close();ids=np.load(checked(a['ids']))
    FOLDER.mkdir(parents=True,exist_ok=False);path=FOLDER/'roster.npz';np.savez(path,query_positions=qp,query_ids=ids[qp],query_components=components[qp],query_old=old[qp],query_raw=q)
    immutable(ROSTER,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arrays=bind(path),old_queries=2048,new_queries=2048,identity_families=4096,
        previous_panel_family_overlap=0,role='additional_development_fitted_coordinates',confirmation_admitted=False,numerical_map_outcomes_obtained=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def truth():
    from .scale_models import setup
    from .growth_scale_prepare import RawView
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import save_truth
    started=time.monotonic();r=read(REG);checked(r['source']);setup();p=read(checked(r['preparation']));q=np.load(checked(read(ROSTER)['arrays']));source=Source('openalex-denseon')
    positions=np.load(checked(p['artifacts']['positions']));ids=np.load(checked(p['artifacts']['ids']))
    v=build_truth_gpu(q['query_raw'],RawView(source,positions),q['query_ids'],ids,'cosine',query_batch=32,reference_chunk_rows=262144,max_resident_reference_bytes=0,global_audit_query_count=4)
    source.close();save_truth(v,FOLDER/'truth');immutable(TRUTH,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),roster=bind(ROSTER),truth=bind(FOLDER/'truth/truth.json'),
        cuda_receipt=v['cuda_receipt'],elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from experiments.scale_explained_20261026.map_score import global_score
    started=time.monotonic();r=read(REG);checked(r['source']);p=read(checked(r['preparation']));q=np.load(checked(read(ROSTER)['arrays']));meta,a=_load_truth_panel(checked(read(TRUTH)['truth']).parent);truth={**meta,**a}
    ids=np.load(checked(p['artifacts']['ids']));binding=read(checked(r['neural']))['neural'] if arm=='neural' else read(checked(r['hard_fit']))['maps']['262144'];z=np.load(checked(binding))
    result,receipt=global_score(z[q['query_positions']],z,q['query_ids'],ids,truth,dict(registration=bind(REG),arm=arm));source=Source('openalex-denseon')
    excess,exreceipt=metrics._top15_source_excess(source.store,np.load(checked(p['artifacts']['source_rows'])),q['query_raw'],result,truth['cutoff'],'cosine');source.close();result['top15_source_distance_excess']=excess
    inv=recall_budget_core.inverse(result);path=FOLDER/(arm+'.npz');np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inv.items() if isinstance(v,np.ndarray)})
    profiles={};cohorts={'old':q['query_old'],'new':~q['query_old']};thresholds={}
    for label,mask in list(cohorts.items()):
        thresholds[label]=np.quantile(truth['cutoff'][mask],[.25,.75]).tolist();density=np.digitize(truth['cutoff'],thresholds[label])
        for i in [0,1,2]:cohorts[label+'_density_'+str(i)]=mask&(density==i)
    for label,mask in cohorts.items():profiles[label]=dict(rows=int(mask.sum()),recall=interval(result['recall'][mask],q['query_components'][mask]),zero=interval((result['recall'][mask]==0).astype(float),q['query_components'][mask]),
        inverse=recall_budget_core.describe({k:inv[k][mask] for k in ['budgets','fractions','coverage','attainable']}),source_excess=metrics._distance_excess_summary(excess[mask]),coverage_mean=float(result['coverage'][mask].mean()))
    immutable(FOLDER/(arm+'.json'),dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arrays=bind(path),profiles=profiles,source_density_thresholds=thresholds,
        map=binding,rank_receipt=receipt,source_excess_receipt=exreceipt,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def report():
    from .code_learning_screen import interval
    r=read(REG);q=np.load(checked(read(ROSTER)['arrays']));base=np.load(checked(read(FOLDER/'neural.json')['arrays']));hard=np.load(checked(read(FOLDER/'hard.json')['arrays']));contrasts={}
    for label,mask in [('old',q['query_old']),('new',~q['query_old'])]:contrasts[label]=interval((hard['recall']-base['recall'])[mask],q['query_components'][mask],alpha=.05/6)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),roster=bind(ROSTER),reports={a:bind(FOLDER/(a+'.json')) for a in ['neural','hard']},contrasts=contrasts,
        decisions=dict(validity='Frozen additional development families and unchanged final maps; original population/result kept separate.',mechanism='Precision continuation only; no optimization intervention.',
            utility=dict(new_useful_supported=contrasts['new']['adjusted_ci'][0][0]>.005,old_noninferiority=contrasts['old']['adjusted_ci'][0][0]>-.005),promotion='not_assessed'),
        confirmation_admitted=False,original_primary_unchanged=True,no_further_panel_expansion=True,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
