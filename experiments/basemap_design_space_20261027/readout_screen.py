"""Matched frozen-code readout capacity, with fitted and unseen fidelity separated."""
from .common import *
from .jobs import enqueue,spec
from .readout_prepare import OUT as PREP,QUAL,FOLDER
from .readout_models import ARMS,HORIZON
import numpy as np
import sys
import time

REG=ROOT/'registrations/frozen-code-readout-screen-v1.json'
OUT=ROOT/'reports/frozen-code-readout-screen-v1.json'
STEPS=[16384,32768]


def register():
    from . import readout_models,readout_prepare,scale_models,code_learning_screen
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import public_source,recall_budget_core,cpu_box_rank_v2
    from experiments.scale_explained_20261026 import map_score,rank_f64
    q=read(QUAL);assert q['qualification_passed'];assert all(v['safety2_fit_forecast_seconds']<600 for v in q['arms'].values())
    bounds={a:max(300,int(np.ceil(q['arms'][a]['safety2_fit_forecast_seconds']/60))*60+180) for a in ARMS}
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-frozen-readout-screen-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),preparation=bind(PREP),qualification=bind(QUAL),preparation_registration=bind(ROOT/'registrations/frozen-code-readout-preparation-v1.json'),models=bind(readout_models.__file__),checkpoint=bind(scale_models.__file__),
        uncertainty=bind(code_learning_screen.__file__),metric=bind(metrics.__file__),truth_source=bind(truth.__file__),truth_loader=bind(density_curve_score_v4.__file__),reader=bind(public_source.__file__),inverse=bind(recall_budget_core.__file__),
        map_score=bind(map_score.__file__),ranker=bind(rank_f64.__file__),tree_core=bind(cpu_box_rank_v2.__file__),
        hypothesis='A larger readout may recover useful native display geometry from a fixed learned96D code. Compare fresh narrow/wide decoders with matched support, updates, draws and native target; distinguish fitted approximation from unseen map retrieval.',
        arms=ARMS,checkpoints=STEPS,training='Exactly the preparation’s32768 uniform1024-row updates and frozen features; original native2 mean/scalar RMS. Source-input control has more input parameters and is only a descriptive feasibility bound. PCA and learned wide heads have identical capacity.',
        evaluation='Full2M fitted-coordinate MSE with exact finite-population mean; all4096 exposed queries and1M heldout references for unseen native-coordinate MSE, original source recovery and complete profiles. Every reference eligible; source truth and native2 control reused from qualified reference-scale evaluation.',
        primary=dict(description='Final learned512 minus learned128 B15 useful gain>.005 and B250 noninferiority>-.005. Separately assess at least10% relative reduction in native-coordinate dev MSE. Three tests use98.333333% family intervals; report mechanism and retrieval utility separately.',alpha=.05/3,useful_gain=.005,b250_allowance=-.005,relative_mse_reduction=.10),
        secondary='PCA512 minus learned512, source512 minus learned512, and each arm versus native2 are descriptive95% contrasts. Report parameter/input bytes; source control does not isolate information alone. Midpoint is a fixed work prefix, not checkpoint selection.',
        profile='Six budgets, actual clipping, full source/map ties, zero/inverse tails, coverage/excluded mass, source excess and density cohorts, exact coordinate collisions, radius/occupancy, native-frame movement and top15 turnover. Full training MSE separate from dev/reference MSE. All model, feature, projection and stage costs retained.',
        stopping='One fixed four-arm capacity roster. Save numeric restart every2048 updates;16384/32768 checkpoints. No learning-rate/head sweep. No useful result still informs decoder/representation limits in this scope; a failed final gate does not reject codes.',
        forecast=dict(measured_qualification=q['arms'],fit_projection_gpu_hard_seconds=bounds,score_cpu_hard_seconds_each=900,score_threads=2,report_cpu_seconds=300,
            max_gpu_stage_hours=sum(bounds.values())/3600,max_cpu_core_hours=(4*sum(bounds.values())+2*(4*900+300))/3600,new_storage_gib=.65,
            inherited='Existing trained encoders/PCA/native2/source truth are unchanged; preparation and earlier screening costs charged once in their original receipts. No confirmation.')))
    sources=[__file__,readout_models.__file__,readout_prepare.__file__,scale_models.__file__,code_learning_screen.__file__,metrics.__file__,truth.__file__,density_curve_score_v4.__file__,public_source.__file__,recall_budget_core.__file__,map_score.__file__,rank_f64.__file__,cpu_box_rank_v2.__file__,Path(__file__).with_name('common.py')]
    common=dict(card='P5',experiment='BDS-P5-frozen-readout-screen-v1',registration=REG,sources=sources,category='followup')
    for arm in ARMS:
        fitpath=ROOT/'fits'/('frozen-readout-'+arm+'-v1')/'fit.json'
        job=spec('frozen-readout-fit-'+arm+'-v1',MODULE+'.readout_screen',['fit',arm],threads=4,memory=16,seconds=bounds[arm],gpu=True,disk=.14,fit=True,outputs=[fitpath],**common)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)
        enqueue(spec('frozen-readout-score-'+arm+'-v1',MODULE+'.readout_screen',['score',arm],threads=2,memory=8,seconds=900,disk=.015,outputs=[ROOT/'scores/frozen-readout-v1'/arm/'summary.json'],**common),dependencies=[dict(path=str(fitpath),status='complete')])
    enqueue(spec('frozen-readout-report-v1',MODULE+'.readout_screen',['report'],threads=2,memory=5,seconds=300,disk=.01,outputs=[OUT],**common),
        dependencies=[dict(path=str(ROOT/'scores/frozen-readout-v1'/a/'summary.json'),status='complete') for a in ARMS])


def fit(arm):
    import torch
    from . import readout_models as m,scale_models
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);checked(r['source']);scale_models.setup();p=read(checked(r['preparation']));data=m.load(p,arm)
    model=m.Readout(arm).cuda();opt=m.optimizer(model);folder=ROOT/'fits'/('frozen-readout-'+arm+'-v1');folder.mkdir(exist_ok=True);latest=folder/'latest.pt';start=scale_models.restore(latest,model,opt) if latest.exists() else 0
    trace=[];block=[];tick=time.monotonic()
    for i in range(start,HORIZON):
        block.append(m.step(model,opt,data,i))
        if (i+1)%2048==0:
            record=dict(updates=i+1,loss_gradient=torch.stack(block).mean(0).cpu().tolist());trace.append(record);block=[];write(folder/f'trace-{i+1}.json',record)
            if i+1 in STEPS:scale_models.save_checkpoint(folder/f'step-{i+1}.pt',model,opt,i+1)
            scale_models.save_checkpoint(latest,model,opt,i+1)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick;projection={};training={};source=Source('monet-dino-full');target=np.load(checked(p['target']))
    for step in STEPS:
        checkpoint=folder/f'step-{step}.pt';scale_models.restore(checkpoint,model,opt);tick=time.monotonic();entry=dict(model=bind(checkpoint))
        z=m.project(model,data['features'],data['mean'],data['scale'],data['raw_source']);path=folder/f'train-{step}.npy';np.save(path,z);entry['train']=bind(path)
        error=np.mean((z.astype(np.float64)-target)**2,axis=1);training[str(step)]=dict(native_coordinate_mse=float(error.mean()),normalized_mse=float(error.mean()/p['display_scale']**2),
            error_quantiles=np.quantile(error,[.5,.95,.99,1]).tolist(),rows=len(z),scope='Exact finite training population; one fit seed, no sampling confidence claim')
        for role,tag,n in [('dev_queries','query',4096),('ref_heldout','reference',1000000)]:
            if arm=='source512':
                z=np.empty((n,2),np.float32)
                for begin in range(0,n,8192):z[begin:begin+8192]=m.project(model,source.vectors(role,slice(begin,min(n,begin+8192)),normalize=True),data['mean'],data['scale'])
            else:
                endpoint='pca96' if arm=='pca512' else 'independent96';feature=np.load(ROOT/'projections/code-reference-scale-v1'/(endpoint+'-'+tag+'.npy'),mmap_mode='r')
                z=m.project(model,feature,data['mean'],data['scale'])
            path=folder/f'{tag}-{step}.npy';np.save(path,z);entry[tag]=bind(path)
        entry['projection_seconds']=time.monotonic()-tick;projection[str(step)]=entry
    source.close();immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),arm=arm,successful_updates=HORIZON,
        training_row_events=HORIZON*1024,parameters=sum(v.numel() for v in model.parameters()),parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),input_feature_bytes=data['features'].numel()*data['features'].element_size(),
        fit_seconds_this_invocation=fit_seconds,start_step_this_invocation=start,projection=projection,training_error=training,trace=trace,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from scipy.stats import spearmanr
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from experiments.scale_explained_20261026.map_score import global_score
    started=time.monotonic();r=read(REG);checked(r['source']);pr=read(checked(r['preparation_registration']));a=read(checked(pr['reference_scale_audit']));roles=np.load(checked(a['roles']))
    qi,ri,groups=[roles[k] for k in ['query_ids','reference_ids','query_components']];meta,arrays=_load_truth_panel(checked(a['truth']).parent);truth={**meta,**arrays}
    nativeq=np.load(checked(a['native_coordinates']['dev_queries']));nativer=np.load(checked(a['native_coordinates']['ref_heldout']));native=read(ROOT/'scores/code-reference-scale-v1/native2/summary.json');base=np.load(checked(native['arrays']))
    f=read(ROOT/'fits'/('frozen-readout-'+arm+'-v1')/'fit.json');folder=ROOT/'scores/frozen-readout-v1'/arm;folder.mkdir(parents=True,exist_ok=True);scores={};cohort=np.digitize(truth['cutoff'],np.quantile(truth['cutoff'],[.25,.75]))
    source=Source('monet-dino-full');qraw=source.vectors('dev_queries',normalize=False)
    grid_range=[np.quantile(nativer[:,axis],[.005,.995]).tolist() for axis in range(2)]
    for step,entry in f['projection'].items():
        q=np.load(checked(entry['query']));z=np.load(checked(entry['reference']));result,receipt=global_score(q,z,qi,ri,truth,dict(registration=bind(REG),arm=arm,step=step))
        excess,exreceipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],qraw,result,truth['cutoff'],'cosine');result['top15_source_distance_excess']=excess
        error=np.mean((q.astype(np.float64)-nativeq)**2,axis=1);result['native_coordinate_query_mse']=error;inv=recall_budget_core.inverse(result);path=folder/(step+'.npz')
        np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inv.items() if isinstance(v,np.ndarray)})
        radii=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(truth['cutoff'],radii).statistic);turnover=1-np.mean(np.any(result['map_top15_reference_ids'][:,:,None]==base['map_top15_reference_ids'][:,None,:],axis=2),axis=1)
        hist=np.histogram2d(z[:,0],z[:,1],bins=128,range=grid_range)[0];probs=hist.ravel()/len(z);positive=probs[probs>0]
        scores[step]=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),intervals=interval(result['recall'],groups),zero=interval((result['recall']==0).astype(float),groups),
            inverse=recall_budget_core.describe(inv),coverage_mean=float(result['coverage'].mean()),source_excess=metrics._distance_excess_summary(excess),
            native_coordinate_dev_mse=interval(error,groups),native_coordinate_reference_mse=float(np.mean((z.astype(np.float64)-nativer)**2)),
            native_frame_movement=dict(query=np.quantile(np.linalg.norm(q-nativeq,axis=1),[.5,.95,.99,1]).tolist(),reference=np.quantile(np.linalg.norm(z-nativer,axis=1),[.5,.95,.99,1]).tolist()),
            top15_turnover_vs_native=interval(turnover,groups),against_native=interval(result['recall']-base['recall'],groups),
            density=dict(radius_spearman=rho if np.isfinite(rho) else None,exact_reference_coordinate_collisions=len(z)-len(np.unique(z,axis=0)),fixed_native_grid_range=grid_range,nonempty_cells=int(np.count_nonzero(hist)),native_grid_entropy=float(-np.sum(positive*np.log(positive))),outside_grid_fraction=float(1-probs.sum())),
            source_density_cohorts={str(c):dict(rows=int(np.sum(cohort==c)),recall=interval(result['recall'][cohort==c],groups[cohort==c]),zero=interval((result['recall'][cohort==c]==0).astype(float),groups[cohort==c]),
                inverse=recall_budget_core.describe({k:inv[k][cohort==c] for k in ['budgets','fractions','coverage','attainable']}),source_excess=metrics._distance_excess_summary(excess[cohort==c])) for c in [0,1,2]},
            rank_receipt=receipt,source_excess_receipt=exreceipt)
        print(arm,step,'B15',scores[step]['means'][0],'devMSE',float(error.mean()),flush=True)
    source.close();immutable(folder/'summary.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,fit=bind(ROOT/'fits'/('frozen-readout-'+arm+'-v1')/'fit.json'),
        scores=scores,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def report():
    from .code_learning_screen import interval
    r=read(REG);pr=read(checked(r['preparation_registration']));a=read(checked(pr['reference_scale_audit']));groups=np.load(checked(a['roles']))['query_components']
    summaries={arm:read(ROOT/'scores/frozen-readout-v1'/arm/'summary.json') for arm in ARMS};data={arm:np.load(checked(s['scores'][str(HORIZON)]['arrays'])) for arm,s in summaries.items()}
    contrasts={}
    for candidate,control in [('learned512','learned128'),('pca512','learned512'),('source512','learned512')]:
        contrasts[candidate+' minus '+control]=interval(data[candidate]['recall']-data[control]['recall'],groups,alpha=r['primary']['alpha'] if control=='learned128' else .05)
    # The relative error estimand is the ratio of full-query means; paired family bootstrap preserves that ratio.
    small=data['learned128']['native_coordinate_query_mse'];large=data['learned512']['native_coordinate_query_mse'];unique,ix=np.unique(groups,return_inverse=True)
    s=np.bincount(ix,weights=small);l=np.bincount(ix,weights=large);rng=np.random.default_rng(2026102799);boot=[]
    for _ in range(100):
        draw=rng.integers(len(unique),size=(100,len(unique)));boot.extend((1-l[draw].sum(1)/s[draw].sum(1)).tolist())
    alpha=r['primary']['alpha'];mse=dict(mean=float(1-large.mean()/small.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),adjusted_ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist(),adjusted_confidence=1-alpha)
    primary=contrasts['learned512 minus learned128'];utility=dict(useful_b15_supported=primary['adjusted_ci'][0][0]>.005,b250_noninferiority=primary['adjusted_ci'][0][1]>-.005)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),reports={a:bind(ROOT/'scores/frozen-readout-v1'/a/'summary.json') for a in ARMS},
        contrasts=contrasts,relative_dev_mse_reduction=mse,training_error={a:read(checked(s['fit']))['training_error'] for a,s in summaries.items()},
        decisions=dict(validity='Qualified restart/reorder, frozen encoders/roles/calibration, matched training draws and exact full-reference witnesses.',mechanism=dict(dev_mse_reduction10pct_supported=mse['adjusted_ci'][0]>.1),utility=utility,promotion='not_assessed'),
        limitations=['One fit seed and exposed development queries; no independent confirmation.','Source control has extra input-layer parameters; it is a descriptive feasibility bound.','Exact full training MSE describes fitted approximation, not retrieval or generalization.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
