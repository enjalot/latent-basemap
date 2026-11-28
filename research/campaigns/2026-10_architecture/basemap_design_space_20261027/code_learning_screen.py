"""Registered independent/nested MONET codes with separate display evaluation."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/code-learning-screen-v1.json'
OUT=ROOT/'reports/code-learning-screen-v1.json'
ARMS=['independent16','independent32','independent96','nested']
STEPS=[8192,16384]


def register():
    from . import code_learning_models as models,code_learning_qualification_v2 as qualified,scale_models
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import public_source,recall_budget_core
    qualification=ROOT/'reports/code-learning-qualification-v2.json';q=read(qualification)
    assert q['status']=='complete' and q['qualification_passed']
    prior=ROOT/'reports/code-prefix-precision-v1.json';p=read(prior)
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-code-learning-screen-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(models.__file__),
        qualification=bind(qualification),qualification_registration=q['registration'],loader=bind(qualified.__file__),
        checkpoint_adapter=bind(scale_models.__file__),metric=bind(metrics.__file__),truth_source=bind(truth.__file__),
        truth_loader=bind(density_curve_score_v4.__file__),source_reader=bind(public_source.__file__),inverse=bind(recall_budget_core.__file__),
        prior=bind(prior),roles=p['roles'],truth=bind(ROOT/'targets/code-prefix-precision-v1/truth/truth.json'),
        question='Do shared learned prefixes offer useful retrieval or nonlinear-display quality relative to independent codes with the same support and schedule? What changes when reference codes use fewer bytes?',
        arms=ARMS,checkpoints=STEPS,training='Exactly the qualified fixed objective, architecture,2M source support and16384 alternating updates. Same random draws per arm. Nested averages three width losses; independent uses one. Count events, total model bytes and compute separately.',
        restart='Before each fit, verify16 uninterrupted updates against8 plus numeric model/optimizer checkpoint restore and8 more, with exact state equality. Checkpoint every2048 updates; retain8192/16384 and one rolling recovery state.',
        inference='Same256 exposed queries and16384 heldout references as the PCA screen. FP32 source normalization, fixed2048 padded projection batches. Quantization calibration only on frozen65536 training positions. Each prefix independently normalized.',
        precision='FP32 queries throughout; referenceFP32,FP16 decoded toFP32, or per-channel train-max-absolute/127 int8 rounded ties-to-even and clipped. No post-decode renormalization. Decode each precision through the same nonlinear display head. Persisted code bytes and optional2D display cache bytes reported separately.',
        primary=dict(contrasts='Nested minus independent at each width, separately for retrieval and display; six contrasts. Final B15 useful gain>.005, accompanied by B250 noninferiority>-.005. Twelve one-dimensional tests use paired family99.583333% intervals. Midpoint and remaining budgets descriptive95%.',
            useful_b15=.005,b250_allowance=-.005,alpha=.05/12,
            precision='Int8 minusFP32 at each of six model/width endpoints and both geometries; B15/B250 noninferiority>-.005.24 tests use99.791667% intervals. FP16 is descriptive. A byte saving is not a display-quality claim.'),
        profile='All six actual budgets, source-complete ties, zero tails, inverse budgets, coverage and source excess, source/map radius correlation, collisions, native-frame display drift and top15 turnover. Source-density cohorts frozen from existing truth quartiles before new outcomes. All references eligible.',
        scope='One fit seed and existing256-query development panel conditional on16384 references. Prior PCA uses65536 training rows versus2M here, so only independent/nested contrasts isolate sharing. No independent confirmation or promotion.',
        stopping='One fixed roster and two common checkpoints; no objective/width/quantization sweep. Failure to meet a useful frontier stops only this recipe. A specific failure mechanism may get a separately registered bounded diagnostic.',
        forecast=dict(measured_fit_forecast_seconds={k:v['forecast16384_fit_seconds'] for k,v in q['arms'].items()},
            per_arm_gpu_hard_seconds=300,per_arm_score_wall_seconds=600,report_wall_seconds=180,
            threads=4,host_gib=18,total_max_gpu_stage_hours=1200/3600,total_max_cpu_core_hours=4*(1200+2400+180)/3600,
            new_storage_gib=.8)))
    common=[__file__,models.__file__,qualified.__file__,scale_models.__file__,Path(__file__).with_name('common.py'),public_source.__file__]
    for arm in ARMS:
        fit=ROOT/'fits'/f'code-learning-{arm}-v1'/'fit.json'
        job=spec(f'code-learning-fit-{arm}-v1',MODULE+'.code_learning_screen',['fit',arm],threads=4,memory=18,
            seconds=300,gpu=True,disk=.15,fit=True,outputs=[fit],card='P5',experiment='BDS-P5-code-learning-screen-v1',registration=REG,sources=common)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(job)
        enqueue(spec(f'code-learning-score-{arm}-v1',MODULE+'.code_learning_screen',['score',arm],threads=4,memory=8,
            seconds=600,disk=.05,outputs=[ROOT/'scores/code-learning-v1'/arm/'summary.json'],card='P5',experiment='BDS-P5-code-learning-screen-v1',
            registration=REG,sources=common+[metrics.__file__,truth.__file__,density_curve_score_v4.__file__,recall_budget_core.__file__]),dependencies=[dict(path=str(fit),status='complete')])
    enqueue(spec('code-learning-report-v1',MODULE+'.code_learning_screen',['report'],threads=4,memory=4,
        seconds=180,disk=.01,outputs=[OUT],card='P5',experiment='BDS-P5-code-learning-screen-v1',registration=REG,
        sources=common),dependencies=[dict(path=str(ROOT/'scores/code-learning-v1'/arm/'summary.json'),status='complete') for arm in ARMS])


def interval(delta,groups,alpha=.05):
    delta=np.asarray(delta,np.float64)
    if delta.ndim==1:delta=delta[:,None]
    unique,ix=np.unique(groups,return_inverse=True);sums=np.zeros((len(unique),delta.shape[1]));np.add.at(sums,ix,delta)
    counts=np.bincount(ix);rng=np.random.default_rng(2026102754);boot=[]
    for _ in range(100):
        draw=rng.integers(len(unique),size=(100,len(unique)))
        boot.append(sums[draw].sum(1)/counts[draw].sum(1)[:,None])
    a=np.concatenate(boot)
    return dict(mean=delta.mean(0).tolist(),ci95=np.quantile(a,[.025,.975],axis=0).tolist(),
        adjusted_ci=np.quantile(a,[alpha/2,1-alpha/2],axis=0).tolist(),adjusted_confidence=1-alpha,
        query_rows=len(delta),identity_families=len(unique),fit_seeds=1)


def project(model,x):
    import torch
    output={w:[] for w in model.widths};model.eval()
    with torch.inference_mode():
        for begin in range(0,len(x),2048):
            part=torch.as_tensor(x[begin:begin+2048],device='cuda',dtype=torch.float32)
            padded=torch.zeros((2048,1536),device='cuda');padded[:len(part)]=part
            z=model(padded)
            for w in output:output[w].append(z[w][:len(part)].cpu().numpy())
    return {w:np.concatenate(a) for w,a in output.items()}


def decode(model,z,width,mean,scale):
    import torch
    output=[]
    with torch.inference_mode():
        for begin in range(0,len(z),2048):
            part=torch.as_tensor(z[begin:begin+2048],device='cuda',dtype=torch.float32)
            padded=torch.zeros((2048,width),device='cuda');padded[:len(part)]=part
            output.append((model.decoders[str(width)](padded)[:len(part)]*scale+mean).cpu().numpy())
    return np.concatenate(output)


def fit(arm):
    import torch
    from . import code_learning_models as models,code_learning_qualification_v2 as qualified,scale_models
    from experiments.openalex_scale48_20261024.public_source import Source
    assert arm in ARMS;started=time.monotonic();r=read(REG)
    for key in ['source','models','loader','checkpoint_adapter','source_reader']:checked(r[key])
    scale_models.setup();qr=read(checked(r['qualification_registration']));data=qualified.load(qr)
    tick=time.monotonic();schedule=qualified.draws(data,16384);draw_seconds=time.monotonic()-tick
    folder=ROOT/'fits'/f'code-learning-{arm}-v1';folder.mkdir(parents=True,exist_ok=True)
    model=models.CodeModel(arm).cuda();opt=models.optimizer(model)
    for i in range(16):models.step(model,opt,data,schedule[i],i)
    other=models.CodeModel(arm).cuda();otheropt=models.optimizer(other)
    for i in range(8):models.step(other,otheropt,data,schedule[i],i)
    scale_models.save_checkpoint(folder/'restart-canary.pt',other,otheropt,8)
    del other,otheropt
    other=models.CodeModel(arm).cuda();otheropt=models.optimizer(other)
    start=scale_models.restore(folder/'restart-canary.pt',other,otheropt);assert start==8
    for i in range(start,16):models.step(other,otheropt,data,schedule[i],i)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
    del model,opt,other,otheropt
    model=models.CodeModel(arm).cuda();opt=models.optimizer(model);start=0
    latest=folder/'latest.pt'
    if latest.exists():start=scale_models.restore(latest,model,opt)
    trace=[];tick=time.monotonic();block=[]
    for i in range(start,16384):
        block.append(models.step(model,opt,data,schedule[i],i))
        if (i+1)%2048==0:
            a=torch.stack(block).cpu().numpy();block=[]
            trace.append(dict(completed=i+1,loss_mean=float(a[:,0].mean()),retrieval_loss_mean=float(a[::2,0].mean()),display_loss_mean=float(a[1::2,0].mean()),gradient_mean=float(a[:,1].mean())))
            scale_models.save_checkpoint(latest,model,opt,i+1)
            if i+1 in STEPS:scale_models.save_checkpoint(folder/f'step-{i+1}.pt',model,opt,i+1)
            write(folder/f'trace-through-{i+1}.json',trace)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick
    roles=np.load(checked(r['roles']));source=Source('monet-dino-full')
    tick=time.monotonic();q=source.vectors('dev_queries',roles['query_positions'],normalize=True)
    ref=source.vectors('ref_heldout',roles['reference_positions'],normalize=True)
    train=source.vectors('train_2m',roles['training_positions'],normalize=True);source.close();gather_seconds=time.monotonic()-tick
    checkpoints={};calibration={};timings={};bytes_profile={}
    for step in STEPS:
        checkpoint=folder/f'step-{step}.pt';scale_models.restore(checkpoint,model,opt)
        tick=time.monotonic();codes={role:project(model,x) for role,x in [('query',q),('reference',ref),('training',train)]}
        projection_seconds=time.monotonic()-tick;arrays={};width_metadata={}
        for w in model.widths:
            cq,cr,ct=[codes[role][w] for role in ['query','reference','training']]
            scale=np.maximum(np.max(np.abs(ct),axis=0)/127,np.finfo(np.float32).tiny).astype(np.float32)
            arrays[f'code{w}-query']=cq;dq=decode(model,cq,w,data['display_mean'],data['display_scale']);arrays[f'display{w}-query']=dq
            for precision in ['fp32','fp16','int8']:
                tick=time.monotonic()
                encoded=cr if precision=='fp32' else cr.astype(np.float16) if precision=='fp16' else np.clip(np.rint(cr/scale),-127,127).astype(np.int8)
                decoded=encoded.astype(np.float32)*(scale if precision=='int8' else 1)
                arrays[f'code{w}-{precision}']=encoded
                display=decode(model,decoded,w,data['display_mean'],data['display_scale']);arrays[f'display{w}-{precision}']=display
                key=f'{step}-w{w}-{precision}'
                timings[key]=dict(codec_and_display_seconds=time.monotonic()-tick)
                bytes_profile[key]=dict(reference_code_payload_bytes=int(encoded.nbytes),code_bytes_per_row=encoded.dtype.itemsize*w,
                    scale_bytes=int(scale.nbytes) if precision=='int8' else 0,shared_ids_bytes=int(roles['reference_ids'].nbytes),
                    optional_display_cache_bytes=int(display.nbytes),decoder_parameter_bytes=sum(p.numel()*p.element_size() for p in model.decoders[str(w)].parameters()),
                    encoder_parameter_bytes=sum(p.numel()*p.element_size() for p in model.encoder.parameters()),
                    whole_model_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                    index_bytes=0,index_status='No ANN index; exhaustive scoring. Shared encoder counted once when packaging all prefixes.')
            arrays[f'scale{w}']=scale
            width_metadata[str(w)]=dict(int8_reference_clipping_fraction=float(np.mean(np.abs(cr/scale)>127)),
                training_code_norm_max_error=float(np.max(np.abs(np.linalg.norm(ct,axis=1)-1))),
                decoder_training_mse_native=float(np.mean((decode(model,ct,w,data['display_mean'],data['display_scale'])-data['display'][data['calibration_positions']].cpu().numpy())**2)))
        path=folder/f'projections-{step}.npz';np.savez(path,**arrays)
        checkpoints[str(step)]=dict(model=bind(checkpoint),projections=bind(path),widths=width_metadata,projection_seconds=projection_seconds)
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,widths=model.widths,
        parameters=sum(p.numel() for p in model.parameters()),successful_updates=16384,restart_exact=True,
        schedule_seed=2026102753,per_width_retrieval_pairs=8192*512,per_width_display_rows=8192*1024,
        aggregate_endpoint_loss_pairs=8192*512*len(model.widths),aggregate_endpoint_display_rows=8192*1024*len(model.widths),
        checkpoints=checkpoints,bytes=bytes_profile,timings=timings,trace=trace,
        display_mean=data['display_mean'].cpu().tolist(),display_scale=data['display_scale'],
        draw_seconds=draw_seconds,fit_seconds=fit_seconds,gather_seconds=gather_seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    started=time.monotonic();r=read(REG)
    for key in ['source','metric','truth_source','truth_loader','source_reader','inverse']:checked(r[key])
    meta,a=_load_truth_panel(checked(r['truth']).parent);t={**meta,**a};roles=np.load(checked(r['roles']))
    qi,ri,groups=[roles[k] for k in ['query_ids','reference_ids','query_components']]
    assert t['query_ids_sha256']==array_sha256(qi) and t['reference_ids_sha256']==array_sha256(ri)
    f=read(ROOT/'fits'/f'code-learning-{arm}-v1'/'fit.json');prior=read(checked(r['prior']))
    previous_reg=read(checked(prior['registration']));native=read(checked(previous_reg['baseline_fit']))
    ncoords={role:np.load(native['inference_roles'][role]['coordinates']['path'],mmap_mode='r')[roles[key]] for role,key in [('dev_queries','query_positions'),('ref_heldout','reference_positions')]}
    base=np.load(checked(prior['scores']['native2']['arrays']));base_top=base['map_top15_reference_ids']
    source=Source('monet-dino-full');q=source.vectors('dev_queries',roles['query_positions'],normalize=True);ref=source.vectors('ref_heldout',roles['reference_positions'],normalize=True);source.close()
    cohort=np.digitize(t['cutoff'],np.quantile(t['cutoff'],[.25,.75]));folder=ROOT/'scores/code-learning-v1'/arm;folder.mkdir(parents=True,exist_ok=True)
    scores={}
    with threadpool_limits(limits=4):
        for step in STEPS:
            p=np.load(checked(f['checkpoints'][str(step)]['projections']))
            for width in f['widths']:
                for geometry in ['code','display']:
                    qm=p[f'{geometry}{width}-query']
                    for precision in ['fp32','fp16','int8']:
                        key=f'{step}-{geometry}{width}-{precision}';tick=time.monotonic()
                        rm=p[f'{geometry}{width}-{precision}'].astype(np.float32)
                        if geometry=='code' and precision=='int8':rm*=p[f'scale{width}']
                        result=metrics.score_exact(qm,rm,qi,ri,t,scaled_fractions=(.0001,.001,.01),query_source=q,reference_source=ref,source_metric='cosine')
                        assert result['recall'].shape==(256,6)
                        inverse=recall_budget_core.inverse(result);path=folder/(key+'.npz')
                        np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inverse.items() if isinstance(v,np.ndarray)})
                        radii=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(t['cutoff'],radii).statistic)
                        top=result['map_top15_reference_ids'];turnover=1-np.mean(np.any(top[:,:,None]==base_top[:,None,:],axis=2),axis=1)
                        motion={}
                        if geometry=='display':
                            for role,z,target in [('queries',qm,ncoords['dev_queries']),('references',rm,ncoords['ref_heldout'])]:
                                motion[role]=np.quantile(np.linalg.norm(z-target,axis=1),[.5,.95,.99,1]).tolist()
                        scores[key]=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),intervals=interval(result['recall'],groups),
                            zero_fraction=(result['recall']==0).mean(0).tolist(),zero_intervals=interval((result['recall']==0).astype(float),groups),
                            coverage_mean=float(result['coverage'].mean()),inverse=recall_budget_core.describe(inverse),
                            source_excess=metrics._distance_excess_summary(result['top15_source_distance_excess']),
                            density=dict(source_map_k15_radius_spearman=rho if np.isfinite(rho) else None,
                                map_radius_quantiles=np.quantile(radii,[0,.1,.5,.9,1]).tolist(),exact_reference_coordinate_collisions=len(rm)-len(np.unique(rm,axis=0))),
                            source_density_cohorts={str(c):interval(result['recall'][cohort==c],groups[cohort==c]) for c in [0,1,2]},
                            top15_turnover_vs_native=interval(turnover,groups),native_frame_movement=motion,
                            scoring_seconds=time.monotonic()-tick)
                        print(arm,key,scores[key]['means'],flush=True)
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),fit=bind(ROOT/'fits'/f'code-learning-{arm}-v1'/'fit.json'),
        scores=scores,source_density_cutoff_thresholds=np.quantile(t['cutoff'],[.25,.75]).tolist(),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def report():
    started=time.monotonic();r=read(REG);roles=np.load(checked(r['roles']));groups=roles['query_components']
    summaries={a:read(ROOT/'scores/code-learning-v1'/a/'summary.json') for a in ARMS}
    prior=read(checked(r['prior']));contrasts={};precision={};against_baselines={};decisions={}
    def recall(arm,key):return np.load(checked(summaries[arm]['scores'][key]['arrays']))['recall']
    for width in [16,32,96]:
        arm='independent'+str(width)
        for step in STEPS:
            for geometry in ['code','display']:
                key=f'{step}-{geometry}{width}-fp32';name=f'nested minus {arm}, {key}'
                c=interval(recall('nested',key)-recall(arm,key),groups,.05/12);contrasts[name]=c
                if step==16384:
                    lo,hi=np.asarray(c['adjusted_ci']);decisions[name]='useful_frontier_supported_in_screen' if lo[0]>.005 and lo[1]>-.005 else 'useful_b15_margin_excluded_in_this_recipe' if hi[0]<.005 else 'unresolved'
                baseline='native2' if geometry=='display' else f'pca{width}-fp32'
                baseline_recall=np.load(checked(prior['scores'][baseline]['arrays']))['recall']
                for model in [arm,'nested']:
                    against_baselines[f'{model} {key} minus {baseline}']=interval(recall(model,key)-baseline_recall,groups)
                    for p in ['fp16','int8']:
                        pkey=f'{step}-{geometry}{width}-{p}'
                        precision[f'{model} {pkey} minus fp32']=interval(recall(model,pkey)-recall(model,key),groups,.05/24 if p=='int8' else .05)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        arms={a:dict(summary=bind(ROOT/'scores/code-learning-v1'/a/'summary.json'),fit=s['fit']) for a,s in summaries.items()},
        primary=contrasts,precision=precision,against_baselines=against_baselines,
        decisions=dict(validity='Qualified original-source bindings, fixed role panel, exact numeric restart, common draws and explicit work accounting.',
            mechanism='Independent versus shared nested codes under alternating source-cosine and native-display supervision; storage precision varied after fitting.',
            utility=decisions,promotion='not_assessed'),
        limitations=['One fit seed;256 exposed queries versus16384 references; no confirmation or full1M/103M extrapolation.',
            'Independent versus nested differs in total parameters and number of per-width losses; bytes/work report that tradeoff. No claim of pure parameter-matched architecture causality.',
            'PCA uses65536 fit rows versus2M learned support. Display decoders imitate native2; retrieval and display remain separate.',
            'No ANN index, browser or network cost. Precision byte saving applies to code storage, not automatically to a2D display cache.'],
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
