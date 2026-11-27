"""Initial useful-detail screen on full allowed support; native training core."""
from .common import *
from .jobs import enqueue,spec
import math
import numpy as np
import sys
import time

REG=ROOT/'registrations/p1-useful-detail-full-support-v1.json'


def register():
    from . import native_detail
    qp=ROOT/'reports/p1-native-qualification-v1.json';q=read(qp);assert q['status']=='passed'
    qr=read(checked(q['registration']))
    g=read(checked(qr['graph']))
    fit=read(checked(qr['parent']))
    base=read(checked(qr['base']))
    ratio=q['small_fit_seconds']['residual']/q['small_fit_seconds']['flat']
    forecasts=dict(flat=q['conservative_per_arm_seconds'],residual=q['conservative_per_arm_seconds']*ratio+120)
    bounds=dict(flat=3300,residual=2200)
    assert all(forecasts[k]<bounds[k] for k in bounds)
    kwargs=dict(fit['binding']['constructor'])
    kwargs.update(learning_rate=.0001,lr_schedule='cosine',total_steps_estimate=32768,
        n_epochs=math.ceil(32768*1638/g['edge_count'])+4,rankneg_window=int(round(g['training_rows']*.25)),
        use_amp=False,gpu_resident_data=True,gpu_resident_vram_budget_gb=12.,weighted_edge_sampling=False)
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-A-full-support-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),
        source=bind(__file__),adapter=bind(native_detail.__file__),core=qr['core'],qualification=bind(qp),
        parent=qr['parent'],model=qr['model'],base=qr['base'],graph=qr['graph'],pilot=qr['pilot'],
        question='Can a bounded source residual improve detail while the overview is exactly unchanged, beyond simply continuing the parent on the same pairs?',
        hypothesis_class='representation',arms=['parent','flat','residual'],
        identifiability='One switched residual equals a static residual. This initial screen establishes no sharing-across-scales claim. P1-B still requires two learned scales and independent/width controls.',
        controlled_intervention='Flat continues all parent parameters; residual freezes parent and learns768->512->512->2 with SiLU, zero-output initialization and training-derived per-axis tanh bound. No owner filtering; global reference eligibility in primary geometry.',
        support_change='Initial pilot graph was sparse (registered before any student scores). Both new arms use1983615 original training rows after whole validation-family exclusion. This remains an initial bounded screen, not a budget increase or a claim on the exact original2M fit population.',
        training=kwargs,seed=2026102702,successful_checkpoints=[16384,32768],
        successful_positive_pair_events=[16384*1638,32768*1638],
        optimizer=dict(name='AdamW',betas=[.9,.999],eps=1e-8,weight_decay=.01,reset=True),
        negative_sampling='Native25%-fraction rank-window sampler with original epoch refresh clock. Every refresh uses the frozen same parent, so positive/negative draws match across architectures. Preserve rank-order and sampler-state hashes at both checkpoints.',
        precision='FP32 forward/backward and loss, no AMP/TF32; native normalized-input FP16 device storage shared across arms. Inference uses normalizedFP32 inputs in fixed8192 padded context.',
        primary=dict(panel='fixed1024 exposed development queries against unchanged heldout1M',
            contrasts=['residual-parent at16384','residual-flat at16384','residual-parent at32768','residual-flat at32768'],
            metric='B15 fractional source/map-tie recovery',useful_effect=.005,
            uncertainty='10000 paired identity-family bootstrap draws;98.75% pointwise intervals for four primary contrasts (Bonferroni95% family). All six-budget95% descriptive intervals remain visible; one fit seed, conditional on fixed graph/parent/references.'),
        secondary=['all six budgets at identical levels','zero recovery and inverse-budget tails','source-distance excess',
            'density and collisions','native-frame drift/neighbor turnover','fitted/internal-validation/external panels separate',
            'training-derived source-radius and parent-boundary/density cohorts','actual pair/CPU/GPU/storage costs'],
        mechanism='Exact overview preservation plus changed source-conditioned detail. Lower loss alone is not map utility.',
        promotion='not_assessed: initial exposed1024-query screen; common4096 and separate frozen confirmation needed for reusable superiority',
        stopping='One common32768 horizon with16384 prefix; no outcome-dependent stopping/tuning. Hard runtime safety checkpoint; incomplete exposure is resource-limited. One newly identified diagnostic permitted later within P1 reserve.',
        forecasts_seconds=forecasts,hard_runtime_seconds=bounds,
        forecast_basis='Full-support256 flat timing scaled with2x safety, plus120s; residual scaled by measured128-update ratio plus120s. Hard bounds, actual work and total P1/shared caps remain authoritative.',
        forecast_total_gpu_hours=(sum(bounds.values())+180+q['elapsed_seconds'])/3600,
        evaluation_gpu_reserve_seconds=180,source_store=base['source_vector_store_identity']))
    for arm in ['flat','residual']:
        out=ROOT/'fits'/('p1-'+arm+'-v1')/'fit.json'
        job=spec('p1-fit-'+arm+'-v1',MODULE+'.p1_train',['run',arm],threads=4,memory=24,
            seconds=bounds[arm],gpu=True,disk=1.0,fit=True,outputs=[out],card='P1',experiment='BDS-P1-A-full-support-v1',
            registration=REG,sources=[__file__,native_detail.__file__,qr['core']['path'],Path(__file__).with_name('common.py')])
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(job)
    print(json.dumps(dict(status='registered',forecasts=forecasts,bounds=bounds)))


def run(arm):
    import torch
    from . import native_detail as nd
    from experiments.scale_explained_20261026.dose_fit import model_state_sha
    start=time.monotonic();r=read(REG)
    for key in ['source','adapter','core','qualification']:checked(r[key])
    assert arm in ['flat','residual']
    b=read(checked(r['base']));g=read(checked(r['graph']));p=read(checked(r['pilot']));f=read(checked(r['parent']))
    nd.setup(b['umap_vendor_site'])
    parent_state=torch.load(checked(r['model']),map_location='cpu',weights_only=False)['model_state_dict']
    allowed=np.load(checked(g['parent_positions']))
    features=nd.SelectedNormalized(b['inputs']['train_vectors'],allowed)
    # Full gathered cache identity was verified by the source-bound substrate.
    gathered=read(checked(p['registration']))['gathered_vectors']
    checked(gathered)
    bound=p['training_coordinate_calibration']['residual_per_axis_bound']
    model=nd.model_factory(arm,parent_state,bound)(**r['training'])
    hook=nd.SuccessfulCheckpoints(model,r['successful_checkpoints'])
    model._checkpoint_step_targets=hook
    folder=ROOT/'fits'/('p1-'+arm+'-v1');folder.mkdir(exist_ok=False)
    tick=time.monotonic()
    model.fit(features,precomputed_edges_path=str(checked(g['edges'])),random_state=r['seed'],
        verbose=False,checkpoint_dir=str(folder/'checkpoints'),checkpoint_every_epochs=1)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick
    assert model._train_stats['positive_lr_optimizer_steps']==32768
    assert model._train_stats['amp_overflow_skips']==model._train_stats['nonfinite_gradient_skips']==model._train_stats['nonfinite_loss_skips']==0
    assert [h['successful_updates'] for h in hook.hits]==r['successful_checkpoints']
    if arm=='residual':assert model_state_sha(model.model.overview)==f['trained_state_sha256']
    checkpoints=[]
    for h in hook.hits:
        cp=folder/'checkpoints'/f"ckpt-step{h['attempted_step']}.pt"
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        checkpoints.append(dict(**h,checkpoint=bind(cp),
            sampler_state_sha256=hashlib.sha256(ck['loader_gen'].numpy().tobytes()).hexdigest(),
            successful_positive_pair_events=h['successful_updates']*1638,
            model_parameters=sum(v.numel() for v in ck['model'].values())))
    weights=folder/'model.pt'
    torch.save(dict(schema='basemap-bounded-detail-v1',arm=arm,bound=bound,
        registration=bind(REG),model_state_dict=model.model.state_dict(),input_dim=768,
        trained_state_sha256=model_state_sha(model.model)),weights)
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],arm=arm,
        registration=bind(REG),model=bind(weights),checkpoints=checkpoints,stats=model._train_stats,
        rank_order_hashes=model.rank_refresh_identity,overview_exactly_frozen=arm=='residual',
        trainable_parameters=sum(v.numel() for v in model.model.parameters() if v.requires_grad),
        total_parameters=sum(v.numel() for v in model.model.parameters()),
        training_rows=len(features),internal_validation_excluded=True,fit_seconds=fit_seconds,
        quality_scored=False,promotion='not_assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(json.dumps(dict(status='complete',arm=arm,fit_seconds=fit_seconds)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
