"""Operational recovery with an exact epoch-boundary restart qualification."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/p1-residual-recovery-v1.json'


def register():
    original=ROOT/'registrations/p1-useful-detail-full-support-v1.json';r=read(original)
    folder=ROOT/'fits/p1-residual-v1'
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-A-recovery-v1',created_utc=now(),
        source=bind(__file__),campaign=bind(ROOT/'campaign.json'),original=bind(original),
        checkpoint=bind(folder/'checkpoints/ckpt-epoch1.pt'),
        prefix=bind(folder/'checkpoints/ckpt-step16384.pt'),
        cause=bind(ROOT/'audits/execution-recovery-v1.json'),
        hypothesis_change='None. Engineering continuation of the identical frozen recipe/horizon, with new execution identity and additional spending.',
        qualification='Before production resume, compare64 uninterrupted updates with epoch20+resume64 on the retained4096-row ring fixture. Require bitwise weights and predictions and identical final loader RNG. No outcome-based changes.',
        spending='Original attempt retains full interrupted reservation. Recovery is extra P1 diagnostic debit.',
        hard_seconds=300,forecast_seconds=110,original_successful_updates=29331,remaining_successful_updates=3437))
    job=spec('p1-fit-residual-resume-v1',MODULE+'.p1_resume',['run'],threads=4,memory=24,
        seconds=300,gpu=True,disk=.7,fit=True,outputs=[folder/'fit.json'],card='P1',
        experiment='BDS-P1-A-recovery-v1',registration=REG,
        sources=[__file__,r['adapter']['path'],r['core']['path'],Path(__file__).with_name('common.py')],category='screen_diagnostic')
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job)


def run():
    import gc
    import torch
    from . import native_detail as nd
    from experiments.scale_explained_20261026.dose_fit import model_state_sha
    start=time.monotonic();r=read(REG);checked(r['source']);v=read(checked(r['original']))
    for key in ['adapter','core']:checked(v[key])
    b=read(checked(v['base']));p=read(checked(v['pilot']));g=read(checked(v['graph']));f=read(checked(v['parent']))
    nd.setup(b['umap_vendor_site'])
    state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    bound=p['training_coordinate_calibration']['residual_per_axis_bound']
    root=ROOT/'fits/p1-residual-recovery-v1';root.mkdir(exist_ok=False)
    x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')[:4096]
    edges=ROOT/'fits/p1-qualification-v1/qualification-edges.npz'
    kwargs=dict(v['training']);kwargs.update(total_steps_estimate=64,n_epochs=12,rankneg_window=1024)
    def small(folder,resume=None):
        torch.manual_seed(v['seed']);torch.cuda.manual_seed_all(v['seed'])
        m=nd.model_factory('residual',state,bound)(**kwargs)
        hook=nd.SuccessfulCheckpoints(m,[64]);m._checkpoint_step_targets=hook
        m.fit(x,precomputed_edges_path=str(edges),random_state=v['seed'],verbose=False,
            checkpoint_dir=str(folder),checkpoint_every_epochs=1,resume_from=str(resume) if resume else None)
        return m
    m=small(root/'whole');whole={k:a.cpu().clone() for k,a in m.model.state_dict().items()}
    prediction=nd.fixed_forward(m.model,x[:32]);del m;gc.collect();torch.cuda.empty_cache()
    checkpoints=sorted((root/'whole').glob('ckpt-epoch*.pt'))
    assert checkpoints
    cp=next(p for p in checkpoints if int(torch.load(p,map_location='cpu',weights_only=False)['global_step'])<64)
    m=small(root/'resumed',cp)
    assert all(torch.equal(a,m.model.state_dict()[k].cpu()) for k,a in whole.items())
    np.testing.assert_array_equal(prediction,nd.fixed_forward(m.model,x[:32]))
    ca=torch.load(root/'whole/ckpt-step64.pt',map_location='cpu',weights_only=False)
    cb=torch.load(root/'resumed/ckpt-step64.pt',map_location='cpu',weights_only=False)
    assert torch.equal(ca['loader_gen'],cb['loader_gen'])
    proof=dict(passed=True,checkpoint=bind(cp),exact_weights=True,exact_predictions=True,exact_sampler_rng=True)
    del m,whole,ca,cb;gc.collect();torch.cuda.empty_cache()
    features=nd.SelectedNormalized(b['inputs']['train_vectors'],np.load(checked(g['parent_positions'])))
    original_ck=torch.load(checked(r['checkpoint']),map_location='cpu',weights_only=False)
    assert original_ck['train_stats']['positive_lr_optimizer_steps']==29331
    first_rank=hashlib.sha256(original_ck['loader_node_at_rank'].numpy().tobytes()).hexdigest()
    del original_ck
    m=nd.model_factory('residual',state,bound)(**v['training'])
    hook=nd.SuccessfulCheckpoints(m,[32768]);m._checkpoint_step_targets=hook
    tick=time.monotonic()
    m.fit(features,precomputed_edges_path=str(checked(g['edges'])),random_state=v['seed'],verbose=False,
        checkpoint_dir=str(root/'production'),checkpoint_every_epochs=1,resume_from=str(checked(r['checkpoint'])))
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick
    assert m._train_stats['positive_lr_optimizer_steps']==32768
    assert m._train_stats['amp_overflow_skips']==m._train_stats['nonfinite_gradient_skips']==m._train_stats['nonfinite_loss_skips']==0
    assert model_state_sha(m.model.overview)==f['trained_state_sha256']
    checkpoints=[]
    for updates,path in [(16384,checked(r['prefix'])),(32768,root/'production/ckpt-step32768.pt')]:
        c=torch.load(path,map_location='cpu',weights_only=False)
        checkpoints.append(dict(successful_updates=updates,attempted_step=c['global_step'],checkpoint=bind(path),
            sampler_state_sha256=hashlib.sha256(c['loader_gen'].numpy().tobytes()).hexdigest(),
            successful_positive_pair_events=updates*1638,model_parameters=sum(v.numel() for v in c['model'].values())))
    folder=ROOT/'fits/p1-residual-v1';weights=folder/'model.pt'
    torch.save(dict(schema='basemap-bounded-detail-v1',arm='residual',bound=bound,
        registration=v,model_state_dict=m.model.state_dict(),input_dim=768,trained_state_sha256=model_state_sha(m.model)),weights)
    immutable(folder/'fit.json',dict(status='complete',experiment_id=v['experiment_id'],arm='residual',
        registration=r['original'],recovery_registration=bind(REG),recovery_qualification=proof,
        model=bind(weights),checkpoints=checkpoints,stats=m._train_stats,
        rank_order_hashes=[first_rank,*m.rank_refresh_identity],overview_exactly_frozen=True,
        trainable_parameters=sum(a.numel() for a in m.model.parameters() if a.requires_grad),
        total_parameters=sum(a.numel() for a in m.model.parameters()),training_rows=len(features),
        internal_validation_excluded=True,fit_seconds=fit_seconds,fit_seconds_scope='Recovery production segment only; original attempt fully charged separately.',
        quality_scored=False,promotion='not_assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
