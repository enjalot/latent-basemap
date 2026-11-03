"""Correct model-admission order in the P4 engineering fixture."""
from .common import *
from .jobs import enqueue,spec
import sys,time
import numpy as np
REG=ROOT/'registrations/chart-screen-qualification-v2.json'
PREP=ROOT/'reports/chart-preparation-v1.json'
OUT=ROOT/'reports/chart-qualification-v2.json'

def register():
    prior=ROOT/'registrations/chart-screen-qualification-v1.json'
    original=read(prior)
    value={**original,'source':bind(__file__),'created_utc':now(),'experiment_id':'BDS-P4-chart-qualification-v2',
        'supersedes':bind(prior),'failure':bind(ROOT/'jobs/chart-qualification-v1/receipt.json'),
        'repair':'The zero-initialization fixture preallocated a model that native edge-list admission correctly rejected. Use a separate fresh trainer for fit; architecture, objectives, exact-match gates and forecast method unchanged.',
        'preparation':bind(PREP)}
    immutable(REG,value)
    job=spec('chart-qualification-v2',MODULE+'.chart_qualification_v2',['qualify'],threads=4,memory=24,
        seconds=300,gpu=True,disk=.9,fit=True,outputs=[OUT],card='P4',
        experiment='BDS-P4-chart-qualification-v2',registration=REG,
        sources=[__file__,original['models']['path'],original['native_adapter']['path'],original['core']['path'],Path(__file__).with_name('common.py')],category='screen_diagnostic')
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job)

def qualify():
    import gc
    import torch
    from . import chart_models as cm,native_detail as nd
    started=time.monotonic();r=read(REG)
    for key in ['source','models','native_adapter','core']:checked(r[key])
    v=read(checked(r['parent_contract']));b=read(checked(v['base']));p=read(checked(v['pilot']));g=read(checked(v['graph']))
    pr=read(PREP)
    with np.load(checked(pr['charts'])) as a:prototypes=a['prototypes'];temp=float(a['temperature'])
    nd.setup(b['umap_vendor_site']);parent_state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    bound=p['training_coordinate_calibration']['residual_per_axis_bound']
    x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')[:4096]
    edges=ROOT/'fits/p1-qualification-v1/qualification-edges.npz'
    folder=ROOT/'fits/chart-qualification-v2';folder.mkdir(exist_ok=False)
    params=dict(v['training']);params.update(total_steps_estimate=16,n_epochs=5,rankneg_window=1024)
    timings={};counts={};proof=[];previous=None
    for arm,injected in [(a,True) for a in cm.ARMS]+[('soft',False)]:
        torch.manual_seed(2026102742);torch.cuda.manual_seed_all(2026102742)
        m=cm.factory(arm,parent_state,bound,prototypes,temp,injected=injected)(**params)
        m._init_model(768)
        np.testing.assert_array_equal(nd.fixed_forward(m.model,x[:32]),nd.fixed_forward(m.model,x[:32],level=0))
        # Allocate a fresh trainer after the explicit zero-init fixture.
        del m;gc.collect();torch.cuda.empty_cache()
        m=cm.factory(arm,parent_state,bound,prototypes,temp,injected=injected)(**params)
        torch.manual_seed(2026102742);torch.cuda.manual_seed_all(2026102742)
        hook=nd.SuccessfulCheckpoints(m,[16]);m._checkpoint_step_targets=hook
        tick=time.monotonic();where=folder/(arm+('-injected' if injected else '-original'))
        m.fit(x,precomputed_edges_path=str(edges),random_state=2026102742,verbose=False,checkpoint_dir=str(where))
        torch.cuda.synchronize();elapsed=time.monotonic()-tick
        assert m._train_stats['positive_lr_optimizer_steps']==16 and m._train_stats['nonfinite_loss_skips']==0
        np.testing.assert_array_equal(nd.fixed_forward(m.model,x[:32],level=0),nd.fixed_forward(m.model.overview,x[:32]))
        pred=nd.fixed_forward(m.model,x[:32]);np.testing.assert_array_equal(pred[[17,0,31]],nd.fixed_forward(m.model,x[[17,0,31]]))
        checkpoint=where/'ckpt-step16.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if arm=='soft':
            current={k:a.cpu().clone() for k,a in m.model.state_dict().items()}
            if injected:previous=(current,ck['loader_gen'])
            else:
                assert all(torch.equal(a,current[k]) for k,a in previous[0].items())
                assert torch.equal(previous[1],ck['loader_gen']);proof.append('No-penalty AST adapter exactly matches unchanged native training weights and sampler RNG.')
        if injected:
            timings[arm]=elapsed;counts[arm]=sum(a.numel() for a in m.model.parameters() if a.requires_grad)
        proof.append(arm+': exact zero initialization, frozen overview, finite16 updates, padded request reorder')
        del m,ck;gc.collect();torch.cuda.empty_cache()
    full=nd.SelectedNormalized(b['inputs']['train_vectors'],np.load(checked(g['parent_positions'])))
    params=dict(v['training']);params.update(total_steps_estimate=8192,n_epochs=5)
    m=cm.factory('soft',parent_state,bound,prototypes,temp)(**params)
    hook=nd.SuccessfulCheckpoints(m,[128],stop_at=128);m._checkpoint_step_targets=hook
    tick=time.monotonic();m.fit(full,precomputed_edges_path=str(checked(g['edges'])),random_state=2026102742,
        verbose=False,checkpoint_dir=str(folder/'full-canary'))
    torch.cuda.synchronize();elapsed=time.monotonic()-tick
    forecast=max(elapsed-float(getattr(m,'_setup_seconds',0)),0)*8192/128*2+120
    immutable(OUT,dict(status='passed',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),
        checks=proof,trainable_parameters=counts,small_fixture_seconds=timings,
        full128_seconds=elapsed,conservative_soft8192_forecast_seconds=forecast,
        overlap_regularizer='Coefficient.1, normalized expert displacement; qualified as explicit objective change only in agreement arm.',
        quality_scored=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
