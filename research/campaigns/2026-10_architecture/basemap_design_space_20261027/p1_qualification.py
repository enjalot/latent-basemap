"""Qualify exact overview, matched sampling, resume and full-support cost."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/p1-native-qualification-v1.json'
OUT=ROOT/'reports/p1-native-qualification-v1.json'


def register():
    from . import native_detail
    graph=ROOT/'reports/allowed-training-graph-v1.json';assert read(graph)['status']=='complete'
    base=RANK/'specs/oa-2000000-N2-common-v3.json';b=read(base)
    fit=Path(b['output_dir'])/'fit_receipt.json';f=read(fit)
    pilot=ROOT/'reports/pilot-substrate-v1.json'
    core=REPO/'basemap/pumap/parametric_umap/core.py'
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-A-qualification-v1',created_utc=now(),
        source=bind(__file__),adapter=bind(native_detail.__file__),core=bind(core),
        campaign=bind(ROOT/'campaign.json'),parent=bind(fit),base=bind(base),
        model=dict(path=f['model_path'],sha256=f['model_sha256']),graph=bind(graph),pilot=bind(pilot),
        numerical_qualification='Native loss/optimizer/sampler core unchanged. Adapter changes only model and uses the same frozen parent for rank refresh in both arms. Compare128 uninterrupted with64+resume128 for flat and residual on4096 allowed training rows and a synthetic symmetric ring graph. Check exact frozen overview, zero initialization, switched/static equivalence, fixed-batch reload/reorder, finite gradients, identical rank-order hashes and sampler state.',
        timing_canary='One256-successful-update flat continuation on the full allowed training graph, horizon32768; no quality scoring or tuning. Full-support time and setup bound forecast both initial arms before production admission.',
        recipe=dict(learning_rate=.0001,horizon=32768,checkpoints=[16384,32768],
            optimizer='AdamW',betas=[.9,.999],eps=1e-8,weight_decay=.01,
            fp32_forward=True,use_amp=False,tf32=False,source_residency='native FP16 device cache for both arms',
            rank_window_fraction=.25,rank_refresh='original graph-epoch clock, coordinates from frozen parent in every arm',
            seed=2026102702,batch_size=16384,positive_pairs_per_update=1638,
            residual='768->512 SiLU->512 SiLU->2; last layer zero; per-axis training-derived bound*tanh',
            overview='exact frozen parent output with no arithmetic at level0',
            target='retained native binary UMAP pair objective with original fneg/tanh weighting'),
        decision='Qualification failure is engineering blocked, not a scientific rejection. Production requires a new immutable initial experiment contract plus a forecast fitting the remaining P1 initial/shared allocation.',
        output=str(OUT)))
    job=spec('p1-native-qualification-v1',MODULE+'.p1_qualification',['run'],threads=4,memory=24,
        seconds=600,gpu=True,disk=1.0,fit=True,outputs=[OUT],card='P1',experiment='BDS-P1-A-qualification-v1',
        registration=REG,sources=[__file__,native_detail.__file__,core,Path(__file__).with_name('common.py')])
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job)


def run():
    import gc
    import torch
    from . import native_detail as nd
    from experiments.scale_explained_20261026.dose_fit import model_state_sha
    start=time.monotonic();r=read(REG)
    for key in ['source','adapter','core']:checked(r[key])
    b=read(checked(r['base']));f=read(checked(r['parent']));p=read(checked(r['pilot']));g=read(checked(r['graph']))
    nd.setup(b['umap_vendor_site'])
    parent_state=torch.load(checked(r['model']),map_location='cpu',weights_only=False)['model_state_dict']
    bound=p['training_coordinate_calibration']['residual_per_axis_bound']
    folder=ROOT/'fits/p1-qualification-v1';folder.mkdir(exist_ok=False)
    x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')[:4096]
    src=np.repeat(np.arange(len(x),dtype=np.int32),4)
    dst=np.concatenate([[(i-2)%len(x),(i-1)%len(x),(i+1)%len(x),(i+2)%len(x)] for i in range(len(x))]).astype(np.int32)
    ep=folder/'qualification-edges.npz'
    np.savez(ep,sources=src,targets=dst,weights=np.ones(len(src),np.float32),n_nodes=np.asarray(len(x)))
    def params(rows,edges,horizon):
        kwargs=dict(f['binding']['constructor'])
        kwargs.update(learning_rate=.0001,lr_schedule='cosine',total_steps_estimate=horizon,
            n_epochs=int(np.ceil(horizon*1638/edges))+4,rankneg_window=int(round(rows*.25)),
            use_amp=False,gpu_resident_data=True,gpu_resident_vram_budget_gb=12.,weighted_edge_sampling=False)
        return kwargs
    def train(arm,features,edges,horizon,target,where,resume=None):
        torch.manual_seed(r['recipe']['seed']);torch.cuda.manual_seed_all(r['recipe']['seed'])
        with np.load(edges) as a:ne=len(a['sources'])
        model=nd.model_factory(arm,parent_state,bound)(**params(len(features),ne,horizon))
        hook=nd.SuccessfulCheckpoints(model,[target],stop_at=target if target<horizon else None)
        model._checkpoint_step_targets=hook
        t=time.monotonic()
        model.fit(features,precomputed_edges_path=str(edges),random_state=r['recipe']['seed'],
            verbose=False,checkpoint_dir=str(where),resume_from=str(resume) if resume else None)
        torch.cuda.synchronize();elapsed=time.monotonic()-t
        assert model._train_stats['positive_lr_optimizer_steps']==target and len(hook.hits)==1
        assert model._train_stats['amp_overflow_skips']==model._train_stats['nonfinite_gradient_skips']==model._train_stats['nonfinite_loss_skips']==0
        ck=where/f"ckpt-step{hook.hits[0]['attempted_step']}.pt"
        return model,ck,elapsed
    checks=[];sampling={};timings={}
    for arm in ['flat','residual']:
        whole,wholeck,seconds=train(arm,x,ep,128,128,folder/(arm+'-whole'))
        final={k:v.cpu().clone() for k,v in whole.model.state_dict().items()}
        predictions=nd.fixed_forward(whole.model,x[:32])
        if arm=='residual':
            overview=nd.fixed_forward(whole.model,x[:32],level=0)
            np.testing.assert_array_equal(overview,nd.fixed_forward(whole.model.overview,x[:32]))
            assert model_state_sha(whole.model.overview)==f['trained_state_sha256']
            # The switched one-level function is exactly the static residual.
            xx=torch.from_numpy(np.asarray(x[:32])).cuda()
            with torch.no_grad():
                a=whole.model(xx,1)
                z=whole.model.overview(xx)+bound*torch.tanh(whole.model.residual(xx))
            assert torch.equal(a,z)
        np.testing.assert_array_equal(predictions[[17,0,31]],nd.fixed_forward(whole.model,x[[17,0,31]]))
        c=torch.load(wholeck,map_location='cpu',weights_only=False)
        sampling[arm]=dict(rank_orders=whole.rank_refresh_identity,
            loader_rng_sha=hashlib.sha256(c['loader_gen'].numpy().tobytes()).hexdigest(),
            attempted=c['train_stats']['attempted_batches'],positive_updates=128)
        del whole,c;gc.collect();torch.cuda.empty_cache()
        prefix,prefixck,_=train(arm,x,ep,128,64,folder/(arm+'-prefix'))
        del prefix;gc.collect();torch.cuda.empty_cache()
        resumed,_,_=train(arm,x,ep,128,128,folder/(arm+'-resumed'),prefixck)
        assert all(torch.equal(v,resumed.model.state_dict()[k].cpu()) for k,v in final.items())
        np.testing.assert_array_equal(predictions,nd.fixed_forward(resumed.model,x[:32]))
        checks.append(arm+': exact128 versus64+64 weights, inference, finite updates and fixed-context request replay')
        timings[arm]=seconds
        del resumed,final;gc.collect();torch.cuda.empty_cache()
    assert sampling['flat']==sampling['residual']
    checks.append('flat/residual positive-attempt clock, complete rank-order hashes and sampler RNG identical')
    # Prove zero initialization independently of successful learning.
    model=nd.model_factory('residual',parent_state,bound)(**params(len(x),len(src),128));model._init_model(x.shape[1])
    np.testing.assert_array_equal(nd.fixed_forward(model.model,x[:32]),nd.fixed_forward(model.model,x[:32],level=0))
    checks.append('zero residual equals exact overview; switched/static identity preserved')
    del model;gc.collect();torch.cuda.empty_cache()
    allowed=np.load(checked(g['parent_positions']))
    full=nd.SelectedNormalized(b['inputs']['train_vectors'],allowed)
    canary,canaryck,seconds=train('flat',full,checked(g['edges']),32768,256,folder/'full-support-canary')
    stats=dict(canary._train_stats);setup=float(getattr(canary,'_setup_seconds',0))
    train_seconds=float(time.perf_counter()-canary._train_t0)
    # Include measured checkpoint/rank refresh overhead; factor2 absorbs early
    # throughput noise. A production run must still fit independent hard caps.
    forecast=max(0,seconds-setup)*32768/256*2+setup+120
    immutable(OUT,dict(status='passed',experiment_id='BDS-P1-A-qualification-v1',registration=bind(REG),
        checks=checks,sampling=sampling,small_fit_seconds=timings,
        full_support_canary=dict(rows=len(full),successful_updates=256,fit_seconds=seconds,
            setup_seconds=setup,training_wall_seconds=train_seconds,stats=stats,checkpoint=bind(canaryck)),
        conservative_per_arm_seconds=forecast,
        forecast_scope='Full-support flat256 timing scaled128x with2x margin plus setup120seconds; native residual compute differs and must use a separate production bound. No scientific quality score.',
        overview_identity=True,switched_static_equivalence=True,predecessor_confirmation_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(json.dumps(dict(status='passed',checks=len(checks),forecast_per_arm_seconds=forecast)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
