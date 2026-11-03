"""Bounded, training/calibration-only operational qualification; no selection."""
from .common import *
import sys
import time
import shutil
import numpy as np
from .sources import Source


def reader(ds, revision='v2'):
    from threadpoolctl import threadpool_info
    start=time.monotonic();source=Source(ds);role=source.role('train_A_2000000')
    assert len(role)==2000000
    positions=np.argsort(role.rows[:40000],kind='stable')
    timings=[];digest=hashlib.sha256()
    for pos in [positions[:20000],positions[20000:]]:
        t=time.monotonic();x=role[pos];timings.append(time.monotonic()-t)
        assert np.isfinite(x).all() and np.max(abs(np.linalg.norm(x,axis=1)-1))<1e-6
        digest.update(np.asarray(pos,dtype=np.int64).tobytes());digest.update(x.tobytes())
    libraries=threadpool_info();assert all(p['num_threads']==1 for p in libraries),libraries
    immutable(ROOT/'reports'/f'qualification-reader-{ds}-{revision}.json',dict(status='complete',dataset=ds,
        source_role=source.roles['records']['train_A_2000000'],rows_read=40000,pca_verified_rows=source.verified_rows,
        normalized_panel_sha256=digest.hexdigest(),two_steady_windows_seconds=timings,
        source_read_seconds=source.read_seconds,pca_seconds=source.pca_seconds,
        libraries=libraries,source=bind(__file__),reader=bind(RUNTIME/'sources.py'),
        elapsed_seconds=time.monotonic()-start,scope='First40000 training-role rows only. Source PCA bytes gated against frozen per-row digests. Not a full2M liveness measurement.',completed_utc=now()))
    source.close()


def resume(revision='v2'):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic()
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch,gc
    from threadpoolctl import threadpool_info
    from experiments.universality_capacity_20261028 import observed_training,rank_core
    from experiments.scale_explained_20261026.dose_fit import controlled_config,model_state_sha
    from experiments.scale_explained_20261026.common_horizon import equality
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(26*GIB/torch.cuda.get_device_properties(0).total_memory)
    folder=ROOT/'phase-a'/('qualification-'+revision);folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(271028);x=rng.normal(size=(8192,768)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    src=np.repeat(np.arange(8192,dtype=np.int32),16);dst=(src+np.tile(np.arange(1,17,dtype=np.int32),8192))%8192
    edges=folder/'fixture-edges.npz';np.savez(edges,sources=src,targets=dst,n_nodes=np.int64(8192))
    states={};checkpoints={};records={};retired=[];identity=dict(fixture='SB-A-qualification-'+revision,rows=8192,seed=42)
    def retire(p):
        retired.append(dict(**bind(p),bytes=p.stat().st_size,reason='Owned synthetic fixture; last named consumer has validated its contents.'))
        p.unlink()
    for name in ['plain','observed','prefix','resumed']:
        out=folder/name;out.mkdir(exist_ok=True)
        policy=dict(clock='successful_updates',refresh_period=32,rank_seed_base=271028,repulsion_scale=.5**.75,checkpoint_period=64)
        if name=='prefix':policy['segment_stop_updates']=64
        callbacks=[]
        evaluator=observed_training.CurveEvaluator(PREV/'data/openalex/learning-panels-v2/complete.json',out/'curves') if name=='observed' else None
        def callback(model,u):
            callbacks.append(u)
            if evaluator:evaluator(model,u)
        observation=dict(curve_updates=[64,128],export_updates=[64,128],checkpoint_dir=str(out),model_dir=str(out),curve_callback=callback)
        cls=rank_core.factory(policy,identity) if name=='plain' else observed_training.factory(policy,identity,observation)
        kwargs=dict(controlled_config(8192,len(src),2,768,target_updates=128)['kwargs'],hidden_dim=2048,
                    gpu_resident_data=True,gpu_resident_vram_budget_gb=24)
        torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=cls(**kwargs);model.require_graph_manifest=False
        original=checkpoints['prefix'] if name=='resumed' else None;t=time.monotonic()
        model.fit(x,precomputed_edges_path=str(edges),random_state=42,checkpoint_every_epochs=0,checkpoint_dir=str(out),
                  resume_from=str(original) if original else None,verbose=False)
        steps=64 if name=='prefix' else 128;s=model._train_stats;assert s['positive_lr_optimizer_steps']==steps
        states[name]={k:v.detach().cpu().clone() for k,v in model.model.state_dict().items()}
        checkpoints[name]=max(out.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]))
        if name!='plain':
            full,tail=divmod(steps,(len(src)+1637)//1638);expected=full*len(src)+tail*1638
            assert s['uc_positive_pair_events']==expected and s['uc_negative_pair_events']==steps*14746
            for k,c in s['uc_exposure'].items():assert int(c.sum())==s['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
            loaded=ParametricUMAP.load(str(out/f'model-u{steps}.pt'),device='cuda')
            assert model_state_sha(loaded.model)==model_state_sha(model.model);del loaded
        records[name]=dict(updates=steps,initial_state_sha256=model.init_state_sha256,final_state_sha256=model_state_sha(model.model),
                           elapsed_seconds=time.monotonic()-t,callbacks=callbacks,checkpoint=bind(checkpoints[name]))
        del model;gc.collect();torch.cuda.empty_cache()
        # Stream retention: plain needs only its captured weight tensors; the
        # other arms need only their final full states for the equality test.
        for p in sorted(out.glob('ckpt-step*.pt')):
            if name=='plain' or p!=checkpoints[name]:retire(p)
        for p in sorted(out.glob('model-u*.pt')):retire(p)
    equality(states['plain'],states['observed']);equality(states['plain'],states['resumed'])
    a=torch.load(checkpoints['observed'],map_location='cpu',weights_only=False);b=torch.load(checkpoints['resumed'],map_location='cpu',weights_only=False)
    fields=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm','loader_pos_idx','loader_batch_no',
            'loader_rank_of_node','loader_node_at_rank','rankneg_scale','mn_gen','dens_gen','hold_gen','replay_gen','deriv_gen']
    for key in fields:equality(a[key],b[key])
    equality(a['train_stats']['uc_exposure'],b['train_stats']['uc_exposure'])
    assert len({r['initial_state_sha256'] for r in records.values()})==1
    libraries=threadpool_info();assert all(p['num_threads']==1 for p in libraries),libraries
    retired += [dict(**bind(p),bytes=p.stat().st_size,reason='All synthetic qualification consumers completed; entire fixture retired.') for p in folder.rglob('*') if p.is_file()]
    result=dict(status='complete',experiment_id='SB-A-qualification-'+revision,records=records,
        bitwise_observation_weights_equal=True,bitwise_resume_weights_equal=True,exposure_resume_equal=True,resume_equal_fields=fields,
        inference_reload_exact=True,curve_rng_preserved=True,libraries=libraries,
        scratch_retired_after_validation=retired,scope='Synthetic8192x768 wide2048 fullbatch16384; actual2M liveness and long-run rate remain unmeasured.',
        source=bind(__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    immutable(ROOT/'reports'/('qualification-resume-'+revision+'.json'),result)
    # Only this owned, reconstructible fixture; receipts identify every removed file.
    shutil.rmtree(folder)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
