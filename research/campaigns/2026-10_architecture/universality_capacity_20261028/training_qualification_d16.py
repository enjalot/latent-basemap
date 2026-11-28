"""Bitwise observation/resume controls before any scientific fit admission."""
from .common import *
from .jobs import spec,enqueue
from . import observed_training,rank_core
import sys,time
import numpy as np

REG=ROOT/'registrations/U0-training-observation-d16-v1.json'

def register():
    from experiments.scale_explained_20261026 import dose_fit
    inputs=[__file__,observed_training.__file__,rank_core.__file__,dose_fit.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/datasets/edge_list_dataset.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U0-training-observation-d16-v1',campaign=bind(ROOT/'campaign.json'),source=bind(__file__),sources=[bind(p) for p in inputs],created_utc=now(),
        repair='Correct the fixture assertion to count the final 32-positive partial batch each 81-update graph epoch; the actual sampler observations and training are unchanged.',
        question='Do exposure/curve observations and genuine mid-epoch resumption preserve the exact optimizer trajectory?',
        fixture='16D output:8192normalizedsynthetic768Drows,16cyclicedgesperrow;medium2048architecture,full16384batch,128successfulupdates. Plaincontrolledrank,observedfull,observed64prefixand64to128resume. Sameinitialtensors,optimizer/scheduler/scaler/RNGstatesandfinalweightsrequired.',
        observation='Successful positive/negative endpointcounts fromactualsamplerIDs,includingpartiallastbatches;failedAMPattemptsseparate. IntegerscattercountsandreadoutsmustnotadvanceRNGs. Checkpointsexport fulloptimizer/RNG/loaderstate plus observationstate. Rollingoldcheckpointsretiredonlyafternewercompleteoneexists.',
        qualification='Exacthistogramtotals,curveboundarycounts,canonicalinferenceexportreload;realcalibrationpanelscallbackexecutedonceat64and128withoutalteringweights. Negative-rankdiagnostics fixedstride; testedbelowits4096productioncadence.',
        forecast=dict(gpu_stage_hours_bound=.5,cpu_core_hours_bound=2.5,host_gib=14,disk_gib=3)))
    j=spec('07d-training-observation-d16',MODULE+'.training_qualification_d16',['run'],threads=4,memory=14,seconds=1800,gpu=True,disk=3,
        outputs=[ROOT/'reports/training-observation-d16-v1.json'],card='U0',experiment='UC-U0-training-observation-d16-v1',registration=REG,sources=inputs,category='preparation')
    j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(j,[dict(path=str(ROOT/'reports/measurements-v3.json'),status='complete'),dict(path=str(ROOT/'data/openalex/learning-panels-v2/complete.json'),status='complete')])


def run():
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch,gc
    from experiments.scale_explained_20261026.dose_fit import controlled_config,model_state_sha
    from experiments.scale_explained_20261026.common_horizon import equality
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=ROOT/'data/training-qualification-d16-v1';folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(271028);x=rng.normal(size=(8192,768)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    src=np.repeat(np.arange(8192,dtype=np.int32),16);dst=(src+np.tile(np.arange(1,17,dtype=np.int32),8192))%8192
    edges=folder/'fixture-edges.npz';np.savez(edges,sources=src,targets=dst,n_nodes=np.int64(8192))
    states={};ckpts={};records={};identity=dict(fixture='UC-U0-observation-d16-v1',rows=8192,seed=42)
    for name in ['plain','observed','prefix','resumed']:
        out=folder/name;out.mkdir(exist_ok=True)
        policy=dict(clock='successful_updates',refresh_period=32,rank_seed_base=271028,repulsion_scale=.5**.75,checkpoint_period=64)
        if name=='prefix':policy['segment_stop_updates']=64
        callbacks=[]
        evaluator=observed_training.CurveEvaluator(ROOT/'data/openalex/learning-panels-v2/complete.json',out/'curves') if name=='observed' else None
        def callback(model,u):
            callbacks.append(u)
            if evaluator:evaluator(model,u)
        config=dict(curve_updates=[64,128],export_updates=[64,128],checkpoint_dir=str(out),model_dir=str(out),curve_callback=callback)
        cls=rank_core.factory(policy,identity) if name=='plain' else observed_training.factory(policy,identity,config)
        kwargs=dict(controlled_config(8192,len(src),2,768,target_updates=128)['kwargs'],gpu_resident_data=True,gpu_resident_vram_budget_gb=24)
        kwargs['n_components']=16
        torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=cls(**kwargs);model.require_graph_manifest=False
        resume=ckpts['prefix'] if name=='resumed' else None
        model.fit(x,precomputed_edges_path=str(edges),random_state=42,checkpoint_every_epochs=0,checkpoint_dir=str(out),resume_from=str(resume) if resume else None,verbose=False)
        steps=64 if name=='prefix' else 128;assert model._train_stats['positive_lr_optimizer_steps']==steps
        states[name]={k:v.detach().cpu().clone() for k,v in model.model.state_dict().items()}
        ckpts[name]=max(out.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]))
        s=model._train_stats
        if name!='plain':
            assert s['uc_last_counted_update']==steps
            batches_per_epoch=(len(src)+1637)//1638
            full_epochs,tail=divmod(steps,batches_per_epoch)
            expected_positive_events=full_epochs*len(src)+tail*1638
            assert s['uc_positive_pair_events']==expected_positive_events and s['uc_negative_pair_events']==steps*(16384-1638)
            for k,c in s['uc_exposure'].items():assert int(c.sum())==s['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
            exported=out/f'model-u{steps}.pt';loaded=ParametricUMAP.load(str(exported),device='cuda');assert model_state_sha(loaded.model)==model_state_sha(model.model);del loaded
        records[name]=dict(updates=steps,initial_weights_sha256=model.init_state_sha256,final_weights_sha256=model_state_sha(model.model),callbacks=callbacks,checkpoint=bind(ckpts[name]))
        del model;gc.collect();torch.cuda.empty_cache()
    equality(states['plain'],states['observed']);equality(states['plain'],states['resumed'])
    a=torch.load(ckpts['observed'],map_location='cpu',weights_only=False);b=torch.load(ckpts['resumed'],map_location='cpu',weights_only=False)
    keys=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm','loader_pos_idx','loader_batch_no','loader_rank_of_node','loader_node_at_rank','rankneg_scale','mn_gen','dens_gen','hold_gen','replay_gen','deriv_gen']
    for key in keys:equality(a[key],b[key])
    equality(a['train_stats']['uc_exposure'],b['train_stats']['uc_exposure'])
    assert len({v['initial_weights_sha256'] for v in records.values()})==1
    immutable(ROOT/'reports/training-observation-d16-v1.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),records=records,
        bitwise_observation_weights_equal=True,bitwise_resume_weights_equal=True,resume_equal_fields=keys,exposure_resume_equal=True,full_batch16384=True,
        fitted_calibration_curve_callback_rng_preserved=True,source_graph_optout='Syntheticfixtureonly;productionrequirescontentboundmanifestandfullinputSHA.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
