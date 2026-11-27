"""Reviewed finalization after an attempt plan exhausted below its fixed horizon."""
from .common import *
from . import fits
from .jobs import spec,enqueue
import sys,time,copy

REG=ROOT/'registrations/operations-openalex-coverage-attempt-allowance-v1.json'
QUAL=ROOT/'reports/attempt-allowance-qualification-v1.json'
CELL='openalex-coverage1000000-w1024-d2-s42'
FAILED='11-fit-openalex-coverage1000000-w1024-d2-s42-resume-v2-enrollment-v2-archive-order-v1'
JOB='11-fit-openalex-coverage-finalize-v1'


def factory(original,checkpoint,identity,epochs,horizon):
    def build(policy,actual_identity,observation):
        assert actual_identity==identity
        Base=original(policy,identity,observation)
        class Extended(Base):
            def __init__(self,**kwargs):
                assert kwargs['n_epochs']==epochs and kwargs['total_steps_estimate']==horizon
                assert kwargs.get('lr_schedule')=='cosine'
                super().__init__(**dict(kwargs,n_epochs=epochs+1))
            def _prepare_edge_list_training(self,*args,**kwargs):
                result=super()._prepare_edge_list_training(*args,**kwargs)
                self._attempt_allowance_loader_length=len(result[1])
                return result
            def fit(self,X,*args,**kwargs):
                assert not kwargs.get('resume_from')
                result=super().fit(X,*args,**dict(kwargs,resume_from=str(checkpoint)))
                s=self._train_stats
                assert s['positive_lr_optimizer_steps']==horizon and s['lr_horizon']==horizon
                # The core restores the checkpoint's historical planned-loop
                # counter. Preserve that counter and separately name the new
                # allowance; do not misreport it as the effective loop bound.
                s['execution_attempt_allowance']=dict(original_epochs=epochs,actual_epochs=epochs+1,
                    original_planned_loop_iters=s['planned_loop_iters'],
                    actual_planned_loop_iters=self._attempt_allowance_loader_length*(epochs+1),
                    successful_update_horizon=horizon)
                return result
        return Extended
    return build


def qualify():
    from basemap.run_controller import require_active_lease
    require_active_lease();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch,numpy as np,gc
    from experiments.universality_capacity_20261028 import observed_training
    from experiments.scale_explained_20261026.dose_fit import controlled_config,model_state_sha
    from experiments.scale_explained_20261026.common_horizon import equality
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic();folder=ROOT/'data/attempt-allowance-fixture-v1';folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(301004);x=rng.normal(size=(8192,768)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    src=np.repeat(np.arange(8192,dtype=np.int32),16);dst=(src+np.tile(np.arange(1,17,dtype=np.int32),8192))%8192
    edges=folder/'edges.npz';np.savez(edges,sources=src,targets=dst,n_nodes=np.int64(8192))
    identity=dict(fixture='attempt-allowance-v1',rows=8192,horizon=128,seed=42)
    records={};checkpoints={}
    for name in ('reference','prefix','continued'):
        out=folder/name;out.mkdir()
        policy=dict(clock='successful_updates',refresh_period=32,rank_seed_base=271028,repulsion_scale=.5**.75,checkpoint_period=64)
        if name=='prefix':policy['segment_stop_updates']=64
        observation=dict(curve_updates=[64,128],export_updates=[64,128],checkpoint_dir=str(out),model_dir=str(out))
        build=observed_training.factory if name!='continued' else factory(observed_training.factory,checkpoints['prefix'],identity,1,128)
        cls=build(policy,identity,observation)
        kwargs=dict(controlled_config(8192,len(src),2,768,target_updates=128)['kwargs'],hidden_dim=128,
            n_epochs=2 if name=='reference' else 1,gpu_resident_data=True,gpu_resident_vram_budget_gb=24)
        torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=cls(**kwargs);model.require_graph_manifest=False
        model.fit(x,precomputed_edges_path=str(edges),random_state=42,checkpoint_every_epochs=0,checkpoint_dir=str(out),verbose=False)
        updates=64 if name=='prefix' else 128;s=model._train_stats;assert s['positive_lr_optimizer_steps']==updates
        assert s['nonfinite_loss_skips']==s['nonfinite_gradient_skips']==0
        for k,v in s['uc_exposure'].items():assert int(v.sum())==s['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
        checkpoints[name]=max(out.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]))
        records[name]=dict(checkpoint=bind(checkpoints[name]),weights=model_state_sha(model.model),
            updates=updates,actual_epochs=model.n_epochs,stats=observed_training.clean({k:v for k,v in s.items() if k!='uc_exposure'}))
        del model;gc.collect();torch.cuda.empty_cache()
    a,b=[torch.load(checkpoints[k],map_location='cpu',weights_only=False) for k in ('reference','continued')]
    keys=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm','loader_pos_idx',
          'loader_batch_no','loader_rank_of_node','loader_node_at_rank','rankneg_scale']
    for key in keys:equality(a[key],b[key])
    equality(a['train_stats']['uc_exposure'],b['train_stats']['uc_exposure'])
    for key in ('positive_lr_optimizer_steps','lr_used_sum','lr_used_count','amp_overflow_skips','uc_curves_done'):
        equality(a['train_stats'][key],b['train_stats'][key])
    equality(a['train_stats']['rank_sampling_control']['refreshes'],b['train_stats']['rank_sampling_control']['refreshes'])
    for key in ('clock','refresh_period','rank_seed_base','repulsion_scale'):
        equality(a['train_stats']['rank_sampling_control']['policy'][key],b['train_stats']['rank_sampling_control']['policy'][key])
    assert records['reference']['weights']==records['continued']['weights']
    assert a['epoch']==b['epoch']==1
    immutable(QUAL,dict(status='passed',registration=bind(REG),records=records,exact_state_fields=keys,
        epoch_boundary_crossed=True,exposure_and_successful_lr_sequence_equal=True,
        scope='One-epoch prefix at64 resumes into two-epoch allowance to128 and exactly matches a two-epoch uninterrupted fixture, including optimizer/scaler/RNG/loader/exposure. Synthetic qualification, not scientific replication or a forced-overflow test.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    import torch
    from .scheduler_v3 import admission_lock,alive,charged_cpu_seconds
    torch.set_num_threads(1);folder=ROOT/'jobs'/FAILED;receipt=read(folder/'receipt.json');old=read(folder/'spec.json')
    assert receipt['status']=='failed' and receipt['returncode']==1
    log=(folder/'stdout.log').read_text()
    assert 'exhausted its 650936-iter plan with only 650661/650874 positive-LR updates' in log
    assert not alive(read(folder/'state.json').get('child',{}))
    out=SECONDARY/'fits'/CELL;identity=read(out/'identity.json');parent=checked(identity['registration']);science=read(parent)
    assert not (out/'fit.json').exists()
    original=out/'ckpt-step650000.pt';ck=torch.load(original,map_location='cpu',weights_only=False);stats=ck['train_stats']
    assert ck['step_checkpoint'] and ck['card012_identity']==identity and ck['config']['n_epochs']==44
    assert stats['positive_lr_optimizer_steps']==stats['uc_last_counted_update']==650000
    assert stats['amp_overflow_skips']==275 and stats['nonfinite_loss_skips']==stats['nonfinite_gradient_skips']==0
    fields=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm','loader_pos_idx',
        'loader_batch_no','loader_rank_of_node','loader_node_at_rank','rankneg_scale','train_stats']
    assert all(k in ck for k in fields)
    for k,v in stats['uc_exposure'].items():assert int(v.sum())==stats['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
    retained=ROOT/'resume-inputs'/CELL/'attempt-allowance-v1-650000.pt.input'
    retained.parent.mkdir(parents=True,exist_ok=True)
    if not retained.exists():os.link(original,retained)
    assert sha(retained)==sha(original)
    exports=[bind(p) for p in sorted([*out.glob('model-u*.pt'),*(out/'curves').glob('*')]) if p.is_file()]
    from experiments.scale_explained_20261026 import common_horizon
    sources=list(dict.fromkeys([str(__file__),str(common_horizon.__file__),*[b['path'] for b in science['sources']]]))
    for b in science['sources']:checked(b)
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        v=read(p);j=read(p.parent/'spec.json');terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    forecast=dict(new_cpu_core_hours_bound=940*5/3600,new_gpu_stage_hours_bound=940/3600,
        campaign_cpu_core_hours_full_enrolled_bound=(cpu+940*5)/3600,campaign_gpu_stage_hours_full_enrolled_bound=(gpu+940)/3600,
        fixture_seconds=300,finalization_seconds=600,fixture_disk_gib=.12,finalization_new_disk_gib=.45,
        start_successful_updates=650000,target_successful_updates=650874,
        replayed_after_checkpoint_updates=661,remaining_updates_from_checkpoint=874,
        note='Failed suffix is charged and discarded; resume latest full checkpoint. 600s covers874 updates at degraded16/s plus setup/closure. One extra graph epoch gives14794 additional attempts; successful horizon and LR schedule remain650874.')
    assert forecast['campaign_cpu_core_hours_full_enrolled_bound']<232 and forecast['campaign_gpu_stage_hours_full_enrolled_bound']<24
    replacements=[]
    for p in (ROOT/'queue').glob('*.json'):
        item=read(p)
        if not any(v.get('path')==str(folder/'receipt.json') and v.get('status')=='complete' for v in item['dependencies']):continue
        j=read(checked(item['spec']));assert not (ROOT/'jobs'/j['id']/'receipt.json').exists()
        state=ROOT/'jobs'/j['id']/'state.json'
        if state.exists():assert not alive(read(state).get('child',{}))
        name='05-archive-openalex-coverage-finalize-v1' if '-archive-' in j['id'] else '12-project-openalex-coverage-finalize-v1'
        replacements.append((p,item,j,name))
    assert len(replacements)==2
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-coverage-attempt-allowance-v1',created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),scientific_registration=bind(parent),sources=[bind(p) for p in sources],
            failed_job=bind(folder/'receipt.json'),failed_stdout=bind(folder/'stdout.log'),identity=bind(out/'identity.json'),
            checkpoint=bind(retained),complete_state_fields=fields,preexisting_scientific_exports=exports,forecast=forecast,
            cause='44 graph epochs allowed650936 attempts, only62 above650874 successful updates.275 AMP skips left650661 updates. Model invalid-loss/gradient counts stayedzero. This is attempt allowance, not convergence evidence.',
            changed='Execution-only: constructor n_epochs44→45, exact-state resume from650000. Fixed650874 successful-update horizon, LR function, graph, sampler, refresh clock, initialization and scientific gates remain unchanged. Original failed suffix661 updates is charged and replayed.',
            qualification='A small full-batch numerical fixture crosses an epoch boundary and must match uninterrupted final weights, optimizer/scaler/RNG/loader states, exposure and successful-update LR sequence exactly before production.',
            stopping='One reviewed600second finalization after300second qualification. Another failure remains unresolved and does not trigger unchanged retries. Original campaigndeadline/caps stayfixed; all costs charged.',
            dependency_changes=[dict(old=j['id'],new=name) for p,item,j,name in replacements]))
        q=spec('07-attempt-allowance-qualification-v1',MODULE+'.attempt_allowance',['qualify'],threads=4,memory=8,seconds=300,disk=.12,gpu=True,
            outputs=[QUAL],card='U0',experiment='UC-B2-coverage-attempt-allowance-v1',registration=REG,sources=sources,category='diagnostic')
        q['priority']=4;q['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(q)
        j=spec(JOB,MODULE+'.attempt_allowance',['run'],threads=4,memory=old['memory_gib'],seconds=600,disk=.45,gpu=True,fit=True,
            outputs=old['expected_outputs'],card=old['card'],experiment='UC-B2-coverage-attempt-allowance-v1',registration=REG,sources=sources)
        j['priority']=5;j['env']=q['env'];enqueue(j,[dict(path=str(QUAL),status='passed')])
        for p,item,oldjob,name in replacements:
            os.replace(p,ROOT/'retired-queue'/p.name)
            successor=dict(oldjob,id=name)
            deps=[dict(v,path=str(ROOT/'jobs'/JOB/'receipt.json')) if v.get('path')==str(folder/'receipt.json') and v.get('status')=='complete' else v for v in item['dependencies']]
            enqueue(successor,deps)
        immutable(ROOT/'reports/coverage-attempt-allowance-admission-v1.json',dict(status='complete',registration=bind(REG),forecast=forecast,created_utc=now()))
    print(json.dumps(forecast,indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    qualification=read(QUAL)
    assert qualification['status']=='passed' and qualification['registration']==bind(REG)
    assert read(checked(r['failed_job']))['status']=='failed'
    parent=checked(r['scientific_registration']);identity=read(checked(r['identity']));checkpoint=checked(r['checkpoint'])
    for b in r['preexisting_scientific_exports']:checked(b)
    original_factory=fits.observed_training.factory;original_immutable=fits.immutable
    out=SECONDARY/'fits'/CELL
    def record(target,value):
        if Path(target)==out/'fit.json':
            for b in r['preexisting_scientific_exports']:checked(b)
            nominal=copy.deepcopy(value['recipe']);recipe=copy.deepcopy(nominal)
            assert nominal['n_epochs']==nominal['kwargs']['n_epochs']==value['constructor']['n_epochs']==44
            recipe['n_epochs']=recipe['kwargs']['n_epochs']=45
            value=dict(value,recipe=recipe,constructor=dict(value['constructor'],n_epochs=45),
                execution_attempt_allowance=dict(registration=bind(REG),qualification=bind(QUAL),checkpoint=r['checkpoint'],
                    nominal_recipe=nominal,failed_job=r['failed_job'],successful_updates_added=874,
                    discarded_suffix_successful_updates_charged=661,preexisting_scientific_exports_unchanged=True),
                fit_seconds_scope='Finalization segment only. All original/failed/continuation GPU and CPU work, including replayed suffix, is charged separately. Exposure and scientific update horizon describe the completed retained trajectory.')
        original_immutable(target,value)
    fits.observed_training.factory=factory(original_factory,checkpoint,identity,44,650874);fits.immutable=record
    try:fits.run(CELL,str(parent))
    finally:fits.observed_training.factory=original_factory;fits.immutable=original_immutable


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
