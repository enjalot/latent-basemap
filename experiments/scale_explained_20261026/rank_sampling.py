"""Registered controls for support, absolute rank window and refresh clock."""
from .common import *
from .jobs import enqueue, spec as job_spec
from . import dose_fit, rank_sampling_core
import ast
import copy
import difflib
import gc
import sys
import time
import numpy as np

REG=ROOT/'registrations/rank-sampling-controls-v1.json'
QUAL=ROOT/'reports/rank-sampling-controls-qualification-v1.json'
CORE=REPO/'basemap/pumap/parametric_umap/core.py'
UPDATES=323102
PERIOD=29813
SCALE=0.5**0.75


def controlled_recipe(value,*args,**kwargs):
    recipe=dose_fit.controlled_config(*args,**kwargs)
    recipe['kwargs']['rankneg_window']=int(value['rank_control']['window'])
    recipe['recipe_id']='scale-explained-rank-sampling-controls-v1'
    recipe['rank_sampling_control']=value['rank_control']
    return recipe


def model_factory(value,path):
    identity=dict(spec=bind(path),adapter=bind(__file__),sampling_core=bind(rank_sampling_core.__file__),
        training_core=bind(CORE),graph_receipt=bind(value['edges_receipt_path']))
    return rank_sampling_core.factory(value['rank_control'],identity)


def adapted_run():
    tree=ast.parse(Path(dose_fit.__file__).read_text())
    original=ast.unparse(next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='run'))
    changed=original
    for before,after in [
        ('from basemap.pumap.parametric_umap.core import ParametricUMAP','ParametricUMAP = _rank_factory(spec, spec_file)'),
        ('recipe = controlled_config(', 'recipe = _controlled_recipe(spec, '),
        ("checkpoint_dir.glob('ckpt-epoch*.pt')", "checkpoint_dir.glob('ckpt-step*.pt')"),
        ("p.stem.split('epoch')[1]", "p.stem.split('step')[1]"),
    ]:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after)
    marker='binding_sha = hashlib.sha256('
    assert changed.count(marker)==1
    changed=changed.replace(marker,
        "contract['rank_sampling_control'] = {'spec': _control_bind(spec_file), 'registration': _control_bind(_control_reg), 'qualification': _control_bind(_control_qual), 'sampling_core': _control_bind(_sampling_core), 'policy': spec['rank_control']}\n        "+marker)
    namespace=dict(dose_fit.__dict__)
    namespace.update(__file__=__file__,_rank_factory=model_factory,_controlled_recipe=controlled_recipe,
        _control_bind=bind,_control_reg=REG,_control_qual=QUAL,_sampling_core=rank_sampling_core.__file__)
    exec(compile(ast.parse(changed),__file__+':qualified-adapter','exec'),namespace)
    return namespace['run'],dict(parent=bind(dose_fit.__file__),adapter=bind(__file__),
        sampling_core=bind(rank_sampling_core.__file__),
        parent_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        diff=''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),
            fromfile='dose_fit.run',tofile='rank_sampling.run')))


def register():
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    assert read(ROOT/'registrations/support-update-factorial-v1.json')['core']==bind(CORE)
    cells=[]
    for key,n,window,clock in [
        ('n2m-w500k-step',2000000,500000,'successful_updates'),
        ('n4m-w500k-step',4000000,500000,'successful_updates'),
        ('n4m-w1000k-step',4000000,1000000,'successful_updates'),
        ('n4m-w1000k-epoch',4000000,1000000,'epoch'),
    ]:
        original=RANK/'specs'/f'oa-{n}-N2-common-v3.json'
        value=copy.deepcopy(read(original));name='oa-rank-'+key+'-u323102-s42-v1'
        policy=dict(clock=clock,window=window,refresh_period=PERIOD,rank_seed_base=20261026,
                    repulsion_scale=SCALE,checkpoint_period=100000)
        value.update(dataset=name,output_dir=str(ROOT/'fits'/name),target_updates=UPDATES,
            expected_horizon_updates=UPDATES,checkpoint_every_epochs=0,rank_control=policy)
        value['roles'].pop('projection')
        path=ROOT/'specs'/(name+'.fit.json');immutable(path,value)
        edge_count=read(value['edges_receipt_path'])['edge_count']
        recipe=controlled_recipe(value,n,edge_count,2,768,target_updates=UPDATES)
        native=dose_fit.controlled_config(n,edge_count,2,768,target_updates=UPDATES)
        changes=[k for k in recipe['kwargs'] if recipe['kwargs'][k]!=native['kwargs'][k]]
        assert changes==(['rankneg_window'] if n==4000000 and window==500000 else [])
        assert recipe['runtime_positive_rows_per_update']==1638
        cells.append(dict(key=key,name=name,support=n,updates=UPDATES,policy=policy,reuse=False,
            fit_spec=bind(path),fit_receipt_path=str(Path(value['output_dir'])/'fit_receipt.json'),
            original_spec=bind(original),role_audit=audit_spec_contract(value),recipe=recipe,
            changed_constructor_keys=changes))
    original2=read(checked(cells[0]['original_spec']));original4=read(checked(cells[1]['original_spec']))
    small=np.load(original2['roles']['train']['ids']);large=np.load(original4['roles']['train']['ids'],mmap_mode='r')
    np.testing.assert_array_equal(small,large[:len(small)])
    for role in ['dev_queries','ref_heldout']:assert original2['roles'][role]==original4['roles'][role]
    edges=read(original2['edges_receipt_path'])['edge_count']
    assert int(np.ceil(edges/1638))==PERIOD
    immutable(REG,dict(status='registered',source=bind(__file__),sampling_core=bind(rank_sampling_core.__file__),
        training_core=bind(CORE),adaptation=adapted_run()[1],cells=cells,
        question='Separate support size, absolute hard-negative rank window and rank-refresh cadence at the same completed cosine update budget.',
        contrasts=['n4m-w500k-step minus n2m-w500k-step: support at fixed window/clock/force',
            'n4m-w1000k-step minus n4m-w500k-step: window at fixed support/clock/force',
            'n4m-w1000k-epoch minus n4m-w1000k-step: refresh clock at fixed support/window/force',
            'n4m-w1000k-epoch minus original n4m-u323102: isolated rank RNG policy, descriptive'],
        primary='B15 exact recall on unchanged development4096 against heldout1M; all six budgets, inverse tails, source-distance excess, density and costs accompany it.',
        inference='Ten thousand paired identity-family draws.95% and98.33333333333333% intervals for three primary contrasts; fourth and other metrics descriptive. One initialization seed; no universal sample-size law.',
        fixed=dict(successful_updates=UPDATES,cosine_horizon=UPDATES,batch_size=16384,positive_pairs_per_update=1638,
            initialization_seed=42,repulsion_scale=SCALE,rank_projection_seed_base=20261026,
            refresh_period_successful_updates=PERIOD,query_rows=4096,reference_rows=1000000),
        refresh_policy='An initial refresh at0, then every29813 successful updates below the horizon. Epoch arm refreshes at graph epoch boundaries. Each refresh uses a separate CUDA generator seeded20261026+ordinal; sampler RNG is restored exactly.',
        force_policy='Native rank correction is (2W/N)^0.75. Fix its value to(0.5)^0.75 in every arm, preventing a window or support contrast from silently changing negative-loss strength.',
        checkpoint_policy='Genuine full step checkpoints at each100000 successful updates and the endpoint; only identity-bound step resumes allowed. No epoch checkpoint substitutes for retained rank order.',
        qualification='Production architecture and AMP/device path on nested synthetic8192/16384x768 supports. Legacy adapter must match the unchanged model. Common refresh directions/clock/force, changed windows, genuine64-to128 checkpoint continuation, and duplicate skipped-attempt clock checks must pass before production.',
        limitations=['Fixed updates match batch work, not wall time, rank-refresh FLOPs, or work per point.',
            'Separate rank RNG also changes the relationship to the original shared sampler RNG; the native-to-isolated contrast is a policy intervention.',
            'Supports are nested and graph construction is fixed, but the larger support has a different graph.',
            'Same seeded initialization and one run per arm; intervals exclude training-seed variability.'],
        stopping='Complete every preregistered arm once; no tuning or outcome-dependent arm selection.',registered_utc=now()))
    enqueue(job_spec('rank-sampling-controls-qualification-v1',MODULE+'.rank_sampling',['qualify'],
        threads=4,memory=10,seconds=1500,gpu=True,disk=3,outputs=[QUAL]),
        dependencies=[{**bind(REG),'status':'registered'}])
    for cell in cells:
        enqueue(job_spec(cell['name'],MODULE+'.rank_sampling',['fit',cell['fit_spec']['path']],
            threads=4,memory=48,seconds=10000,gpu=True,disk=5,fit=True,outputs=[cell['fit_receipt_path']]),
            dependencies=[{**bind(REG),'status':'registered'},dict(path=str(QUAL),status='passed')])
    print('Registered four matched-update rank-sampling controls',flush=True)


def qualify():
    from basemap.run_controller import require_active_lease
    from .common_horizon import equality
    from types import SimpleNamespace
    require_active_lease();started=time.monotonic();reg=read(REG)
    assert reg['source']==bind(__file__) and reg['sampling_core']==bind(rank_sampling_core.__file__)
    assert reg['training_core']==bind(CORE) and reg['adaptation']==adapted_run()[1]
    events=[]
    def refresh(loader,count):
        if not events or events[-1]!=count:events.append(count)
    mock=SimpleNamespace(_train_stats={},total_steps_estimate=8,_rank_control_loader=None,_controlled_refresh=refresh)
    hook=rank_sampling_core.Tick(mock,dict(clock='successful_updates',refresh_period=2,checkpoint_period=4))
    observations=[]
    for attempt,count in enumerate([0,1,1,2,2,3,4,4,5,6,6,7,8],1):
        mock._train_stats['positive_lr_optimizer_steps']=count;observations.append(attempt in hook)
    assert events==[2,4,6] and sum(observations)==2
    assert [v['successful_updates'] for v in mock._train_stats['rank_control_checkpoints']]==[4,8]
    base=read(checked(reg['cells'][0]['fit_spec']));sys.path.insert(0,base['umap_vendor_site'])
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=ROOT/'qualification/rank-sampling-v1';root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261026);x=rng.normal(size=(16384,768)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    edges={}
    for n in [8192,16384]:
        src=np.repeat(np.arange(n,dtype=np.int32),16)
        dst=((src.astype(np.int64)+np.tile(np.arange(1,17),n))%n).astype(np.int32)
        path=root/f'edges-{n}.npz';np.savez(path,sources=src,targets=dst,n_nodes=n,k=16);edges[n]=path
    records={};states={};checkpoints={}
    cases=[('plain',8192,2048,None),('legacy',8192,2048,'legacy'),
        ('small',8192,2048,'successful_updates'),('large_fixed',16384,2048,'successful_updates'),
        ('large_fractional',16384,4096,'successful_updates'),('large_epoch',16384,4096,'epoch'),
        ('small_resume',8192,2048,'successful_updates')]
    numeric_keys=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm',
        'loader_pos_idx','loader_batch_no','loader_rank_of_node','loader_node_at_rank','rankneg_scale',
        'mn_gen','mn_rng','dens_gen','dens_rng','hold_gen','hold_rng','replay_gen','deriv_gen']
    for name,n,window,clock in cases:
        require_active_lease();torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        kwargs=dict(dose_fit.controlled_config(n,n*16,2,768,target_updates=128)['kwargs'],
            n_epochs=8,rankneg_window=window,gpu_resident_data=True,gpu_resident_vram_budget_gb=22.)
        policy=dict(clock=clock,window=window,refresh_period=16,rank_seed_base=20261026,
            repulsion_scale=SCALE,checkpoint_period=64,qualification_fixture=True)
        identity=dict(fixture='rank-sampling-v1',arm='small' if name=='small_resume' else name,rows=n,window=window)
        cls=ParametricUMAP if clock is None else rank_sampling_core.factory(policy,identity)
        model=cls(**kwargs);model.require_graph_manifest=False
        folder=root/name;folder.mkdir(exist_ok=True)
        resume=checkpoints['small'][64] if name=='small_resume' else None
        model.fit(x[:n],precomputed_edges_path=str(edges[n]),random_state=42,checkpoint_every_epochs=0,
            checkpoint_dir=str(folder),resume_from=str(resume) if resume else None,verbose=False)
        assert model._train_stats['positive_lr_optimizer_steps']==128 and model._fast_device_path
        states[name]={k:v.detach().cpu().clone() for k,v in model.model.state_dict().items()}
        records[name]=dict(rows=n,window=window,clock=clock,initial_state_sha256=model.init_state_sha256,
            trained_state_sha256=dose_fit.model_state_sha(model.model),training_stats=model._train_stats)
        if clock is not None:
            checkpoints[name]={v['successful_updates']:folder/f"ckpt-step{v['attempted_step']}.pt"
                for v in model._train_stats['rank_control_checkpoints']
                if (folder/f"ckpt-step{v['attempted_step']}.pt").exists()}
            assert 128 in checkpoints[name]
        del model;gc.collect();torch.cuda.empty_cache()
    equality(states['plain'],states['legacy']);equality(states['small'],states['small_resume'])
    a=torch.load(checkpoints['small'][128],map_location='cpu',weights_only=False)
    b=torch.load(checkpoints['small_resume'][128],map_location='cpu',weights_only=False)
    for key in numeric_keys:equality(a[key],b[key])
    equality(a['train_stats']['rank_sampling_control'],b['train_stats']['rank_sampling_control'])
    assert len({v['initial_state_sha256'] for v in records.values()})==1
    controls={name:records[name]['training_stats']['rank_sampling_control']['refreshes']
        for name in ['small','large_fixed','large_fractional','large_epoch','small_resume']}
    expected=list(range(0,128,16))
    for name in ['small','large_fixed','large_fractional','small_resume']:
        assert [v['successful_updates'] for v in controls[name]]==expected
        assert all(v['repulsion_scale']==SCALE and v['sampler_rng_unchanged'] for v in controls[name])
        assert [v['direction'] for v in controls[name]]==[v['direction'] for v in controls['small']]
    assert [v['successful_updates'] for v in controls['large_epoch']]!=expected
    assert [v['direction'] for v in controls['large_epoch']]==[v['direction'] for v in controls['small'][:len(controls['large_epoch'])]]
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),
        sampling_core=bind(rank_sampling_core.__file__),training_core=bind(CORE),adaptation=reg['adaptation'],
        legacy_adapter_endpoint_bitwise_equal=True,controlled_step_resume_endpoint_bitwise_equal=True,
        resumed_numerical_checkpoint_fields_equal=numeric_keys,shared_initial_weights=True,
        shared_rank_directions_by_ordinal=True,step_refreshes_at_exact_successful_updates=expected,
        skipped_attempt_mock=dict(refreshes=events,checkpoint_observations=observations),records=records,
        fixture=dict(nested_rows=[8192,16384],features=768,edges={str(n):bind(p) for n,p in edges.items()},
            graph_manifest_opt_out='Explicit synthetic qualification fixture only; production admission unchanged.'),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Rank-sampling controls qualified',flush=True)


def fit(path):
    reg=read(REG);qual=read(QUAL)
    assert reg['source']==qual['source']==bind(__file__)
    assert reg['sampling_core']==qual['sampling_core']==bind(rank_sampling_core.__file__)
    assert reg['training_core']==qual['training_core']==bind(CORE)
    assert qual['status']=='passed' and qual['registration']==bind(REG)
    assert bind(path) in [cell['fit_spec'] for cell in reg['cells']]
    run,adaptation=adapted_run();assert adaptation==reg['adaptation']
    result=run(path)
    print(json.dumps({k:result.get(k) for k in ['status','dataset','target_updates','error']}),flush=True)
    if result['status']!='complete':raise SystemExit(1)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
