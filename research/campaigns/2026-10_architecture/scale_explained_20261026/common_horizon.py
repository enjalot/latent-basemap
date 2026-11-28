"""Successful-update prefixes of an unchanged longer cosine schedule.

Use the core's existing step-checkpoint and benchmark-stop hooks. No optimizer,
loss, sampler, learning-rate or checkpoint arithmetic is replaced. Qualify the
hook against uninterrupted training and genuine checkpoint/resume first.
"""
from .common import *
from .jobs import enqueue, spec as job_spec
from . import dose_fit
import ast
import copy
import difflib
import gc
import sys
import time
import numpy as np

REG = ROOT / 'registrations/common-horizon-prefix-v1.json'
QUAL = ROOT / 'reports/common-horizon-prefix-qualification-v1.json'
CORE = REPO / 'basemap/pumap/parametric_umap/core.py'
LOW, HIGH = 323102, 650874


class SuccessfulCheckpoint:
    """Membership is evaluated after the core records each successful update."""
    def __init__(self, model, target, *, stop):
        self.model, self.target, self.stop = model, int(target), bool(stop)
        self.hits = []

    def __bool__(self):
        return True

    def __contains__(self, attempted_step):
        count = int(self.model._train_stats['positive_lr_optimizer_steps'])
        if self.hits:
            return False
        assert count <= self.target, 'Successful-update checkpoint was missed'
        if count != self.target:
            return False
        self.hits.append(dict(attempted_step=int(attempted_step), successful_updates=count))
        if self.stop:
            self.model._max_train_steps = int(attempted_step)
        return True


def factory(value):
    # Called only after the runner has inserted its content-bound UMAP vendor.
    from basemap.pumap.parametric_umap.core import ParametricUMAP

    class PrefixModel(ParametricUMAP):
        def fit(self, X, *args, **kwargs):
            assert self.total_steps_estimate == int(value['target_updates'])
            target = int(value['stop_updates'])
            assert 0 < target < self.total_steps_estimate
            inherited = 0
            origin = None
            if kwargs.get('resume_from'):
                origin = Path(kwargs['resume_from'])
            elif value.get('resume_receipt_path'):
                receipt = read(value['resume_receipt_path'])
                assert receipt['status'] == 'complete'
                assert receipt['registration'] == value['resume_preservation_registration']
                origin = checked(receipt['checkpoint'])
                kwargs['resume_from'] = str(origin)
            if origin is not None:
                import torch
                checkpoint = torch.load(origin, map_location='cpu', weights_only=False)
                inherited = int(checkpoint['train_stats']['positive_lr_optimizer_steps'])
                assert 0 < inherited < target
                assert checkpoint['config']['lr_horizon'] == int(value['target_updates'])
                del checkpoint
            hook = SuccessfulCheckpoint(self, target, stop=True)
            self._checkpoint_step_targets = hook
            result = super().fit(X, *args, **kwargs)
            assert len(hook.hits) == 1
            assert self._train_stats['positive_lr_optimizer_steps'] == target
            self._train_stats['common_horizon_control'] = dict(
                horizon=int(value['target_updates']), target_successful_updates=target,
                successful_update_stop_completed=True, full_cosine_schedule_completed=False,
                inherited_successful_updates=inherited,
                incremental_successful_updates=target-inherited,
                inherited_checkpoint=bind(origin) if origin is not None else None,
                checkpoint_hook_events=hook.hits,
                timing_scope='Runner fit_seconds measures this invocation only. Core legacy updates_per_s includes inherited updates and must not be used as incremental throughput.')
            return result
    return PrefixModel


def adapted_run():
    source = Path(dose_fit.__file__).read_text()
    tree = ast.parse(source)
    function = next(v for v in tree.body if isinstance(v, ast.FunctionDef) and v.name == 'run')
    original = ast.unparse(function)
    replacements = [
        ('from basemap.pumap.parametric_umap.core import ParametricUMAP',
         'ParametricUMAP = _prefix_factory(spec)'),
        ("if realized_updates != recipe['horizon_updates']:",
         "if realized_updates != int(spec['stop_updates']):"),
        ("f\"{recipe['horizon_updates']} successful updates\"",
         "f\"{spec['stop_updates']} successful updates\""),
        ("'target_updates': recipe['horizon_updates']",
         "'target_updates': int(spec['stop_updates']), 'schedule_horizon_updates': recipe['horizon_updates'], 'training_budget_kind': 'common_schedule_prefix'"),
    ]
    changed = original
    # ast.unparse can merge adjacent f-strings, so handle its canonical form.
    replacements[2] = ("{recipe['horizon_updates']} successful updates", "{spec['stop_updates']} successful updates")
    for before, after in replacements:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after)
    marker = 'binding_sha = hashlib.sha256('
    assert changed.count(marker) == 1
    changed = changed.replace(marker,
        "contract['common_horizon_control'] = {'spec': _control_bind(spec_file), 'registration': _control_bind(_control_reg), 'qualification': _control_bind(_control_qual), 'stop_successful_updates': int(spec['stop_updates']), 'schedule_horizon_updates': recipe['horizon_updates']}\n        " + marker)
    namespace = dict(dose_fit.__dict__)
    namespace.update(__file__=__file__, _prefix_factory=factory, _control_bind=bind,
                     _control_reg=REG, _control_qual=QUAL)
    exec(compile(ast.parse(changed), __file__ + ':qualified-adapter', 'exec'), namespace)
    diff = ''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
        fromfile='dose_fit.run', tofile='common_horizon.run'))
    return namespace['run'], dict(parent=bind(dose_fit.__file__), adapter=bind(__file__),
        parent_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(), diff=diff)


def register():
    _, adaptation = adapted_run()
    preserved = ROOT/'registrations/common-horizon-checkpoint-preservation-v1.json'
    old = read(ROOT/'registrations/support-update-factorial-v1.json')
    assert old['core'] == bind(CORE)
    cells = []
    for n in [2000000, 4000000]:
        path = RANK/'specs'/f'oa-{n}-N2-common-v3.json'
        value = copy.deepcopy(read(path))
        name = f'oa-n{n//1000000}m-h650874-prefix323102-s42-v1'
        value.update(dataset=name, output_dir=str(ROOT/'fits'/name), target_updates=HIGH,
                     expected_horizon_updates=HIGH, stop_updates=LOW, checkpoint_every_epochs=1)
        value['roles'].pop('projection')
        if n == 2000000:
            value.update(resume_receipt_path=str(ROOT/'data/common-horizon/2m-epoch10/receipt.json'),
                         resume_preservation_registration=bind(preserved))
        fp = ROOT/'specs'/(name+'.fit.json'); immutable(fp, value)
        from experiments.benchmark_20261019.native_fit import audit_spec_contract
        audit = audit_spec_contract(value)
        count = read(value['edges_receipt_path'])['edge_count']
        recipe = dose_fit.controlled_config(n,count,2,768,target_updates=HIGH)
        high_binding = (read(ROOT/'fits/oa-n2m-u650874-s42-v1/fit_binding.json') if n==2000000
                        else read(Path(read(path)['output_dir'])/'fit_receipt.json')['binding'])
        expected_recipe = high_binding['recipe']
        assert recipe['kwargs'] == expected_recipe['kwargs']
        cells.append(dict(support=n,name=name,spec=bind(fp),original_spec=bind(path),
            role_audit=audit,recipe=recipe,shared_high_budget_spec=bind(ROOT/'specs/oa-n2m-u650874-s42-v1.fit.json') if n==2000000 else bind(path),
            resume_from_preserved_epoch=n==2000000,fit_receipt_path=str(Path(value['output_dir'])/'fit_receipt.json')))
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(CORE),adaptation=adaptation,
        cells=cells,existing_factorial=bind(ROOT/'registrations/support-update-factorial-v1.json'),
        question='At either fixed support, distinguish extra optimization along the same cosine schedule from completing a shorter stretched schedule.',
        schedule_horizon_successful_updates=HIGH,prefix_successful_updates=LOW,
        contrasts=['common-horizon prefix minus completed short schedule at2M',
                   'common-horizon prefix minus completed short schedule at4M',
                   'long endpoint minus common-horizon prefix at2M',
                   'long endpoint minus common-horizon prefix at4M',
                   '4M minus2M at common-horizon prefix'],
        qualification='Production architecture, AMP, device sampler and rank window on an explicitly synthetic8192x768 fixture. Compare unchanged128-update run, checkpoint-only run, successful64-update stop, and continuation from its genuine step checkpoint. Require bitwise model/optimizer/scheduler/scaler/RNG/loader state equality at64, unchanged endpoint at128, and bitwise resumed endpoint. Mock skipped attempts separately.',
        scientific_scope='Same seeded initialization and graph within support. Schedule prefix holds LR trajectory fixed. Rank-refresh cadence remains per graph epoch and differs between supports. One neural seed; no universal scaling-law inference.',
        timing='Prefix resume inherits training work; report absolute scientific update count and incremental invocation work separately. No computational saving claim based on an inherited checkpoint.',
        stopping='One execution per cell after qualification; no tuning from outcomes. Shared heldout1M/dev4096 evaluation identities.',registered_utc=now()))
    enqueue(job_spec('common-horizon-prefix-qualification-v1',MODULE+'.common_horizon',['qualify'],
        threads=4,memory=10,seconds=1200,gpu=True,disk=2,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    for cell in cells:
        deps=[dict(path=str(QUAL),status='passed'),{**bind(REG),'status':'registered'}]
        if cell['resume_from_preserved_epoch']:
            deps.append(dict(path=str(ROOT/'data/common-horizon/2m-epoch10/receipt.json'),status='complete'))
        enqueue(job_spec(cell['name'],MODULE+'.common_horizon',['fit',cell['spec']['path']],threads=4,memory=48,
            seconds=3000 if cell['support']==2000000 else 10000,gpu=True,disk=4,fit=True,
            outputs=[cell['fit_receipt_path']]),dependencies=deps)
    print('Registered common-horizon prefixes',flush=True)


def equality(a,b):
    import torch
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equality(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert type(a)==type(b) and len(a)==len(b)
        for v,w in zip(a,b):equality(v,w)
    else:assert a==b,(a,b)


def qualify():
    from basemap.run_controller import require_active_lease
    require_active_lease();started=time.monotonic();reg=read(REG)
    assert reg['source']==bind(__file__) and reg['core']==bind(CORE)
    assert adapted_run()[1]==reg['adaptation']
    from types import SimpleNamespace
    mock=SimpleNamespace(_train_stats={},_max_train_steps=None);hook=SuccessfulCheckpoint(mock,3,stop=True)
    observed=[]
    for attempt,success in enumerate([0,1,1,2,2,3],1):
        mock._train_stats['positive_lr_optimizer_steps']=success;observed.append(attempt in hook)
    assert observed==[False]*5+[True] and mock._max_train_steps==6
    base=read(reg['cells'][0]['spec']['path']);sys.path.insert(0,base['umap_vendor_site'])
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=ROOT/'qualification/common-horizon';folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261026);n=8192
    x=rng.normal(size=(n,768)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    sources=np.repeat(np.arange(n,dtype=np.int32),16)
    targets=((sources.astype(np.int64)+np.tile(np.arange(1,17),n))%n).astype(np.int32)
    edge=folder/'synthetic_edges.npz';np.savez(edge,sources=sources,targets=targets,n_nodes=n,k=16)
    recipe=dose_fit.controlled_config(n,len(sources),2,768,target_updates=128)
    kwargs=dict(recipe['kwargs'],gpu_resident_data=True,gpu_resident_vram_budget_gb=22.)
    records={};states={};prefixes={}
    for name,checkpoint,stop,resume in [('plain',False,False,None),('observe',True,False,None),
                                      ('stop',True,True,None),('resume',False,False,'stop')]:
        require_active_lease();torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        model=ParametricUMAP(**kwargs);model.require_graph_manifest=False
        if checkpoint:model._checkpoint_step_targets=SuccessfulCheckpoint(model,64,stop=stop)
        out=folder/name;out.mkdir(exist_ok=True)
        model.fit(x,precomputed_edges_path=str(edge),random_state=42,checkpoint_every_epochs=1,
            checkpoint_dir=str(out),resume_from=str(prefixes[resume]) if resume else None,verbose=False)
        expected=64 if stop else 128
        assert model._train_stats['positive_lr_optimizer_steps']==expected
        states[name]={k:v.detach().cpu().clone() for k,v in model.model.state_dict().items()}
        if checkpoint:
            hook=model._checkpoint_step_targets;assert len(hook.hits)==1
            prefixes[name]=out/f"ckpt-step{hook.hits[0]['attempted_step']}.pt"
            assert prefixes[name].exists()
        records[name]=dict(successful_updates=expected,initial_state_sha256=model.init_state_sha256,
            trained_state_sha256=dose_fit.model_state_sha(model.model),training_stats=model._train_stats)
        del model;gc.collect();torch.cuda.empty_cache()
    equality(states['plain'],states['observe']);equality(states['plain'],states['resume'])
    a=torch.load(prefixes['observe'],map_location='cpu',weights_only=False)
    b=torch.load(prefixes['stop'],map_location='cpu',weights_only=False)
    equality(a,b);equality(states['stop'],b['model'])
    assert len({v['initial_state_sha256'] for v in records.values()})==1
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),core=bind(CORE),
        adaptation=reg['adaptation'],synthetic_fixture=dict(rows=n,dimensions=768,edges=bind(edge),
        unverified_graph_opt_out='Only this explicitly synthetic qualification fixture; production graph admission unchanged.',recipe=recipe),
        skipped_attempt_mock=observed,checkpoint_hook_numerically_invisible=True,
        complete_checkpoint_state_equal=True,resumed_endpoint_bitwise_equal=True,
        prefix_weights_equal_to_uninterrupted_checkpoint=True,records=records,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Common-horizon successful-update prefix qualified',flush=True)


def fit(path):
    reg=read(REG);qual=read(QUAL)
    assert reg['source']==qual['source']==bind(__file__) and reg['core']==qual['core']==bind(CORE)
    assert qual['status']=='passed' and qual['registration']==bind(REG)
    assert bind(path) in [c['spec'] for c in reg['cells']]
    run,adaptation=adapted_run();assert adaptation==reg['adaptation']
    result=run(path)
    print(json.dumps({k:result.get(k) for k in ['status','dataset','target_updates','schedule_horizon_updates','error']}),flush=True)
    if result['status']!='complete':raise SystemExit(1)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
