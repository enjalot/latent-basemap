"""UNEXECUTED native CPU/CUDA qualification of the timing subclass.

A supervised post-controls qualification owns all outputs, budgets and cleanup.
Toy timing validates instrumentation and unchanged accepted updates only; its
speed cannot forecast the full code/router workloads or deployment latency.
"""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from . import p1_training as original,p1_training_clock_v1 as successor
from . import p1_clock_math_v1 as clocks,p1_events as events
from . import p1_qualification_v1 as fixtures,p1_features_v2 as features
from .durable_common import bind


def check_faults():
    """Exercise the actual subclass method with exact synthetic raw clocks."""
    def fresh():
        fit=successor.PairedFit.__new__(successor.PairedFit)
        fit.prior_elapsed=0;fit.started=0;fit.device='cpu'
        fit.exclusive_arm_seconds={'router2':40,'router32':40}
        return fit
    fit=fresh()
    with mock.patch.object(successor,'synchronized_time',return_value=100):fit.update_clock()
    initial=copy.deepcopy(fit.raw_clock)
    fit.exclusive_arm_seconds={'router2':48,'router32':48}
    try:
        with mock.patch.object(successor,'synchronized_time',return_value=110):fit.update_clock()
    except ValueError:pass
    else:raise AssertionError('Decreasing shared interval accepted by actual subclass')
    assert fit.raw_clock==initial,'Failed update published a new usable clock'
    fit=fresh();fit.exclusive_arm_seconds={'router2':80,'router32':80}
    try:
        with mock.patch.object(successor,'synchronized_time',return_value=100):fit.update_clock()
    except ValueError:pass
    else:raise AssertionError('Overlapping initial intervals silently clipped')
    assert not hasattr(fit,'raw_clock')
    try:fit.restore_into_new_attempt(None,None)
    except ValueError:pass
    else:raise AssertionError('Unqualified resumed history accepted')
    for updates,elapsed in ((1,0),(0,1)):
        fit=fresh();fit.stream=SimpleNamespace(successful_updates=updates);fit.attributable_seconds=elapsed
        try:fit.run(128)
        except ValueError:pass
        else:raise AssertionError('Nonfresh stream/prior-time run accepted')
    return dict(overlap_rejected=True,shared_decrease_rejected=True,
                failed_clock_not_published=True,resumed_history_rejected=True,nonfresh_run_rejected=True)


def qualify(device,output):
    features.validate_environment()
    output=features.new_scope(output)
    case=fixtures.synthetic_case()
    graph,_,_,stream_identity=fixtures.prepare_fixture(case,device)
    generator=torch.Generator(device='cpu').manual_seed(4815)
    values=torch.randn((case['n'],768),generator=generator).to(device)
    initial=torch.randn((2,768),generator=generator)*.001
    identity={key:'synthetic-clock-qualification-v1' for key in
        ('scientific_registration','stage_registration','source_role','source_graph','families','implementation','precision')}
    def fresh(engine,label):
        counts=torch.tensor([len(case['allowed_global'][i]) for i in range(case['n'])],device=device)
        complement=events.Complement(graph,torch.as_tensor(case['families'],device=device),counts)
        stream=events.Stream(graph,complement,'code',identity=stream_identity,batch_size=1024)
        model=torch.nn.Linear(768,2).to(device)
        with torch.no_grad():model.weight.copy_(initial.to(device));model.bias.zero_()
        pair={'router2':model,'router32':copy.deepcopy(model)}
        return engine.PairedFit(pair,{arm:values for arm in pair},stream,'code',identity,
            {arm:{'synthetic_linear':[768,2]} for arm in pair},output/label,mode='qualification')
    baseline=fresh(original,'original');baseline_record=baseline.run(128)
    changed=fresh(successor,'unclipped');changed_record=changed.run(128)
    assert baseline_record['status']==changed_record['status']=='complete'
    assert baseline_record['successful_updates']==changed_record['successful_updates']==128
    assert original.state_identity(baseline.models)==original.state_identity(changed.models)
    for arm in baseline.models:
        assert fixtures.same_tree(baseline.optimizers[arm].state_dict(),changed.optimizers[arm].state_dict())
    for key in ('accepted_tape_sha256','event_hash_chain','attempted_updates'):
        assert baseline_record[key]==changed_record[key]
    assert (output/'original/accepted-packs.sha256').read_bytes()==(output/'unclipped/accepted-packs.sha256').read_bytes()
    assert changed_record['timing_policy']=='p1-unclipped-paired-clock-v1'
    initial_clock=changed_record['history'][0]['raw_clock'];final_clock=changed_record['final_raw_clock']
    for raw in (initial_clock,final_clock):
        shared,own=clocks.clock_parts(raw['elapsed_seconds'],raw['exclusive_arm_seconds'])
        assert clocks.computed_seconds(raw['shared_seconds'])==shared
        assert all(clocks.computed_seconds(raw['exact_arm_pipeline_seconds'][arm])==own[arm] for arm in own)
    assert final_clock['elapsed_seconds']==changed_record['attributable_seconds']
    assert final_clock['exclusive_arm_seconds']==changed_record['exclusive_arm_seconds']
    assert clocks.computed_seconds(final_clock['shared_seconds'])>=clocks.computed_seconds(initial_clock['shared_seconds'])
    # Initial exported state is durable; the final safe checkpoint still stores
    # its own pre-write clock, while the returned final clock covers that write.
    saved=torch.load(output/'unclipped/latest.pt',map_location='cpu',weights_only=False)
    assert saved['successful_updates']==128 and saved['accepted_tape_sha256']==changed_record['accepted_tape_sha256']
    assert saved['attributable_seconds']<=final_clock['elapsed_seconds']
    assert fixtures.same_tree(saved['models'],{arm:model.state_dict() for arm,model in changed.models.items()})
    assert fixtures.same_tree(saved['optimizers'],{arm:optimizer.state_dict() for arm,optimizer in changed.optimizers.items()})
    assert fixtures.same_tree(saved['stream'],changed.stream.state_dict())
    assert fixtures.same_tree(saved['history'],changed_record['history'])
    expected_initial={'weight':initial,'bias':torch.zeros(2,dtype=torch.float32)}
    for arm in changed.models:
        exported=torch.load(output/'unclipped'/(arm+'-u0.pt'),map_location='cpu',weights_only=False)
        assert exported['schema']=='p1-stage-inference-v1' and exported['mode']=='qualification'
        assert exported['arm']==arm and exported['successful_updates']==0 and exported['stage']=='code'
        assert exported['identity']==identity and exported['constructor']=={'synthetic_linear':[768,2]}
        assert exported['initial_model_sha256']==changed.initial_model_sha256
        for field in ('event_hash_chain','accepted_tape_sha256'):
            assert exported[field]==changed_record['history'][0][field]
        assert fixtures.same_tree(exported['model'],expected_initial)
    return dict(status='passed',device=str(device),completed_toy_runs=2,
        total_successful_toy_paired_updates=256,total_successful_toy_optimizer_updates=512,
        exact_model_optimizer_event_parity=True,initial_export_raw_clock=initial_clock,
        final_raw_clock=final_clock,faults=check_faults(),
        saved_optimizer_stream_history_and_initial_exports_checked=True,
        artifacts=[bind(p) for p in sorted(Path(output).rglob('*')) if p.is_file()],
        scope='Actual tiny paired code updates and checkpoint/export instrumentation only. Full81920 router grid, full-shape costs, supervised producer joins and equal-time application remain unqualified.')
