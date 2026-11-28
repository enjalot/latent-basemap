"""Uninstalled P4 cost-only witnesses; never production state or outcomes.

Synthetic late metadata measures serialization size/cost, not successful work.
Real short-run model/Adam/graph tensor shapes are retained. The production
trainer and observer are unchanged; timing wrappers only record elapsed cost.
"""
import copy
import hashlib
import math
import os
import time
from pathlib import Path
import torch
from . import p4_training_v5 as training,p4_observer_v7 as observations
from .durable_common import bind


def clock(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
    return time.monotonic()


class CostObserver(observations.Observer):
    def __init__(self,*args,**kwargs):
        self.cost_events=[]
        super().__init__(*args,**kwargs)

    def at_checkpoint(self,fit,u):
        started=clock(fit.device)
        result=super().at_checkpoint(fit,u)
        self.cost_events.append(dict(operation='checkpoint_observer',successful_updates=u,seconds=clock(fit.device)-started))
        return result


class CostFit(training.PairedFit):
    def __init__(self,*args,**kwargs):
        self.cost_events=[]
        super().__init__(*args,**kwargs)

    def checkpoint(self):
        begun=clock(self.device);result=super().checkpoint()
        self.cost_events.append(dict(operation='checkpoint',successful_updates=self.stream.successful_updates,
            seconds=clock(self.device)-begun,bytes=(self.output/'latest.pt').stat().st_size))
        return result

    def export(self):
        begun=clock(self.device);result=super().export()
        self.cost_events.append(dict(operation='export',successful_updates=self.stream.successful_updates,seconds=clock(self.device)-begun))
        return result


def timing_record(fit):
    history={v['successful_updates']:v for v in fit.history};windows=[]
    for begin,end in [(64,128),(128,192)]:
        if begin not in history or end not in history:continue
        a,b=history[begin],history[end]
        occupied=b['occupied_seconds']-a['occupied_seconds']
        exclusive={k:b['exclusive_seconds'][k]-a['exclusive_seconds'][k] for k in fit.models}
        shared=occupied-sum(exclusive.values())
        if occupied<0 or shared<0 or any(v<0 for v in exclusive.values()):raise ValueError('Nonmonotonic paired timings')
        windows.append(dict(from_update=begin,to_update=end,occupied_seconds=occupied,exclusive_arm_seconds=exclusive,shared_seconds=shared))
    return dict(windows=windows,trainer_events=copy.deepcopy(fit.cost_events),observer_events=copy.deepcopy(fit.observer.cost_events),
        scope='Synchronized paired64-update windows. Constructor, reload, initial/final export, checkpoint and endpoint observer have separate timers. These are nested attribution, never additional GPU charges.')


def anchor_rollover_witness(stream):
    """Isolated anchor sampler boundary at full positive population size."""
    isolated=copy.copy(stream)
    isolated.generator=torch.Generator(device='cpu');isolated.generator.set_state(stream.generator.get_state())
    before_generator=stream.generator.get_state().clone();before_position=stream.position;before_cycles=stream.cycles_started
    isolated.permutation=stream.permutation.clone();isolated.position=len(stream.positive_rows)-1
    isolated.cycles_started=stream.cycles_started
    expected_last=stream.positive_rows[isolated.permutation[-1]].reshape(1)
    expected_generator=torch.Generator(device='cpu');expected_generator.set_state(isolated.generator.get_state())
    expected_permutation=torch.randperm(len(stream.positive_rows),generator=expected_generator,device='cpu')
    begun=clock(stream.targets.device);actual=isolated.anchors(1638);seconds=clock(stream.targets.device)-begun
    expected=torch.cat((expected_last,stream.positive_rows[expected_permutation[:1637].to(stream.targets.device)]))
    if (not torch.equal(actual,expected) or isolated.position!=1637 or isolated.cycles_started!=before_cycles+1
        or not torch.equal(isolated.generator.get_state(),expected_generator.get_state())
        or stream.position!=before_position or stream.cycles_started!=before_cycles
        or not torch.equal(stream.generator.get_state(),before_generator)):
        raise ValueError('Isolated full-size anchor rollover witness failed')
    return dict(seconds=seconds,positive_degree_rows=len(stream.positive_rows),rows=1638,status='passed',
        result_sha256=hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest(),
        scope='Synthetic position at last anchor, exact production anchors() and CPU randperm. No optimizer/event commit or claimed long training; original stream unchanged.')



def observer_window_witness(fit):
    """Exact observer1024 rollover with synthetic preceding scalar records."""
    isolated=copy.copy(fit.observer);isolated.pending=None
    proxy=copy.copy(fit);proxy.stream=copy.copy(fit.stream)
    proxy.stream.successful_updates=1023;proxy.attempted_updates=1024;proxy.selected_endpoint=161551
    template=copy.deepcopy(fit.history[-1]['losses'])
    rates=[training.components.residual_learning_rate(i,warmup_steps=0) for i in range(1024)]
    isolated.data=dict(successful_updates=1023,windows=[],gradient_norms=[],actual_steps=[],
        active_window=dict(start=0,attempted_start=0,learning_rates=rates[:1023],
            losses={k:[copy.deepcopy(template[k]) for _ in range(1023)] for k in fit.models}))
    before=training.tree_digest(dict(models={k:v.state_dict() for k,v in fit.models.items()},
        gradients={k:{n:p.grad for n,p in m.named_parameters()} for k,m in fit.models.items()}))
    begun=clock(fit.device)
    for name in fit.models:isolated.gradient(proxy,name)
    isolated.accepted(proxy,dict(successful_updates=1024,learning_rate=rates[-1],losses=template))
    seconds=clock(fit.device)-begun
    window=isolated.data['windows']
    if (len(window)!=1 or window[0]['count']!=1024 or window[0]['start']!=0 or window[0]['end']!=1024
        or window[0]['final_partial'] or isolated.data['active_window']['learning_rates']
        or len(isolated.data['gradient_norms'])!=len(fit.models)):
        raise ValueError('Observer1024 boundary failed')
    after=training.tree_digest(dict(models={k:v.state_dict() for k,v in fit.models.items()},
        gradients={k:{n:p.grad for n,p in m.named_parameters()} for k,m in fit.models.items()}))
    if before!=after:raise ValueError('Observer boundary mutated actual pilot model/gradients')
    return dict(status='passed',seconds=seconds,completed_window=window[0],gradient_records=len(fit.models),
        scope='Synthetic1023 prior losses and cursor plus current real gradients through unchanged gradient()/accepted() methods. No claimed1024 optimizer updates or long-horizon diagnostic values.')


def synthetic_late_payload(fit):
    """Construct worst-endpoint metadata from actual short checkpoint shapes."""
    payload=torch.load(fit.output/'latest.pt',map_location='cpu',weights_only=False)
    if fit.stage!='residual' or payload['successful_updates']!=192:raise ValueError('Actual completed residual pilot required')
    payload['schema']='p4-cost-only-synthetic-late-payload-v1'
    payload['synthetic_cost_only']=True;payload['production_reuse_authorized']=False
    payload['synthetic_target_update']=161551
    observer=payload['observer'];last=observer['checkpoints']['192']
    observer['checkpoints']['80000']=copy.deepcopy(last)
    observer['checkpoints']['161551']=copy.deepcopy(last)
    # Retain the original192 entry too: this deliberately overbounds three
    # real production checkpoints and prevents any appearance of resume validity.
    collision_shapes=[]
    for update,record in observer['checkpoints'].items():
        for arm,values in record['arms'].items():
            for category in ('source_collisions','code_collisions','output_collisions'):
                item=values[category]
                for key in ('multiplicities','distinct_inputs_per_group'):
                    previous=item[key]
                    if previous.ndim!=1 or previous.dtype!=torch.int64 or len(previous)>16384:
                        raise ValueError('Unexpected observed collision payload shape')
                    collision_shapes.append(dict(checkpoint=update,arm=arm,category=category,key=key,actual_elements=len(previous),bounded_elements=16384))
                    item[key]=torch.ones(16384,dtype=torch.int64)
    payload['synthetic_collision_bounds']=collision_shapes
    window=observer['windows'][-1]
    observer['windows']=[copy.deepcopy(window) for _ in range(math.ceil(161551/1024))]
    gradient=observer['gradient_norms'][-len(fit.models):]
    observer['gradient_norms']=[copy.deepcopy(v) for _ in range(math.ceil(161551/1024)) for v in gradient]
    steps=observer['actual_steps'][:16]
    if len(steps)!=16:raise ValueError('Real first16 actual-step observation payload required')
    observer['actual_steps']=[copy.deepcopy(v) for _ in range(3) for v in steps]
    # Include a full1023-entry in-flight loss window although the endpoint
    # itself empties it; it bounds an interrupted periodic save.
    values={k:dict(loss=1.,display=1.,latent=1.) for k in fit.models}
    observer['active_window']=dict(start=160768,attempted_start=160768,
        learning_rates=[.001]*1023,losses={k:[dict(values[k]) for _ in range(1023)] for k in fit.models})
    template=payload['history'][-1]
    payload['history']=[copy.deepcopy(template) for _ in range(math.ceil(161551/64))]
    return payload


def serialize_late_witness(payload,directory):
    directory=Path(directory);path=directory/'synthetic-late.pt';events=[]
    for repeat in range(2):
        started=time.monotonic();training.atomic_torch_save(path,training.cpu_copy(payload))
        events.append(dict(repeat=repeat,seconds=time.monotonic()-started,bytes=path.stat().st_size,
            previous_plus_atomic_replacement=repeat==1))
    tape=directory/'synthetic-tape.bin';started=time.monotonic()
    with tape.open('xb') as f:
        for _ in range(161551):f.write(bytes(32))
        f.flush();os.fsync(f.fileno())
    tape_seconds=time.monotonic()-started
    started=time.monotonic();loaded=torch.load(path,map_location='cpu',weights_only=False)
    same=training.tree_digest(loaded)==training.tree_digest(payload)
    reload_seconds=time.monotonic()-started
    if not same:raise ValueError('Synthetic late payload changed during serialization')
    return dict(status='passed',synthetic_cost_only=True,production_reuse_authorized=False,
        checkpoint=bind(path),tape=bind(tape),serialization_events=events,tape_write_seconds=tape_seconds,
        reload_and_full_digest_seconds=reload_seconds,synthetic_target_updates=161551,
        collision_shape_bounds=payload['synthetic_collision_bounds'],
        checkpoint_forecast_policy='Conservatively add maximum actual full GPU checkpoint time and maximum synthetic CPU copy/save time per late checkpoint. Do not use CPU-only serialization as a replacement for device transfer and nested observer copies.',
        payload_profile=dict(observer_checkpoints=4,window_records=len(payload['observer']['windows']),
            gradient_records=len(payload['observer']['gradient_norms']),actual_step_records=48,
            history_records=len(payload['history']),active_window_entries=1023,tape_bytes=32*161551),
        scope='Real model/Adam/event tensor shapes with deliberately overcomplete synthetic late observer/history/tape. Not valid training state, checkpoint completion, a scientific observation or production resume evidence.')
