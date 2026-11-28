"""UNINSTALLED P4 paired warm/residual trainer with exact committed resume.

The supervised wrapper owns immutable source/role/recipe admission, resources,
output lifetimes and stopping deadlines. This primitive has no CLI, automatic
retry, outcome selection, corpus discovery or dynamic learning-rate horizon.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal

import torch

from . import p4_components_v1 as components
from .p1_features_v2 import validate_environment
from .p4_model_assets_v2 import module_configuration
from .p1_training import atomic_torch_save, synchronized_time, state_identity


ROSTERS={'warm':('warm-JC','warm-R_HX'), 'residual':('J','C','R_HX')}


def cpu_copy(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    if value is None or isinstance(value,(str,bool,int,float)):return value
    raise TypeError('Unsupported checkpoint value '+type(value).__name__)


def tree_digest(value):
    """Typed recursive state identity; timing witnesses are not model state."""
    digest=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            y=x.detach().cpu().contiguous()
            digest.update(b'tensor\0'+str(y.dtype).encode()+b'\0'+str(tuple(y.shape)).encode()+b'\0')
            digest.update(y.numpy().tobytes());return
        if isinstance(x,dict):
            digest.update(b'dict\0')
            for k in sorted(x,key=lambda k:(type(k).__name__,str(k))):visit(k);visit(x[k])
            digest.update(b'end\0');return
        if isinstance(x,(list,tuple)):
            digest.update(type(x).__name__.encode()+b'\0')
            for y in x:visit(y)
            digest.update(b'end\0');return
        digest.update(type(x).__name__.encode()+b'\0'+json.dumps(x,sort_keys=True,allow_nan=False).encode()+b'\0')
    visit(value);return digest.hexdigest()


def finite_parameters(model):
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


class PairedFit:
    """Both warm producers or all three residual arms, one accepted stream.

    Parent/source forward work is shared within an update. Every model has
    its own AdamW state. A partial model or event failure poisons this attempt;
    only a preceding complete serialized boundary can be resumed in a new
    reviewed attempt. No partially applied update is called a checkpoint.
    """
    def __init__(self,models,source,parent,stream,latent_lengths,identity,output,
                 *,mode,selected_endpoint,observer=None):
        validate_environment()
        self.stage=stream.stage
        if self.stage not in ROSTERS or tuple(models)!=ROSTERS[self.stage]:
            raise ValueError('The complete fixed P4 arm roster and order are required')
        if mode not in ('qualification','production'):
            raise ValueError('Explicit P4 qualification/production mode required')
        if type(selected_endpoint) is not int:
            raise ValueError('Integer successful endpoint required')
        allowed=(128,192) if mode=='qualification' else ((1024,) if self.stage=='warm' else (80000,161551))
        if selected_endpoint not in allowed:
            raise ValueError('Unregistered P4 endpoint')
        if not isinstance(parent,components.FrozenParent):
            raise ValueError('Exact frozen native parent required')
        if stream.successful_updates or stream.pending is not None or not stream.healthy:
            raise ValueError('Construct from a fresh exact event stream')
        self.models=dict(models);self.parent=parent;self.source=source;self.stream=stream
        self.mode=mode;self.selected_endpoint=selected_endpoint
        self.device=next(parent.parameters()).device
        if source.shape!=(stream.n,768) or source.dtype!=torch.float32 or source.device!=self.device:
            raise ValueError('Exact resident canonical FP32 source and event support required')
        if stream.targets.device!=self.device:
            raise ValueError('Source/model/event device differs')
        self.source_object=source
        self.source_version=source._version
        self.parent_configuration=module_configuration([('parent',parent)])
        self.parent_versions=[(x,x._version) for x in list(parent.parameters())+list(parent.buffers())]
        self.lengths={k:float(v) for k,v in latent_lengths.items()}
        if set(self.lengths)!=set(models) or any(not math.isfinite(v) or v<=0 for v in self.lengths.values()):
            raise ValueError('Every actual arm needs its frozen positive latent length')
        if self.stage=='residual' and self.lengths['J']!=self.lengths['C']:
            raise ValueError('J/C latent scales differ')
        self.identity=json.loads(json.dumps(identity,sort_keys=True,allow_nan=False))
        required={'scientific_registration','stage_registration','source_role','source_graph',
                  'parent','calibration','implementation','precision','initializers'}
        if not required<=set(self.identity):raise ValueError('Incomplete P4 source/recipe identity')
        for name,model in models.items():
            wanted=components.DirectResidual if name in ('R_HX','warm-R_HX') else components.BottleneckResidual
            if type(model) is not wanted or next(model.parameters()).device!=self.device:
                raise ValueError('Wrong P4 architecture/device '+name)
            if any(p.dtype!=torch.float32 or not p.requires_grad for p in model.parameters()):
                raise ValueError('All new P4 parameters remain trainable FP32')
            if not finite_parameters(model):raise FloatingPointError('Nonfinite initial P4 weights')
            if wanted is components.BottleneckResidual and model.stop_display!=(name=='C'):
                raise ValueError('Only C stops the display-to-code gradient')
            model.train()
        if len({float(m.display.radius) for m in models.values()})!=1:
            raise ValueError('All arms require the same fixed display radius')
        if self.stage=='residual' and tree_digest(models['J'].state_dict())!=tree_digest(models['C'].state_dict()):
            raise ValueError('J/C must begin from the identical complete warm state')
        self.initial_model_sha256=state_identity(models)
        self.optimizers={k:components.fresh_optimizer(m,self.stage) for k,m in models.items()}
        self.optimizer_contracts={k:[{field:cpu_copy(value) for field,value in group.items()
            if field not in ('params','lr')} for group in optimizer.param_groups]
            for k,optimizer in self.optimizers.items()}
        self.optimizer_parameters={k:[tuple(id(p) for p in g['params']) for g in o.param_groups]
            for k,o in self.optimizers.items()}
        self.observer=observer
        if mode=='production' and observer is None:
            raise ValueError('Production requires the complete registered observer')
        self.output=Path(output)
        if self.output.exists():raise FileExistsError('Use a fresh owned P4 attempt directory')
        self.output.mkdir(parents=True)
        self.tape_path=self.output/'accepted-packs.sha256'
        self.tape=self.tape_path.open('xb',buffering=0);self.tape_digest=hashlib.sha256()
        self.attempted_updates=0;self.saved_update=None;self.failure=None;self.stop_requested=False
        self.exclusive_seconds={k:0. for k in models};self.prior_seconds=0.;self.started=None
        self.run_called=False;self.restored=False;self.closed=False
        self.statistics={k:dict(loss_sum=0.,display_loss_sum=0.,latent_loss_sum=0.,
            unique_forward_endpoints=0,endpoint_occurrences=0,last_loss=None) for k in models}
        self.history=[]
        if observer is not None:
            try:observer.bind(self)
            except BaseException as error:
                self.failure=dict(type=type(error).__name__,message=str(error),in_memory_state_resumable=False)
                self.closed=True
                try:self.tape.close()
                except BaseException as close_error:
                    raise BaseExceptionGroup('P4 observer binding and tape closure failed',[error,close_error])
                raise

    def check_inputs(self):
        validate_environment()
        if (self.source is not self.source_object or self.source._version!=self.source_version
            or module_configuration([('parent',self.parent)])!=self.parent_configuration
            or any(x._version!=v for x,v in self.parent_versions)):
            raise RuntimeError('Bound source or frozen parent was mutated')
        if self.parent.training or any(p.requires_grad for p in self.parent.parameters()):
            raise RuntimeError('Frozen parent configuration changed')
        self.stream.check_bound()

    def validate_optimizer(self,name,successful_updates,learning_rate):
        """Check canonical AdamW contract and every moment before acceptance."""
        optimizer=self.optimizers[name]
        if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups)!=len(self.optimizer_contracts[name]):
            raise ValueError('P4 optimizer class/group count changed')
        parameters=[]
        for i,group in enumerate(optimizer.param_groups):
            contract={k:v for k,v in group.items() if k not in ('params','lr')}
            if contract!=self.optimizer_contracts[name][i] or group['lr']!=learning_rate:
                raise ValueError('P4 optimizer recipe/LR changed '+name)
            if tuple(id(p) for p in group['params'])!=self.optimizer_parameters[name][i]:
                raise ValueError('P4 optimizer parameter order changed '+name)
            parameters.extend(group['params'])
        if successful_updates==0:
            if optimizer.state:raise ValueError('Fresh P4 stage must have empty optimizer state')
            return
        if set(optimizer.state)!=set(parameters):raise ValueError('Optimizer state/parameter roster differs')
        for parameter in parameters:
            state=optimizer.state[parameter]
            if set(state)!= {'step','exp_avg','exp_avg_sq'}:
                raise ValueError('Canonical non-AMSGrad AdamW state required')
            step=state['step']
            if (not isinstance(step,torch.Tensor) or step.shape!=() or step.dtype!=torch.float32
                or step.device.type!='cpu' or not bool(torch.isfinite(step)) or float(step)!=successful_updates):
                raise ValueError('AdamW parameter step differs from committed cursor')
            for key in ('exp_avg','exp_avg_sq'):
                moment=state[key]
                if (not isinstance(moment,torch.Tensor) or moment.shape!=parameter.shape
                    or moment.dtype!=torch.float32 or moment.device!=parameter.device
                    or not bool(torch.isfinite(moment).all())):
                    raise FloatingPointError('Nonfinite or incompatible AdamW '+key+' '+name)
                if key=='exp_avg_sq' and bool((moment<0).any()):
                    raise ValueError('Negative AdamW second moment')

    def elapsed(self):
        return self.prior_seconds+(0. if self.started is None else synchronized_time(self.device)-self.started)

    def step(self):
        if self.failure is not None or self.closed:raise RuntimeError('Failed/closed P4 attempt cannot step')
        self.check_inputs();self.attempted_updates+=1
        pack=self.stream.next();digest=pack.digest(self.stream.ids)
        endpoints,inverse=torch.unique(torch.cat((pack.left,pack.right)),sorted=True,return_inverse=True)
        x=self.source[endpoints]
        if not bool(torch.isfinite(x).all()):raise FloatingPointError('Nonfinite canonical P4 source')
        y0,h=self.parent(x);left=inverse[:16384];right=inverse[16384:]
        if (x.shape!=(len(endpoints),768) or h.shape!=x.shape or y0.shape!=(len(endpoints),3)
            or h.requires_grad or y0.requires_grad):raise RuntimeError('Native frozen-parent interface differs')
        learning_rate=(.001 if self.stage=='warm' else components.residual_learning_rate(
            self.stream.successful_updates,warmup_steps=0))
        records={}
        batch=dict(pack=pack,endpoints=endpoints,x=x,h=h,y0=y0,left=left,right=right)
        # Clear every previous gradient before observing the new pack. Exact
        # resumed checkpoints do not need to serialize stale prior-step .grad;
        # all arms have the same None gradient boundary in either execution.
        for name,optimizer in self.optimizers.items():
            start=synchronized_time(self.device);optimizer.zero_grad(set_to_none=True)
            self.exclusive_seconds[name]+=synchronized_time(self.device)-start
        if self.observer is not None:self.observer.before_step(self,batch)
        # Validate every gradient before applying any optimizer. A nonfinite
        # optimizer result still makes the complete in-memory attempt invalid.
        for name,model in self.models.items():
            start=synchronized_time(self.device);optimizer=self.optimizers[name]
            for group in optimizer.param_groups:group['lr']=learning_rate
            loss,details=components.objective(model,x,h,y0,left,right,pack.labels,
                latent_length=self.lengths[name],stage=self.stage)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite P4 objective '+name)
            loss.backward()
            parameters=[p for group in optimizer.param_groups for p in group['params']]
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
                raise FloatingPointError('Missing/nonfinite required P4 gradient '+name)
            records[name]=dict(loss=float(loss.detach()),latent=float(details['latent_loss'].detach()),
                display=0. if self.stage=='warm' else float(details['display_loss'].detach()))
            if self.observer is not None:self.observer.gradient(self,name)
            del loss,details
            self.exclusive_seconds[name]+=synchronized_time(self.device)-start
        for name,model in self.models.items():
            start=synchronized_time(self.device);self.optimizers[name].step()
            if not finite_parameters(model):raise FloatingPointError('Nonfinite P4 optimizer result '+name)
            self.validate_optimizer(name,self.stream.successful_updates+1,learning_rate)
            self.exclusive_seconds[name]+=synchronized_time(self.device)-start
        if self.observer is not None:self.observer.after_step(self,batch)
        if self.stream.commit()!=digest:raise RuntimeError('P4 accepted events changed')
        self.tape.write(bytes.fromhex(digest));self.tape_digest.update(bytes.fromhex(digest))
        for name,value in records.items():
            stats=self.statistics[name];stats['loss_sum']+=value['loss'];stats['last_loss']=value['loss']
            stats['display_loss_sum']+=value['display'];stats['latent_loss_sum']+=value['latent']
            stats['unique_forward_endpoints']+=len(endpoints);stats['endpoint_occurrences']+=32768
        record=dict(successful_updates=self.stream.successful_updates,learning_rate=learning_rate,
            accepted_digest=digest,unique_forward_endpoints=len(endpoints),losses=records)
        if self.observer is not None:self.observer.accepted(self,record)
        return record

    def checkpoint(self):
        if self.failure is not None or self.closed or self.stream.pending is not None or not self.stream.healthy:
            raise RuntimeError('Only a complete healthy P4 update can be checkpointed')
        self.check_inputs();self.tape.flush();os.fsync(self.tape.fileno())
        u=self.stream.successful_updates
        value=dict(schema='p4-paired-stage-resume-v2',identity=self.identity,stage=self.stage,mode=self.mode,
            selected_endpoint=self.selected_endpoint,latent_lengths=self.lengths,
            models={k:m.state_dict() for k,m in self.models.items()},
            optimizers={k:o.state_dict() for k,o in self.optimizers.items()},stream=self.stream.state_dict(),
            initial_model_sha256=self.initial_model_sha256,successful_updates=u,
            attempted_updates=self.attempted_updates,accepted_tape_bytes=self.tape.tell(),
            accepted_tape_sha256=self.tape_digest.hexdigest(),statistics=self.statistics,history=self.history,
            occupied_seconds_before_checkpoint=self.elapsed(),exclusive_seconds=self.exclusive_seconds,
            global_cpu_rng=torch.get_rng_state(),
            global_device_rng=torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None,
            observer=None if self.observer is None else self.observer.state_dict(),
            schedule=dict(horizon=650874,warmup_steps=0,clock='successful_residual_updates'))
        if value['accepted_tape_bytes']!=32*u:raise RuntimeError('Accepted tape/cursor mismatch')
        atomic_torch_save(self.output/'latest.pt',cpu_copy(value));self.saved_update=u

    def export(self):
        if self.failure is not None or not self.stream.healthy or self.stream.pending is not None:
            raise RuntimeError('Cannot export uncommitted P4 weights')
        u=self.stream.successful_updates
        for name,model in self.models.items():
            path=self.output/f'{name}-u{u}.pt'
            if path.exists():raise FileExistsError('P4 scientific export cannot be overwritten')
            atomic_torch_save(path,cpu_copy(dict(schema='p4-stage-inference-v1',identity=self.identity,
                mode=self.mode,stage=self.stage,arm=name,successful_updates=u,
                radius=float(model.display.radius),latent_length=self.lengths[name],model=model.state_dict(),
                initial_model_sha256=self.initial_model_sha256,event_hash_chain=self.stream.hash_chain,
                accepted_tape_sha256=self.tape_digest.hexdigest())))

    def restore(self,checkpoint,tape,*,expected_start,prior_occupied_seconds):
        """Caller authenticates exact files and new-attempt continuation authority."""
        if (self.run_called or self.restored or self.stream.successful_updates or self.tape.tell()
            or self.failure is not None or self.closed):raise RuntimeError('Restore into one fresh attempt only')
        try:
            value=torch.load(checkpoint,map_location='cpu',weights_only=False)
            expected=dict(schema='p4-paired-stage-resume-v2',identity=self.identity,mode=self.mode,
                stage=self.stage,selected_endpoint=self.selected_endpoint,latent_lengths=self.lengths,
                initial_model_sha256=self.initial_model_sha256,
                schedule=dict(horizon=650874,warmup_steps=0,clock='successful_residual_updates'))
            if any(value[k]!=v for k,v in expected.items()):raise ValueError('P4 resume recipe/identity changed')
            if (type(expected_start) is not int or not 0<=expected_start<self.selected_endpoint
                or value['successful_updates']!=expected_start or value['attempted_updates']!=expected_start
                or value['accepted_tape_bytes']!=32*expected_start
                or set(value['models'])!=set(self.models) or set(value['optimizers'])!=set(self.models)):
                raise ValueError('P4 resume cursor/arm roster differs')
            if (not math.isfinite(prior_occupied_seconds) or prior_occupied_seconds<value['occupied_seconds_before_checkpoint']
                or sum(value['exclusive_seconds'].values())>prior_occupied_seconds):
                raise ValueError('Resume cannot discard occupied work or overlap exclusive clocks')
            from .p1_model_assets_v2 import load_exact_state
            for name,model in self.models.items():
                load_exact_state(model,value['models'][name]);self.optimizers[name].load_state_dict(value['optimizers'][name])
                # load_state_dict can cast values. Reject any resulting change
                # to original scalar/tensor optimizer metadata, including steps.
                if tree_digest(self.optimizers[name].state_dict())!=tree_digest(value['optimizers'][name]):
                    raise ValueError('P4 optimizer reconstruction changed '+name)
                lr=.001 if self.stage=='warm' or expected_start==0 else components.residual_learning_rate(expected_start-1,warmup_steps=0)
                self.validate_optimizer(name,expected_start,lr)
            self.stream.load_state_dict(value['stream'])
            if self.stream.successful_updates!=expected_start:raise ValueError('Event cursor differs from model cursor')
            remaining=32*expected_start
            with Path(tape).open('rb') as source:
                while remaining:
                    block=source.read(min(8*1024**2,remaining))
                    if not block:raise ValueError('Truncated P4 accepted tape')
                    self.tape.write(block);self.tape_digest.update(block);remaining-=len(block)
            if self.tape_digest.hexdigest()!=value['accepted_tape_sha256']:
                raise ValueError('Accepted P4 event prefix differs')
            torch.set_rng_state(value['global_cpu_rng'])
            if self.device.type=='cuda':torch.cuda.set_rng_state(value['global_device_rng'],self.device)
            elif value['global_device_rng'] is not None:raise ValueError('Unexpected GPU RNG in CPU resume')
            for name in ('attempted_updates','statistics','history','exclusive_seconds'):
                setattr(self,name,value[name])
            if self.observer is None:
                if value['observer'] is not None:raise ValueError('Missing registered P4 observer on restore')
            else:self.observer.load_state_dict(value['observer'],successful_updates=expected_start)
            self.prior_seconds=float(prior_occupied_seconds);self.saved_update=expected_start;self.restored=True
        except BaseException as error:
            self.failure=dict(type=type(error).__name__,message=str(error),in_memory_state_resumable=False)
            raise

    def run(self,*,stop_after=None):
        if self.run_called or self.failure is not None or self.closed:
            raise RuntimeError('Each reviewed attempt runs once')
        # A qualification prefix permits a real serialization/resume test
        # under one fixed endpoint. Production interruptions use SIGTERM only.
        if stop_after is not None and (self.mode!='qualification' or type(stop_after) is not int
                or not self.stream.successful_updates<stop_after<self.selected_endpoint):
            raise ValueError('Only a prospective qualification prefix can stop early')
        self.run_called=True;old=None;handler_installed=False;primary_error=None
        try:
            self.started=synchronized_time(self.device)
            old=signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM,lambda *_:setattr(self,'stop_requested',True));handler_installed=True
            if self.stream.successful_updates==0:
                self.export()
                if self.observer is not None:self.observer.at_checkpoint(self,0)
                self.checkpoint()
            while self.stream.successful_updates<self.selected_endpoint and not self.stop_requested:
                record=self.step();u=self.stream.successful_updates
                if u%64==0 or u==self.selected_endpoint:
                    self.history.append(dict(record,occupied_seconds=self.elapsed(),exclusive_seconds=dict(self.exclusive_seconds)))
                if u in (80000,161551) or u==self.selected_endpoint:
                    self.export()
                    if self.observer is not None:self.observer.at_checkpoint(self,u)
                if u%8192==0 or u==self.selected_endpoint or u==stop_after:self.checkpoint()
                if u==stop_after:break
            self.checkpoint()
            elapsed=self.elapsed()
            if elapsed<sum(self.exclusive_seconds.values()):raise RuntimeError('P4 exclusive timing exceeds occupied work')
            return dict(status='complete' if self.stream.successful_updates==self.selected_endpoint else 'safely_checkpointed',
                successful_updates=self.stream.successful_updates,attempted_updates=self.attempted_updates,
                event_hash_chain=self.stream.hash_chain,accepted_tape_sha256=self.tape_digest.hexdigest(),
                history=self.history,statistics=self.statistics,occupied_seconds=elapsed,
                exclusive_seconds=self.exclusive_seconds,shared_seconds=elapsed-sum(self.exclusive_seconds.values()),
                mode=self.mode,stage=self.stage,selected_endpoint=self.selected_endpoint,
                observer=None if self.observer is None else self.observer.state_dict())
        except BaseException as error:
            primary_error=error
            self.failure=dict(type=type(error).__name__,message=str(error),last_complete_resume_update=self.saved_update,
                successful_updates=self.stream.successful_updates,attempted_updates=self.attempted_updates,
                in_memory_state_resumable=False)
            raise
        finally:
            cleanup_errors=[]
            operations=([lambda:signal.signal(signal.SIGTERM,old)] if handler_installed else [])
            operations.extend((self.tape.flush,lambda:os.fsync(self.tape.fileno()),self.tape.close))
            for operation in operations:
                try:operation()
                except BaseException as error:cleanup_errors.append(error)
            self.closed=True
            if cleanup_errors:
                prior_failure=self.failure
                self.failure=dict(type='P4FinalizationFailure',in_memory_state_resumable=False,
                    original_failure=prior_failure,cleanup_errors=[dict(type=type(e).__name__,message=str(e)) for e in cleanup_errors])
                errors=([primary_error] if primary_error is not None else [])+cleanup_errors
                raise BaseExceptionGroup('P4 attempt finalization failed; all closure operations attempted',errors)

