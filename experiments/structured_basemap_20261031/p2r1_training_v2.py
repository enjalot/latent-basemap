"""UNINSTALLED paired P2 R1 root-update engine; no fitting CLI or admission.

One complete event batch updates both roots atomically. Only finite numerical
failures get the single same-event replay. Integrity, resource and persistence
failures poison the engine; they do not select a new arithmetic recipe.
"""
from __future__ import annotations
import copy
import hashlib
import time
import numpy as np
import torch
from . import p2r1_components_v1 as model
from . import p2r1_events_v1 as event

SLICE_LADDER=(512,1024,2048,4096,8192,16384)


def numerical_mode(device):
    if (torch.get_default_dtype()!=torch.float32 or torch.is_autocast_enabled(device.type)
        or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
        or torch.backends.cudnn.benchmark or not torch.are_deterministic_algorithms_enabled()
        or torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1):
        raise ValueError('P2 requires deterministic FP32/no AMP/no TF32 and one numerical thread')
    if not torch.is_grad_enabled():raise ValueError('P2 training requires gradients')



def clone_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,np.ndarray):return value.copy()
    if isinstance(value,dict):return {key:clone_tree(item) for key,item in value.items()}
    if isinstance(value,list):return [clone_tree(item) for item in value]
    if isinstance(value,tuple):return tuple(clone_tree(item) for item in value)
    return copy.deepcopy(value)


def exact(left,right,label='state'):
    if isinstance(left,torch.Tensor):
        if not isinstance(right,torch.Tensor) or left.dtype!=right.dtype or left.shape!=right.shape or not torch.equal(left.cpu(),right.cpu()):raise ValueError('Changed tensor '+label)
    elif isinstance(left,np.ndarray):
        if not isinstance(right,np.ndarray) or left.dtype!=right.dtype or left.shape!=right.shape or not np.array_equal(left,right):raise ValueError('Changed array '+label)
    elif isinstance(left,dict):
        if not isinstance(right,dict) or set(left)!=set(right):raise ValueError('Changed keys '+label)
        for key in left:exact(left[key],right[key],label+'/'+str(key))
    elif isinstance(left,(tuple,list)):
        if type(left) is not type(right) or len(left)!=len(right):raise ValueError('Changed sequence '+label)
        for index,(a,b) in enumerate(zip(left,right)):exact(a,b,label+'/'+str(index))
    elif type(left) is not type(right) or left!=right:raise ValueError('Changed scalar '+label)


def rng_state(device):
    return {'torch_cpu':torch.get_rng_state().clone(),
            'torch_device':torch.cuda.get_rng_state(device).cpu().clone() if device.type=='cuda' else None,
            'numpy':clone_tree(np.random.get_state())}


def restore_rng(value,device):
    if set(value)!={'torch_cpu','torch_device','numpy'}:raise ValueError('Exact RNG roster required')
    torch.set_rng_state(value['torch_cpu']);np.random.set_state(value['numpy'])
    if device.type=='cuda':
        if value['torch_device'] is None:raise ValueError('CUDA RNG missing')
        torch.cuda.set_rng_state(value['torch_device'],device)
    elif value['torch_device'] is not None:raise ValueError('CPU checkpoint gained CUDA state')
    exact(rng_state(device),value,'restored RNG')


def finite_tensors(values,label):
    groups={}
    for value in values:
        if not isinstance(value,torch.Tensor):raise TypeError('Expected actual tensor '+label)
        if value.is_floating_point() or value.is_complex():groups.setdefault((value.device,value.dtype),[]).append(value.detach().reshape(-1))
    for group in groups.values():
        if not bool(torch.isfinite(torch.cat(group)).all()):raise FloatingPointError('Nonfinite '+label)


def optimizer_finite(optimizer):
    values=[]
    for state in optimizer.state.values():
        for key,value in state.items():
            if not isinstance(value,torch.Tensor):raise ValueError('Unexpected non-tensor AdamW state '+key)
            values.append(value)
    finite_tensors(values,'AdamW state')


class PairedRoot:
    def __init__(self,law,reader,*,device,slice_size,identity,anchor_inputs):
        self.device=torch.device(device);numerical_mode(self.device)
        if type(slice_size) is not int or slice_size not in SLICE_LADDER:raise ValueError('Registered common event slice required')
        if not isinstance(identity,dict) or not identity:raise ValueError('Exact scientific/implementation identity required')
        if len(reader)!=len(law.ids):raise ValueError('Canonical reader/source population differs')
        self.identity=copy.deepcopy(identity);self.slice_size=slice_size;self.reader=reader;self.law=law
        self.roots=dict(zip(('A','B'),model.root_pair(anchor_inputs)))
        self.optimizers={};self.decay_masks={}
        for arm,root in self.roots.items():
            root.to(self.device);root.train();optimizer,mask=model.optimizer(root)
            self.optimizers[arm]=optimizer;self.decay_masks[arm]=mask
        self.stream=event.RootStream(law);self.tape=bytearray();self.witnesses={}
        self.failed=False;self.failure=None;self.replay_attempts=0;self.accepted_steps=0
        self.descriptors={arm:{name:value.detach().cpu().numpy().tobytes()
            for name,value in root.named_buffers()} for arm,root in self.roots.items()}
        self.validate_descriptors()
        self.validate_committed_optimizer(0)

    def healthy(self):
        if self.failed or self.stream.failed:raise RuntimeError('Poisoned paired engine requires a qualified durable checkpoint')

    def validate_descriptors(self,models=None):
        expected={}
        for arm,root in self.roots.items():
            actual=dict(root.named_buffers()) if models is None else {key:value for key,value in models[arm].items() if key in expected}
            if set(actual)!=set(expected):raise ValueError('Exact immutable Q descriptor roster required')
            for key,(dtype,shape) in expected.items():
                value=actual[key]
                if not isinstance(value,torch.Tensor) or value.dtype!=dtype or tuple(value.shape)!=shape or value.detach().cpu().numpy().tobytes()!=self.descriptors[arm][key]:
                    raise ValueError('Registered immutable Q descriptor changed '+arm+'/'+key)


    def snapshot_models(self):
        return {'models':{arm:clone_tree(root.state_dict()) for arm,root in self.roots.items()},
                'optimizers':{arm:clone_tree(opt.state_dict()) for arm,opt in self.optimizers.items()},
                'rng':rng_state(self.device)}

    def restore_models(self,snapshot):
        if set(snapshot)!={'models','optimizers','rng'}:raise ValueError('Exact paired model snapshot required')
        if set(snapshot['models'])!={'A','B'} or set(snapshot['optimizers'])!={'A','B'}:raise ValueError('Both root snapshots required')
        self.validate_descriptors(snapshot['models'])
        for arm in ('A','B'):
            self.roots[arm].load_state_dict(snapshot['models'][arm],strict=True)
            # Optimizer.load_state_dict may alias CPU step tensors, including
            # with CUDA parameters. Every restore owns a new full optimizer
            # subtree so later steps cannot mutate caller or rollback images.
            self.optimizers[arm].load_state_dict(clone_tree(snapshot['optimizers'][arm]));self.optimizers[arm].zero_grad(set_to_none=True)
        restore_rng(snapshot['rng'],self.device)
        exact(self.snapshot_models(),snapshot,'restored paired model/Adam/RNG')

    def state_dict(self):
        self.healthy()
        try:
            self.validate_descriptors();self.validate_committed_optimizer(self.stream.successful_updates)
            if self.accepted_steps!=self.stream.successful_updates:raise ValueError('Paired checkpoint accepted count differs')
            event.integer(self.replay_attempts,'replay_attempts',0,self.accepted_steps)
            stream=self.stream.state_dict()
            if len(self.tape)!=32*self.stream.successful_updates or hashlib.sha256(self.tape).hexdigest()!=stream['accepted_tape_sha256']:
                raise ValueError('Actual accepted tape differs from stream')
            return {'schema':'p2-paired-root-state-v1','identity':copy.deepcopy(self.identity),
                    'device_type':self.device.type,'slice_size':self.slice_size,'decay_masks':copy.deepcopy(self.decay_masks),
                    'paired_models':self.snapshot_models(),'stream':stream,'tape':bytes(self.tape),
                    'scheduler':{'stage':'root','fixed_horizon':650874,'warmup':4096,
                        'next_successful_update':self.stream.successful_updates},
                    'witnesses':copy.deepcopy(self.witnesses),'replay_attempts':self.replay_attempts,
                    'accepted_steps':self.accepted_steps}
        except BaseException as error:
            self.failed=True;self.failure={'phase':'state_dict','type':type(error).__name__,'message':str(error)};raise

    def validate_committed_optimizer(self,count):
        expected_lr=model.learning_rate(count-1,'root') if count else .001
        for arm,root in self.roots.items():
            optimizer=self.optimizers[arm];named={id(p):name for name,p in root.named_parameters()}
            actual=[p for group in optimizer.param_groups for p in group['params']]
            if len(actual)!=len(named) or len(set(map(id,actual)))!=len(actual) or set(map(id,actual))!=set(named):raise ValueError('AdamW parameter attachment differs')
            if set(optimizer.state)!=(set(actual) if count else set()):raise ValueError('AdamW state contains missing or unattached parameters')
            for group in optimizer.param_groups:
                if (group['lr']!=expected_lr or group['betas']!=(.9,.999) or group['eps']!=1e-8
                    or group['foreach'] is not False or group['fused'] is not False
                    or any(group.get(key,False) for key in ('amsgrad','maximize','capturable','differentiable'))):
                    raise ValueError('Committed AdamW numerical options differ')
                for parameter in group['params']:
                    if parameter.dtype!=torch.float32 or group['weight_decay']!=self.decay_masks[arm][named[id(parameter)]]:raise ValueError('Committed precision/decay mask differs')
                    state=optimizer.state.get(parameter,{})
                    if not count:
                        if state:raise ValueError('Initial optimizer already has moments')
                    else:
                        if set(state)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('Exact AdamW moments required')
                        if state['step'].dtype!=torch.float32 or state['step'].numel()!=1 or float(state['step'])!=count:raise ValueError('AdamW step differs from committed event count')
                        for key in ('exp_avg','exp_avg_sq'):
                            if state[key].dtype!=torch.float32 or state[key].shape!=parameter.shape:raise ValueError('Moment dtype/shape differs')
            finite_tensors(list(root.parameters()),'restored model');optimizer_finite(optimizer)


    def restore(self,state):
        self.healthy()
        try:
            if self.stream.successful_updates or self.stream.pending is not None or self.tape:raise ValueError('Fresh engine restore only')
            expected=set(self.state_dict())
            if set(state)!=expected or state['schema']!='p2-paired-root-state-v1' or state['identity']!=self.identity or state['device_type']!=self.device.type or state['slice_size']!=self.slice_size or state['decay_masks']!=self.decay_masks:
                raise ValueError('Exact paired recipe/backend/slice/decay state required')
            count=event.integer(state['stream']['successful_updates'],'successful_updates',0,650874)
            if state['scheduler']!={'stage':'root','fixed_horizon':650874,'warmup':4096,'next_successful_update':count}:raise ValueError('Fixed-horizon schedule changed')
            if event.integer(state['accepted_steps'],'accepted_steps',0,650874)!=count:raise ValueError('Paired accepted count differs')
            replay=event.integer(state['replay_attempts'],'replay_attempts',0,count)
            witnesses=state['witnesses']
            if not isinstance(witnesses,dict):raise ValueError('Explicit intermediate witness map required')
            for key,value in witnesses.items():
                update=event.integer(key,'witness update',1,count)
                if value!=state['tape'][(update-1)*32:update*32].hex():raise ValueError('Intermediate batch witness differs')
            new_stream=event.RootStream(self.law);new_stream.restore(state['stream'],state['tape'])
            self.restore_models(state['paired_models']);self.validate_committed_optimizer(count)
            self.stream=new_stream;self.tape=bytearray(state['tape']);self.witnesses=copy.deepcopy(witnesses)
            self.replay_attempts=replay;self.accepted_steps=count
            exact(self.state_dict(),state,'complete restored paired state')
        except BaseException as error:
            self.failed=True;self.failure={'phase':'restore','type':type(error).__name__,'message':str(error)};raise

    def step(self,*,witness=False,fault=None):
        """fault is only for admitted synthetic qualification; absent in pilots.

        One commit covers both models. No consumed event or checkpoint is
        published after a partial update/commit. Caller owns durable exports.
        """
        self.healthy();started=time.monotonic();snapshot=None;pack=None
        metrics={'arm_seconds':{'A':0.,'B':0.},'attempts':0,'source_occurrences':0}
        try:
            numerical_mode(self.device);self.validate_descriptors()
            if type(witness) is not bool:raise ValueError('Explicit witness flag required')
            before=time.monotonic();snapshot=self.snapshot_models();metrics['snapshot_seconds']=time.monotonic()-before
            before=time.monotonic();pack=self.stream.next();metrics['event_seconds']=time.monotonic()-before
            update=self.stream.successful_updates
            if update>=650874:raise ValueError('Fixed root schedule exhausted')
            for attempt in (0,1):
                metrics['attempts']+=1
                try:
                    if attempt:
                        before=time.monotonic();self.restore_models(snapshot);metrics['rollback_seconds']=time.monotonic()-before
                    for arm in ('A','B'):
                        before=time.monotonic()
                        try:
                            root=self.roots[arm];optimizer=self.optimizers[arm]
                            optimizer.zero_grad(set_to_none=True)
                            for group in optimizer.param_groups:group['lr']=model.learning_rate(update,'root')
                            accumulated=0.
                            for begin in range(0,16384,self.slice_size):
                                end=min(begin+self.slice_size,16384);size=end-begin
                                indices=np.concatenate((pack['a'][begin:end],pack['b'][begin:end]))
                                canonical=self.reader[indices];metrics['source_occurrences']+=len(indices)
                                if isinstance(canonical,torch.Tensor):
                                    if canonical.dtype!=torch.float32 or tuple(canonical.shape)!=(2*size,768) or canonical.device!=self.device or not bool(torch.isfinite(canonical).all()):raise ValueError('Canonical resident training input differs')
                                    x=canonical
                                else:
                                    if canonical.dtype!=np.float32 or canonical.shape!=(2*size,768) or not np.isfinite(canonical).all():raise ValueError('Canonical training input differs')
                                    x=torch.from_numpy(canonical).to(self.device)
                                with model.batch_checks():
                                    y,p,_,_=root(x)
                                left=torch.arange(size,device=self.device);right=left+size
                                labels=torch.from_numpy(np.array(pack['label'][begin:end],copy=True)).to(self.device)
                                loss=model.event_losses(y,p,left,right,labels,'root').sum()/16384
                                if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite complete-event slice loss')
                                loss.backward();accumulated+=float(loss.detach())
                                del x,y,p,left,right,labels,loss,canonical,indices
                            gradient=torch.nn.utils.clip_grad_norm_(root.parameters(),1.,error_if_nonfinite=False)
                            if not bool(torch.isfinite(gradient)):raise FloatingPointError('Nonfinite complete-event gradient norm')
                            finite_tensors([parameter.grad for parameter in root.parameters()],'gradients')
                            optimizer.step();finite_tensors(list(root.parameters()),'updated model');optimizer_finite(optimizer)
                            if fault is not None:fault(arm,attempt,update,root,optimizer)
                            metrics.setdefault('losses',{})[arm]=accumulated
                        finally:
                            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
                            metrics['arm_seconds'][arm]+=time.monotonic()-before
                    break
                except FloatingPointError:
                    self.replay_attempts+=1
                    if attempt==1:
                        self.restore_models(snapshot)
                        raise
            before=time.monotonic();raw=self.stream.commit(pack);self.tape.extend(raw)
            self.accepted_steps+=1
            if witness:self.witnesses[self.stream.successful_updates]=raw.hex()
            if self.accepted_steps!=self.stream.successful_updates:raise RuntimeError('Paired commit cursor differs')
            metrics['commit_seconds']=time.monotonic()-before
            metrics.update(successful_update=self.stream.successful_updates,event_sha256=raw.hex(),
                unique_endpoints=len(np.unique(np.r_[pack['a'],pack['b']])))
            metrics['full_step_seconds']=time.monotonic()-started
            return metrics
        except BaseException as error:
            self.failed=True;self.failure={'phase':'step','type':type(error).__name__,'message':str(error),
                'last_committed_successful_updates':self.accepted_steps,'in_memory_resumable':False,
                'same_event_sha256':pack['event_sha256'] if pack is not None else None,
                'elapsed_seconds_including_failed_attempts':time.monotonic()-started,'partial_metrics':metrics}
            raise
