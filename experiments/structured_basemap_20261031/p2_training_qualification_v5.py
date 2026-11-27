"""UNINSTALLED exact P2 paired-update/replay fixture on synthetic source rows.

Uses actual A/G roots and 16,384-event batches. No corpus/model quality reads.
A separately admitted packet bounds execution; CPU and CUDA are distinct claims.
"""
from __future__ import annotations
import copy
import hashlib
import io
import numpy as np
import torch
from .p2_event_qualification_v2 import tiny_law,require,rejects
from .p2_training_v4 import PairedRoot,exact,rng_state


class SyntheticRows:
    def __init__(self):
        x=np.sin(np.arange(3*768,dtype=np.float32).reshape(3,768)*np.float32(.031))
        self.values=np.ascontiguousarray(x/np.linalg.norm(x,axis=1,keepdims=True),dtype=np.float32)
        self.requested_occurrences=0
    def __len__(self):return 3
    def __getitem__(self,indices):
        self.requested_occurrences+=len(indices);return self.values[indices].copy()


def qualify(device,guard=lambda:None):
    device=torch.device(device);law=tiny_law();reader=SyntheticRows()
    identity={'fixture':'p2-exact-native-paired-root-v1','source':'three-synthetic-canonical-rows',
        'architecture':'actual-R2-A-and-G','events':16384,'synthetic':True}
    optimizer_calls={'A':0,'G':0};rng_perturbations=[]
    def perturb_rng(label):
        before=rng_state(device)
        torch.rand(7,dtype=torch.float32,device='cpu');np.random.random_sample(7)
        if device.type=='cuda':torch.rand(7,dtype=torch.float32,device=device)
        after=rng_state(device)
        require(not torch.equal(before['torch_cpu'],after['torch_cpu']),'CPU RNG perturbation ineffective')
        require(before['numpy'][2:]!=after['numpy'][2:] or not np.array_equal(before['numpy'][1],after['numpy'][1]),'NumPy RNG perturbation ineffective')
        if device.type=='cuda':require(not torch.equal(before['torch_device'],after['torch_device']),'CUDA RNG perturbation ineffective')
        rng_perturbations.append(label)
    def fresh():
        guard();engine=PairedRoot(law,reader,device=device,slice_size=512,identity=identity)
        for arm,optimizer in engine.optimizers.items():
            original_step=optimizer.step
            def counted(*args,_arm=arm,_original=original_step,**kwargs):
                result=_original(*args,**kwargs);optimizer_calls[_arm]+=1;return result
            optimizer.step=counted
        return engine
    continuous=fresh();initial=continuous.state_dict()
    guard();continuous.step(witness=True);prefix=continuous.state_dict()
    guard();continuous.step(witness=True);endpoint=continuous.state_dict()
    # Serialize actual tensors, NumPy counters, optimizer and RNG state. Only
    # bytes made in this exact process are deserialized here.
    buffer=io.BytesIO();torch.save(prefix,buffer);payload=buffer.getvalue()
    restored_payload=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=False)
    exact(prefix,restored_payload,'complete checkpoint serialization')
    frozen_prefix=copy.deepcopy(prefix)
    resumed=fresh();perturb_rng('before serialized checkpoint restore');resumed.restore(restored_payload)
    guard();resumed.step(witness=True);exact(endpoint,resumed.state_dict(),'continuous2 versus restored1 plus1')
    exact(restored_payload,frozen_prefix,'caller checkpoint unchanged after resumed update')
    exact(prefix,frozen_prefix,'original checkpoint unchanged after serialized continuation')
    del resumed
    replay=fresh();replay.restore(prefix);injections=[]
    original_G_step=replay.optimizers['G'].step;G_attempt=[0]
    def once(*args,**kwargs):
        result=original_G_step(*args,**kwargs);G_attempt[0]+=1
        if G_attempt[0]==1:
            with torch.no_grad():next(replay.roots['G'].parameters()).fill_(float('inf'))
            injections.append({'arm':'G','attempt':0,'update':1,'injection':'nonfinite parameter before native finite check'})
            perturb_rng('failed first G tentative step')
        return result
    replay.optimizers['G'].step=once
    guard();metric=replay.step(witness=True);replayed=replay.state_dict()
    expected=copy.deepcopy(endpoint);expected['replay_attempts']=1
    exact(replayed,expected,'same-event full-pair rollback/replay')
    require(len(injections)==1 and metric['attempts']==2,'Permitted single replay did not occur')
    require(metric['event_sha256']==endpoint['stream']['last_batch_sha256'],'Replay changed accepted event')
    exact(prefix,frozen_prefix,'caller checkpoint unchanged after successful paired rollback/replay')
    del replay
    failed=fresh();failed.restore(prefix);failures=[]
    original_A_step=failed.optimizers['A'].step
    def twice(*args,**kwargs):
        result=original_A_step(*args,**kwargs)
        with torch.no_grad():next(iter(failed.optimizers['A'].state.values()))['exp_avg'].fill_(float('nan'))
        failures.append({'arm':'A','attempt':len(failures),'update':1,'injection':'nonfinite moment before native finite check'})
        perturb_rng('failed A tentative step '+str(len(failures)))
        return result
    failed.optimizers['A'].step=twice
    guard();rejects(lambda:failed.step(witness=True),'second numerical failure',types=(FloatingPointError,))
    require(len(failures)==2 and failed.failed and failed.stream.successful_updates==1 and failed.accepted_steps==1,'Second failure consumed an event or failed to poison pair')
    exact(failed.snapshot_models(),prefix['paired_models'],'terminal failure restored last committed pair')
    require(bytes(failed.tape)==prefix['tape'],'Terminal failure changed accepted tape')
    exact(prefix,frozen_prefix,'caller checkpoint unchanged after terminal double failure')
    for call in (failed.step,failed.state_dict,lambda:failed.restore(prefix)):rejects(call,'failed engine reuse')
    del failed
    # Bidirectional ownership: caller mutations after restore must not
    # reach the live engine. This adds no optimizer step or source gather.
    independent=fresh();caller=copy.deepcopy(frozen_prefix);independent.restore(caller)
    live_before=independent.state_dict()
    state_a=next(iter(caller['paired_models']['optimizers']['A']['state'].values()))
    state_a['step'].add_(17);state_a['exp_avg'].add_(1);state_a['exp_avg_sq'].add_(1)
    caller['paired_models']['optimizers']['A']['param_groups'][0]['lr']=.25
    exact(independent.state_dict(),live_before,'caller mutation cannot change restored optimizer')
    del independent,caller,live_before
    # Native committed restore must validate scientific options/moments, not
    # merely reproduce an invalid payload after load_state_dict.
    def first_state(state):return next(iter(state['paired_models']['optimizers']['A']['state'].values()))
    bad=[('recipe',lambda state:state['identity'].update(source='different')),
         ('replay_count',lambda state:state.update(replay_attempts=2)),
         ('unattached_adam_state',lambda state:state['paired_models']['optimizers']['A']['state'].__setitem__(99999,copy.deepcopy(first_state(state)))),
         ('schedule',lambda state:state['scheduler'].update(next_successful_update=2)),
         ('adam_lr',lambda state:state['paired_models']['optimizers']['A']['param_groups'][0].update(lr=.2)),
         ('adam_step',lambda state:first_state(state)['step'].fill_(3)),
         ('adam_nonfinite',lambda state:first_state(state)['exp_avg'].fill_(float('nan'))),
         ('accepted_tape',lambda state:state.update(tape=state['tape'][:-1])),
         ('witness',lambda state:state['witnesses'].update({1:'0'*64})),
         ('immutable_permutation',lambda state:state['paired_models']['models']['A'].update({'bank.permutation':torch.zeros(1024,dtype=torch.uint16)})),
         ('immutable_signs',lambda state:state['paired_models']['models']['G'].update({'bank.packed_signs':torch.zeros(128,dtype=torch.uint8)}))]
    rejected=[]
    for name,change in bad:
        guard();candidate=fresh();value=copy.deepcopy(prefix);change(value)
        rejects(lambda:candidate.restore(value),'invalid native restored '+name,types=(ValueError,RuntimeError,FloatingPointError))
        require(candidate.failed,'Failed native restore remained reusable '+name)
        for call in (candidate.step,candidate.state_dict,lambda:candidate.restore(prefix)):rejects(call,'invalid restore poison '+name)
        rejected.append(name);del candidate
    invalid_initial=fresh();bad_initial=copy.deepcopy(initial)
    bad_initial['paired_models']['optimizers']['A']['state'][99999]=copy.deepcopy(first_state(prefix))
    rejects(lambda:invalid_initial.restore(bad_initial),'unattached Adam state at zero updates')
    require(invalid_initial.failed,'Invalid initial state restore remained reusable');del invalid_initial
    broken_export=fresh();broken_export.restore(prefix);broken_export.tape[0]^=1
    rejects(broken_export.state_dict,'changed accepted tape during serialization')
    require(broken_export.failed,'Failed serialization remained reusable')
    for call in (broken_export.step,broken_export.state_dict,lambda:broken_export.restore(prefix)):rejects(call,'failed serialization poison')
    del broken_export
    broken_descriptor=fresh()
    broken_descriptor.roots['A'].bank.permutation=torch.zeros(1024,dtype=torch.uint16).to(device)
    rejects(broken_descriptor.step,'changed immutable Q at actual update boundary')
    require(broken_descriptor.failed and broken_descriptor.accepted_steps==0,'Changed Q executed or remained reusable')
    del broken_descriptor
    autocast_dtype=torch.float16 if device.type=='cuda' else torch.bfloat16
    with torch.autocast(device_type=device.type,dtype=autocast_dtype):
        rejects(fresh,'constructor under autocast')
    mode_changed=fresh()
    with torch.autocast(device_type=device.type,dtype=autocast_dtype):
        rejects(mode_changed.step,'update under autocast')
    require(mode_changed.failed and mode_changed.accepted_steps==0,'Wrong arithmetic executed or remained reusable')
    del mode_changed
    require(optimizer_calls=={'A':7,'G':5},'Actual optimizer-call work differs from bounded fixture')
    require(reader.requested_occurrences==393216,'Exact ordered source occurrence count differs')
    require(len(rng_perturbations)==4,'All intended RNG restore paths were not perturbed')
    return {'status':'passed','backend':str(device),'actual_roots':['A','G'],'slice_size':512,
        'scientific_events_per_arm_update':16384,'normal_paired_updates':3,'replay_attempted_pairs':2,
        'fatal_attempts_on_A':2,'actual_optimizer_steps_including_failed_attempts':sum(optimizer_calls.values()),'optimizer_calls_by_arm':optimizer_calls,
        'independent_RNG_perturbations':rng_perturbations,'parameter_and_Adam_nonfinite_detection_native':True,
        'continuous_endpoint':2,'resume_prefix':1,'resume_suffix':1,
        'exact_model_Adam_RNG_schedule_stream_tape_witness_parity':True,
        'full_pair_same_event_single_replay':True,'second_failure_abort_and_poison':True,
        'caller_checkpoint_unchanged_after_resume_replay_and_terminal_failure':True,
        'caller_optimizer_mutation_after_restore_does_not_reach_live_state':True,
        'invalid_native_restore_fields':rejected,'immutable_Q_restore_and_update_guards':True,
        'failed_export_poison':True,'constructor_and_update_autocast_rejection':True,'checkpoint_payload_bytes':len(payload),
        'checkpoint_payload_sha256':hashlib.sha256(payload).hexdigest(),
        'canonical_source_occurrences':reader.requested_occurrences,
        'scope':'Actual native roots and scientific-size batches on three synthetic records only; no full-million source, original corpus event construction, late checkpoint/serving/scorer costs or scientific geometry qualification.'}
