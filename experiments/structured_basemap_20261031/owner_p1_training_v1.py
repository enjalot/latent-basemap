"""Uninstalled P1/R4 exact timing continuation; no CLI or admission authority.

Preserves the original numerical update statements and full81920 production
horizon. New tagged checkpoints retain raw signed clock witnesses; historical
clipped or fresh-only checkpoints cannot be silently adopted for continuation.
"""
import copy
import os
import signal
from pathlib import Path
import torch
from . import p1_training as original,p1_training_clock_v1 as fresh
from .p1_clock_math_v1 import clock_parts,computed_seconds,seconds
from .p1_model_assets_v2 import load_exact_state
from .p1_cost_probe_v3 import tree_digest

synchronized_time=original.synchronized_time
state_identity=original.state_identity
atomic_torch_save=original.atomic_torch_save
POLICY='p1-unclipped-paired-clock-resume-v4'
SCHEMA='p1-stage-unclipped-clock-resume-v4'


def validate_clock(raw,arms):
    keys={'semantics','elapsed_seconds','exclusive_arm_seconds','shared_seconds','exact_arm_pipeline_seconds'}
    if (not isinstance(raw,dict) or set(raw)!=keys or raw['semantics']!='p1-unclipped-paired-clock-v1'
        or set(raw['exclusive_arm_seconds'])!=set(arms) or set(raw['exact_arm_pipeline_seconds'])!=set(arms)):
        raise ValueError('Complete exact raw paired clock required')
    shared,own=clock_parts(raw['elapsed_seconds'],raw['exclusive_arm_seconds'])
    if computed_seconds(raw['shared_seconds'])!=shared or any(computed_seconds(raw['exact_arm_pipeline_seconds'][a])!=own[a] for a in arms):
        raise ValueError('Stored raw paired clock decomposition differs')
    return seconds(raw['elapsed_seconds']),{a:seconds(v) for a,v in raw['exclusive_arm_seconds'].items()},shared,own


def monotone(previous,current):
    pe,px,ps,po=previous;ce,cx,cs,co=current
    if ce<pe or cs<ps or set(cx)!=set(px) or any(cx[a]<px[a] or co[a]<po[a] for a in px):
        raise ValueError('Nonmonotone exact cumulative timing witness')


def validate_committed_stream(stream,saved,expected_start):
    """Validate all serialized state before the inherited loader touches RNGs.

    Caller authenticates the checkpoint and graph/role identities. This checks
    complete types/shapes and the duplicated anchor RNG; exact post-load digest
    then prevents omission, coercion or normalization by that loader.
    """
    current=stream.state_dict()
    if not isinstance(saved,dict) or set(saved)!=set(current):
        raise ValueError('Complete stream schema required')
    for key in ('schema','identity','kind','batch_size','negative_population'):
        if tree_digest(saved[key],torch)!=tree_digest(current[key],torch):
            raise ValueError('Changed exact stream recipe '+key)
    for key in ('pending','pending_statistics'):
        if saved[key] is not None:raise ValueError('Only committed stream state can resume')
    for key in ('successful_updates','negative_attempts','empty_negative_events'):
        if type(saved[key]) is not int or saved[key]<0:raise ValueError('Invalid stream counter '+key)
    if saved['successful_updates']!=expected_start:raise ValueError('Stream update boundary differs')
    chain=saved['hash_chain']
    if type(chain) is not str or len(chain)!=64 or any(c not in '0123456789abcdef' for c in chain):
        raise ValueError('Malformed stream event hash chain')
    def tensor(value,template,label):
        if (type(value) is not torch.Tensor or value.layout!=torch.strided
            or value.dtype!=template.dtype or tuple(value.shape)!=tuple(template.shape)):
            raise ValueError('Changed serialized tensor schema '+label)
    for key,value in current.items():
        if isinstance(value,torch.Tensor):
            tensor(saved[key],value,key)
            if bool((saved[key]<0).any()):raise ValueError('Negative exposure count '+key)
    generators=saved['generators']
    if not isinstance(generators,dict) or set(generators)!=set(current['generators']):
        raise ValueError('Every stage-local generator is required')
    for key,value in current['generators'].items():tensor(generators[key],value,'generator '+key)
    cycle=saved['cycle']
    if not isinstance(cycle,dict) or set(cycle)!=set(current['cycle']):raise ValueError('Complete anchor cycle required')
    tensor(cycle['generator'],current['cycle']['generator'],'cycle generator')
    if not torch.equal(cycle['generator'].cpu(),generators['anchors'].cpu()):
        raise ValueError('Duplicated anchor generator is inconsistent')
    count=len(stream.cycle.rows);draws=expected_start*stream.batch_size
    if (type(cycle['position']) is not int or type(cycle['cycles_started']) is not int
        or cycle['position']!=(draws-1)%count+1 or cycle['cycles_started']!=(draws-1)//count+1):
        raise ValueError('Anchor cycle cursor differs from committed event count')
    permutation=cycle['permutation']
    if (type(permutation) is not torch.Tensor or permutation.layout!=torch.strided
        or permutation.dtype!=torch.int64 or tuple(permutation.shape)!=(count,)
        or bool(((permutation<0)|(permutation>=count)).any())):
        raise ValueError('Invalid complete anchor permutation')
    if not bool((torch.bincount(permutation.cpu(),minlength=count)==1).all()):
        raise ValueError('Anchor permutation must contain each position once')
    if 'local_exposure' in current:
        values=saved['local_exposure'];templates=current['local_exposure']
        if not isinstance(values,dict) or set(values)!=set(templates):raise ValueError('Complete local exposure required')
        for key,value in templates.items():
            if isinstance(value,torch.Tensor):
                tensor(values[key],value,'local '+key)
                if bool((values[key]<0).any()):raise ValueError('Negative local exposure '+key)
            elif type(values[key]) is not type(value) or values[key]!=value:
                raise ValueError('Changed local exposure identity '+key)
    return tree_digest(saved,torch)


class PairedFit(fresh.PairedFit):
    def __init__(self,*args,**kwargs):
        self.cleanup_errors=[]
        try:
            super().__init__(*args,**kwargs)
            self.clock_restored=False;self.clock_run_called=False
        except BaseException as error:
            self._close_owned(error)
            raise

    def _close_owned(self,primary=None,*,restore_handler=False,previous_handler=None):
        errors=[]
        if restore_handler:
            try:signal.signal(signal.SIGTERM,previous_handler)
            except BaseException as error:errors.append(('SIGTERM handler',error))
        for name in ('tape','replay'):
            handle=getattr(self,name,None)
            if handle is not None:
                try:handle.close()
                except BaseException as error:errors.append((name,error))
        self.cleanup_errors.extend(dict(resource=name,type=type(error).__name__,message=str(error)) for name,error in errors)
        if errors:
            if primary is not None:
                primary.add_note('Cleanup also failed: '+repr(self.cleanup_errors))
            else:
                self.failure=dict(type='CleanupFailure',message=repr(self.cleanup_errors),in_memory_state_resumable=False)
                raise RuntimeError('Attempt cleanup failed: '+repr(self.cleanup_errors)) from errors[0][1]

    def checkpoint(self,label='latest'):
        if self.failure is not None or self.stream.pending is not None:
            raise RuntimeError('Only a healthy committed boundary can be saved')
        self.update_clock()
        validate_clock(self.raw_clock,self.models)
        self.tape.flush();os.fsync(self.tape.fileno())
        value=dict(schema=SCHEMA,timing_policy=POLICY,identity=self.identity,stage=self.stage,mode=self.mode,
            constructors=self.constructors,models={name:model.state_dict() for name,model in self.models.items()},
            optimizers={name:optimizer.state_dict() for name,optimizer in self.optimizers.items()},
            stream=self.stream.state_dict(),successful_updates=self.stream.successful_updates,
            attempted_updates=self.attempted_updates,accepted_tape_bytes=self.tape.tell(),
            accepted_tape_sha256=self.tape_digest.hexdigest(),initial_model_sha256=self.initial_model_sha256,
            history=self.history,statistics=self.statistics,attributable_seconds=self.attributable_seconds,
            exclusive_arm_seconds=self.exclusive_arm_seconds,raw_clock=copy.deepcopy(self.raw_clock))
        if value['accepted_tape_bytes']!=32*self.stream.successful_updates:raise ValueError('Checkpoint tape/cursor mismatch')
        atomic_torch_save(self.output/(label+'.pt'),value);self.saved_update=self.stream.successful_updates

    def restore_into_new_attempt(self,bound_checkpoint,bound_tape,*,expected_start,prior_attempt_occupied_seconds):
        try:
            if (self.clock_run_called or self.clock_restored or self.failure is not None
                or self.stream.successful_updates!=0 or self.tape.tell()!=0):
                raise RuntimeError('One restore into a fresh exact attempt required')
            # u0 checkpoints precede initial grid publication in the inherited run
            # engine. Restart from the registered initializer instead of inventing
            # a missing u0 availability witness. Positive checkpoints retain it.
            if type(expected_start) is not int or not 0<expected_start<81920:
                raise ValueError('Positive incomplete registered update boundary required')
            saved=torch.load(bound_checkpoint,map_location='cpu',weights_only=False)
            expected=dict(schema=SCHEMA,timing_policy=POLICY,identity=self.identity,stage=self.stage,mode=self.mode,
                constructors=self.constructors,initial_model_sha256=self.initial_model_sha256,
                successful_updates=expected_start,attempted_updates=expected_start,accepted_tape_bytes=32*expected_start)
            for key in ('successful_updates','attempted_updates','accepted_tape_bytes'):
                if type(saved[key]) is not int or saved[key]<0:raise ValueError('Native nonnegative committed integer required: '+key)
            if any(saved[k]!=v for k,v in expected.items()):raise ValueError('Exact resumed recipe/cursor/initializer differs')
            if set(saved['models'])!=set(self.models) or set(saved['optimizers'])!=set(self.models):raise ValueError('Complete paired states required')
            final_clock=validate_clock(saved['raw_clock'],self.models)
            if (seconds(saved['attributable_seconds'])!=final_clock[0]
                or saved['exclusive_arm_seconds']!=saved['raw_clock']['exclusive_arm_seconds']):
                raise ValueError('Checkpoint/raw duration disagreement')
            prior=seconds(prior_attempt_occupied_seconds)
            if prior<final_clock[0]:raise ValueError('Prior occupied work cannot be discarded')
            expected_grid=([0]+list(range(1024,expected_start+1,1024)) if self.stage=='router'
                else [0]+[u for u in (40960,81920) if u<=expected_start])
            if (not isinstance(saved['history'],list) or any(not isinstance(v,dict) or type(v.get('successful_updates')) is not int or v['successful_updates']<0 for v in saved['history'])):
                raise ValueError('Native nonnegative history update integers required')
            if [v['successful_updates'] for v in saved['history']]!=expected_grid:raise ValueError('Complete pre-interruption grid required')
            previous=None
            for item in saved['history']:
                clock=validate_clock(item['raw_clock'],self.models)
                if seconds(item['complete_stage_elapsed_seconds'])!=clock[0]:raise ValueError('History elapsed/raw mismatch')
                if previous is not None:monotone(previous,clock)
                previous=clock
            if previous is not None:monotone(previous,final_clock)
            for name,model in self.models.items():
                load_exact_state(model,saved['models'][name]);self.optimizers[name].load_state_dict(copy.deepcopy(saved['optimizers'][name]))
                if tree_digest(self.optimizers[name].state_dict(),torch)!=tree_digest(saved['optimizers'][name],torch):
                    raise ValueError('Optimizer reconstruction changed '+name)
            expected_stream=validate_committed_stream(self.stream,saved['stream'],expected_start)
            self.stream.load_state_dict(saved['stream'])
            if tree_digest(self.stream.state_dict(),torch)!=expected_stream:
                raise ValueError('Stream/RNG reconstruction changed the committed state')
            if self.stream.successful_updates!=expected_start or self.stream.pending is not None:raise ValueError('Uncommitted stream state')
            remaining=32*expected_start
            with Path(bound_tape).open('rb') as source:
                while remaining:
                    block=source.read(min(8*1024**2,remaining))
                    if not block:raise ValueError('Truncated committed event prefix')
                    self.tape.write(block);self.tape_digest.update(block);remaining-=len(block)
            if self.tape_digest.hexdigest()!=saved['accepted_tape_sha256']:raise ValueError('Changed committed event prefix')
            if self.replay is not None:
                import hashlib
                replay=hashlib.sha256();remaining=32*expected_start
                while remaining:
                    block=self.replay.read(min(8*1024**2,remaining))
                    if not block:raise ValueError('Truncated historical replay prefix')
                    replay.update(block);remaining-=len(block)
                if replay.hexdigest()!=saved['accepted_tape_sha256']:raise ValueError('Historical replay prefix differs')
            for name in ('attempted_updates','history','statistics','exclusive_arm_seconds'):
                setattr(self,name,saved[name])
            self.raw_clock=copy.deepcopy(saved['raw_clock']);self.attributable_seconds=float(prior_attempt_occupied_seconds)
            self.saved_update=expected_start;self.clock_restored=True
        except BaseException as error:
            self.failure=dict(type=type(error).__name__,message=str(error),in_memory_state_resumable=False)
            self._close_owned(error)
            raise

    def run(self,stop_update,*,checkpoint_period=8192,router_export_period=1024):
        primary=None;previous_handler=None;restore_handler=False
        try:
            if self.clock_run_called or self.failure is not None:raise RuntimeError('One healthy run per admitted attempt')
            if self.stream.successful_updates and not self.clock_restored:raise ValueError('Unreviewed continuation state')
            self.clock_run_called=True
            if self.mode=='production' and stop_update!=81920:
                raise ValueError('Production cannot shorten the frozen81920-update horizon')
            if self.mode=='qualification' and stop_update not in (128,192,384):
                raise ValueError('Only registered bounded stage-pilot counts')
            if not self.stream.successful_updates<stop_update:raise ValueError('Do not step a completed checkpoint')
            if checkpoint_period!=8192 or router_export_period!=1024:raise ValueError('Prospective checkpoint/grid policy changed')
            previous_handler=signal.getsignal(signal.SIGTERM);restore_handler=True
            signal.signal(signal.SIGTERM,lambda *_:setattr(self,'stop_requested',True))
            self.started=synchronized_time(self.device);self.prior_elapsed=self.attributable_seconds
            if self.stream.successful_updates==0:
                self.export();self.checkpoint()
                self.history.append(self.grid_record())
            while self.stream.successful_updates<stop_update and not self.stop_requested:
                self.attempted_updates+=1;pack=self.stream.next();digest=pack.digest()
                if self.replay is not None and self.replay.read(32)!=bytes.fromhex(digest):
                    raise ValueError('Historical accepted event differs; matched comparison stops')
                # Each arm receives the same actual pack. On any partial
                # update failure, no event or tape entry is committed.
                records={}
                for name,model in self.models.items():
                    arm_started=synchronized_time(self.device)
                    loss,stats=self.step(model,self.features[name],pack)
                    norm=original.components.checked_update(model,self.optimizers[name],loss)
                    if self.stage=='router':
                        model.project_constraints()
                        if not all(bool(torch.isfinite(v).all()) for v in model.parameters()):
                            raise original.components.UncommittedUpdateFailure('Invalid post-projection router')
                    records[name]=(float(loss.detach()),stats,float(norm))
                    self.exclusive_arm_seconds[name]+=synchronized_time(self.device)-arm_started
                committed=self.stream.commit()
                if committed!=digest:raise RuntimeError('Accepted pack mutated during the model update')
                self.tape.write(bytes.fromhex(digest));self.tape_digest.update(bytes.fromhex(digest))
                for name,(loss,stats,norm) in records.items():
                    s=self.statistics[name];s['loss_sum']+=loss;s['last_loss']=loss;s['last_unclipped_gradient_norm']=norm
                    s['unique_endpoints']+=int(stats['unique_endpoints']);s['endpoint_occurrences']+=int(stats['endpoint_occurrences'])
                update=self.stream.successful_updates
                self.update_clock()
                export=update in (40960,81920) or (self.stage=='router' and update%router_export_period==0)
                if export:
                    self.export()
                    self.history.append(self.grid_record())
                if update%checkpoint_period==0 or update==stop_update:self.checkpoint()
            self.update_clock()
            if self.stream.pending is not None:raise RuntimeError('Stopping with an uncommitted event')
            self.checkpoint()
            self.update_clock()
        except BaseException as error:
            primary=error
            self.failure=dict(type=type(error).__name__,message=str(error),
                last_complete_resume_update=self.saved_update,uncommitted_attempt=self.attempted_updates,
                in_memory_state_resumable=False)
            # No failed state is serialized as a valid checkpoint. The stage
            # caller writes a failure receipt and retains the last complete one.
            raise
        finally:
            self._close_owned(primary,restore_handler=restore_handler,previous_handler=previous_handler)
        result=dict(status='complete' if self.stream.successful_updates==stop_update else 'safely_checkpointed',
            successful_updates=self.stream.successful_updates,attempted_updates=self.attempted_updates,
            accepted_tape_sha256=self.tape_digest.hexdigest(),event_hash_chain=self.stream.hash_chain,
            history=self.history,statistics=self.statistics,attributable_seconds=self.attributable_seconds,
            exclusive_arm_seconds=self.exclusive_arm_seconds)
        result['final_raw_clock']=copy.deepcopy(self.raw_clock);result['timing_policy']=POLICY
        result['resumed_positive_boundary']=self.clock_restored
        return result
