"""UNADMITTED transactional P1 training primitives.

No CLI or data discovery. A separately reviewed stage runner must provide the
complete card/role/graph identities, permitted stage and measured bounds. Every
failed paired update halts: the in-memory state is not a continuation point.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import time

import torch

from . import p1_components as components


def synchronized_time(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)
    return time.monotonic()


def atomic_torch_save(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.writing')
    if temporary.exists():raise FileExistsError('Unreviewed interrupted checkpoint exists')
    with temporary.open('xb') as stream:
        torch.save(value,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def state_identity(models):
    digest=hashlib.sha256()
    for arm,model in sorted(models.items()):
        digest.update(arm.encode()+b'\0')
        for name,value in sorted(model.state_dict().items()):
            digest.update(name.encode()+b'\0');digest.update(str(value.dtype).encode()+b'\0')
            digest.update(str(tuple(value.shape)).encode()+b'\0')
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def code_step(model,source,pack):
    endpoints=torch.cat((pack.anchor[:,None],pack.positive[:,None],pack.negative),1)
    values,count=components.evaluate_unique(model,source,endpoints)
    loss,statistics=components.sampled_code_loss(values[:,0],values[:,1],values[:,2:],pack.negative_present)
    return loss,dict(statistics,unique_endpoints=count,endpoint_occurrences=endpoints.numel())


def router_step(model,features,pack):
    if pack.uniform_rows is None:raise ValueError('Router needs independent uniform calibration records')
    endpoints=torch.stack((pack.anchor,pack.positive,pack.uniform_rows),1)
    values,count=components.evaluate_unique(model,features,endpoints)
    loss,statistics=components.router_loss(values[:,0],values[:,1],values[:,2],pack.importance)
    return loss,dict(statistics,unique_endpoints=count,endpoint_occurrences=endpoints.numel())


def local_step(model,features,pack):
    if pack.positive_chart is None or pack.negative_chart is None:
        raise ValueError('Local event pack must carry actual chart identities')
    endpoints=torch.cat((pack.anchor[:,None],pack.positive[:,None],pack.negative_anchor,pack.negative),1)
    chart=torch.cat((pack.positive_chart[:,None],pack.positive_chart[:,None],pack.negative_chart,pack.negative_chart),1)
    values,count=components.evaluate_unique(model,features,endpoints,chart)
    loss=components.local_loss(values[:,0],values[:,1],pack.importance,values[:,2:7],values[:,7:12],pack.negative_present)
    return loss,dict(unique_endpoints=count,endpoint_occurrences=endpoints.numel())


class PairedFit:
    """Common accepted events and all-or-halt model updates.

    Two arms have independent optimizer states and per-arm gradient clipping.
    Events advance only after every arm succeeds. This is not rollback after a
    failed in-memory step; only an earlier complete checkpoint can be resumed
    under a new reviewed continuation. One arm can also replay historical pack
    digests, requiring equality before each update and at every saved boundary.
    """
    def __init__(self,models,features,stream,stage,identity,constructors,output,
                 *,mode='production',replay_digest_path=None):
        if stage not in ('code','router','local') or mode not in ('qualification','production'):
            raise ValueError('Unknown registered P1 stage/mode')
        if stream.kind != stage or stream.batch_size != 1024:
            raise ValueError('P1/R4 requires a matching stage event law and batch size 1024')
        if not models or set(models)!=set(features) or set(models)!=set(constructors):
            raise ValueError('Complete arm/features/constructor roster required')
        self.models=dict(models);self.features=features;self.stream=stream;self.stage=stage;self.mode=mode
        self.identity=json.loads(json.dumps(identity,sort_keys=True,allow_nan=False));self.constructors=constructors
        required={'scientific_registration','stage_registration','source_role','source_graph','families','implementation','precision'}
        if not required<=set(identity):raise ValueError('Incomplete scientific stage identity')
        self.output=Path(output)
        if self.output.exists():raise FileExistsError('Each admitted attempt needs a new stage output')
        self.output.mkdir(parents=True)
        self.optimizers={name:components.adam(model.parameters()) for name,model in self.models.items()}
        self.device=next(iter(models.values())).parameters().__next__().device
        for model in self.models.values():model.train()
        self.step={'code':code_step,'router':router_step,'local':local_step}[stage]
        self.stop_requested=False;self.history=[];self.initial_model_sha256=state_identity(self.models)
        self.tape_path=self.output/'accepted-packs.sha256';self.tape=self.tape_path.open('xb',buffering=0)
        self.replay=Path(replay_digest_path).open('rb') if replay_digest_path is not None else None
        self.tape_digest=hashlib.sha256();self.attempted_updates=0;self.attributable_seconds=0.
        self.exclusive_arm_seconds={name:0. for name in models}
        self.statistics={name:dict(unique_endpoints=0,endpoint_occurrences=0,loss_sum=0.,last_loss=None) for name in models}
        self.saved_update=0;self.failure=None

    def checkpoint(self,label='latest'):
        if self.stream.pending is not None:raise RuntimeError('Cannot checkpoint an uncommitted event')
        self.tape.flush();os.fsync(self.tape.fileno())
        value=dict(schema='p1-stage-resume-v1',identity=self.identity,stage=self.stage,mode=self.mode,
            constructors=self.constructors,models={name:model.state_dict() for name,model in self.models.items()},
            optimizers={name:optimizer.state_dict() for name,optimizer in self.optimizers.items()},
            stream=self.stream.state_dict(),successful_updates=self.stream.successful_updates,
            attempted_updates=self.attempted_updates,accepted_tape_bytes=self.tape.tell(),
            accepted_tape_sha256=self.tape_digest.hexdigest(),initial_model_sha256=self.initial_model_sha256,
            history=self.history,statistics=self.statistics,attributable_seconds=self.attributable_seconds)
        value['exclusive_arm_seconds']=self.exclusive_arm_seconds
        atomic_torch_save(self.output/(label+'.pt'),value);self.saved_update=self.stream.successful_updates

    def export(self):
        update=self.stream.successful_updates
        for name,model in self.models.items():
            began=synchronized_time(self.device)
            path=self.output/f'{name}-u{update}.pt'
            if path.exists():raise FileExistsError('Scientific export cannot be overwritten')
            atomic_torch_save(path,dict(schema='p1-stage-inference-v1',identity=self.identity,
                stage=self.stage,constructor=self.constructors[name],arm=name,successful_updates=update,
                model=model.state_dict(),initial_model_sha256=self.initial_model_sha256,
                event_hash_chain=self.stream.hash_chain,accepted_tape_sha256=self.tape_digest.hexdigest(),
                elapsed_stage_seconds_before_this_export=self.attributable_seconds,mode=self.mode))
            self.exclusive_arm_seconds[name]+=synchronized_time(self.device)-began

    def update_clock(self):
        self.attributable_seconds=self.prior_elapsed+synchronized_time(self.device)-self.started
        shared=max(0.,self.attributable_seconds-sum(self.exclusive_arm_seconds.values()))
        return {name:shared+value for name,value in self.exclusive_arm_seconds.items()}

    def grid_record(self):
        attributed=self.update_clock()
        return dict(successful_updates=self.stream.successful_updates,
            complete_stage_elapsed_seconds=self.attributable_seconds,
            arm_pipeline_stage_seconds=attributed,
            event_hash_chain=self.stream.hash_chain,accepted_tape_sha256=self.tape_digest.hexdigest(),
            timing_scope='After model export completes. Shared event/receipt/checkpoint overhead attributed fully to each arm; other arms\' numerical update/export time excluded. Common preparation outside this stage is added by the pipeline report.')

    def restore_into_new_attempt(self,bound_checkpoint,bound_tape,*,expected_start,
                                 prior_attempt_occupied_seconds):
        """Caller has checked hashes and reviewed the continuation identity.

        Copy only the exact checkpoint prefix into this new attempt; never
        mutate or truncate the prior attempt's files. A tail is not accepted
        evidence and must be preserved/retired by its separate reviewed record.
        """
        if self.stream.successful_updates!=0 or self.tape.tell()!=0:raise RuntimeError('Restore requires a fresh attempt')
        saved=torch.load(bound_checkpoint,map_location='cpu',weights_only=False)
        if saved['schema']!='p1-stage-resume-v1' or saved['identity']!=self.identity:
            raise ValueError('Resume scientific/implementation identity changed')
        if saved['stage']!=self.stage or saved['mode']!=self.mode or saved['constructors']!=self.constructors:
            raise ValueError('Resume architecture/stage mismatch')
        if saved['successful_updates']!=expected_start or saved['accepted_tape_bytes']!=32*expected_start:
            raise ValueError('Resume successful-event boundary mismatch')
        if saved['initial_model_sha256']!=self.initial_model_sha256:raise ValueError('Resume initializer differs')
        remaining=saved['accepted_tape_bytes']
        with Path(bound_tape).open('rb') as source:
            while remaining:
                block=source.read(min(8*1024**2,remaining))
                if not block:raise ValueError('Incomplete accepted-event prefix')
                self.tape.write(block);self.tape_digest.update(block);remaining-=len(block)
        if self.tape_digest.hexdigest()!=saved['accepted_tape_sha256']:raise ValueError('Resume event prefix changed')
        for name,model in self.models.items():
            model.load_state_dict(saved['models'][name]);self.optimizers[name].load_state_dict(saved['optimizers'][name])
        self.stream.load_state_dict(saved['stream'])
        if self.stream.successful_updates!=expected_start or self.stream.pending is not None:
            raise ValueError('Checkpoint is not a complete committed stream boundary')
        for name in ('attempted_updates','history','statistics','attributable_seconds'):
            setattr(self,name,saved[name])
        self.exclusive_arm_seconds=saved['exclusive_arm_seconds']
        if prior_attempt_occupied_seconds<saved['attributable_seconds']:
            raise ValueError('Continuation cannot discard prior occupied work or checkpoint cost')
        # The reviewed prior-attempt receipt includes the checkpoint write,
        # shutdown and any work after this safe boundary. Charge it once in
        # the ledger and disclose conservative attribution to this pipeline.
        self.attributable_seconds=prior_attempt_occupied_seconds
        if self.replay is not None:
            replay=hashlib.sha256();remaining=32*expected_start
            while remaining:
                block=self.replay.read(min(8*1024**2,remaining))
                if not block:raise ValueError('Historical replay prefix is too short')
                replay.update(block);remaining-=len(block)
            if replay.hexdigest()!=saved['accepted_tape_sha256']:raise ValueError('Historical event prefix differs')
        self.saved_update=expected_start

    def run(self,stop_update,*,checkpoint_period=8192,router_export_period=1024):
        if self.mode=='production' and stop_update!=81920:
            raise ValueError('Production cannot shorten the frozen81920-update horizon')
        if self.mode=='qualification' and stop_update not in (128,192,384):
            raise ValueError('Only registered bounded stage-pilot counts')
        if not self.stream.successful_updates<stop_update:raise ValueError('Do not step a completed checkpoint')
        if checkpoint_period!=8192 or router_export_period!=1024:raise ValueError('Prospective checkpoint/grid policy changed')
        previous_handler=signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM,lambda *_:setattr(self,'stop_requested',True))
        self.started=synchronized_time(self.device);self.prior_elapsed=self.attributable_seconds
        try:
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
                    norm=components.checked_update(model,self.optimizers[name],loss)
                    if self.stage=='router':
                        model.project_constraints()
                        if not all(bool(torch.isfinite(v).all()) for v in model.parameters()):
                            raise components.UncommittedUpdateFailure('Invalid post-projection router')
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
            self.failure=dict(type=type(error).__name__,message=str(error),
                last_complete_resume_update=self.saved_update,uncommitted_attempt=self.attempted_updates,
                in_memory_state_resumable=False)
            # No failed state is serialized as a valid checkpoint. The stage
            # caller writes a failure receipt and retains the last complete one.
            raise
        finally:
            signal.signal(signal.SIGTERM,previous_handler)
            self.tape.close()
            if self.replay is not None:self.replay.close()
        return dict(status='complete' if self.stream.successful_updates==stop_update else 'safely_checkpointed',
            successful_updates=self.stream.successful_updates,attempted_updates=self.attempted_updates,
            accepted_tape_sha256=self.tape_digest.hexdigest(),event_hash_chain=self.stream.hash_chain,
            history=self.history,statistics=self.statistics,attributable_seconds=self.attributable_seconds,
            exclusive_arm_seconds=self.exclusive_arm_seconds)
