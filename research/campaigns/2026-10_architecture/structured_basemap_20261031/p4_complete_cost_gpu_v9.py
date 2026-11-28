"""UNINSTALLED bounded actual1M P4 GPU implementation/cost path.

No utility outcomes. Native fixtures and actual full-source warm/residual
prefix-resume paths are disposable; production must start at frozen state.
"""
import copy
import gc
import hashlib
import os
import subprocess
import signal
from pathlib import Path
import time
import numpy as np
import torch
from . import p4_components_v1 as components,p4_events_v1 as events
from . import p4_source_assets_v1 as graphs,p4_model_assets_v2 as assets
from . import p4_initialization_v7 as initialization,p4_training_v5 as training,p4_observer_v7 as observations
from .durable_common import bind,checked,read,immutable,MODULE,PYTHON
from .architecture_qualification_runner_v3 import process
from . import p4_cost_boundaries_v3 as boundaries

COMPONENTS=['native','graph','initialization','warm-prefix','warm-resumed','residual-prefix','residual-resumed','boundary-costs','serving','cold-serving']
PARAMETERS=dict(warm_updates=192,residual_updates=192,resume_prefix=8,actual_observer=True,
    calibration_rows=16384,latent_pairs=32768,projection_windows=[[0,4096],[4096,8192]],
    serving_rows=[1,32,256,1024],serving_warm_repeats=3,cleanup_seconds=50,cold_serving_arms=['parent','J','C','R_HX'],cold_serving_rows=32,
    cold_process_timeout_seconds=60,state_switches=[1,0,1],coordinate_scan_rows=[65536,262144],synthetic_late_update=161551,
    native_fixture_work=dict(committed_packs=517,partially_attempted_packs=2,successful_optimizer_steps=1296,
        normal_backward_calls=1300,additional_observer_autograd_calls=7200,
        static_inversion_parent_point_evaluations=1572864,checkpoint_parent_point_evaluations=65536,
        fixed_pack_parent_point_evaluations_maximum=7104))


def timed(function,device):
    if device.type=='cuda':torch.cuda.synchronize(device)
    start=time.monotonic();value=function()
    if device.type=='cuda':torch.cuda.synchronize(device)
    return value,time.monotonic()-start


def wire(value):
    """Retain tensor identities and full small scalar records, not huge arrays in JSON."""
    if isinstance(value,torch.Tensor):
        v=value.detach().cpu().contiguous();return dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest())
    if isinstance(value,np.ndarray):return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value,dict):return {k:wire(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [wire(v) for v in value]
    return value


def final_reload(fit):
    """Authenticate final serialized state and each inference export before retirement."""
    path=fit.output/'latest.pt';saved=torch.load(path,map_location='cpu',weights_only=False)
    expected=dict(schema='p4-paired-stage-resume-v2',identity=fit.identity,stage=fit.stage,mode=fit.mode,
        selected_endpoint=fit.selected_endpoint,latent_lengths=fit.lengths,successful_updates=192,
        initial_model_sha256=fit.initial_model_sha256,attempted_updates=fit.attempted_updates,
        accepted_tape_bytes=32*192,accepted_tape_sha256=fit.tape_digest.hexdigest(),
        schedule=dict(horizon=650874,warmup_steps=0,clock='successful_residual_updates'))
    if any(saved[k]!=v for k,v in expected.items()):raise ValueError('Final checkpoint metadata differs from completed fit')
    tape=bind(fit.tape_path)
    if fit.tape_path.stat().st_size!=32*192 or tape['sha256']!=saved['accepted_tape_sha256']:
        raise ValueError('Actual final accepted tape size/hash differs from committed checkpoint')
    actual=dict(global_cpu_rng=torch.get_rng_state(),
        global_device_rng=torch.cuda.get_rng_state(fit.device) if fit.device.type=='cuda' else None,models={k:m.state_dict() for k,m in fit.models.items()},optimizers={k:o.state_dict() for k,o in fit.optimizers.items()},
        stream=fit.stream.state_dict(),statistics=fit.statistics,history=fit.history,observer=fit.observer.state_dict())
    digests={}
    for key,value in actual.items():
        got=training.tree_digest(saved[key]);want=training.tree_digest(value)
        if got!=want:raise ValueError('Final serialized state differs: '+key)
        digests[key]=got
    exports={};models={}
    for name,original in fit.models.items():
        export_path=fit.output/(name+'-u192.pt');value=torch.load(export_path,map_location='cpu',weights_only=False)
        expected_export=dict(schema='p4-stage-inference-v1',identity=fit.identity,mode=fit.mode,stage=fit.stage,arm=name,
            successful_updates=192,radius=float(original.display.radius),latent_length=fit.lengths[name],
            initial_model_sha256=fit.initial_model_sha256,event_hash_chain=fit.stream.hash_chain,
            accepted_tape_sha256=fit.tape_digest.hexdigest())
        if any(value[k]!=v for k,v in expected_export.items()):raise ValueError('Final inference export metadata differs '+name)
        if training.tree_digest(value['model'])!=training.tree_digest(saved['models'][name]):raise ValueError('Export/final checkpoint model differs '+name)
        model=assets.construct(name,value['radius']).to(fit.device);model.load_state_dict(value['model'],strict=True)
        if training.tree_digest(model.state_dict())!=training.tree_digest(original.state_dict()):raise ValueError('Reconstructed native inference model differs '+name)
        models[name]=model;exports[name]=dict(artifact=bind(export_path),state_sha256=training.tree_digest(value['model']))
    del actual,saved;gc.collect()
    return models,dict(status='passed',checkpoint=bind(path),accepted_tape=tape,state_sha256=digests,exports=exports,
        scope='Actual192update final model/AdamW/event/observer/history/RNG deserialization and actual accepted-tape identity equals the committed in-memory state. No192-to193 optimizer step is performed; actual resumed updates are from the bound u8 prefix.')


def run(source,scientific,request,binding,inputs,workspace,publish,retire):
    if request['parameters']!=PARAMETERS:raise ValueError('Exact finite GPU work roster required')
    device=torch.device('cuda:0')
    from . import p4_qualification_v1 as primitive_fixture,p4_event_qualification_v1 as event_fixture
    from . import p4_source_qualification_v1 as source_fixture,p4_training_qualification_v8 as trainer_fixture
    directory=workspace.create('native');native={}
    for name,function in [('components',lambda:primitive_fixture.run_fixture_suite(device)),
        ('events_cpu',lambda:event_fixture.run_fixture_suite(torch.device('cpu'))),('events_cuda',lambda:event_fixture.run_fixture_suite(device)),
        ('source',lambda:source_fixture.run_fixture_suite(device)),('trainer',lambda:trainer_fixture.run_fixture_suite(device,directory/'trainer'))]:
        value,seconds=timed(function,device);native[name]=dict(result=wire(value),seconds=seconds);publish('native',native)
    gc.collect();torch.cuda.empty_cache();retire('native',native)
    directory=workspace.create('graph');graph_record,graph_seconds=timed(lambda:graphs.prepare(source,scientific['source_identity'],directory/'assets'),device)
    graph_binding=bind(directory/'assets/complete.json');graph_record,arrays=graphs.load(graph_binding)
    role,ids,families,manifest=graphs.authenticate(source,scientific['source_identity'])
    copied={key:torch.from_numpy(np.array(arrays[key],copy=True)).to(device) for key in ('offsets','targets','ordered_ids')}
    graph_identity=dict(producer=graph_binding,identity=scientific['source_identity'],arrays=graph_record['arrays'])
    init_dir=workspace.create('initialization')
    pairs,fixed,events_record=initialization.freeze_calibration_events(arrays,init_dir/'events')
    for value in arrays.values():
        if getattr(value,'_mmap',None) is not None:value._mmap.close()
    arrays.clear();gc.collect()
    publish('graph',dict(seconds=graph_seconds,record=graph_record,device_array_bytes=sum(v.numel()*v.element_size() for v in copied.values()),
        simultaneous_scope='Full original graph reconstruction/canonicalization plus source mappings; retained CSR copied to device before exact owned scratch retirement.'))
    retire('graph',dict(seconds=graph_seconds,record=graph_record,graph_identity=graph_identity))
    (parent,parent_record),parent_seconds=timed(lambda:assets.parent(scientific['parent'],expected_roles=scientific['source_identity']['roles'],device=device),device)
    (resident,resident_record),resident_seconds=timed(lambda:initialization.resident_source(role,device,expected_sha256=manifest['normalized_input_full_sha256'],on_progress=lambda record:publish('resident_source_progress',record)),device)
    (initial,lengths,calibration),calibration_seconds=timed(lambda:initialization.initialize(parent,resident,pairs,init_dir/'models',
        source_identity=scientific['source_identity'],event_binding=bind(init_dir/'events/events.json'),resident_record=resident_record),device)
    initial_record=dict(parent=parent_record,parent_seconds=parent_seconds,resident=resident_record,resident_seconds=resident_seconds,
        events=events_record,calibration=calibration,calibration_seconds=calibration_seconds)
    publish('initialization',initial_record)
    identity=dict(scientific_registration=request['card_registration'],stage_registration=binding,source_role=source.roles['records']['train_A_1000000'],
        source_graph=graph_identity,parent=parent_record,calibration=bind(init_dir/'models/complete.json'),implementation=request['implementation'],
        precision='NativeFP32 noAMP/TF32 singlethread deterministic',initializers=calibration['initializers'],qualification_only=True)
    saved_warm=None;final_models=None;records={};late_payload=None;boundary_records={}
    for stage in ('warm','residual'):
        if stage=='warm':initial_models=initial;stage_lengths=lengths
        else:
            warm={k:assets.construct(k,calibration['radius_fp32']).to(device) for k in ('warm-JC','warm-R_HX')}
            for k,m in warm.items():m.load_state_dict(saved_warm[k],strict=True)
            joint,control=components.clone_joint_and_control(warm['warm-JC'])
            initial_models=dict(J=joint,C=control,R_HX=copy.deepcopy(warm['warm-R_HX']))
            stage_lengths=dict(J=lengths['warm-JC'],C=lengths['warm-JC'],R_HX=lengths['warm-R_HX'])
            del warm;gc.collect()
        def create(output):
            stream=events.Events(copied['offsets'],copied['targets'],copied['ordered_ids'],stage=stage,identity=graph_identity)
            observer=boundaries.CostObserver(fixed,dict(frozen_events=bind(init_dir/'events/events.json'),source=scientific['source_identity']))
            return boundaries.CostFit(copy.deepcopy(initial_models),resident,parent,stream,stage_lengths,identity,output,
                mode='qualification',selected_endpoint=192,observer=observer)
        prefix_name=stage+'-prefix';resume_name=stage+'-resumed'
        prefix_dir=workspace.create(prefix_name);prefix,constructor_seconds=timed(lambda:create(prefix_dir/'fit'),device)
        prefix_result,prefix_seconds=timed(lambda:prefix.run(stop_after=8),device)
        if prefix_result['status']!='safely_checkpointed' or prefix.saved_update!=8:raise ValueError('Exact8update safe prefix missing')
        prefix_record=dict(result=wire(prefix_result),constructor_seconds=constructor_seconds,run_seconds=prefix_seconds,
            checkpoint=bind(prefix.output/'latest.pt'),tape=bind(prefix.tape_path),cost_breakdown=boundaries.timing_record(prefix))
        publish(prefix_name,prefix_record)
        del prefix;gc.collect();torch.cuda.empty_cache()
        resumed_dir=workspace.create(resume_name);resumed,constructor_seconds=timed(lambda:create(resumed_dir/'fit'),device)
        _,reload_seconds=timed(lambda:resumed.restore(prefix_dir/'fit/latest.pt',prefix_dir/'fit/accepted-packs.sha256',expected_start=8,
            prior_occupied_seconds=prefix_result['occupied_seconds']),device)
        del prefix_result;gc.collect()
        result,run_seconds=timed(resumed.run,device)
        if result['status']!='complete' or result['successful_updates']!=192:raise ValueError('Complete192update cost continuation required')
        record=dict(result=wire(result),constructor_seconds=constructor_seconds,reload_seconds=reload_seconds,run_seconds=run_seconds,
            checkpoint=bind(resumed.output/'latest.pt'),tape=bind(resumed.tape_path),
            cost_breakdown=boundaries.timing_record(resumed),observed_actual_resume=True,scope='Actual1M source/graph192update prefix with native full-sized optimizer/event/observer state. Controlled continuous/resume exactness comes from the separate37row fixture; this does not certify161551update cost.')
        del result;gc.collect()
        (reloaded,reload_record),final_reload_seconds=timed(lambda:final_reload(resumed),device)
        record.update(final_deserialization=reload_record,final_deserialization_seconds=final_reload_seconds)
        records[stage]=record;publish(resume_name,record)
        if stage=='warm':saved_warm={k:training.cpu_copy(m.state_dict()) for k,m in reloaded.items()}
        else:
            final_models={k:m.eval().requires_grad_(False) for k,m in reloaded.items()}
            value,seconds=timed(lambda:boundaries.anchor_rollover_witness(resumed.stream),device)
            boundary_records['anchor_rollover']=dict(result=value,whole_call_seconds=seconds)
            value,seconds=timed(lambda:boundaries.observer_window_witness(resumed),device)
            boundary_records['observer_window']=dict(result=value,whole_call_seconds=seconds)
            late_payload,seconds=timed(lambda:boundaries.synthetic_late_payload(resumed),device)
            boundary_records['late_payload_preparation_seconds']=seconds
        del resumed,reloaded;gc.collect();torch.cuda.empty_cache()
        retire(prefix_name,prefix_record);retire(resume_name,record)
        if stage=='residual':del initial_models
    # Bind calibration evidence before its disposable initializer files retire.
    del initial,pairs,fixed,saved_warm,copied;gc.collect();torch.cuda.empty_cache()
    retire('initialization',initial_record)
    directory=workspace.create('boundary-costs')
    value,seconds=timed(lambda:boundaries.serialize_late_witness(late_payload,directory),device)
    boundary_records['late_checkpoint']=dict(result=value,whole_call_seconds=seconds)
    del late_payload;gc.collect()
    publish('boundary-costs',boundary_records);retire('boundary-costs',boundary_records)
    directory=workspace.create('serving');maps={'parent':assets.PointMap(parent)}
    maps.update({name:assets.PointMap(parent,model) for name,model in final_models.items()})
    serving=[];raw=np.asarray(role[:8192]).copy()
    for name,point_map in maps.items():
        projections=[]
        for start,stop in PARAMETERS['projection_windows']:
            value,seconds=timed(lambda:point_map.project(raw[start:stop],state=1),device)
            path=directory/(name+'-'+str(start)+'.npy')
            with path.open('xb') as f:np.save(f,value['coordinates'],allow_pickle=False)
            projections.append(dict(rows=[start,stop],seconds=seconds,artifact=bind(path)))
        timings=[]
        for count in PARAMETERS['serving_rows']:
            for repeat in range(3):
                value,seconds=timed(lambda:point_map.project(raw[:count],state=1),device)
                timings.append(dict(rows=count,repeat=repeat,seconds=seconds,coordinate_sha256=hashlib.sha256(value['coordinates'].tobytes()).hexdigest()))
        scan_costs=[]
        for count in PARAMETERS['coordinate_scan_rows']:
            saved={};reference_ids=np.asarray(ids[:count],dtype=np.int64);reference_families=np.asarray(families[:count],dtype=np.int64)
            if len(np.unique(reference_ids))!=count:raise ValueError('Unique stable scan IDs required')
            eligible=np.flatnonzero((reference_ids!=reference_ids[0])&(reference_families!=reference_families[0]))
            for state in (0,1):
                path=directory/(name+'-synthetic-'+str(count)+'-s'+str(state)+'.npy')
                sample=point_map.project(raw[:4096],state=state)['coordinates']
                proxy=np.tile(sample,(count//4096,1));begun=time.monotonic()
                with path.open('xb') as f:np.save(f,proxy,allow_pickle=False);f.flush();os.fsync(f.fileno())
                saved[state]=dict(path=path,write_seconds=time.monotonic()-begun,
                    coordinate_sha256=hashlib.sha256(proxy.tobytes()).hexdigest(),query=sample[0].copy(),artifact=bind(path))
                del proxy,sample
            switches=[]
            for state in (0,1,0):
                begun=time.monotonic();loaded=np.load(saved[state]['path'],allow_pickle=False);load_seconds=time.monotonic()-begun
                if loaded.shape!=(count,3) or loaded.dtype!=np.float32 or hashlib.sha256(loaded.tobytes()).hexdigest()!=saved[state]['coordinate_sha256']:
                    raise ValueError('Saved synthetic state coordinate identity changed')
                begun=time.monotonic();distance=np.zeros(len(eligible),np.float64)
                for column in range(3):
                    delta=loaded[eligible,column].astype(np.float64)-float(saved[state]['query'][column]);distance+=delta*delta
                order=np.lexsort((reference_ids[eligible],distance));ordered=distance[order];ordered_ids=reference_ids[eligible][order]
                scan_seconds=time.monotonic()-begun
                if (not np.isfinite(distance).all() or np.any(ordered[1:]<ordered[:-1])
                    or np.any((ordered[1:]==ordered[:-1])&(ordered_ids[1:]<=ordered_ids[:-1]))):
                    raise ValueError('Exact eligible distance/stable-ID ordering failed')
                switches.append(dict(state=state,load_and_state_switch_seconds=load_seconds,exact_scan_and_order_seconds=scan_seconds,
                    eligible_rows=len(eligible),excluded_rows=count-len(eligible),full_sorted_ids_sha256=hashlib.sha256(ordered_ids.tobytes()).hexdigest()))
                del loaded,distance,delta,order,ordered,ordered_ids
            scan_costs.append(dict(rows=count,saved_states={str(k):dict(artifact=v['artifact'],write_seconds=v['write_seconds']) for k,v in saved.items()},
                switches=switches,synthetic_cost_only=True,
                scope='Two saved full-cardinality tiled coordinate states; exact FP64 ordered-distance scan with whole-family/self exclusion and stable-ID tie order. One training-query proxy, no utility outcome. OS page cache uncontrolled.'))
            del saved,eligible,reference_ids,reference_families
        serving.append(dict(arm=name,projection_windows=projections,canonical_warm_timings=timings,saved_coordinate_costs=scan_costs))
        publish('serving',dict(maps=serving,cold_process_qualified=False))
    cold_directory=workspace.create('cold-serving');tickets=[]
    for arm in PARAMETERS['cold_serving_arms']:
        directory=cold_directory/arm;directory.mkdir()
        point_map=maps[arm]
        expected={str(state):hashlib.sha256(point_map.project(raw[:32],state=state)['coordinates'].tobytes()).hexdigest() for state in (0,1)}
        model=None if arm=='parent' else final_models[arm]
        model_binding=None;model_digest=None
        if model is not None:
            path=directory/'model.pt'
            training.atomic_torch_save(path,training.cpu_copy(dict(schema='p4-disposable-cold-model-v1',arm=arm,
                radius=float(model.display.radius),model=model.state_dict())))
            model_binding=bind(path);model_digest=training.tree_digest(model.state_dict())
        ticket=dict(schema='p4-subordinate-cold-serving-ticket-v1',task_id=request['task_id'],request=binding,
            arm=arm,rows=32,parent=process(os.getpid()),parent_bindings=scientific['parent'],
            source_roles=scientific['source_identity']['roles'],source_sha256=hashlib.sha256(raw[:32].tobytes()).hexdigest(),
            pilot_model=model_binding,model_state_sha256=model_digest,expected_coordinate_sha256=expected)
        path=directory/'ticket.json';immutable(path,ticket);tickets.append(bind(path))
    maps.clear();final_models.clear();del point_map,model,parent,resident,raw;gc.collect();torch.cuda.empty_cache()
    retire('serving',dict(maps=serving,cold_process_qualified=False,
        scope='Warm native placement, exact saved-coordinate proxy load/scan; fresh-process source-to-point qualification follows separately.'))
    cold=[]
    for ticket in tickets:
        directory=Path(ticket['path']).parent;begun=time.monotonic()
        with (directory/'worker.log').open('xb') as log:
            child=None;returncode=None
            try:
                # Defer the advisory deadline during spawn+assignment only.
                # The child unmasks these signals immediately on entry; SIGKILL
                # and the supervisor's group/resource backstop remain active.
                prior_mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM,signal.SIGTERM})
                try:
                    child=subprocess.Popen([PYTHON,'-B','-m',MODULE+'.p4_cold_serving_v4',ticket['path'],ticket['sha256']],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,
                        pass_fds=(int(os.environ['BASEMAP_GPU_LEASE_FD']),))
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK,prior_mask)
                immutable(directory/'spawn.json',dict(ticket=ticket,parent_pid=os.getpid(),child=process(child.pid),
                    shared_process_group=True,serial_parent_wait=True,lease_fd_inherited=True))
                returncode=child.wait(timeout=PARAMETERS['cold_process_timeout_seconds'])
            finally:
                if child is not None:
                    if child.poll() is None:child.kill()
                    try:reaped=child.wait(timeout=10)
                    except BaseException as error:
                        immutable(directory/'child-lifecycle.json',dict(status='unreaped',ticket=ticket,pid=child.pid,
                            error_type=type(error).__name__,error=str(error),scratch_retirement_permitted=False))
                        raise
                    immutable(directory/'child-lifecycle.json',dict(status='reaped',ticket=ticket,pid=child.pid,
                        returncode=reaped,scratch_retirement_permitted=reaped==0))
                else:
                    immutable(directory/'child-lifecycle.json',dict(status='spawn_failed_or_unobserved',ticket=ticket,
                        scratch_retirement_permitted=False))
        occupied_seconds=time.monotonic()-begun
        if returncode!=0:raise RuntimeError('Cold serving subprocess failed for '+directory.name+'; exact log preserved')
        value=read(directory/'result.json')
        if (value['status']!='complete' or value['arm']!=directory.name or value['ticket']!=ticket
            or value['request']!=binding or value['task_id']!=request['task_id']):raise ValueError('Cold result roster differs')
        cold.append(dict(arm=directory.name,ticket=ticket,result=bind(directory/'result.json'),whole_spawn_wait_reap_seconds=occupied_seconds,measurement=value))
        publish('cold-serving',dict(completed=cold,parent_numerical_worker_waited=True))
    retire('cold-serving',dict(completed=cold,parent_numerical_worker_waited=True))
    return dict(status='complete',measured_paths=COMPONENTS,quality_or_confirmation_outcomes=False,
        actual_source_resume_qualified=True,final_checkpoint_and_exports_reload_qualified=True,serving_uses_reloaded_exports=True,
        cpu_trainer_portability_qualified=False,complete_production_forecast=False,cold_process_serving_qualified=True,
        bounded_late_serialization_measured=True,
        limitations=['Cost prefix uses192warm updates, not required1024production warm horizon; production restarts registered initialization.',
            'Native trainer fixture is CUDA only; full CPU trainer portability remains unmeasured.',
            'Synthetic rollover/late metadata is cost-only and overcomplete, never completed long training or a production checkpoint.',
            'Fresh-process serving is32training rows; OS disk page cache uncontrolled. Full production roster and complete cost/retention forecast remain required.'])
