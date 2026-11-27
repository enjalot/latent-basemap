"""UNINSTALLED bounded actual1M P4 GPU implementation/cost path.

No utility outcomes. Native fixtures and actual full-source warm/residual
prefix-resume paths are disposable; production must start at frozen state.
"""
import copy
import gc
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from . import p4_components_v1 as components,p4_events_v1 as events
from . import p4_source_assets_v1 as graphs,p4_model_assets_v2 as assets
from . import p4_initialization_v6 as initialization,p4_training_v5 as training,p4_observer_v7 as observations
from .durable_common import bind,checked,read

COMPONENTS=['native','graph','initialization','warm-prefix','warm-resumed','residual-prefix','residual-resumed','serving']
PARAMETERS=dict(warm_updates=192,residual_updates=192,resume_prefix=8,actual_observer=True,
    calibration_rows=16384,latent_pairs=32768,projection_windows=[[0,4096],[4096,8192]],
    serving_rows=[1,32,256,1024],serving_warm_repeats=3,cleanup_seconds=50,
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
    (resident,resident_record),resident_seconds=timed(lambda:initialization.resident_source(role,device,expected_sha256=manifest['normalized_input_full_sha256']),device)
    (initial,lengths,calibration),calibration_seconds=timed(lambda:initialization.initialize(parent,resident,pairs,init_dir/'models',
        source_identity=scientific['source_identity'],event_binding=bind(init_dir/'events/events.json'),resident_record=resident_record),device)
    initial_record=dict(parent=parent_record,parent_seconds=parent_seconds,resident=resident_record,resident_seconds=resident_seconds,
        events=events_record,calibration=calibration,calibration_seconds=calibration_seconds)
    publish('initialization',initial_record)
    identity=dict(scientific_registration=request['card_registration'],stage_registration=binding,source_role=source.roles['records']['train_A_1000000'],
        source_graph=graph_identity,parent=parent_record,calibration=bind(init_dir/'models/complete.json'),implementation=request['implementation'],
        precision='NativeFP32 noAMP/TF32 singlethread deterministic',initializers=calibration['initializers'],qualification_only=True)
    saved_warm=None;final_models=None;records={}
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
            observer=observations.Observer(fixed,dict(frozen_events=bind(init_dir/'events/events.json'),source=scientific['source_identity']))
            return training.PairedFit(copy.deepcopy(initial_models),resident,parent,stream,stage_lengths,identity,output,
                mode='qualification',selected_endpoint=192,observer=observer)
        prefix_name=stage+'-prefix';resume_name=stage+'-resumed'
        prefix_dir=workspace.create(prefix_name);prefix,constructor_seconds=timed(lambda:create(prefix_dir/'fit'),device)
        prefix_result,prefix_seconds=timed(lambda:prefix.run(stop_after=8),device)
        if prefix_result['status']!='safely_checkpointed' or prefix.saved_update!=8:raise ValueError('Exact8update safe prefix missing')
        prefix_record=dict(result=wire(prefix_result),constructor_seconds=constructor_seconds,run_seconds=prefix_seconds,
            checkpoint=bind(prefix.output/'latest.pt'),tape=bind(prefix.tape_path))
        publish(prefix_name,prefix_record)
        del prefix;gc.collect();torch.cuda.empty_cache()
        resumed_dir=workspace.create(resume_name);resumed,constructor_seconds=timed(lambda:create(resumed_dir/'fit'),device)
        _,reload_seconds=timed(lambda:resumed.restore(prefix_dir/'fit/latest.pt',prefix_dir/'fit/accepted-packs.sha256',expected_start=8,
            prior_occupied_seconds=prefix_result['occupied_seconds']),device)
        result,run_seconds=timed(resumed.run,device)
        if result['status']!='complete' or result['successful_updates']!=192:raise ValueError('Complete192update cost continuation required')
        record=dict(result=wire(result),constructor_seconds=constructor_seconds,reload_seconds=reload_seconds,run_seconds=run_seconds,
            checkpoint=bind(resumed.output/'latest.pt'),tape=bind(resumed.tape_path),
            observed_actual_resume=True,scope='Actual1M source/graph192update prefix with native full-sized optimizer/event/observer state. Controlled continuous/resume exactness comes from the separate37row fixture; this does not certify161551update cost.')
        (reloaded,reload_record),final_reload_seconds=timed(lambda:final_reload(resumed),device)
        record.update(final_deserialization=reload_record,final_deserialization_seconds=final_reload_seconds)
        records[stage]=record;publish(resume_name,record)
        if stage=='warm':saved_warm={k:training.cpu_copy(m.state_dict()) for k,m in reloaded.items()}
        else:final_models={k:m.eval().requires_grad_(False) for k,m in reloaded.items()}
        del resumed,reloaded;gc.collect();torch.cuda.empty_cache()
        retire(prefix_name,prefix_record);retire(resume_name,record)
        if stage=='residual':del initial_models
    # Bind calibration evidence before its disposable initializer files retire.
    del initial,pairs,fixed,saved_warm,copied;gc.collect();torch.cuda.empty_cache()
    retire('initialization',initial_record)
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
        serving.append(dict(arm=name,projection_windows=projections,canonical_warm_timings=timings))
        publish('serving',dict(maps=serving,cold_process_qualified=False))
    maps.clear();final_models.clear();del parent,resident;gc.collect();torch.cuda.empty_cache()
    retire('serving',dict(maps=serving,cold_process_qualified=False,
        limitation='Process startup/import/first source load measured by wrapper; dedicated fresh-process serving remains unmeasured. Warm native point placement is not source-to-point cold latency.'))
    return dict(status='complete',measured_paths=COMPONENTS,quality_or_confirmation_outcomes=False,
        actual_source_resume_qualified=True,final_checkpoint_and_exports_reload_qualified=True,serving_uses_reloaded_exports=True,
        cpu_trainer_portability_qualified=False,complete_production_forecast=False,
        limitations=['Cost prefix uses192warm updates, not the required1024production warm horizon; production restarts registered initialization.',
            'Native trainer fixture runs on CUDA only. CPU event/scalar arithmetic is exercised; full CPU trainer portability is unmeasured. Native fixture uses37synthetic rows; actual full-source prefix continuation has no separate full-source continuous twin.',
            'Long-cycle/8192periodic checkpoint and full scientific publication/clean-source serving path still need explicit forecast.',
            'Dedicated cold-process serving remains unmeasured; never substitute warm timings for it.'])
