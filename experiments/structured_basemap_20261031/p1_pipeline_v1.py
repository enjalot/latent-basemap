"""UNADMITTED supervised P1 preparation/code-fit stages.

This is a partial pipeline under source review, not a complete-card admission.
Router/head/serving/scoring stages and their complete cost roster remain
required. Each invocation owns one exact reviewed request and output scope.
The64MiB first probe cannot use this code-fit path: full Stream resume state
exceeds that allowance and no pilot scratch-retirement path is implemented.
"""
from __future__ import annotations

import os
import importlib.metadata
import copy
from pathlib import Path
import sys
import time
import traceback

from .durable_common import ROOT, MODULE, bind, checked, immutable, now, read, write
from .architecture_stage_context_v1 import authorize, check_sources, recheck_inputs, THREAD_KEYS


OPERATIONS={'graph':False,'roles':False,'pca':False,'code_fit':True}


def validate_stage_request(spec,request,root,destination):
    """Metadata-only roster check, called before any data input is read."""
    if destination!=root/'stage.json':raise ValueError('The exact stage result must be artifact_root/stage.json')
    if any(Path(output)!=destination and Path(output).is_relative_to(destination) for output in spec['outputs']):
        raise ValueError('Declared stage outputs collide with the fixed result file')
    operation=request['operation']
    if spec['gpu']!=OPERATIONS[operation]:raise ValueError('Operation differs from its declared CPU/GPU resource class')
    scientific=read(checked(request['card_registration']));identity=scientific['p1_source_identity']
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if set(identity)!=keys or identity['dataset']!='openalex' or identity['role_name']!='train_A_1000000':
        raise ValueError('Only the exact initial OpenAlex1M source is implemented')
    if request['data_inputs']!={key:identity[key] for key in keys-{'dataset','role_name'}}:
        raise ValueError('Exact inherited scientific data identity must be committed in the stage request')
    if operation!='code_fit':
        if request['parameters']!={} or request['inputs']!={}:raise ValueError('Preparation roster is entirely fixed in the scientific identity')
        return
    if request['kind']=='qualification' and spec['retained_gib_bound']<=64/1024:
        raise ValueError('The64MiB probe needs a separately reviewed scratch/retirement runner; this path retains full Stream checkpoints')
    parameters=request['parameters']
    if set(parameters)!={'purpose','dimensions','updates','storage'}:raise ValueError('Exact code stage parameter schema required')
    purpose=parameters['purpose']
    if purpose not in ('R1','R4_fresh') or scientific['code_purpose']!=purpose:
        raise ValueError('Only R1 or fresh paired R4; historical reuse is not implemented')
    if parameters['dimensions']!={'R1':[32],'R4_fresh':[2,32]}[purpose] or parameters['dimensions']!=scientific['code_dimensions']:
        raise ValueError('Registered complete code-arm roster differs')
    updates=({'R1':384,'R4_fresh':192}[purpose]) if request['kind']=='qualification' else 81920
    if type(parameters['updates']) is not int or parameters['updates']!=updates or parameters['storage'] not in ('compact','streamed'):
        raise ValueError('Unregistered horizon or source-storage path')
    expected={'graph'}|({'storage_selection'} if request['kind']=='production' else set())
    if set(request['inputs'])!=expected:raise ValueError('Code input roster differs')
    if request['inputs']['graph'].get('role')!='produced':raise ValueError('The graph requires its exact completed B producer')
    if 'storage_selection' in request['inputs']:
        value=request['inputs']['storage_selection']
        if value.get('role')=='inherited':
            path=Path(value['artifact']['path'])
            if path!=path.resolve() or not path.is_relative_to(ROOT/'registrations') or path.suffix!='.json':
                raise ValueError('Inherited storage selection must be an exact registered metadata record')
        elif value.get('role')!='produced':raise ValueError('Storage selection role is not registered')


def numerical_environment(spec):
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    if not torch.set_flush_denormal(False):raise RuntimeError('CPU denormal control unsupported')
    torch.manual_seed(42);np.random.seed(42)
    if spec['gpu']:
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(spec['device_gib']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
    return np,torch


def clamp_known_import_effects():
    changes={key:os.environ.get(key) for key in THREAD_KEYS if os.environ.get(key)!='1'}
    if any(key not in ('OMP_NUM_THREADS','MKL_NUM_THREADS') or value!='32' for key,value in changes.items()):
        raise RuntimeError('Unknown numerical import environment mutation: '+repr(changes))
    for key in changes:os.environ[key]='1'
    from threadpoolctl import threadpool_limits
    # Keep the controller object alive for the entire process, never restore
    # an imported library's former many-thread setting between stages.
    clamp=threadpool_limits(limits=1)
    return clamp,changes


def environment_witness(spec,np,torch):
    from threadpoolctl import threadpool_info
    versions={}
    for package in ('torch','numpy','scipy','scikit-learn','numba','threadpoolctl'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    observed=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if spec['gpu'] else 'cpu',package_versions=versions,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        cpu_subnormal_probe=float((torch.tensor(2.**-149,dtype=torch.float32,device='cpu')*1.).item()),
        default_dtype=str(torch.get_default_dtype()),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
        numerical_library_thread_pools=threadpool_info(),
        thread_environment={key:os.environ.get(key) for key in THREAD_KEYS},
        precision_environment={key:os.environ.get(key) for key in
            ('NVIDIA_TF32_OVERRIDE','CUBLAS_WORKSPACE_CONFIG','CUDA_VISIBLE_DEVICES')})
    if any(value!='1' for value in observed['thread_environment'].values()):raise RuntimeError('Thread environment changed')
    if observed['torch_threads']!=1 or observed['interop_threads']!=1 or any(pool['num_threads']!=1 for pool in observed['numerical_library_thread_pools']):
        raise RuntimeError('Numerical library thread policy changed')
    if (not observed['deterministic_algorithms'] or observed['matmul_tf32'] or observed['cudnn_tf32'] or
        observed['cudnn_benchmark'] or observed['default_dtype']!='torch.float32' or observed['cpu_subnormal_probe']!=2.**-149):
        raise RuntimeError('Precision/determinism/denormal policy changed')
    if observed['precision_environment']!={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8',
                                         'CUDA_VISIBLE_DEVICES':'0' if spec['gpu'] else ''}:
        raise RuntimeError('Precision/device environment changed')
    return observed


def stage_identity(request,request_binding,source_identity,graph_binding,graph):
    return dict(scientific_registration=request['card_registration'],stage_registration=request_binding,
        source_role=read(checked(source_identity['roles']))['records'][source_identity['role_name']],
        source_graph=graph_binding,families=graph['arrays']['families'],
        implementation={name:bind(Path(__file__).with_name(name+'.py')) for name in
                        ('p1_components','p1_events','p1_training','p1_routing_assets_v1','source_storage_v1','source_storage_stream_v1')},
        precision='FP32 model/gradients/loss/Adam; autocast and TF32 off; explicitly selected qualified compact or streamed exact canonical source.',
        source_storage=request['parameters']['storage'])


def code_fit(source,source_identity,request,request_binding,inputs,root,torch,np):
    from . import p1_components as components,p1_training as training,p1_routing_assets_v1 as routing
    from . import p1_source_assets_v1 as graph_assets,source_storage_v1 as storage,source_storage_stream_v1 as streamed
    began=time.monotonic();scientific=read(checked(request['card_registration']));parameters=request['parameters']
    if set(parameters)!={'purpose','dimensions','updates','storage'}:raise ValueError('Exact code stage parameter schema required')
    if parameters['storage'] not in ('compact','streamed'):raise ValueError('Explicit prospective source-storage path required')
    dimensions=parameters['dimensions']
    purpose=parameters['purpose']
    if purpose not in ('R1','R4_fresh') or scientific['code_purpose']!=purpose:
        raise ValueError('Only registered R1 and fresh paired R4 are implemented; historical reuse remains unimplemented')
    if dimensions!=({'R1':[32],'R4_fresh':[2,32]}[purpose]) or dimensions!=scientific['code_dimensions']:
        raise ValueError('Code stage differs from the registered complete arm roster')
    updates=({'R1':384,'R4_fresh':192}[purpose]) if request['kind']=='qualification' else 81920
    if parameters['updates']!=updates:raise ValueError('No changed code horizon or unbounded pilot')
    expected_inputs={'graph'}
    if request['kind']=='production':expected_inputs.add('storage_selection')
    if set(request['inputs'])!=expected_inputs:raise ValueError('Code stage input roster differs')
    if request['kind']=='production':
        selection=read(checked(inputs['storage_selection']))
        if (selection.get('schema')!='p1-source-storage-selection-v1' or selection.get('status')!='complete' or
            selection['choice']!=parameters['storage'] or selection['card_registration']!=request['card_registration'] or
            selection['selected_before_development_quality'] is not True):raise ValueError('Frozen measured storage selection required')
        review=read(checked(selection['review']))
        if (review['status']!='passed' or review['unresolved_material_objections'] or
            review['selection_body']!={key:value for key,value in selection.items() if key!='review'}):
            raise ValueError('Measured storage decision lacks exact independent review')
    graph_binding=inputs['graph'];graph,unused=graph_assets.load(graph_binding);del unused
    if graph['identity']!=source_identity:raise ValueError('Code graph identity differs from scientific source')
    role,_,_=graph_assets.authenticate(source,source_identity)
    if parameters['storage']=='compact':
        resident,storage_record=storage.materialize_exact(role,'cuda:0',identity=source_identity,
            expected_canonical_sha256=graph['canonical_input_sha256'],chunk_rows=4096)
    else:
        resident,storage_record=streamed.prepare(role,'cuda:0',identity=source_identity,
            expected_canonical_sha256=graph['canonical_input_sha256'])
    immutable(root/'source-storage.json',storage_record)
    stream=routing.global_stream(graph_binding,'cuda:0','code')
    models={'learned'+str(d):components.Code(dimension=d,seed=1729).to('cuda:0') for d in dimensions}
    constructors={name:dict(kind='p1_code',dimension=model.dimension,seed=1729) for name,model in models.items()}
    training.atomic_torch_save(root/'coupled-initializers.pt',{name:model.initializer() for name,model in models.items()})
    identity=stage_identity(request,request_binding,source_identity,graph_binding,graph)
    class TimedFit(training.PairedFit):
        def update_clock(self):
            attributed=super().update_clock();update=self.stream.successful_updates
            if update%64==0 and update not in self.boundaries:
                self.boundaries[update]=dict(paired_elapsed_seconds=self.attributable_seconds,
                    arm_attributed_seconds=dict(attributed))
            return attributed
    fit=TimedFit(models,{name:resident for name in models},stream,'code',identity,constructors,root/'fit',mode=request['kind'])
    fit.boundaries={};setup_seconds=time.monotonic()-began
    # The engine uses qualification/production names and never accepts a
    # partial paired update. Caller failure records preserve safe checkpoints.
    result=copy.deepcopy(fit.run(updates))
    if result['status']!='complete':raise RuntimeError('Code stage safely checkpointed before its registered endpoint; completion remains false')
    extra_export_seconds=0.
    if request['kind']=='qualification':
        export_began=training.synchronized_time(fit.device);fit.export()
        extra_export_seconds=training.synchronized_time(fit.device)-export_began
    windows=[]
    if request['kind']=='qualification':
        for lower in range(0,updates,64):
            upper=lower+64
            windows.append(dict(from_update=lower,to_update=upper,
                role='warmup' if lower==0 else 'steady',
                paired_seconds=fit.boundaries[upper]['paired_elapsed_seconds']-fit.boundaries[lower]['paired_elapsed_seconds'],
                arm_attributed_seconds={name:fit.boundaries[upper]['arm_attributed_seconds'][name]-fit.boundaries[lower]['arm_attributed_seconds'][name] for name in models}))
    timings=dict(pre_run_setup_seconds=setup_seconds,initial_exports_checkpoint_seconds=fit.boundaries[0]['paired_elapsed_seconds'],
        whole_paired_update_windows=windows,
        endpoint_checkpoint_closure_seconds=fit.attributable_seconds-fit.boundaries[updates]['paired_elapsed_seconds'],
        extra_pilot_export_seconds=extra_export_seconds,
        policy='Synchronized accepted whole-update windows include event construction, canonical gathers, all paired model/optimizer updates and commit. Fixed setup/initial export/endpoint closure/extra pilot exports stay separate; supervised receipt charges the entire occupied lifetime including later summaries, hashes and rechecks.')
    positive=stream.graph.positive_rows
    exposure=dict(positive_degree_rows=len(positive),visited_positive_anchors=int((stream.anchor_counts[positive]>0).sum()),
        source_rows_with_positive_endpoint=int((stream.source_positive_counts>0).sum()),
        distinct_directed_edges_visited=int((stream.edge_counts>0).sum()),directed_edges=len(stream.edge_counts),
        negative_attempts=stream.negative_attempts,empty_negative_events=stream.empty_negative_events,
        source_rows_without_positive_degree=stream.graph.n-len(positive))
    if request['kind']=='production' and exposure['visited_positive_anchors']!=exposure['positive_degree_rows']:
        raise RuntimeError('Completed horizon did not visit every allowed positive-degree source anchor')
    models={path.name:bind(path) for path in sorted((root/'fit').glob('learned*-u*.pt'))}
    return dict(status='complete',fit=result,models=models,accepted_packs=bind(root/'fit/accepted-packs.sha256'),
        latest_resume=bind(root/'fit/latest.pt'),coupled_initializers=bind(root/'coupled-initializers.pt'),
        source_storage=bind(root/'source-storage.json'),exposure=exposure,identity=identity,timings=timings,
        scope='Code training only. Source/graph/native/runtime validity and full metric profiles remain separate; no router/head/utility conclusion.')


def run(request_path):
    spec,request,request_binding,root,destination,inputs,resolution=authorize(request_path,
        entrypoint=MODULE+'.p1_pipeline_v1',operations=OPERATIONS,validate_request=validate_stage_request)
    operation=request['operation']
    scientific=read(checked(request['card_registration']));source_identity=scientific['p1_source_identity']
    started=time.monotonic();source=None;environment={};import_changes=[]
    root.mkdir(parents=True)
    try:
        write(destination,dict(schema='p1-supervised-stage-v1',status='running',request=request_binding,
            input_resolution=resolution,started_utc=now()))
        np,torch=numerical_environment(spec)
        from .sources import Source
        from . import p1_source_assets_v1 as graph_assets,p1_roles_v1 as roles,p1_features_v1 as features
        # Import all operation adapters before restoring known legacy import
        # side effects, including native libraries loaded by those adapters.
        if operation=='code_fit':
            from . import p1_components,p1_training,p1_routing_assets_v1,source_storage_v1,source_storage_stream_v1
        pool_guard,changes=clamp_known_import_effects();import_changes.append(dict(stage='adapter_imports',restored=changes))
        environment['after_imports']=environment_witness(spec,np,torch);features.validate_environment()
        check_sources(spec,request);source=Source('openalex')
        source_pool_guard,changes=clamp_known_import_effects();import_changes.append(dict(stage='source_constructor',restored=changes))
        environment['before_stage']=environment_witness(spec,np,torch);features.validate_environment()
        if operation=='graph':result=graph_assets.prepare(source,source_identity,root/'graph')
        elif operation=='roles':result=roles.prepare(source,source_identity,request['card_registration'],root/'roles')
        elif operation=='pca':
            role,_,_=graph_assets.authenticate(source,source_identity)
            result=features.fit_pca(role,source.roles['records']['train_A_1000000'],request['card_registration'],root/'pca')
        elif operation=='code_fit':result=code_fit(source,source_identity,request,request_binding,inputs,root,torch,np)
        else:raise AssertionError('Operation dispatch changed')
        source.close();source=None
        if spec['gpu']:torch.cuda.synchronize()
        features.validate_environment();check_sources(spec,request);recheck_inputs(resolution)
        environment['after_stage']=environment_witness(spec,np,torch)
        # The supervisor subsequently verifies every declared output and
        # records measured process/device/storage cost exactly once.
        write(destination,dict(schema='p1-supervised-stage-v1',status='complete',operation=operation,
            request=request_binding,card_registration=request['card_registration'],mode=request['kind'],result=result,
            input_resolution=resolution,environment=environment,known_import_environment_restored=import_changes,
            elapsed_before_receipt_seconds=time.monotonic()-started,
            completed_utc=now(),scope='One stage only; does not establish complete P1/R4 scientific execution.'))
    except BaseException as error:
        write(destination,dict(schema='p1-supervised-stage-v1',status='failed',operation=operation,request=request_binding,
            mode=request['kind'],input_resolution=resolution,environment=environment,
            known_import_environment_restored=import_changes,error_type=type(error).__name__,error=str(error)[:8000],
            traceback=traceback.format_exc()[-16000:],elapsed_before_receipt_seconds=time.monotonic()-started,failed_utc=now(),
            continuation='No automatic retry. Inspect retained safe state and register a new reviewed identity.'))
        raise
    finally:
        if source is not None:source.close()


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python -B -m '+MODULE+'.p1_pipeline_v1 REQUEST.json')
    run(sys.argv[1])
