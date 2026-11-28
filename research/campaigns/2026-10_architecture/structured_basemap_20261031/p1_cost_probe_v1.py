"""UNADMITTED disposable full-source P1/R4 code/storage cost probe.

Only this finite preparation subset is implemented: source graph, canonical
storage construction/gathers and bounded code updates. Router/head/scorer and
serving measurements remain explicitly missing. Completion is not a complete
qualification, storage selection, scientific fit or production admission.
"""
from __future__ import annotations

import copy
from datetime import datetime,timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

from .durable_common import ROOT,MODULE,bind,checked,immutable,mkdir_durable,now,read,write
from .architecture_stage_context_v2 import authorize,check_sources,recheck_inputs
from .architecture_pilot_storage_v1 import PilotWorkspace


COMPONENTS=['graph','storage-fixtures','streamed-code','compact-code']
OPERATIONS={'code_storage_probe':True}
MISSING=['full1M router192-update paired windows and actual simultaneous state',
    'root/code/router canonical serving and cold/warm source-to-coordinate costs',
    'full1M reference/index liveness including32D and tied/clustered stress',
    'complete registered profile/source-truth/excess/uncertainty roster',
    'complete-card measured forecast and pre-quality storage selection',
    'source-adapter external-alias mutation and serialized reload reconstruction',
    'production horizons, half/full/grid exports and scientific outcomes']


class ProbeLimit(RuntimeError):pass


def native_dependency(spec,inputs,resolution):
    record=resolution['inputs']['native_qualification'];producer=read(checked(record['producer_spec']))
    native=read(checked(inputs['native_qualification']))
    producer_request=read(checked(producer['qualification_request']))
    expected=[('p1','cpu'),('p1','cuda:0')]
    if (producer['kind']!='qualification' or producer['phase']!='B' or not producer['gpu'] or
        producer['card_registration']!=spec['card_registration'] or producer['card_id']!=spec['card_id'] or
        native.get('phase')!='B' or native.get('status')!='complete' or native.get('schema')!='supervised-architecture-synthetic-qualification-v1' or
        native.get('task_id')!=producer['id'] or native.get('request')!=producer['qualification_request'] or
        producer_request['task_id']!=producer['id'] or producer_request['status']!='registered' or producer_request['phase']!='B' or
        producer_request['output']!=inputs['native_qualification']['path'] or
        native.get('runner')!=bind(Path(__file__).with_name('architecture_qualification_runner_v3.py'))):
        raise ValueError('Native task/request/runner/card identity differs')
    if (producer['argv'][1:]!=['-B','-m',MODULE+'.architecture_qualification_runner_v3',producer['qualification_request']['path']] or
        sum(binding==producer['qualification_request'] for binding in producer['sources'])!=1):
        raise ValueError('Native exact invocation/request source binding differs')
    if ([(entry['name'],entry['backend']) for entry in native['suites']]!=expected or
        [(entry['name'],entry['backend']) for entry in producer_request['suites']]!=expected):
        raise ValueError('Exactly one ordered CPU/CUDA P1 result is required')
    names=['architecture_qualification_runner_v3','p1_qualification_v1','p1_components','p1_assets','p1_events','p1_training']
    identities={name:bind(Path(__file__).with_name(name+'.py')) for name in names}
    for name,binding in identities.items():
        if sum(item==binding for item in producer['sources'])!=1:raise ValueError('Native source changed: '+name)
    for entry in native['suites']:
        if entry['implementation']!=identities['p1_qualification_v1'] or entry['result'].get('status')!='passed':
            raise ValueError('Native suite implementation/result differs')
    return native,dict(producer_spec=record['producer_spec'],producer_receipt=record['producer_receipt'],
        result=inputs['native_qualification'],request=producer['qualification_request'],qualified_sources=identities)


def validate_request(spec,request,root,destination):
    if not spec['gpu'] or spec['workers']!=1 or request['kind']!='qualification':
        raise ValueError('One supervised GPU qualification worker required')
    if destination!=root/'stage.json' or spec['outputs']!=[str(destination)]:
        raise ValueError('Only the exact retained pilot stage receipt is a declared output')
    if request['disposable_scratch_components']!=COMPONENTS:
        raise ValueError('Fixed disposable probe scope required')
    scientific=read(checked(request['card_registration']));identity=scientific['p1_source_identity']
    if scientific.get('status')!='registered':raise ValueError('Frozen scientific roster required before a cost probe')
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if set(identity)!=keys or identity['dataset']!='openalex' or identity['role_name']!='train_A_1000000':
        raise ValueError('Only the exact initial OpenAlex1M source is implemented')
    if request['data_inputs']!={key:identity[key] for key in keys-{'dataset','role_name'}}:
        raise ValueError('Inherited source roster differs')
    parameters=request['parameters'];purpose=scientific['code_purpose']
    if purpose not in ('R1','R4_fresh'):raise ValueError('Historical learned32 reuse is not implemented')
    expected=dict(purpose=purpose,dimensions={'R1':[32],'R4_fresh':[2,32]}[purpose],
        updates={'R1':384,'R4_fresh':192}[purpose],storage_order=['streamed','compact'],
        construction_chunks=[4096,20000],gather_rows=[1,32,256,1024,4096,18432],cleanup_seconds=90)
    if parameters!=expected or scientific['code_dimensions']!=expected['dimensions']:
        raise ValueError('Exact predeclared source/code pilot law required')
    if set(request['inputs'])!={'native_qualification'} or request['inputs']['native_qualification']['role']!='produced':
        raise ValueError('Completed native P1 qualification must precede full-source model work')
    roster=read(checked(scientific['scoring_roster']))
    if roster.get('status')!='registered' or not roster.get('profiles') or roster.get('code_purpose')!=purpose:
        raise ValueError('Complete scientific/scoring roster must be frozen before any pilot')
    tranche=read(checked(request['execution_registration']))['qualification_tranche']
    if tranche['ordinal']!=1 or tranche['gpu_seconds_cap']>360 or tranche['cpu_seconds_cap']>3600 or tranche['wall_seconds_cap']>1800:
        raise ValueError('Only the bounded first probe is implemented here')
    if spec['seconds']<=parameters['cleanup_seconds']+30:
        raise ValueError('No numerical work window remains after cleanup and supervision reserve')
    if purpose=='R4_fresh' and (spec['memory_gib']>4 or spec['device_gib']>4):
        raise ValueError('Mandatory width study retains its stricter complete host/device limits')


def tree_digest(value,torch):
    """Typed raw tensor/scalar identity; never an equality tolerance."""
    digest=hashlib.sha256()
    def add(item):
        if isinstance(item,torch.Tensor):
            cpu=item.detach().cpu().contiguous()
            digest.update(json.dumps(['tensor',str(cpu.dtype),list(cpu.shape)],separators=(',',':')).encode()+b'\0')
            digest.update(memoryview(cpu.numpy()).cast('B'))
        elif isinstance(item,dict):
            digest.update(b'dict\0')
            for key in sorted(item,key=lambda key:(type(key).__name__,repr(key))):add(key);add(item[key])
            digest.update(b'end\0')
        elif isinstance(item,(list,tuple)):
            digest.update(type(item).__name__.encode()+b'\0')
            for entry in item:add(entry)
            digest.update(b'end\0')
        elif item is None or type(item) in (bool,int,float,str):
            digest.update(json.dumps([type(item).__name__,item],allow_nan=False,separators=(',',':')).encode()+b'\0')
        else:raise TypeError('Unregistered checkpoint value: '+type(item).__name__)
    add(value);return digest.hexdigest()


def checkpoint_evidence(result,torch):
    began=time.monotonic();saved=torch.load(checked(result['latest_resume']),map_location='cpu',weights_only=False)
    expected=result['fit']['successful_updates']
    if (saved['schema']!='p1-stage-resume-v1' or saved['mode']!='qualification' or saved['stage']!='code' or
        saved['successful_updates']!=expected or saved['stream']['successful_updates']!=expected or
        saved['stream']['pending'] is not None or saved['accepted_tape_bytes']!=32*expected or
        saved['accepted_tape_sha256']!=result['fit']['accepted_tape_sha256'] or
        saved['stream']['hash_chain']!=result['fit']['event_hash_chain']):
        raise ValueError('Pilot checkpoint is not the complete accepted endpoint')
    models={}
    for arm,state in saved['models'].items():
        name=f'{arm}-u{expected}.pt';export=torch.load(checked(result['models'][name]),map_location='cpu',weights_only=False)
        if (export['mode']!='qualification' or export['successful_updates']!=expected or
            export['identity']!=saved['identity'] or export['constructor']!=saved['constructors'][arm] or
            export['accepted_tape_sha256']!=saved['accepted_tape_sha256']):
            raise ValueError('Pilot inference export provenance differs from resume')
        for tensor in state.values():
            if tensor.dtype!=torch.float32 or not bool(torch.isfinite(tensor).all()):
                raise FloatingPointError('Pilot exported model is not finite raw FP32')
        if tree_digest(state,torch)!=tree_digest(export['model'],torch):raise ValueError('Pilot model resume/export bytes differ')
        models[arm]=tree_digest(state,torch)
    record=dict(models=models,optimizers=tree_digest(saved['optimizers'],torch),
        stream=tree_digest(saved['stream'],torch),initial_model_sha256=saved['initial_model_sha256'],
        accepted_tape_sha256=saved['accepted_tape_sha256'],successful_updates=expected,
        checkpoint_deserialize_and_digest_seconds=time.monotonic()-began,
        scope='Full pilot checkpoint deserialization and exact exported parameter comparison; not an actual resumed update or a serving-parity test.')
    del saved
    return record


def writable_descriptors(scope):
    """Ordinary single-process writer witness after all producer frames exit."""
    found=[]
    for descriptor in Path('/proc/self/fd').iterdir():
        try:
            target=os.readlink(descriptor);info=Path('/proc/self/fdinfo',descriptor.name).read_text()
        except FileNotFoundError:continue
        target=target.removesuffix(' (deleted)')
        if not target.startswith('/') or not Path(target).is_relative_to(scope):continue
        flags=next(int(line.split()[1],8) for line in info.splitlines() if line.startswith('flags:'))
        if flags&os.O_ACCMODE:found.append(dict(fd=int(descriptor.name),path=target,flags=flags))
    return found


def partial_code_evidence(directory,retained,torch,request,probe_binding,graph_binding,identity):
    """Keep bounded accepted-tape evidence; a failed RAM state is unknown."""
    result=dict(status='incomplete',in_memory_state_resumable=False,
        uncommitted_update_state='unknown; no failed in-memory state is accepted',last_complete_resume_update=None)
    horizon=request['parameters']['updates'];substage_path=retained/'substages'/(directory.name+'.json')
    tape=directory/'fit/accepted-packs.sha256'
    if tape.exists():
        if tape.stat().st_size>horizon*32:raise ValueError('Pilot tape exceeds its exact finite horizon')
        copy_path=retained/'event-tapes'/(directory.name+'-partial.sha256');mkdir_durable(copy_path.parent)
        data=tape.read_bytes()
        with copy_path.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
        from .durable_common import sync_directory
        sync_directory(copy_path.parent)
        result.update(retained_event_tape=bind(copy_path),original_event_tape=bind(tape),
            complete_pack_records=len(data)//32,partial_pack_tail_bytes=len(data)%32,
            tape_scope='Logged complete hash records only; not a reconstructed failed model state or proof that an uncommitted update succeeded.')
    checkpoint=directory/'fit/latest.pt'
    if checkpoint.exists():
        result['checkpoint']=bind(checkpoint)
        if torch is None:raise RuntimeError('Cannot verify existing pilot checkpoint without its loaded numerical runtime')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        update=saved['successful_updates'];prefix=saved['accepted_tape_bytes']
        substage=read(substage_path);substage_binding=bind(substage_path)
        from . import p1_pipeline_v1 as pipeline
        graph=read(checked(graph_binding))
        expected_identity=pipeline.stage_identity(substage,substage_binding,identity,graph_binding,graph)
        expected_parameters={key:request['parameters'][key] for key in ('purpose','dimensions','updates')}
        expected_parameters['storage']=directory.name.removesuffix('-code')
        constructors={'learned'+str(d):dict(kind='p1_code',dimension=d,seed=1729) for d in request['parameters']['dimensions']}
        if (substage.get('schema')!='p1-code-pilot-substage-v1' or substage.get('parent_probe')!=probe_binding or
            substage.get('task_id')!=request['task_id'] or substage.get('card_registration')!=request['card_registration'] or
            substage.get('kind')!='qualification' or substage.get('parameters')!=expected_parameters or
            saved['identity']!=expected_identity or saved['constructors']!=constructors or
            set(saved['models'])!=set(constructors) or set(saved['optimizers'])!=set(constructors)):
            raise ValueError('Partial code checkpoint scientific/substage/constructor identity differs')
        if (saved['schema']!='p1-stage-resume-v1' or saved['mode']!='qualification' or saved['stage']!='code' or
            type(update) is not int or not 0<=update<=horizon or prefix!=32*update or
            saved['stream']['successful_updates']!=update or saved['stream']['pending'] is not None or
            not tape.exists() or prefix>len(data) or hashlib.sha256(data[:prefix]).hexdigest()!=saved['accepted_tape_sha256']):
            raise ValueError('Available pilot checkpoint/tape prefix did not authenticate; scratch must remain unresolved')
        result.update(last_complete_resume_update=update,checkpoint_attempted_updates=saved['attempted_updates'],
            checkpoint_accepted_tape_sha256=saved['accepted_tape_sha256'],checkpoint_event_hash_chain=saved['stream']['hash_chain'],
            checkpoint_models_sha256=tree_digest(saved['models'],torch),checkpoint_optimizers_sha256=tree_digest(saved['optimizers'],torch))
        del saved
    return result


def storage_fixtures(source,identity,graph,parameters,torch,np):
    from . import source_storage_v1 as compact,source_storage_stream_v1 as streamed,p1_source_assets_v1 as assets
    role,_,_=assets.authenticate(source,identity)
    canonical,canonical_record=streamed.prepare(role,'cuda:0',identity=identity,
        expected_canonical_sha256=graph['canonical_input_sha256'])
    results=[]
    for chunk in parameters['construction_chunks']:
        began=time.monotonic();view,record=compact.materialize_exact(role,'cuda:0',identity=identity,
            expected_canonical_sha256=graph['canonical_input_sha256'],chunk_rows=chunk)
        gathers=[]
        for count in parameters['gather_rows']:
            base=(np.arange(count,dtype=np.int64)*7919+17)%len(role)
            duplicate=base[np.arange(count)//2]
            if count>1 and len(np.unique(duplicate))>=count:raise AssertionError('Duplicate fixture lacks repeated row IDs')
            for label,indices in [('ordered',base),('reversed',base[::-1].copy()),('duplicates',duplicate)]:
                expected=canonical[indices];actual=view[indices]
                if actual.dtype!=torch.float32 or actual.shape!=(count,768) or tree_digest(actual,torch)!=tree_digest(expected,torch):
                    raise ValueError('Exact canonical gather parity failed')
                gathers.append(dict(rows=count,ordering=label,sha256=tree_digest(actual,torch)))
                del expected,actual
        malformed=[np.array([-1],np.int64),np.array([len(role)],np.int64),np.array([True]),
            np.array([[1]],np.int64),(slice(0,2),0),slice(0,2,2)]
        for key in malformed:
            for candidate in (canonical,view):
                try:candidate[key]
                except (IndexError,ValueError):pass
                else:raise ValueError('Malformed full-row selector was accepted')
        del candidate
        before_identity=copy.deepcopy(view.identity);altered=view.identity;altered['dataset']='mutated-local-copy'
        if view.identity!=before_identity:raise ValueError('External identity alias mutated the adapter')
        record.update(gathers=gathers,whole_component_seconds=time.monotonic()-began,
            sampled_allocated_bytes=torch.cuda.memory_allocated(),sampled_reserved_bytes=torch.cuda.memory_reserved())
        results.append(record);del view;gc.collect();torch.cuda.empty_cache()
    return dict(status='complete',streamed=canonical_record,compact_constructions=results,
        scope='Actual canonical source constructions and bounded complete-row gathers; simultaneous model/sampler peaks are measured by the subsequent code stages and supervisor. Mutation/serialization/serving paths not exercised here remain separate gates.')


def run(request_path):
    spec,request,binding,root,scratch,destination,inputs,resolution=authorize(request_path,
        entrypoint=MODULE+'.p1_cost_probe_v1',operations=OPERATIONS,validate_request=validate_request)
    native,native_witness=native_dependency(spec,inputs,resolution)
    scientific=read(checked(request['card_registration']));identity=scientific['p1_source_identity']
    mkdir_durable(root);workspace=PilotWorkspace(task_id=spec['id'],request=binding,retained_root=root,
        scratch_root=scratch,components=COMPONENTS)
    started=time.monotonic();environment={};results={};active=None;source=None;failure=None;cleanup_failure=None
    created=[];retired=[];changes=[];guards=[];torch=None;alarm_previous=signal.getsignal(signal.SIGALRM)
    live=read(ROOT/'jobs'/spec['id']/'state.json')
    task_age=(datetime.now(timezone.utc)-datetime.fromisoformat(live['started_utc'])).total_seconds()
    available=min(spec['seconds'],spec['gpu_seconds_bound']-20,spec['cpu_seconds_bound']-25)-task_age
    work_seconds=available-request['parameters']['cleanup_seconds']
    timing_limits=dict(task_age_at_window_registration_seconds=task_age,
        available_before_cleanup_seconds=available,numerical_work_window_seconds=work_seconds,
        cleanup_reserved_seconds=request['parameters']['cleanup_seconds'],
        supervisor_task_seconds=spec['seconds'],gpu_seconds_bound=spec['gpu_seconds_bound'],
        cpu_seconds_bound=spec['cpu_seconds_bound'],
        policy='SIGALRM stops at Python delivery and is advisory inside native code. The supervisor is the hard lifetime/resource backstop. Setup, input/source hashes, all three retirement hash passes, failure handling and cleanup while leased are occupied GPU time; unfinished cleanup remains charged.')
    def alarm(*_):raise ProbeLimit('Bounded numerical window ended; reserved cleanup begins')
    def retirement_chain():
        chain=dict(ownership=workspace.ownership,components={})
        for name in COMPONENTS:
            paths=dict(creation=root/'components'/(name+'.json'),evidence=root/'components-evidence'/(name+'.json'),
                intent=root/'retirements'/name/'intent.json',completion=root/'retirements'/name/'complete.json')
            present={key:bind(path) for key,path in paths.items() if path.exists()}
            if present:chain['components'][name]=present
        if (root/'scratch-closure.json').exists():chain['closure']=bind(root/'scratch-closure.json')
        return chain
    def progress(status):
        write(destination,dict(schema='p1-disposable-code-storage-probe-v1',status=status,task_id=spec['id'],
            request=binding,input_resolution=resolution,native_qualification=native_witness,active_component=active,results=results,
            complete_card_qualification=False,storage_selected=False,missing_measurements=MISSING,
            timing_limits=timing_limits,
            environment=environment,known_import_environment_restored=changes,
            elapsed_before_receipt_seconds=time.monotonic()-started,updated_utc=now(),
            failure=failure,cleanup_failure=cleanup_failure,acknowledged_created_components=created,
            retired_components=retired,retirement_chain=retirement_chain(),
            scope='Bounded qualification measurements only; no development quality, production fit, complete affordability or scientific negative.'))
    def evidence(name,status,*,cause=None,result=None):
        open_writers=writable_descriptors(workspace.path(name))
        if open_writers:raise RuntimeError('Live writable pilot descriptors remain: '+repr(open_writers))
        path=root/'components-evidence'/(name+'.json')
        immutable(path,dict(schema='p1-disposable-component-evidence-v1',task_id=spec['id'],request=binding,
            component=name,kind='qualification',pilot_disposable=True,writers_closed=True,open_writable_descriptors=open_writers,
            production_reuse_authorized=False,status=status,failure_or_limit=cause,result=result,created_utc=now()))
        return bind(path)
    def retire(name,status,*,cause=None,result=None):
        value=evidence(name,status,cause=cause,result=result)
        workspace.retire(name,value);retired.append(name)
    progress('running')
    try:
        if work_seconds<=0:raise ProbeLimit('Setup consumed the numerical window before library import')
        signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,work_seconds)
        from . import p1_pipeline_v1 as pipeline
        np,torch=pipeline.numerical_environment(spec)
        from .sources import Source
        from . import p1_source_assets_v1 as assets,p1_features_v1 as features,p1_components,p1_training,p1_routing_assets_v1
        from . import source_storage_v1,source_storage_stream_v1
        guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        environment['after_imports']=pipeline.environment_witness(spec,np,torch);features.validate_environment()
        for key in ('python','torch','numpy','cuda','device','package_versions','deterministic_algorithms',
                    'torch_threads','interop_threads','cpu_subnormal_probe','default_dtype','matmul_tf32',
                    'cudnn_tf32','cudnn_benchmark','thread_environment'):
            if native['environment'].get(key)!=environment['after_imports'][key]:
                raise ValueError('Native qualification environment changed: '+key)
        source=Source('openalex');guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        environment['before_source_work']=pipeline.environment_witness(spec,np,torch)
        active='graph';directory=workspace.create(active);created.append(active);progress('running')
        graph=assets.prepare(source,identity,directory/'assets');graph_binding=bind(directory/'assets/complete.json')
        results['graph']=graph;progress('running')
        active='storage-fixtures';workspace.create(active);created.append(active);progress('running')
        results[active]=storage_fixtures(source,identity,graph,request['parameters'],torch,np)
        retire(active,'complete',result=results[active]);active=None;progress('running')
        for storage in request['parameters']['storage_order']:
            active=storage+'-code';directory=workspace.create(active);created.append(active);progress('running')
            nested=dict(schema='p1-code-pilot-substage-v1',status='registered',phase='B',task_id=spec['id'],
                parent_probe=binding,kind='qualification',card_registration=request['card_registration'],
                parameters={key:request['parameters'][key] for key in ('purpose','dimensions','updates')},
                inputs={'graph':dict(role='created_by_same_disposable_probe',artifact=graph_binding)})
            nested['parameters']['storage']=storage
            nested_path=root/'substages'/(active+'.json');immutable(nested_path,nested)
            result=pipeline.code_fit(source,identity,nested,bind(nested_path),{'graph':graph_binding},directory,torch,np)
            gc.collect();result['checkpoint_evidence']=checkpoint_evidence(result,torch)
            tape=root/'event-tapes'/(active+'.sha256');mkdir_durable(tape.parent)
            if tape.exists():raise FileExistsError(tape)
            with checked(result['accepted_packs']).open('rb') as incoming,tape.open('xb') as outgoing:
                shutil.copyfileobj(incoming,outgoing);outgoing.flush();os.fsync(outgoing.fileno())
            from .durable_common import sync_directory
            sync_directory(tape.parent)
            if bind(tape)['sha256']!=result['accepted_packs']['sha256']:raise ValueError('Retained pilot event tape differs')
            result['retained_event_tape']=bind(tape);results[active]=result
            retire(active,'complete',result=result);active=None;gc.collect();torch.cuda.empty_cache();progress('running')
        compared=('models','optimizers','stream','initial_model_sha256','accepted_tape_sha256','successful_updates')
        left=results['streamed-code']['checkpoint_evidence'];right=results['compact-code']['checkpoint_evidence']
        if any(left[key]!=right[key] for key in compared):raise ValueError('Storage alternatives changed accepted events, optimizer or model state')
        results['storage_code_parity']=dict(status='passed',exact_fields=list(compared),
            scope='One disposable pilot at the declared update count; not final-horizon, serving or router parity.')
        source.close();source=None;torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache()
        environment['after_work']=pipeline.environment_witness(spec,np,torch)
        check_sources(spec,request);recheck_inputs(resolution)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error)[:8000],traceback=traceback.format_exc()[-16000:],
            active_component=active,status='incomplete' if isinstance(error,ProbeLimit) else 'failed',
            no_automatic_retry=True,failed_utc=now())
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,alarm_previous)
        try:
            if source is not None:source.close();source=None
            gc.collect()
            if torch is not None and torch.cuda.is_initialized():torch.cuda.synchronize();torch.cuda.empty_cache()
        except BaseException as error:
            failure=failure or dict(status='failed',type=type(error).__name__,message=str(error)[:8000],active_component=active)
        progress('finalizing')
        try:
            for name in reversed(created):
                if name in retired:continue
                result=results.get(name)
                if name.endswith('-code') and result is None:
                    result=partial_code_evidence(workspace.path(name),root,torch,request,binding,graph_binding,identity)
                status='complete' if result is not None and failure is None else 'incomplete'
                retire(name,status,cause=failure or ('Probe aborted before this component finished' if status!='complete' else None),result=result)
            workspace.close()
        except BaseException as error:
            cleanup_failure=dict(type=type(error).__name__,message=str(error)[:8000],
                traceback=traceback.format_exc()[-16000:],
                policy='Unremoved scratch remains physically charged; no deletion credit or automatic cleanup retry.')
        active=None;progress('failed' if cleanup_failure else failure['status'] if failure else 'complete')
    if failure or cleanup_failure:raise SystemExit(2)


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python -B -m '+MODULE+'.p1_cost_probe_v1 REQUEST.json')
    run(sys.argv[1])
