"""UNINSTALLED P2 first finite paired-root cost runner.

Exact source/request/admission joins precede numerical imports.
All failed attempts and cleanup retain their occupied supervisor charges.
"""
from datetime import datetime,timezone
import gc
import importlib
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from .durable_common import ROOT,MODULE,bind,checked,immutable,mkdir_durable,now,read,write
from .architecture_stage_context_v26 import authorize,check_sources,recheck_inputs
from .architecture_pilot_storage_v1 import PilotWorkspace
from .p1_cost_probe_v3 import writable_descriptors

PLANS={'gpu': {'COMPONENTS': ['native', 'original-graph', 'slice-ladder', 'steady-pilot', 'cost-summary'],
         'PARAMETERS': {'allocator_headroom_gib': 2,
                        'available_memory_fraction': 0.8,
                        'cleanup_seconds': 50,
                        'events_per_root_update': 16384,
                        'fit_slot_seconds': 4320,
                        'full_device_gib_cap': 24,
                        'initial_card_seconds': 7200,
                        'minimum_common_endpoint': 81920,
                        'native_backends': ['cpu', 'cuda:0'],
                        'paired_updates_per_slice': 32,
                        'slice_ladder': [512, 1024, 2048, 4096, 8192, 16384],
                        'source_population': 1000000,
                        'steady_timed': 4096,
                        'steady_warmup': 512,
                        'synthetic_quality_is_not_development': True,
                        'target_common_endpoint': 163840,
                        'training_device': 'cuda:0',
                        'transaction_actual_optimizer_steps': 12,
                        'transaction_backend': 'cuda:0',
                        'transaction_source_occurrences': 393216,
                        'variable_headroom': 1.25}}}
OPERATIONS={'paired_roots_cost':True}
TRANCHE='B-P2-R2-first-paired-root-cost-v1-tranche-1'

class ProbeLimit(RuntimeError):pass


def tranche_start(spec):
    values=[]
    for path in (ROOT/'jobs').glob('B-*/state.json'):
        value=read(path)
        if value['spec'].get('tranche_id')==spec['tranche_id']:values.append(datetime.fromisoformat(value['started_utc']).timestamp())
    if not values:raise RuntimeError('Supervised tranche has no actual start')
    return min(values)


def validate_request(spec,request,root,destination):
    from .p1_environment_v1 import validate_declaration
    validate_declaration(spec)
    plan=PLANS['gpu']
    if request['kind']!='qualification' or spec['workers']!=1 or spec['gpu'] is not True or request['operation']!='paired_roots_cost':
        raise ValueError('One exact GPU qualification worker required')
    if request['parameters']!=plan['PARAMETERS'] or request['disposable_scratch_components']!=plan['COMPONENTS']:
        raise ValueError('Exact finite P2 parameters/components required')
    if destination!=root/'stage.json' or spec['outputs']!=[str(destination)]:raise ValueError('One exact retained P2 output required')
    scientific=read(checked(request['card_registration']));identity=scientific['source_identity']
    scoring=read(checked(request['scoring_registration']))
    if (scientific['status']!='registered' or scientific['id']!='B-P2-R2' or scoring['status']!='registered'
        or scoring['card_id']!='B-P2-R2' or scientific['scoring_roster']!=request['scoring_registration']
        or request['scoring_registration'] not in spec['sources']):
        raise ValueError('Exact registered P2 scientific/scoring join required')
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if set(identity)!=keys or identity['dataset']!='openalex' or identity['role_name']!='train_A_1000000':raise ValueError('Exact OpenAlex A1M source required')
    if request['data_inputs']!={key:identity[key] for key in keys-{'dataset','role_name'}}:raise ValueError('Complete original source bindings required')
    if request['inputs']!={}:raise ValueError('Initial P2 roots inherit no fitted model input')
    expected={'components':'p2_components_v1.py','primitive_fixture':'p2_qualification_v1.py',
        'events':'p2_events_v2.py','event_fixture':'p2_event_qualification_v2.py',
        'assets':'p2_source_assets_v1.py','training':'p2_training_v3.py',
        'transaction_fixture':'p2_training_qualification_v4.py','helper':'p2_first_cost_gpu_v2.py',
        'context':'architecture_stage_context_v26.py','runner':'p2_first_cost_runner_v3.py'}
    if set(request['implementation'])!=set(expected):raise ValueError('Exact P2 implementation roster required')
    for label,filename in expected.items():
        value=bind(Path(__file__).with_name(filename))
        if request['implementation'][label]!=value or value not in spec['sources']:raise ValueError('Exact P2 implementation missing/changed '+label)
    execution=read(checked(spec['registration']));tranche=execution['qualification_tranche']
    if request['card_registration']!=execution['scientific_roster'] or request['scoring_registration']!=execution['scorer_roster']:
        raise ValueError('P2 exact execution roster differs')
    caps=dict(gpu_seconds_cap=360,cpu_seconds_cap=3600,wall_seconds_cap=1800,workers_cap=2,
        host_gib_cap=8,device_gib_cap=24,scratch_gib_cap=1,retained_receipts_mib_cap=64,retained_artifacts_gib_cap=.0625)
    if tranche['id']!=TRANCHE or tranche['ordinal']!=1 or tranche['prospective_cost_only_continuation'] is not False or any(tranche[key]!=value for key,value in caps.items()):
        raise ValueError('Exact first P2 probe identity/caps required')
    if spec['device_gib']!=24 or spec['gpu_seconds_bound']!=360 or spec['cpu_seconds_bound']!=400 or spec['seconds']!=340:
        raise ValueError('Exact one-worker P2 task resource bounds required')
    if time.time()+spec['seconds']+20>=tranche_start(spec)+1800:raise ValueError('P2 task plus closure exceeds original first tranche wall bound')


def run(request_path):
    authorization_started=time.monotonic()
    spec,request,binding,root,scratch,destination,inputs,resolution=authorize(request_path,
        entrypoint=MODULE+'.p2_first_cost_runner_v3',operations=OPERATIONS,validate_request=validate_request)
    authorization_seconds=time.monotonic()-authorization_started
    kind='gpu' if spec['gpu'] else 'cpu';plan=PLANS[kind];scientific=read(checked(request['card_registration']))
    first_start=tranche_start(spec);absolute_stop=first_start+1800
    current=read(ROOT/'jobs'/spec['id']/'state.json');task_age=time.time()-datetime.fromisoformat(current['started_utc']).timestamp()
    available=min(spec['seconds']-task_age,absolute_stop-time.time()-20,spec['cpu_seconds_bound']-task_age-25)
    if spec['gpu']:available=min(available,spec['gpu_seconds_bound']-task_age-20)
    work_seconds=available-request['parameters']['cleanup_seconds']
    mkdir_durable(root);started=time.monotonic();results={};created=[];retired=[];active=None;failure=None;cleanup_failure=None
    environment={};source=None;torch=None;guards=[];changes=[];workspace=None;outcome=None;finalization_failure=None
    previous=signal.getsignal(signal.SIGALRM)
    timing=dict(authorization_seconds=authorization_seconds,
        first_actual_start_utc=datetime.fromtimestamp(first_start,timezone.utc).isoformat(),absolute_stop_utc=datetime.fromtimestamp(absolute_stop,timezone.utc).isoformat(),
        task_age_before_library_import_seconds=task_age,available_seconds=available,numerical_window_seconds=work_seconds,
        cleanup_reserved_seconds=request['parameters']['cleanup_seconds'],
        stop_policy='One shared1800-second stop from the first actual tranche stage, including between-stage queue/review/implementation delays. SIGALRM is advisory while native code runs; the supervisor is the hard resource/lifetime backstop.')
    def ownership_chain():
        chain=dict(ownership=None,components={},closure=None,observed_scratch_components=[])
        ownership=root/'scratch-ownership.json'
        if ownership.is_file():chain['ownership']=bind(ownership)
        for name in plan['COMPONENTS']:
            records=dict(creation=root/'components'/(name+'.json'),evidence=root/'component-evidence'/(name+'.json'),
                intent=root/'retirements'/name/'intent.json',completion=root/'retirements'/name/'complete.json')
            present={key:bind(path) for key,path in records.items() if path.is_file()}
            if present:chain['components'][name]=present
            if os.path.lexists(scratch/name):chain['observed_scratch_components'].append(name)
        if (root/'scratch-closure.json').is_file():chain['closure']=bind(root/'scratch-closure.json')
        return chain
    def progress(status):
        write(destination,dict(schema='p2-first-paired-cost-qualification-v1',status=status,task_id=spec['id'],operation=request['operation'],
            request=binding,input_resolution=resolution,timing=timing,environment=environment,import_environment_restored=changes,
            results=results,active_component=active,created_components=created,retired_components=retired,outcome=outcome,
            failure=failure,cleanup_failure=cleanup_failure,finalization_failure=finalization_failure,
            ownership_chain=ownership_chain(),cleanup_status='preserved_owned_partial_scratch' if failure or finalization_failure else 'complete' if (root/'scratch-closure.json').is_file() else 'pending',complete_production_forecast=False,production_authorized=False,
            elapsed_before_receipt_seconds=time.monotonic()-started,updated_utc=now(),
            scope='One bounded cost/implementation attempt. Partial cost probes, pilot models and synthetic populations are not scientific quality results; completed bounded components do not establish complete qualification. Whole supervisor charges remain authoritative.'))
    class TrackedWorkspace(PilotWorkspace):
        def create(self,name):
            nonlocal active
            path=super().create(name);created.append(name);active=name;progress('running');return path
    workspace=TrackedWorkspace(task_id=spec['id'],request=binding,retained_root=root,scratch_root=scratch,components=plan['COMPONENTS'])
    def publish(name,result):
        results[name]=result;progress('running')
    def retire(name,result,status='complete',cause=None):
        nonlocal active
        open_writers=writable_descriptors(workspace.path(name))
        if open_writers:raise RuntimeError('Owned scratch still has live writable descriptors: '+repr(open_writers))
        path=root/'component-evidence'/(name+'.json')
        immutable(path,dict(schema='p2-disposable-component-evidence-v1',task_id=spec['id'],request=binding,component=name,
            kind='qualification',pilot_disposable=True,writers_closed=True,open_writable_descriptors=open_writers,
            production_reuse_authorized=False,status=status,failure_or_limit=cause,result=result,created_utc=now()))
        workspace.retire(name,bind(path));retired.append(name)
        if active==name:active=None
        progress('running')
    work_deadline=time.monotonic()+work_seconds
    def check_work():
        if time.monotonic()>=work_deadline:raise ProbeLimit('Finite numerical work window ended; reserved cleanup begins')
    def remaining_work():return max(0.,work_deadline-time.monotonic())
    def alarm(*_):raise ProbeLimit('Finite numerical work window ended; reserved cleanup begins')
    progress('running')
    try:
        if work_seconds<=0:raise ProbeLimit('Authorization consumed the available work window')
        signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,work_seconds)
        from . import p1_pipeline_v1 as pipeline
        began=time.monotonic();np,torch=pipeline.numerical_environment(spec)
        from .sources import Source
        from .p1_environment_v1 import environment_witness
        helper=importlib.import_module(MODULE+'.p2_first_cost_gpu_v2')
        if helper.PARAMETERS!=plan['PARAMETERS'] or helper.COMPONENTS!=plan['COMPONENTS']:
            raise ValueError('Reviewed helper plan differs from the exact wrapper plan')
        guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        timing['numeric_import_and_initialization_seconds']=time.monotonic()-began
        environment['after_import']=environment_witness(spec,np,torch)
        check_sources(spec,request);recheck_inputs(resolution)
        source=Source('openalex');guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        environment['before_work']=environment_witness(spec,np,torch)
        outcome=helper.run(source,scientific,request,binding,inputs,workspace,publish,retire,check_work,remaining_work)
        if outcome['status']!='complete' or outcome['measured_paths']!=plan['COMPONENTS']:
            raise ValueError('Bounded helper component roster did not return; not a full scientific completion gate')
        source.close();source=None
        environment['after_work']=environment_witness(spec,np,torch)
        check_sources(spec,request);recheck_inputs(resolution)
    except BaseException as error:
        failure=dict(status='incomplete' if isinstance(error,ProbeLimit) else 'failed',type=type(error).__name__,message=str(error)[:8000],
            traceback=traceback.format_exc()[-16000:],active_component=active,no_automatic_retry=True,failed_utc=now())
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        try:
            if source is not None:source.close();source=None
            gc.collect()
            if torch is not None and torch.cuda.is_initialized():torch.cuda.synchronize();torch.cuda.empty_cache()
        except BaseException as error:
            finalization_failure=dict(type=type(error).__name__,message=str(error)[:8000],active_component=active)
            failure=failure or dict(status='failed',**finalization_failure)
        progress('finalizing')
        try:
            observed=ownership_chain()['observed_scratch_components']
            if failure or finalization_failure:
                # No automatic deletion of interrupted fits or uncertain
                # mappings. Keep exact owned partial bytes physically charged
                # for a separately reviewed, producer-dead inspection/retirement.
                partial=dict(schema='p2-failed-cost-owned-scratch-v1',task_id=spec['id'],request=binding,
                    status='preserved_uninspected',acknowledged_created=created,acknowledged_retired=retired,
                    observed_components=observed,ownership_chain=ownership_chain(),failure=failure,
                    finalization_failure=finalization_failure,writers_closed=None,
                    committed_boundary='Unknown for unfinished components; no checkpoint/tape was discarded by failure cleanup.',
                    in_memory_state_resumable=False,production_reuse_authorized=False,
                    next_action='Authenticate producer termination, exact inventory and committed/unknown boundaries before any separately reviewed retirement. No automatic numerical retry.')
                immutable(root/'preserved-partial-scratch.json',partial)
                results['preserved_partial_scratch']=bind(root/'preserved-partial-scratch.json')
            else:
                if observed or set(created)!=set(plan['COMPONENTS']) or set(retired)!=set(plan['COMPONENTS']):
                    raise RuntimeError('Successful helper did not create/retire every exact component')
                workspace.close()
        except BaseException as error:
            cleanup_failure=dict(type=type(error).__name__,message=str(error)[:8000],traceback=traceback.format_exc()[-16000:],
                policy='Unremoved scratch remains charged; no retirement credit, automatic retry or implicit new tranche.')
        active=None;progress('failed' if cleanup_failure else failure['status'] if failure else 'complete')
    if failure or cleanup_failure:raise SystemExit(2)


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: python -B -m '+MODULE+'.p2_first_cost_runner_v3 REQUEST.json')
    run(sys.argv[1])
