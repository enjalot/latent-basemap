"""UNINSTALLED P4 first finite complete-path cost runner.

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
from .architecture_stage_context_v16 import authorize,check_sources,recheck_inputs
from .architecture_pilot_storage_v1 import PilotWorkspace
from .p1_cost_probe_v3 import writable_descriptors

PLANS={'cpu': {'COMPONENTS': ['fixtures', 'source', 'truth', 'profiles', 'bootstrap'],
         'PARAMETERS': {'bootstrap_batch_rows': 128,
                        'bootstrap_contrast_blocks': 20,
                        'bootstrap_profiles': 14,
                        'bootstrap_resamples': 65536,
                        'calibration_rows': 16384,
                        'cleanup_seconds': 90,
                        'coordinate_proxy': 'canonical_source_first3_columns',
                        'geometry_rows': 256,
                        'maximum_tied_entries': 1000000,
                        'query_positions': [0, 16],
                        'rank_scenarios': ['coordinate_slice',
                                           'all_tied',
                                           'integer_clustered'],
                        'reference_rows': [65536, 262144],
                        'source_construction_chunk_rows': 20000,
                        'source_construction_order': 'stable_physical_source_rows',
                        'source_dimensions': 768,
                        'truth_query_batch_rows': 8,
                        'truth_reference_chunk_rows': 20000}},
 'gpu': {'COMPONENTS': ['native',
                        'graph',
                        'initialization',
                        'warm-prefix',
                        'warm-resumed',
                        'residual-prefix',
                        'residual-resumed',
                        'boundary-costs',
                        'serving',
                        'cold-serving'],
         'PARAMETERS': {'actual_observer': True,
                        'calibration_rows': 16384,
                        'cleanup_seconds': 50,
                        'cold_process_timeout_seconds': 60,
                        'cold_serving_arms': ['parent', 'J', 'C', 'R_HX'],
                        'cold_serving_rows': 32,
                        'coordinate_scan_rows': [65536, 262144],
                        'latent_pairs': 32768,
                        'native_fixture_work': {'additional_observer_autograd_calls': 7200,
                                                'checkpoint_parent_point_evaluations': 65536,
                                                'committed_packs': 517,
                                                'fixed_pack_parent_point_evaluations_maximum': 7104,
                                                'normal_backward_calls': 1300,
                                                'partially_attempted_packs': 2,
                                                'static_inversion_parent_point_evaluations': 1572864,
                                                'successful_optimizer_steps': 1296},
                        'projection_windows': [[0, 4096], [4096, 8192]],
                        'residual_updates': 192,
                        'resume_prefix': 8,
                        'serving_rows': [1, 32, 256, 1024],
                        'serving_warm_repeats': 3,
                        'state_switches': [1, 0, 1],
                        'synthetic_late_update': 161551,
                        'warm_updates': 192}}}
OPERATIONS={'gpu_complete_path':True,'cpu_complete_score_path':False}
TRANCHE='B-P4-R1-complete-path-qualification-v2-tranche-2'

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
    kind='gpu' if spec['gpu'] else 'cpu';plan=PLANS[kind]
    if request['kind']!='qualification' or spec['workers']!=1 or OPERATIONS[request['operation']]!=spec['gpu']:
        raise ValueError('One exact CPU/GPU qualification worker required')
    if request['parameters']!=plan['PARAMETERS'] or request['disposable_scratch_components']!=plan['COMPONENTS']:
        raise ValueError('Exact finite cost-stage parameters/components required')
    if destination!=root/'stage.json' or spec['outputs']!=[str(destination)]:raise ValueError('One exact retained stage output required')
    scientific=read(checked(request['card_registration']));identity=scientific['source_identity']
    scoring=read(checked(request['scoring_registration']))
    if (scientific['status']!='registered' or scientific['id']!='B-P4-R1' or scoring['status']!='registered'
        or scoring['scientific_registration']!=request['card_registration'] or request['scoring_registration'] not in spec['sources']):
        raise ValueError('Exact registered P4 science/scoring join required')
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if set(identity)!=keys or identity['dataset']!='monet' or identity['role_name']!='train_A_1000000':raise ValueError('Exact MONET A1M source required')
    if request['data_inputs']!={key:identity[key] for key in keys-{'dataset','role_name'}}:raise ValueError('Complete inherited source bindings required')
    expected={key:{'role':'inherited','artifact':scientific['parent'][key]} for key in ('model','fit','registration')} if spec['gpu'] else {}
    if request['inputs']!=expected:raise ValueError('Exact inherited P4 parent inputs required only for GPU stage')
    if not request['implementation'] or any(value not in spec['sources'] for value in request['implementation'].values()):raise ValueError('Bound complete stage implementation required')
    for value in request['implementation'].values():checked(value)
    execution=read(checked(spec['registration']));tranche=execution['qualification_tranche']
    if (request['card_registration']!=execution['scientific_roster']
        or request['scoring_registration']!=execution['scorer_roster']):
        raise ValueError('Request science/scoring differs from the exact execution review rosters')
    caps=dict(gpu_seconds_cap=360,cpu_seconds_cap=3600,wall_seconds_cap=7200,workers_cap=2,
        host_gib_cap=8,device_gib_cap=8,scratch_gib_cap=.875,retained_receipts_mib_cap=64,retained_artifacts_gib_cap=.0625)
    if tranche['id']!=TRANCHE or tranche['ordinal']!=2 or not tranche['prospective_cost_only_continuation'] or any(tranche[key]!=value for key,value in caps.items()):
        raise ValueError('Exact shared second-tranche identity/caps required')
    if not 0<=spec['device_gib']<=tranche['device_gib_cap']:
        raise ValueError('Task device reservation exceeds the exact second tranche cap')
    if not spec['gpu'] and (spec['device_gib']!=0 or spec['gpu_seconds_bound']!=0):
        raise ValueError('CPU qualification cannot reserve GPU memory or time')
    if spec['seconds']<=plan['PARAMETERS']['cleanup_seconds']+30:raise ValueError('No bounded work window remains')
    if time.time()+spec['seconds']+20>=tranche_start(spec)+7200:raise ValueError('Stage plus closure cannot fit the original shared tranche stop')



def verify_cold_retirement(directory,result,task_id,request_binding):
    """Every declared cold child must have an exact waited successful closure."""
    directory=Path(directory);expected=['parent','J','C','R_HX']
    completed=result.get('completed',[])
    if result.get('parent_numerical_worker_waited') is not True or [v.get('arm') for v in completed]!=expected:
        raise RuntimeError('Cold child roster/wait closure incomplete')
    for arm,item in zip(expected,completed):
        root=directory/arm;ticket_binding=bind(root/'ticket.json');ticket=read(root/'ticket.json')
        claim=read(root/'attempt.claim');spawn=read(root/'spawn.json');life=read(root/'child-lifecycle.json');measured=read(root/'result.json')
        if (item['ticket']!=ticket_binding or item['result']!=bind(root/'result.json') or item['measurement']!=measured
            or ticket['task_id']!=task_id or ticket['request']!=request_binding or ticket['arm']!=arm
            or life.get('status')!='reaped' or life.get('returncode')!=0 or life.get('scratch_retirement_permitted') is not True
            or life.get('ticket')!=ticket_binding or spawn.get('ticket')!=ticket_binding
            or spawn['child']['pid']!=life.get('pid') or claim['pid']!=life['pid']
            or claim['task_id']!=task_id or claim['ticket']!=ticket_binding or claim['request']!=request_binding
            or measured.get('status')!='complete' or measured.get('arm')!=arm or measured.get('ticket')!=ticket_binding
            or measured.get('task_id')!=task_id or measured.get('request')!=request_binding
            or measured['pilot_model']!=ticket['pilot_model']):
            raise RuntimeError('Unclosed or mismatched cold child '+arm)
    return True

def run(request_path):
    authorization_started=time.monotonic()
    spec,request,binding,root,scratch,destination,inputs,resolution=authorize(request_path,
        entrypoint=MODULE+'.p4_complete_cost_runner_v5',operations=OPERATIONS,validate_request=validate_request)
    authorization_seconds=time.monotonic()-authorization_started
    kind='gpu' if spec['gpu'] else 'cpu';plan=PLANS[kind];scientific=read(checked(request['card_registration']))
    first_start=tranche_start(spec);absolute_stop=first_start+7200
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
        stop_policy='One shared7200-second stop from the first actual tranche stage, including between-stage queue/review/implementation delays. SIGALRM is advisory while native code runs; the supervisor is the hard resource/lifetime backstop.')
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
        write(destination,dict(schema='p4-complete-path-cost-qualification-v1',status=status,task_id=spec['id'],operation=request['operation'],
            request=binding,input_resolution=resolution,timing=timing,environment=environment,import_environment_restored=changes,
            results=results,active_component=active,created_components=created,retired_components=retired,outcome=outcome,
            failure=failure,cleanup_failure=cleanup_failure,finalization_failure=finalization_failure,
            ownership_chain=ownership_chain(),cleanup_status='preserved_owned_partial_scratch' if failure or finalization_failure else 'complete' if (root/'scratch-closure.json').is_file() else 'pending',complete_production_forecast=False,production_authorized=False,
            elapsed_before_receipt_seconds=time.monotonic()-started,updated_utc=now(),
            scope='One bounded cost/implementation attempt. Cost proxies, pilot models and synthetic populations are not scientific quality results. Whole supervisor charges remain authoritative.'))
    class TrackedWorkspace(PilotWorkspace):
        def create(self,name):
            nonlocal active
            path=super().create(name);created.append(name);active=name;progress('running');return path
    workspace=TrackedWorkspace(task_id=spec['id'],request=binding,retained_root=root,scratch_root=scratch,components=plan['COMPONENTS'])
    def publish(name,result):
        results[name]=result;progress('running')
    def retire(name,result,status='complete',cause=None):
        nonlocal active
        if name=='cold-serving':verify_cold_retirement(workspace.path(name),result,spec['id'],binding)
        open_writers=writable_descriptors(workspace.path(name))
        if open_writers:raise RuntimeError('Owned scratch still has live writable descriptors: '+repr(open_writers))
        path=root/'component-evidence'/(name+'.json')
        immutable(path,dict(schema='p4-disposable-component-evidence-v1',task_id=spec['id'],request=binding,component=name,
            kind='qualification',pilot_disposable=True,writers_closed=True,open_writable_descriptors=open_writers,
            production_reuse_authorized=False,status=status,failure_or_limit=cause,result=result,created_utc=now()))
        workspace.retire(name,bind(path));retired.append(name)
        if active==name:active=None
        progress('running')
    def alarm(*_):raise ProbeLimit('Finite numerical work window ended; reserved cleanup begins')
    progress('running')
    try:
        if work_seconds<=0:raise ProbeLimit('Authorization consumed the available work window')
        signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,work_seconds)
        from . import p1_pipeline_v1 as pipeline
        began=time.monotonic();np,torch=pipeline.numerical_environment(spec)
        from .sources import Source
        from .p1_environment_v1 import environment_witness
        if spec['gpu']:
            from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
        helper=importlib.import_module(MODULE+('.p4_complete_cost_gpu_v9' if spec['gpu'] else '.p4_complete_cost_cpu_v6'))
        if helper.PARAMETERS!=plan['PARAMETERS'] or helper.COMPONENTS!=plan['COMPONENTS']:
            raise ValueError('Reviewed helper plan differs from the exact wrapper plan')
        guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        timing['numeric_import_and_initialization_seconds']=time.monotonic()-began
        environment['after_import']=environment_witness(spec,np,torch)
        check_sources(spec,request);recheck_inputs(resolution)
        source=Source('monet');guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        environment['before_work']=environment_witness(spec,np,torch)
        outcome=helper.run(source,scientific,request,binding,inputs,workspace,publish,retire)
        if outcome['status']!='complete' or outcome['measured_paths']!=plan['COMPONENTS']:
            raise ValueError('Complete helper path roster did not return')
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
                partial=dict(schema='p4-failed-cost-owned-scratch-v1',task_id=spec['id'],request=binding,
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
    if len(sys.argv)!=2:raise SystemExit('usage: python -B -m '+MODULE+'.p4_complete_cost_runner_v5 REQUEST.json')
    run(sys.argv[1])
