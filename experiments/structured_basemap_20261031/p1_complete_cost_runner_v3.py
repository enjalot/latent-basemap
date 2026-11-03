"""UNINSTALLED CPU-only complete scoring cost runner with qualified contiguous-column uncertainty.

Exact source/request/admission/first-stage joins precede numerical imports.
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
from .architecture_stage_context_v11 import authorize,check_sources,recheck_inputs
from .architecture_pilot_storage_v1 import PilotWorkspace
from .p1_cost_probe_v3 import writable_descriptors

PLANS={'gpu': {'COMPONENTS': ['native', 'graph', 'pca', 'features', 'routers', 'initialization', 'local-r2', 'local-r3', 'serving'], 'PARAMETERS': {'router_updates': 192, 'local_updates': 192, 'root_initialization_updates': 1024, 'projection_windows': [[0, 4096], [4096, 8192]], 'serving_rows': [1, 32, 256, 1024], 'serving_warm_repeats': 3, 'qualification_code_state': 'fresh_registered_seed1729_learned32', 'local_cost_memberships': ['actual_if_valid_else_row_mod16', 'single_chart_all_rows'], 'cleanup_seconds': 60}}, 'cpu': {'COMPONENTS': ['fixtures', 'truth', 'rank', 'bootstrap', 'collisions'], 'PARAMETERS': {'query_windows': [[0, 8], [8, 16]], 'reference_rows': 1000000, 'source_dimensions': 768, 'truth_query_batch_rows': 8, 'truth_reference_chunk_rows': 20000, 'maximum_tied_entries': 1000000, 'coordinate_proxy': 'canonical_source_first32_columns', 'dimensions': [2, 32], 'rank_scenarios': ['coordinate_slice', 'all_tied', 'integer_clustered'], 'window_modes': ['all', 'row_mod16'], 'bootstrap_resamples': 65536, 'bootstrap_batch_rows': 256, 'cleanup_seconds': 120}}}
OPERATIONS={'cpu_complete_score_path':False}
FIRST_TASK='B-P1-R1-second-cpu-synthetic-v1'
TRANCHE='B-P1-R1-complete-path-qualification-v1-tranche-2'
PARENT_MODEL={'path':'/data/latent-basemap/sandbox/universality-capacity-20261028/fits/openalex-A4000000-w1024-d2-s42/model-u650874.pt','sha256':'954727136aea0e689653f389b084ff332e6726b86ebd28984af6e07a208ad7c0'}
PARENT_FIT={'path':'/data/latent-basemap/sandbox/universality-capacity-20261028/fits/openalex-A4000000-w1024-d2-s42/fit.json','sha256':'9b5537366c92ce0e03e6100d721d607341606f414a6d2b22b4ffcb3443298d2d'}
PARENT_REGISTRATION={'path':'/data2/latent-basemap-research/universality-capacity-20261028/registrations/U2-capacity-support-v1.json','sha256':'78ec53ee7c9e25126e34bf4d02f6f9780d166fffeda81f5805e108f2a1f7ddb0'}


class ProbeLimit(RuntimeError):pass


def first_stage(request,current_spec):
    binding=request['first_stage_receipt'];receipt=read(checked(binding))
    if (Path(binding['path'])!=ROOT/'jobs'/FIRST_TASK/'receipt.json' or receipt['id']!=FIRST_TASK or
        receipt['status']!='failed' or receipt['returncode']!=1):raise ValueError('Exact preserved failed first ordinal2 stage required')
    original_spec=read(checked(receipt['spec']))
    if (original_spec['tranche_id']!=TRANCHE or original_spec['kind']!='qualification' or
        original_spec['card_registration']!=current_spec['card_registration'] or original_spec['gpu']):
        raise ValueError('First stage belongs to another tranche/card/backend')
    qualified_request=original_spec['qualification_request'];old_request=read(checked(qualified_request))
    runner=Path(__file__).with_name('architecture_qualification_runner_v4.py')
    if (original_spec['argv']!=[current_spec['argv'][0],'-B','-m',MODULE+'.architecture_qualification_runner_v4',qualified_request['path']] or
        old_request['schema']!='architecture-synthetic-qualification-request-v1' or old_request['status']!='registered' or
        old_request['task_id']!=FIRST_TASK or old_request['card_registration']!=request['card_registration']):
        raise ValueError('Exact v4 first-stage request and argv required')
    suites=[('p1_clock_arithmetic','p1_clock_qualification_v1'),('p1_clock_composition','p1_clock_composition_qualification_v1'),
        ('p1_clock_native','p1_clock_native_qualification_v1'),('p1_point_map','p1_point_map_qualification_v1'),
        ('p1_root_regions','p1_root_regions_qualification_v1'),('rank','architecture_rank_qualification_v1'),
        ('truth','architecture_truth_qualification_v1'),('tails','architecture_tail_qualification_v1'),('uncertainty','p1_uncertainty_qualification_v1')]
    if [(x['name'],x['backend']) for x in old_request['suites']]!=[(name,'cpu') for name,_ in suites]:
        raise ValueError('Exact nine ordered CPU qualifications required')
    for source in original_spec['sources']:
        checked(source)
        if source not in current_spec['sources']:raise ValueError('First-stage source closure is missing or changed')
    outputs=[x for x in receipt['outputs'] if x['path']==old_request['output']]
    if len(outputs)!=1:raise ValueError('Unique first-stage receipt-bound output required')
    stage=read(checked(outputs[0]))
    if (stage['schema']!='supervised-architecture-synthetic-qualification-v1' or stage['status']!='failed' or
        stage['task_id']!=FIRST_TASK or stage['request']!=qualified_request or stage['runner']!=bind(runner) or
        [(x['name'],x['backend']) for x in stage['suites']]!=[(name,'cpu') for name,_ in suites[:-1]] or
        stage['active_suite']!={'name':'uncertainty','backend':'cpu'} or stage['error_type']!='AssertionError' or
        stage['error']!='Heterogeneous explicit max/sorted quantile oracle'):
        raise ValueError('Exact eight-suite prefix and unchanged uncertainty failure required')
    for observed,(_,module) in zip(stage['suites'],suites[:-1]):
        if observed['implementation']!=bind(Path(__file__).with_name(module+'.py')) or observed['result'].get('status')!='passed':
            raise ValueError('Suite result or qualified implementation changed')
    review_binding=request['first_stage_completion_review'];review=read(checked(review_binding))
    if (review['schema']!='p1-second-cpu-synthetic-independent-completion-review-v1' or review['status']!='failed' or
        {x['code'] for x in review['unresolved_material_objections']}!={'uncertainty_qualification_failed','failure_values_not_persisted','dependent_completion_and_cleanup_unavailable'} or review['task_id']!=FIRST_TASK or review['supervisor_receipt']!=binding or
        review['stage']!=outputs[0] or review_binding not in current_spec['sources']):
        raise ValueError('Exact independent failed-stage audit required')
    prefix=review['completed_suite_prefix']
    if (prefix['count']!=8 or prefix['requested_count']!=9 or not prefix['all_results_status_passed'] or
        prefix['order']!=[name for name,_ in suites[:-1]] or prefix['results']!=stage['suites']):
        raise ValueError('Exact independently audited eight-suite evidence required')
    if (current_spec['gpu'] or request['operation']!='cpu_complete_score_path' or
        request['inputs']['cpu_synthetic']!={'role':'inherited','artifact':review_binding}):
        raise ValueError('Only this CPU cost consumer with separately qualified uncertainty may use failed-stage prefix evidence')
    return receipt


def uncertainty_evidence(request,spec):
    """Authenticate the independent changed-module qualification, never revive the failed task."""
    declaration=request['uncertainty_qualification']
    if set(declaration)!={'registration','result','completion_review'}:
        raise ValueError('Exact finite repaired-uncertainty qualification bindings required')
    for value in declaration.values():
        checked(value)
        if value not in spec['sources']:raise ValueError('Qualification evidence missing from frozen sources')
    registration=read(checked(declaration['registration']));result=read(checked(declaration['result']))
    review=read(checked(declaration['completion_review']))
    if (registration['qualification_id']!='B-P1-uncertainty-repair-qualification-v1' or
        registration['tranche_id']!=TRANCHE or registration['failed_receipt']!=request['first_stage_receipt'] or
        result['schema']!='p1-uncertainty-repair-qualification-execution-v1' or result['status']!='complete' or
        not result['qualification_pass'] or not result['original_failure_preserved'] or result['production_authorized'] or
        result['registration']!=declaration['registration'] or result['failed_receipt']!=request['first_stage_receipt']):
        raise ValueError('Exact completed changed-implementation qualification required')
    expected=['paired_strata_chunk_invariance_and_identity_guards','expanded_family_statistic_and_payload_ratio_oracles',
        'fixed_simultaneous_max_statistic_and_degeneracy','heterogeneous_biased_max_statistic_oracle',
        'canonical_endpoint_reduction_layout_invariance','all_ratio_and_simultaneous_denominator_gates']
    fixture=result['result']
    if (fixture['schema']!='p1-uncertainty-fixture-v2' or fixture['status']!='passed' or fixture['fixture_groups']!=6 or
        [v['name'] for v in fixture['checks']]!=expected or any(v['status']!='passed' for v in fixture['checks'])):
        raise ValueError('All six unchanged/extended uncertainty fixture groups required')
    for field,name in [('subject_source','p1_uncertainty_v2.py'),('qualification_source','p1_uncertainty_qualification_v2.py')]:
        source=registration[field];checked(source)
        installed=bind(Path(__file__).with_name(name))
        if source not in fixture['sources'] or installed not in spec['sources'] or installed['sha256']!=source['sha256']:
            raise ValueError('Installed uncertainty differs from exact qualified modules')
    if (review['status']!='passed' or review['unresolved_material_objections'] or
        review['registration']!=declaration['registration'] or review['result']!=declaration['result']):
        raise ValueError('Exact independent repaired-qualification completion review required')
    adaptation=request['cpu_stage_adaptation'];value=read(checked(adaptation))
    if (adaptation not in spec['sources'] or value['tranche_id']!=TRANCHE or
        value['first_stage_receipt']!=request['first_stage_receipt'] or value['work_seconds']!=3600 or
        spec['seconds']!=value['work_seconds'] or spec['cpu_seconds_bound']!=value['cpu_seconds_bound'] or
        value['parameters']!=PLANS['cpu']['PARAMETERS'] or value['components']!=PLANS['cpu']['COMPONENTS']):
        raise ValueError('Exact prospectively tightened first CPU cost-stage envelope required')


def validate_request(spec,request,root,destination):
    from .p1_environment_v1 import validate_declaration
    validate_declaration(spec)
    kind='gpu' if spec['gpu'] else 'cpu';plan=PLANS[kind]
    if request['kind']!='qualification' or spec['gpu'] or spec['workers']!=1 or OPERATIONS[request['operation']]!=spec['gpu']:
        raise ValueError('One exact CPU/GPU qualification worker required')
    if request['parameters']!=plan['PARAMETERS'] or request['disposable_scratch_components']!=plan['COMPONENTS']:
        raise ValueError('Unchanged finite cost-stage parameters/components required')
    if destination!=root/'stage.json' or spec['outputs']!=[str(destination)]:raise ValueError('One exact retained output required')
    scientific=read(checked(request['card_registration']));identity=scientific['p1_source_identity']
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if (scientific['status']!='registered' or scientific['code_purpose']!='R1' or
        set(identity)!=keys or identity['dataset']!='openalex' or identity['role_name']!='train_A_1000000'):
        raise ValueError('Exact registered P1 R1 source scope required')
    if request['data_inputs']!={key:identity[key] for key in keys-{'dataset','role_name'}}:
        raise ValueError('Complete unchanged inherited source bindings required')
    expected={'cpu_synthetic'}
    if kind=='gpu':
        expected|={'root_model','root_fit','root_registration','root_tree'}
        scoring=read(checked(scientific['scoring_roster']))
        tree={key:scoring['region_tree'][key] for key in ('path','sha256')}
        if request['inputs']['root_tree']!={'role':'inherited','artifact':tree}:raise ValueError('Exact inherited R0 tree required')
        for name,value in [('root_model',PARENT_MODEL),('root_fit',PARENT_FIT),('root_registration',PARENT_REGISTRATION)]:
            if request['inputs'][name]!={'role':'inherited','artifact':value}:raise ValueError('Exact inherited parent required')
    if set(request['inputs'])!=expected or request['inputs']['cpu_synthetic']!={'role':'inherited','artifact':request['first_stage_completion_review']}:
        raise ValueError('Only the exact failed-stage audit metadata and declared parent inputs are allowed')
    tranche=read(checked(spec['registration']))['qualification_tranche']
    caps=dict(gpu_seconds_cap=300,cpu_seconds_cap=10800,wall_seconds_cap=7200,workers_cap=2,
        host_gib_cap=16,device_gib_cap=8,scratch_gib_cap=3,retained_artifacts_gib_cap=.125)
    if (tranche['id']!=TRANCHE or tranche['ordinal']!=2 or not tranche['prospective_cost_only_continuation'] or
        tranche['first_task_id']!=FIRST_TASK or any(tranche[key]!=value for key,value in caps.items())):
        raise ValueError('Unchanged shared second-tranche identity and caps required')
    if spec['seconds']<=plan['PARAMETERS']['cleanup_seconds']+30:raise ValueError('No complete bounded work window remains')
    receipt=first_stage(request,spec)
    uncertainty_evidence(request,spec)
    stop=datetime.fromisoformat(receipt['started_utc']).timestamp()+7200
    if time.time()+spec['seconds']+20>=stop:raise ValueError('The full stage and closure cannot fit the original absolute tranche stop')
    if dict(**request['first_stage_receipt'],status='failed') not in spec['dependencies']:raise ValueError('First receipt must be an exact dependency')


def run(request_path):
    authorization_started=time.monotonic()
    spec,request,binding,root,scratch,destination,inputs,resolution=authorize(request_path,
        entrypoint=MODULE+'.p1_complete_cost_runner_v3',operations=OPERATIONS,validate_request=validate_request)
    authorization_seconds=time.monotonic()-authorization_started
    kind='gpu' if spec['gpu'] else 'cpu';plan=PLANS[kind];scientific=read(checked(request['card_registration']))
    first=first_stage(request,spec);absolute_stop=datetime.fromisoformat(first['started_utc']).timestamp()+7200
    current=read(ROOT/'jobs'/spec['id']/'state.json');task_age=time.time()-datetime.fromisoformat(current['started_utc']).timestamp()
    available=min(spec['seconds']-task_age,absolute_stop-time.time()-20,spec['cpu_seconds_bound']-task_age-25)
    if spec['gpu']:available=min(available,spec['gpu_seconds_bound']-task_age-20)
    work_seconds=available-request['parameters']['cleanup_seconds']
    mkdir_durable(root);started=time.monotonic();results={};created=[];retired=[];active=None;failure=None;cleanup_failure=None
    environment={};source=None;torch=None;guards=[];changes=[];workspace=None;outcome=None;finalization_failure=None
    previous=signal.getsignal(signal.SIGALRM)
    timing=dict(authorization_seconds=authorization_seconds,first_stage_receipt=request['first_stage_receipt'],
        first_actual_start_utc=first['started_utc'],absolute_stop_utc=datetime.fromtimestamp(absolute_stop,timezone.utc).isoformat(),
        task_age_before_library_import_seconds=task_age,available_seconds=available,numerical_window_seconds=work_seconds,
        cleanup_reserved_seconds=request['parameters']['cleanup_seconds'],
        stop_policy='One shared7200-second stop from the first actual ordinal2 stage, including between-stage queue/review/implementation delays. SIGALRM is advisory while native code runs; the supervisor is the hard resource/lifetime backstop.')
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
        write(destination,dict(schema='p1-complete-path-cost-qualification-v1',status=status,task_id=spec['id'],operation=request['operation'],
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
        open_writers=writable_descriptors(workspace.path(name))
        if open_writers:raise RuntimeError('Owned scratch still has live writable descriptors: '+repr(open_writers))
        path=root/'component-evidence'/(name+'.json')
        immutable(path,dict(schema='p1-disposable-component-evidence-v1',task_id=spec['id'],request=binding,component=name,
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
        helper=importlib.import_module(MODULE+'.p1_complete_cost_cpu_v2')
        if helper.PARAMETERS!=plan['PARAMETERS'] or helper.COMPONENTS!=plan['COMPONENTS']:
            raise ValueError('Reviewed helper plan differs from the exact wrapper plan')
        guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        timing['numeric_import_and_initialization_seconds']=time.monotonic()-began
        environment['after_import']=environment_witness(spec,np,torch)
        check_sources(spec,request);recheck_inputs(resolution)
        source=Source('openalex');guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        environment['before_work']=environment_witness(spec,np,torch)
        if read(checked(inputs['cpu_synthetic']))['status']!='failed':raise ValueError('Original qualification audit must remain failed')
        outcome=helper.run(source,scientific,request,binding,inputs,workspace,publish,retire)
        if outcome['status']!='complete' or outcome['measured_paths']!=plan['COMPONENTS']:
            raise ValueError('Complete helper path roster did not return')
        source.close();source=None
        environment['after_work']=environment_witness(spec,np,torch)
        check_sources(spec,request);recheck_inputs(resolution);uncertainty_evidence(request,spec)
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
                partial=dict(schema='p1-failed-cost-owned-scratch-v1',task_id=spec['id'],request=binding,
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
    if len(sys.argv)!=2:raise SystemExit('usage: python -B -m '+MODULE+'.p1_complete_cost_runner_v3 REQUEST.json')
    run(sys.argv[1])
