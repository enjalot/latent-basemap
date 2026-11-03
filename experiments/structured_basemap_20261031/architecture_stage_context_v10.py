"""UNINSTALLED v10 GPU-only second-tranche probe gate: acyclic exact request/registration binding.

No numerical libraries are imported here. Reuses the independently reviewed
Bv2 resource/transition/source policies, while requiring the exact new stage
entrypoint and immutable request. This module does not grant task admission.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from .durable_common import ROOT, MODULE, bind, checked, read
from . import architecture_resources as resources
from .architecture_stage_registration_v1 import resolve_execution_registration
from .architecture_qualification_runner_v3 import THREAD_KEYS, check_sources, process, transition_witness


ENTRYPOINTS={MODULE+'.p1_complete_cost_runner_v2'}


def launch_witness(job,live,spec,request_path,entrypoint):
    deadline=time.monotonic()+2.
    while not live.get('child') and time.monotonic()<deadline:
        time.sleep(.02);live=read(job/'state.json')
    if live.get('status')!='running' or live.get('spec')!=spec or not live.get('child'):
        raise RuntimeError('Supervisor child publication missing or changed')
    for key in ('controller','child'):
        expected=live[key];actual=process(expected['pid'])
        if actual['start_ticks']!=expected['start_ticks'] or actual['pgrp']!=expected['pgrp'] or actual['state'] in ('Z','X'):
            raise RuntimeError('Supervisor process identity no longer live: '+key)
    actual=process(os.getpid());child=live['child']
    if actual['pgrp']!=child['pgrp'] or actual['start_ticks']<child['start_ticks'] or sorted(os.sched_getaffinity(0))!=sorted(live['cpu_affinity']):
        raise RuntimeError('Invocation differs from admitted group/affinity')
    cursor=actual;seen=set()
    for _ in range(64):
        if cursor['pid']==child['pid']:break
        if cursor['pid'] in seen or cursor['ppid']<=1:raise RuntimeError('Invocation has no admitted child ancestry')
        seen.add(cursor['pid']);cursor=process(cursor['ppid'])
    else:raise RuntimeError('Unbounded child ancestry')
    command=[value.decode() for value in Path('/proc/self/cmdline').read_bytes().split(b'\0') if value]
    if (command!=spec['argv'] or sys.argv[1:]!=[str(request_path)] or
        spec['argv'][1:]!=['-B','-m',entrypoint,str(request_path)]):
        raise RuntimeError('Current argv is not the exact admitted stage command')


def authorize(request_path,*,entrypoint,operations,validate_request):
    if entrypoint not in ENTRYPOINTS:raise ValueError('Unreviewed architecture entrypoint')
    if not sys.dont_write_bytecode or sys.flags.optimize:
        raise ValueError('Use ordinary nonoptimized python -B')
    state=read(ROOT/'state.json')
    if not state['phase_a_complete'] or not state['phase_b_numerical_authorized']:
        raise RuntimeError('Independently reviewed complete controls must precede numerical B work')
    completion=read(checked(state['controls_completion']));review=read(checked(state['controls_review']))
    if (completion['status']!='complete' or not completion['all_four_cells_and_required_analyses_complete'] or
        review['status']!='passed' or review['unresolved_material_objections'] or review['completion']!=state['controls_completion']):
        raise RuntimeError('Exact controls completion barrier is not valid')
    transition_witness(state)
    ident=os.environ.get('STRUCTURED_JOB_ID','')
    if not ident.startswith('B-') or '/' in ident:raise RuntimeError('Supervised phase-B identity required')
    job=ROOT/'jobs'/ident;live=read(job/'state.json');spec=read(job/'spec.json')
    if (live['status']!='running' or live['phase']!='B' or live['id']!=ident or
        spec['id']!=ident or spec['phase']!='B' or live['spec']!=spec):
        raise RuntimeError('Running task/spec identity differs')
    if spec['kind']!='qualification':raise RuntimeError('This disposable probe cannot execute production')
    queue=read(ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(ident+'.json'));path=checked(queue['spec'])
    if read(path)!=spec:raise RuntimeError('Queued stage changed after launch')
    resources.admitted_membership(spec,path);resources.review_allowlist(spec);resources.authority(spec)
    request_path=Path(request_path)
    if request_path!=request_path.resolve() or not request_path.is_relative_to(ROOT/'registrations'):
        raise ValueError('Stage request must be an absolute registered record')
    request_binding=bind(request_path)
    if spec.get('stage_request')!=request_binding or request_binding not in spec['sources']:
        raise RuntimeError('Stage request absent from the exact reviewed spec/snapshot')
    required_sources=[bind(__file__),bind(Path(__file__).with_name(entrypoint.rsplit('.',1)[1]+'.py'))]
    if any(binding not in spec['sources'] for binding in required_sources):raise RuntimeError('Stage runner/context source is unbound')
    request=read(request_path)
    if (request.get('schema')!='structured-architecture-stage-v1' or request['status']!='registered' or
        request['phase']!='B' or request['task_id']!=ident or request['operation'] not in operations or
        request['kind']!=spec['kind'] or request['card_registration']!=spec['card_registration']):raise ValueError('Stage request identity, roster or mode differs')
    checked(request['card_registration']);execution=resolve_execution_registration(spec,request)
    for key in THREAD_KEYS:
        if os.environ.get(key)!='1':raise ValueError('Numerical thread policy changed: '+key)
    if os.environ.get('NVIDIA_TF32_OVERRIDE')!='0' or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise ValueError('Precision/determinism environment changed')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=('0' if spec['gpu'] else ''):raise ValueError('Device visibility differs from admitted class')
    artifact_root=Path(request['artifact_root']);destination=Path(request['output'])
    scopes=[Path(p) for p in spec['disk_paths']]
    if any(p!=p.resolve() or not p.is_relative_to(ROOT/'phase-b') for p in scopes):
        raise ValueError('Declared stage write ownership is noncanonical')
    if (artifact_root!=artifact_root.resolve() or os.path.lexists(artifact_root) or
        not artifact_root.is_relative_to(ROOT/'phase-b') or not any(artifact_root.is_relative_to(p) for p in scopes)):
        raise ValueError('New exact owned stage artifact scope required')
    if (destination!=destination.resolve() or os.path.lexists(destination) or destination==artifact_root or not destination.is_relative_to(artifact_root) or
        str(destination) not in spec['outputs']):raise ValueError('Exact declared stage result path required')
    for output in spec['outputs']:
        output=Path(output)
        if output!=output.resolve() or os.path.lexists(output) or output==artifact_root or not output.is_relative_to(artifact_root):
            raise ValueError('Stage output lies outside its single new owned scope')
    scratch=Path(request['scratch_root'])
    if (scratch!=scratch.resolve() or os.path.lexists(scratch) or scratch==ROOT/'phase-b' or
        not scratch.is_relative_to(ROOT/'phase-b') or not any(scratch.is_relative_to(p) for p in scopes)):
        raise ValueError('New canonical owned probe scratch required')
    if scratch.is_relative_to(artifact_root) or artifact_root.is_relative_to(scratch):
        raise ValueError('Disposable scratch and retained outputs must be disjoint')
    tranche=execution['qualification_tranche']
    if tranche['id']!=spec['tranche_id'] or tranche['card_id']!=spec['card_id'] or tranche['phase']!='B':
        raise ValueError('Exact bounded probe tranche required')
    scratch_scopes=[Path(p) for p in tranche['owned_scratch_directories']]
    retained_scopes=[Path(p) for p in tranche['owned_retained_paths']]
    if any(p!=p.resolve() for p in scratch_scopes+retained_scopes):
        raise ValueError('Canonical tranche ownership required')
    if any(a.is_relative_to(b) or b.is_relative_to(a) for a in scratch_scopes for b in retained_scopes):
        raise ValueError('Tranche scratch and retained ownership overlap')
    if not any(scratch.is_relative_to(p) for p in scratch_scopes) or not any(artifact_root.is_relative_to(p) for p in retained_scopes):
        raise ValueError('Probe writes differ from declared scratch/retained lifetime')
    if any(not (p.is_relative_to(scratch) or p.is_relative_to(artifact_root)) for p in scopes):
        raise ValueError('Disposable probe declares unrelated numerical write scopes')
    # Prove the supervised lifetime before substantial inherited data reads.
    # spec.sources contains copied implementation/metadata, not large data.
    check_sources(spec,request);launch_witness(job,live,spec,request_path,entrypoint)
    if spec['gpu']:
        from basemap.run_controller import require_active_lease
        lease=require_active_lease('/data/latent-basemap/.gpu_lease')
        if lease['controller_id']!='structured-'+ident:raise RuntimeError('Lease belongs to another task')
    # The exact source-bound entrypoint checks its operation/scientific roster
    # using metadata only. A mismatched/extra data input must be rejected
    # before the resolver hashes any inherited or produced data bytes.
    validate_request(spec,request,artifact_root,destination)
    resolved_inputs={};witness=dict(schema='architecture-stage-input-resolution-v1',
        request=request_binding,execution_registration=spec['registration'],
        execution_admission_id=spec['admission_id'],inputs={},data_inputs={})
    for label,value in request['inputs'].items():
        record=dict(declared=value)
        if value['role']=='produced':
            if set(value)!={'role','producer_dependency'}:raise ValueError('Produced inputs use frozen future-output declarations only')
            dependency=value['producer_dependency']
            if dependency not in spec['dependencies']:raise ValueError('Missing producer dependency: '+label)
            path=Path(dependency['path'])
            if path!=path.resolve():raise ValueError('Noncanonical produced input: '+label)
            # The entire DAG can be admitted before numerical outputs exist.
            # Resolve the hash only through this exact completed producer's
            # terminal receipt; retain it in this consumer's own result.
            artifact=resources.producer_dependency(dependency)
            if Path(artifact['path'])!=path:raise ValueError('Producer output path differs from frozen DAG')
            receipt_path=ROOT/'jobs'/dependency['producer_task_id']/'receipt.json'
            receipt=read(receipt_path)
            record.update(producer_receipt=bind(receipt_path),producer_spec=receipt['spec'])
        elif value['role']=='inherited':
            if set(value)!={'role','artifact'}:raise ValueError('Inherited inputs require exact immutable bindings')
            artifact=value['artifact'];path=Path(artifact['path'])
            if path!=path.resolve():raise ValueError('Noncanonical inherited input: '+label)
            checked(artifact)
            if path.is_relative_to(ROOT/'phase-b'):
                raise ValueError('A new B artifact cannot bypass its completed producer: '+label)
        else:raise ValueError('Undeclared stage input role: '+label)
        resolved_inputs[label]=artifact
        record['artifact']=artifact;witness['inputs'][label]=record
    # Frozen data bindings are committed by the immutable request and joined
    # to the scientific identity by the caller. They stay at their inherited
    # locations; hashing/read cost belongs to this supervised stage.
    for label,artifact in request['data_inputs'].items():
        path=Path(artifact['path'])
        if set(artifact)!={'path','sha256'} or path!=path.resolve() or path.is_relative_to(ROOT/'phase-b'):
            raise ValueError('Inherited scientific data binding is not canonical: '+label)
        checked(artifact);witness['data_inputs'][label]=artifact
    return spec,request,request_binding,artifact_root,scratch,destination,resolved_inputs,witness


def recheck_inputs(witness):
    """Reauthenticate exact inputs before declaring stage completion."""
    checked(witness['request'])
    execution=read(checked(witness['execution_registration']))
    if execution.get('admission_id')!=witness['execution_admission_id']:
        raise RuntimeError('Execution registration identity changed during stage')
    for artifact in witness['data_inputs'].values():checked(artifact)
    for record in witness['inputs'].values():
        checked(record['artifact'])
        if record['declared']['role']=='produced':
            receipt=read(checked(record['producer_receipt']));checked(record['producer_spec'])
            if receipt['spec']!=record['producer_spec'] or resources.producer_dependency(record['declared']['producer_dependency'])!=record['artifact']:
                raise RuntimeError('Completed producer resolution changed during stage')
