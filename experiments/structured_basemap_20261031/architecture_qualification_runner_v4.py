"""UNADMITTED supervised entry point for registered synthetic qualifications.

The A/B barrier and exact durable admission are checked using stdlib metadata
before importing any numerical library. Only a reviewed request may select the
finite suite/backend roster; this runner grants no authority by itself.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

from .durable_common import ROOT,REPO,MODULE,bind,checked,read,write,now
from . import architecture_resources as resources


SUITES={
    'p1':('p1_qualification_v1','run_fixture_suite',True),
    'p4':('p4_qualification_v1','run_fixture_suite',False),
    'm2':('m2_qualification_v1','qualify',False),
    'p2':('p2_qualification_v1','qualify',False),
    'p3':('p3_qualification_v1','qualify',False),
    'm1':('m1_qualification_v1','qualify',False),
    'm3':('m3_qualification_v1','qualify',False),
    'm4':('m4_qualification_v1','qualify',False),
    'rank':('architecture_rank_qualification_v1','run_fixture_suite',False),
    'p1_clock_arithmetic':('p1_clock_qualification_v1','qualify',False),
    'p1_clock_composition':('p1_clock_composition_qualification_v1','qualify',False),
    'p1_clock_native':('p1_clock_native_qualification_v1','qualify',True),
    'p1_point_map':('p1_point_map_qualification_v1','qualify',False),
    'p1_root_regions':('p1_root_regions_qualification_v1','qualify',False),
    'truth':('architecture_truth_qualification_v1','run_fixture_suite',True),
    'tails':('architecture_tail_qualification_v1','run_fixture_suite',True),
    'uncertainty':('p1_uncertainty_qualification_v1','run_fixture_suite',True),
    'p3_tails':('p3_tail_qualification_v1','run_fixture_suite',True),
    'p4_events':('p4_event_qualification_v1','run_fixture_suite',False),
    'p4_source':('p4_source_qualification_v1','run_fixture_suite',False),
    'm4_inverse':('m4_inverse_qualification_v1','run_fixture_suite',False),
}
NO_ARGUMENT_SUITES={'rank','p1_clock_arithmetic','p1_clock_composition','p1_root_regions','m4_inverse'}
OUTPUT_ONLY_SUITES={'truth','tails','uncertainty','p3_tails'}
CPU_ONLY_SUITES=NO_ARGUMENT_SUITES|OUTPUT_ONLY_SUITES
THREAD_KEYS=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS')


def process(pid):
    fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,state=fields[0],ppid=int(fields[1]),pgrp=int(fields[2]),start_ticks=int(fields[19]))


def check_sources(spec,request):
    bindings={b['path']:b for b in spec['sources']}
    if len(bindings)!=len(spec['sources']):raise ValueError('Duplicate source identity')
    for binding in bindings.values():checked(binding)
    # Before imports, bind the entire two project import forests. This is
    # deliberately broader than a guessed static closure containing dynamic
    # imports. Installed libraries are separately reported by environment.
    roots=[Path(p) for p in request['project_import_roots']]
    if roots!=[REPO/'basemap',REPO/'experiments']:raise ValueError('Complete project import forests required')
    for root in roots:
        if root.is_symlink() or root!=root.resolve():raise ValueError('Project import root is not canonical')
        for path in root.rglob('*'):
            if path.is_symlink():raise ValueError('Project import symlink is forbidden: '+str(path))
        for path in root.rglob('*.py'):
            if path.is_symlink() or str(path.resolve()) not in bindings:
                raise ValueError('Unbound project import source: '+str(path))
    for name,loaded in list(sys.modules.items()):
        filename=getattr(loaded,'__file__',None)
        namespace=name.split('.')[0]
        if namespace in ('basemap','experiments'):
            expected_root=REPO/namespace
            if filename:
                raw=Path(filename);path=raw.resolve()
                if raw!=path or not path.is_relative_to(expected_root) or str(path) not in bindings:
                    raise ValueError('Loaded project namespace has an unbound/noncanonical origin: '+name)
            else:
                search=list(getattr(loaded,'__path__',[]))
                expected=REPO.joinpath(*name.split('.'))
                if not search or any(Path(p)!=Path(p).resolve() or Path(p)!=expected or not Path(p).is_relative_to(expected_root) for p in search):
                    raise ValueError('Project namespace package has an unbound search path: '+name)
        if filename:
            path=Path(filename).resolve()
            if any(path.is_relative_to(root) for root in roots) and str(path) not in bindings:
                raise ValueError('Loaded project module absent from source inventory: '+str(path))


def transition_witness(state):
    receipt=read(checked(state['phase_transition']));transition=read(checked(receipt['review']))
    if receipt['status']!='reviewed_transition_committed' or receipt['phase']!='B' or transition['status']!='passed' or transition['unresolved_material_objections']:
        raise RuntimeError('Durable independent phase transition is missing')
    for field,current in [('controls_completion','controls_completion'),('storage_baseline','phase_b_storage_baseline')]:
        if receipt[field]!=state[current]:raise RuntimeError('Transition witness differs: '+field)
    for field in ('controls_review','controller_review'):
        if transition[field]!=state[field]:raise RuntimeError('Transition review differs: '+field)
    # Later independently reviewed resource authorities may descend from the
    # original transition authority; their compatibility is checked by policy.
    policy=read(checked(state['architecture_authority']))
    if receipt['architecture_authority']!=state['architecture_authority'] and not any(v['policy']==receipt['architecture_authority'] for v in policy.get('compatible_ancestor_authorities',[])):
        raise RuntimeError('Current authority does not descend from the transition')
    expected=bind(Path(__file__).with_name('operations_b_v2.py'))
    controller=read(checked(state['controller_review']))
    if transition['controller_source']!=expected or controller['controller_source']!=expected or controller['status']!='passed' or controller['unresolved_material_objections']:
        raise RuntimeError('Transition controller source/review changed')
    for field,filename in [('dispatch_source','architecture_dispatch_v1.py'),('resource_policy_source','architecture_resources.py')]:
        expected=bind(Path(__file__).with_name(filename))
        if transition[field]!=expected or controller[field]!=expected:
            raise RuntimeError('Transition runtime policy source/review changed: '+field)
    baseline=read(checked(state['phase_b_storage_baseline']))
    if baseline['controls_review']!=state['controls_review'] or baseline['controls_completion']!=state['controls_completion']:
        raise RuntimeError('Storage baseline no longer joins controls closure')


def launch_witness(job,live,spec,request_path):
    # Popen and the controller's child-record publication are separate writes.
    # A bounded2s metadata wait closes that race; it grants no new task time.
    deadline=time.monotonic()+2.
    while not live.get('child') and time.monotonic()<deadline:
        time.sleep(.02);live=read(job/'state.json')
    if live.get('status')!='running' or live.get('spec')!=spec or not live.get('child'):
        raise RuntimeError('Supervisor child publication missing or changed')
    for key in ('controller','child'):
        expected=live[key];actual=process(expected['pid'])
        if actual['start_ticks']!=expected['start_ticks'] or actual['pgrp']!=expected['pgrp'] or actual['state'] in ('Z','X'):
            raise RuntimeError('Supervisor process identity is no longer live: '+key)
    actual=process(os.getpid());child=live['child']
    if actual['pgrp']!=child['pgrp'] or actual['start_ticks']<child['start_ticks'] or sorted(os.sched_getaffinity(0))!=sorted(live['cpu_affinity']):
        raise RuntimeError('Invocation does not belong to the admitted group/affinity')
    cursor=actual;seen=set()
    for _ in range(64):
        if cursor['pid']==child['pid']:break
        if cursor['pid'] in seen or cursor['ppid']<=1:raise RuntimeError('Invocation has no admitted child ancestry')
        seen.add(cursor['pid']);cursor=process(cursor['ppid'])
    else:raise RuntimeError('Unbounded child ancestry')
    command=[v.decode() for v in Path('/proc/self/cmdline').read_bytes().split(b'\0') if v]
    if command!=spec['argv'] or sys.argv[1:]!=[str(request_path)] or spec['argv'][1:]!=['-B','-m',MODULE+'.architecture_qualification_runner_v4',str(request_path)]:
        raise RuntimeError('Current argv is not the exact admitted qualification command')


def authorize(request_path):
    if not sys.dont_write_bytecode:raise ValueError('Use python -B; imported bytecode is unregistered storage')
    if sys.flags.optimize:raise ValueError('Assertion-based admission checks require ordinary nonoptimized Python')
    state=read(ROOT/'state.json')
    if not state['phase_a_complete'] or not state['phase_b_numerical_authorized']:
        raise RuntimeError('All controls and their independent completion review must precede numerical B work')
    completion=read(checked(state['controls_completion']));review=read(checked(state['controls_review']))
    if completion['status']!='complete' or not completion['all_four_cells_and_required_analyses_complete'] or review['status']!='passed' or review['unresolved_material_objections']:
        raise RuntimeError('Controls completion barrier is not valid')
    if review['completion']!=state['controls_completion']:raise RuntimeError('Controls completion/review join changed')
    transition_witness(state)
    ident=os.environ.get('STRUCTURED_JOB_ID','')
    if not ident.startswith('B-') or '/' in ident:raise RuntimeError('A supervised phase-B task identity is required')
    job=ROOT/'jobs'/ident;live=read(job/'state.json');spec=read(job/'spec.json')
    if live['status']!='running' or live['phase']!='B' or live['id']!=ident or spec['id']!=ident or live['spec']!=spec:
        raise RuntimeError('Running task/spec identity differs')
    if spec['kind']!='qualification':raise RuntimeError('This entry point is only for a bounded qualification tranche')
    queue=read(ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(ident+'.json'))
    path=checked(queue['spec'])
    if read(path)!=spec:raise RuntimeError('Queued qualification changed after launch')
    resources.admitted_membership(spec,path);resources.review_allowlist(spec);resources.authority(spec)
    request_path=Path(request_path)
    if request_path!=request_path.resolve() or not request_path.is_relative_to(ROOT/'registrations'):
        raise ValueError('Qualification request must be an absolute registered record')
    request_binding=bind(request_path)
    if spec.get('qualification_request')!=request_binding or request_binding not in spec['sources']:
        raise RuntimeError('Qualification request must be bound in the reviewed spec and source snapshot')
    if bind(__file__) not in spec['sources']:raise RuntimeError('Qualification runner source is not bound')
    request=read(request_path)
    if request['status']!='registered' or request['phase']!='B' or request['task_id']!=ident or not request['suites']:
        raise ValueError('Invalid frozen qualification request')
    for key in THREAD_KEYS:
        if os.environ.get(key)!='1':raise ValueError('Numerical thread policy changed: '+key)
    if os.environ.get('NVIDIA_TF32_OVERRIDE')!='0' or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise ValueError('Qualification precision/determinism environment changed')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=('0' if spec['gpu'] else ''):raise ValueError('Qualification device visibility differs from admitted resource class')
    destination=Path(request['output'])
    if destination!=destination.resolve() or str(destination) not in spec['outputs'] or destination.exists():
        raise ValueError('New exact declared result output required')
    scopes=[Path(p).resolve() for p in spec['disk_paths']]
    if not destination.is_relative_to(ROOT/'phase-b') or not any(destination.parent.is_relative_to(p) for p in scopes):
        raise ValueError('Result is outside numerical write ownership')
    seen=set();write_paths=[destination]
    for suite in request['suites']:
        name=suite['name'];backend=suite['backend'];identity=(name,backend)
        if name not in SUITES or identity in seen or backend not in ('cpu','cuda:0'):
            raise ValueError('Unknown, duplicate or unbounded suite/backend request')
        seen.add(identity)
        if name in CPU_ONLY_SUITES and backend!='cpu':raise ValueError('This exact fixture is CPU-only: '+name)
        if backend=='cuda:0' and not spec['gpu']:raise ValueError('GPU suite requires the occupied GPU reservation')
        module,_,needs_output=SUITES[name]
        required_path=str(Path(__file__).with_name(module+'.py'))
        if not any(b['path']==required_path for b in spec['sources']):raise ValueError('Suite implementation absent from source snapshot')
        if needs_output:
            scratch=Path(suite['scratch'])
            if scratch!=scratch.resolve() or scratch.exists() or not scratch.is_relative_to(ROOT/'phase-b') or not any(scratch.is_relative_to(p) for p in scopes):
                raise ValueError('New owned fixture scratch scope required')
            write_paths.append(scratch)
    for index,left in enumerate(write_paths):
        for right in write_paths[index+1:]:
            if left.is_relative_to(right) or right.is_relative_to(left):raise ValueError('Qualification result/scratch scopes overlap')
    check_sources(spec,request);launch_witness(job,live,spec,request_path)
    if spec['gpu']:
        from basemap.run_controller import require_active_lease
        lease=require_active_lease('/data/latent-basemap/.gpu_lease')
        if lease['controller_id']!='structured-'+ident:raise RuntimeError('Inherited lease belongs to another task')
    return spec,request,request_binding,destination


def run(request_path):
    spec,request,request_binding,destination=authorize(request_path)
    started=time.monotonic();cpu=resource.getrusage(resource.RUSAGE_SELF);results=[];environment={};active_suite=None
    def progress(status,**extra):
        write(destination,dict(schema='supervised-architecture-synthetic-qualification-v1',status=status,phase='B',
            task_id=spec['id'],request=request_binding,runner=bind(__file__),suites=results,active_suite=active_suite,
            environment=environment,wall_seconds=time.monotonic()-started,updated_utc=now(),**extra))
    progress('running')
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
        if not torch.set_flush_denormal(False):raise RuntimeError('CPU denormal-mode control is unsupported')
        torch.manual_seed(42);np.random.seed(42)
        if spec['gpu']:torch.cuda.init();torch.cuda.reset_peak_memory_stats()
        from threadpoolctl import threadpool_info,threadpool_limits
        import_changes=[];pool_clamps=[]
        package_versions={}
        for package in ('torch','numpy','scipy','scikit-learn','numba','threadpoolctl'):
            try:package_versions[package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:package_versions[package]=None
        def numerical_environment():
            pools=threadpool_info()
            observed=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
                         device=torch.cuda.get_device_name(0) if spec['gpu'] else 'cpu',
                         deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                         torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
                         cpu_denormal_control_supported=True,
                         cpu_subnormal_probe=float((torch.tensor(2.**-149,dtype=torch.float32,device='cpu')*1.).item()),
                         default_dtype=str(torch.get_default_dtype()),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                         cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
                         numerical_library_thread_pools=pools,package_versions=package_versions,
                         thread_environment={key:os.environ.get(key) for key in THREAD_KEYS},
                         restored_known_import_side_effects=list(import_changes))
            if any(v!='1' for v in observed['thread_environment'].values()):raise RuntimeError('Thread environment changed during qualification')
            if observed['torch_threads']!=1 or observed['interop_threads']!=1 or any(p['num_threads']!=1 for p in pools):raise RuntimeError('Numerical library thread policy changed')
            if not observed['deterministic_algorithms'] or observed['matmul_tf32'] or observed['cudnn_tf32'] or observed['cudnn_benchmark'] or observed['default_dtype']!='torch.float32' or observed['cpu_subnormal_probe']!=2.**-149:
                raise RuntimeError('Numerical precision/determinism policy changed')
            return observed
        environment=numerical_environment();progress('running')
        for suite in request['suites']:
            active_suite=dict(name=suite['name'],backend=suite['backend']);progress('running')
            name=suite['name'];module,function,needs_output=SUITES[name]
            implementation=importlib.import_module(MODULE+'.'+module)
            changes={key:os.environ.get(key) for key in THREAD_KEYS if os.environ.get(key)!='1'}
            # The frozen native graph helper sets these two variables to32 at
            # import. Restore that known side effect before any fixture call;
            # an unknown mutation fails instead of silently expanding policy.
            if any(key not in ('OMP_NUM_THREADS','MKL_NUM_THREADS') or value!='32' for key,value in changes.items()):
                raise RuntimeError('Unknown numerical import environment mutation: '+repr(changes))
            if changes:
                import_changes.append(dict(module=implementation.__name__,observed=changes,restored={key:'1' for key in changes}))
                for key in changes:os.environ[key]='1'
            before=time.monotonic()
            # Keep each clamp for the remainder of this isolated process.
            # A context manager would restore a newly imported pool's former
            # size between suites, violating the one-thread launch contract.
            pool_clamps.append(threadpool_limits(limits=1))
            environment=numerical_environment();check_sources(spec,request);progress('running')
            if name in NO_ARGUMENT_SUITES:result=getattr(implementation,function)()
            elif name in OUTPUT_ONLY_SUITES:result=getattr(implementation,function)(Path(suite['scratch']))
            elif needs_output:result=getattr(implementation,function)(suite['backend'],Path(suite['scratch']))
            else:result=getattr(implementation,function)(suite['backend'])
            environment=numerical_environment()
            if spec['gpu']:torch.cuda.synchronize()
            result=json.loads(json.dumps(result,allow_nan=False))
            if result.get('status','passed')!='passed':raise AssertionError('Qualification suite did not pass: '+name)
            check_sources(spec,request);environment=numerical_environment()
            results.append(dict(name=name,backend=suite['backend'],wall_seconds=time.monotonic()-before,
                                implementation=bind(implementation.__file__),result=result))
            active_suite=None;progress('running')
            print(name+' '+suite['backend']+' passed',flush=True)
        current=resource.getrusage(resource.RUSAGE_SELF)
        check_sources(spec,request);environment=numerical_environment()
        value=dict(schema='supervised-architecture-synthetic-qualification-v1',status='complete',phase='B',
            task_id=spec['id'],request=request_binding,runner=bind(__file__),suites=results,environment=environment,
            wall_seconds=time.monotonic()-started,observed_process_cpu_seconds=current.ru_utime+current.ru_stime-cpu.ru_utime-cpu.ru_stime,
            maxrss_kib=current.ru_maxrss,torch_peak_allocated_bytes=torch.cuda.max_memory_allocated() if spec['gpu'] else 0,
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved() if spec['gpu'] else 0,completed_utc=now(),
            resource_authority='Controller receipt measures complete process/device/disk peaks and charges this attempt exactly once; these local observations are not an extra charge.',
            scope='Only the exact synthetic suites/backends listed here; no corpus/role/canonical-serving/full-cost qualification or scientific architecture conclusion.')
        write(destination,value)
    except BaseException as error:
        # Keep passed subsets and failure evidence; they never become a full
        # successful output or permission for an unchanged automatic retry.
        progress('failed',error_type=type(error).__name__,error=str(error)[:8000],
                 traceback=traceback.format_exc()[-16000:],failed_utc=now())
        raise


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python -B -m '+MODULE+'.architecture_qualification_runner_v4 REQUEST.json')
    run(sys.argv[1])
