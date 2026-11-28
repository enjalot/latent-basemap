"""UNADMITTED indexed-ownership successor to the reviewed Bv2 controller.

Durable bounded CPU/GPU queues. Never selects or retries a scientific job.

All jobs need immutable prospective specs. Interrupted jobs remain charged at
their full reservation until independently reconciled. One worker means one
affinity core and one numerical-library thread, including subprocesses.
"""
from .durable_common import *
from . import architecture_resources as architecture
from . import architecture_dispatch_v1 as dispatch
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from zoneinfo import ZoneInfo
import fcntl
import math
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from experiments.universality_capacity_20261029.scheduler_v3 import (
    process, alive, group_memory, memory_available, disk_used, gpu_snapshot, stop_group)

COORD = LABS/'coordination/gpu-basemap-structured.json'
GUARD = Path('/data/latent-basemap/sandbox/overseer-codex/gpu-electricity-september-2026/control.py')
THREAD_KEYS = ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS']


@contextmanager
def locked(name):
    with (ROOT/name).open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def outstanding():
    result = []
    for path in sorted((ROOT/'queue').glob('*/B-*.json')):
        item = read(path)
        spec = read(checked(item['spec']))
        if architecture.prelaunch_withdrawn(spec):continue
        if not (ROOT/'jobs'/spec['id']/'receipt.json').exists():
            result.append(spec)
    return result


def spending(phase, extra=None):
    if phase=='B':return architecture.spending([extra] if extra else [])
    cpu = gpu = 0.
    done = set()
    for path in (ROOT/'jobs').glob('*/receipt.json'):
        r = read(path)
        if r['phase'] == phase:
            done.add(r['id']); cpu += r['charged_cpu_seconds']; gpu += r['gpu_stage_seconds']
    specs = {s['id']:s for s in outstanding() if s['phase']==phase}
    if extra: specs[extra['id']] = extra
    for s in specs.values():
        if s['id'] not in done:
            cpu += s['cpu_seconds_bound']; gpu += s['gpu_seconds_bound']
    for p in (ROOT/'accounting').glob('*.json'):
        r = read(p)
        if r['phase']==phase:
            cpu += r['cpu_seconds']; gpu += r.get('gpu_stage_seconds',0)
    return dict(cpu_seconds=cpu,gpu_stage_seconds=gpu)


def usage():
    return disk_used(ROOT)+disk_used(DOCS)+disk_used(RUNTIME)


def owned_usage(phase,non_task_only=False):
    # The passed phase transition binds an inventory of existing A ownership.
    # New or modified files (including B logs/code/metadata outside phase-b)
    # count toward B. Frozen A ownership remains conservatively counted.
    state=read(ROOT/'state.json')
    ownership=read(checked(state['phase_b_storage_baseline']))
    if phase=='A':return ownership['phase_a_closed_owned_bytes']
    task_scopes=scope_index(architecture.task_paths()) if non_task_only else frozenset()
    for name,record in ownership['protected_phase_a_files'].items():
        info=Path(name).lstat()
        assert stat.S_ISREG(info.st_mode),'Protected A artifact is not a regular file'
        observed=dict(bytes=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns,
                      device=info.st_dev,inode=info.st_ino,allocated_bytes=info.st_blocks*512)
        assert observed==record['signature'],'Protected A evidence changed during B: '+name
    total=0;seen=set();old=ownership['phase_a_files']
    for root in (ROOT,DOCS,RUNTIME):
        for path in root.rglob('*'):
            if not path.is_file():continue
            if non_task_only and inside_scopes(path,task_scopes):continue
            try:info=path.lstat()
            except FileNotFoundError:continue  # concurrent owned scratch retirement
            assert not stat.S_ISLNK(info.st_mode),'Symlink in campaign ownership'
            key=(info.st_dev,info.st_ino)
            signature=dict(bytes=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns,
                           device=info.st_dev,inode=info.st_ino,allocated_bytes=info.st_blocks*512)
            # An unchanged A alias must not hide a later B hard link.
            # Cross-phase links count conservatively toward both owners.
            if old.get(str(path))!=signature and key not in seen:
                total+=info.st_blocks*512;seen.add(key)
    return total


def retained_commitment(phase, candidate=None):
    if phase=='B':return architecture.retained_commitment([candidate] if candidate else [])
    # Numerical retention is conservatively committed before execution. A
    # reviewed retirement may later release it; ordinary process exit may not.
    specs={}
    for p in (ROOT/'queue').glob('*/*.json'):
        v=read(checked(read(p)['spec']))
        if v['phase']==phase:specs[v['id']]=v
    if candidate:specs[candidate['id']]=candidate
    return sum(v['retained_gib_bound'] for v in specs.values())


def scope_bytes(paths):
    total=0;seen=set()
    for root in map(Path,paths):
        files=[root] if root.is_file() else [p for p in root.rglob('*') if p.is_file()] if root.exists() else []
        for p in files:
            try:info=p.lstat()
            except FileNotFoundError:continue  # concurrent owned retirement
            assert not stat.S_ISLNK(info.st_mode),f'Symlink in owned write scope: {p}'
            key=(info.st_dev,info.st_ino)
            if key not in seen:total+=info.st_blocks*512;seen.add(key)
    return total


def scope_index(paths):
    # Lexical Path.is_relative_to semantics: exact path components, never
    # string-prefix matching, realpath broadening, or shared-directory credit.
    # Construct afresh from the current committed roster for each use.
    return frozenset(Path(path).parts for path in paths)


def inside_scopes(path,index):
    path=Path(path);parts=path.parts
    # A relative empty scope contains relative paths, never absolute paths.
    first=1 if path.anchor else 0
    return any(parts[:length] in index for length in range(first,len(parts)+1))


def canonical_scopes(paths):
    values=sorted(set(map(Path,paths)),key=lambda p:(len(p.parts),str(p)))
    result=[];index=set()
    for path in values:
        assert path.is_absolute() and path==path.resolve() and path.is_relative_to(ROOT),f'Noncanonical write scope: {path}'
        if not inside_scopes(path,index):
            result.append(path);index.add(path.parts)
    return result


def assert_disjoint_scopes(paths,active):
    proposed=canonical_scopes(paths)
    for record in active:
        for previous in canonical_scopes(record['disk_paths']):
            assert not any(p.is_relative_to(previous) or previous.is_relative_to(p) for p in proposed),f'Overlapping active write scope: {previous}'


def cpu_charge(elapsed,workers,supervisor_cpu,monitor_subprocess_cpu):
    return elapsed*workers+supervisor_cpu+monitor_subprocess_cpu+1



def stage_time_limit(s,started,gpu_started,deadline,monitor_child_cpu):
    elapsed=time.monotonic()-started
    if elapsed>s['seconds']+16 or time.time()>=datetime.fromisoformat(deadline).timestamp():
        return 'runtime/wall stop'
    own=resource.getrusage(resource.RUSAGE_SELF)
    if cpu_charge(elapsed,s['workers'],own.ru_utime+own.ru_stime,monitor_child_cpu)>s['cpu_seconds_bound']-20*s['workers']-5:
        return 'task CPU charge bound'
    if s['gpu'] and time.monotonic()-gpu_started>s['gpu_seconds_bound']-20:
        return 'task GPU charge bound'
    return None


def remaining_disk(state):
    grown=max(0,scope_bytes(state['disk_paths'])-state['initial_scope_bytes'])
    return max(0,state['spec']['new_disk_gib']*GIB-grown)


def group_members(pgid):
    result=[]
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            p=process(int(path.name))
            if p and p['state']!='Z' and p['pgrp']==pgid:result.append(p)
    return result


def owned_group_alive(state):
    child=state.get('child',{})
    if alive(child):return True
    # The group leader may die first. A previously observed member supplies
    # a PID/start-time witness before signalling the surviving group.
    return any(alive(p) for p in state.get('observed_group_members',[]))


def validate_runtime_sources(sources):
    for module in (sys.modules[__name__],architecture,dispatch):
        assert bind(module.__file__) in sources,'Every runtime policy source must be frozen'


def validate_controller_sources(review):
    assert review['controller_source']==bind(__file__)
    assert review['resource_policy_source']==bind(architecture.__file__)
    assert review['dispatch_source']==bind(dispatch.__file__)


def validate(s, *, check_dependencies=True, allow_unadmitted_clock=False, extra_specs=()):
    assert re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}',s['id'])
    assert s['phase']=='B' and s['kind'] in ['qualification','production','closeout'],'Architecture controller cannot launch controls'
    assert s['workers'] in [1,2,3,4] and s['library_threads']==1
    assert isinstance(s['gpu'],bool) and isinstance(s['argv'],list) and all(isinstance(a,str) for a in s['argv'])
    assert s['argv'][0] in [PYTHON,'/data/latent-basemap/cuml-env/bin/python']
    for k in ['seconds','memory_gib','device_gib','new_disk_gib','cpu_seconds_bound','gpu_seconds_bound']:
        assert math.isfinite(s[k]) and s[k]>=0
    assert s['seconds']>0 and 0<s['memory_gib']<=32 and s['device_gib']<=27
    assert s['cpu_seconds_bound'] >= (s['seconds']+20)*s['workers']+30
    assert s['gpu_seconds_bound'] >= ((s['seconds']+20) if s['gpu'] else 0)
    assert s['outputs'] and s['sources']
    assert s['disk_paths'];scopes=canonical_scopes(s['disk_paths'])
    assert all(p.is_relative_to(ROOT/'phase-b') for p in scopes),'Numerical write scope must be exclusively phase B'
    assert all(Path(p).is_absolute() and Path(p)==Path(p).resolve() and Path(p).is_relative_to(ROOT/'phase-b') for p in s['outputs']),'Noncanonical or non-B output path'
    assert all(any(Path(p).is_relative_to(scope) for scope in scopes) for p in s['outputs']),'Output outside owned write scopes'
    assert .25<=s.get('sample_seconds',2)<=2
    for b in [s['registration'],*s['sources']]: checked(b)
    validate_runtime_sources(s['sources'])
    for dep in s.get('dependencies',[]):
        if not check_dependencies and 'producer_task_id' in dep:
            assert 'sha256' not in dep,'Future output dependency has no known byte identity'
            continue  # Complete admission writer verifies the producer/output DAG.
        if 'producer_task_id' in dep:
            architecture.producer_dependency(dep,extra_specs)
            continue
        p = checked(dep) if 'sha256' in dep else Path(dep['path'])
        assert p.exists(), f'Missing dependency {p}'
        if 'status' in dep: assert read(p)['status']==dep['status'],f'Invalid dependency {p}'
    state=read(ROOT/'state.json')
    if s['phase']=='A':
        assert not state['phase_a_complete'] and not state['phase_b_numerical_authorized'],'Controls phase closed'
    if s['phase']=='B':
        assert state['phase_a_complete'] and state['phase_b_numerical_authorized']
        completion=read(checked(state['controls_completion']));review=read(checked(state['controls_review']))
        assert completion['status']=='complete' and review['status']=='passed'
        assert not review['unresolved_material_objections'] and review['completion']==state['controls_completion']
        for output in s['outputs']:
            assert Path(output).is_relative_to(ROOT/'phase-b'),'B numerical output must be phase-owned'
        architecture.validate(s,allow_unadmitted_clock=allow_unadmitted_clock,extra_specs=extra_specs)
        architecture.review_allowlist(s)
    if s['kind']=='production':
        review=read(checked(s['admission_review']))
        assert review['status']=='passed' and not review['unresolved_material_objections']
        assert review['registration']==s['registration']
        checked(s['measured_forecast'])
    if s['kind']=='qualification':
        tranche=read(checked(s['registration']))['qualification_tranche']
        assert tranche['id']==s['tranche_id'] and tranche['phase']==s['phase']
        if tranche['ordinal']==1:
            assert tranche['gpu_seconds_cap']<=360 and tranche['cpu_seconds_cap']<=3600
            assert tranche['wall_seconds_cap']<=1800 and tranche['workers_cap']<=2
            assert tranche['host_gib_cap']<=8 and tranche['scratch_gib_cap']<=1
            assert tranche['retained_receipts_mib_cap']<=64
            assert tranche.get('retained_artifacts_gib_cap',tranche['retained_receipts_mib_cap']/1024)<=64/1024
        else:
            assert tranche['ordinal']==2 and tranche['prospective_cost_only_continuation']
        assert tranche['card_id']==s['card_id']
        scratch=canonical_scopes(tranche['owned_scratch_directories'])
        retained=canonical_scopes(tranche['owned_retained_paths'])
        retained_index=scope_index(retained)
        assert all(p.is_relative_to(ROOT/'phase-b') for p in scratch)
        assert not any(a.is_relative_to(b) or b.is_relative_to(a) for a in scratch for b in retained),'Probe scratch/retained scopes overlap'
        assert all(any(Path(p).is_relative_to(root) for root in scratch+retained) for p in s['disk_paths']),'Unowned probe output scope'
        assert inside_scopes(ROOT/'jobs'/s['id'],retained_index),'Probe job logs/receipts omitted from retained accounting'
        for source in s['sources']:
            snapshot=ROOT/'code'/source['sha256']
            assert inside_scopes(snapshot,retained_index),'Probe source snapshot omitted from retained accounting'
        assert s['seconds']+20<=tranche['wall_seconds_cap']
        cohort={v['id']:v for v in architecture.committed_specs([*extra_specs,s]).values() if v.get('tranche_id')==s['tranche_id']}
        cohort[s['id']]=s
        assert sum(v['retained_gib_bound'] for v in cohort.values())<=tranche.get('retained_artifacts_gib_cap',tranche['retained_receipts_mib_cap']/1024),'Complete tranche retained commitment'
        spent_cpu=spent_gpu=0.
        for p in (ROOT/'jobs').glob('*/receipt.json'):
            r=read(p);v=read(p.parent/'spec.json')
            if v.get('tranche_id')==s['tranche_id']:
                spent_cpu+=r['charged_cpu_seconds'];spent_gpu+=r['gpu_stage_seconds'];cohort.pop(r['id'],None)
        for p in (ROOT/'accounting').glob('*.json'):
            r=read(p)
            if r.get('tranche_id')==s['tranche_id']:
                spent_cpu+=r['cpu_seconds'];spent_gpu+=r.get('gpu_stage_seconds',0)
        assert spent_cpu+sum(v['cpu_seconds_bound'] for v in cohort.values())<=tranche['cpu_seconds_cap']
        assert spent_gpu+sum(v['gpu_seconds_bound'] for v in cohort.values())<=tranche['gpu_seconds_cap']
    cap=read(checked(architecture.authority(s)['ledger']))['budgets']['B']
    assert cap['retained_gib']==4 and cap['physical_gib']==6 and cap['gpu_stage_hours']==48 and cap['cpu_core_hours']==240
    assert cap['protected_closeout_cpu_core_hours']==8,'One immutable protected closeout allocation'
    assert owned_usage('B',non_task_only=True)<=architecture.NON_TASK_RETAINED_GIB*GIB,'Non-task preparation/metadata retained reserve'
    proposed=[*extra_specs,s]
    b_retained=architecture.retained_commitment(proposed)
    assert b_retained<=cap['retained_gib'],'Per-phase retained commitments'
    assert retained_commitment('A')+b_retained<=10,'Combined retained commitments'
    spent=architecture.spending(proposed)
    reserve=cap.get('protected_closeout_cpu_core_hours',0) if s['kind']!='closeout' else 0
    assert spent['cpu_seconds'] <= (cap['cpu_core_hours']-reserve)*3600,'CPU budget incl outstanding commitments'
    assert spent['gpu_stage_seconds'] <= cap['gpu_stage_hours']*3600,'GPU budget incl outstanding commitments'


def coordinate(s=None):
    old=read(COORD) if COORD.exists() else {}
    previous=old.get('current',[])
    same=bool(s and previous and previous[0].get('job_id')==s['id'])
    started=previous[0]['started'] if same else now()
    eta=previous[0]['eta'] if same else (datetime.fromisoformat(started)+timedelta(seconds=s['seconds']+20)).isoformat() if s else None
    write(COORD,dict(agent='basemap-structured',updated=now(),current=[] if s is None else [
        dict(job_id=s['id'],pid=os.getpid(),gpu_profile='saturating',vram_gb=s['device_gib'],
             preemptible=bool(s.get('is_fit')),started=started,eta=eta,
             description='Controls-first Structured Basemap: '+s['id'])],
        pending=old.get('pending',[]),requests=old.get('requests',[]),responses=old.get('responses',[]),
        notes='Separate A16/B48 GPU-stage-hour budgets. Dual legacy locks and OFD lease; four single-thread workers.'))


def acquire_gpu(stack,s):
    subprocess.run(['/usr/bin/python3',str(GUARD),'condition','--unit','basemap-structured-20261031.service'],check=True,capture_output=True)
    fds=[]
    for p in ['/data/latent-basemap/sandbox/.gpu.lock','/data/latent-basemap/.gpu_lease']:
        handle=stack.enter_context(open(p,'a')); fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB); fds.append(handle.fileno())
    for path in COORD.parent.glob('gpu-*.json'):
        if path==COORD:continue
        r=read(path)
        assert not r.get('current'),f'Other GPU current reservation: {path}'
        for p in r.get('pending',[]):
            earliest=p.get('earliest_start')
            assert earliest and datetime.fromisoformat(earliest.replace('Z','+00:00')).timestamp()>time.time()+s['seconds']+20, f'Other GPU pending reservation: {path}'
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10)
    assert not apps.strip(),'Existing GPU process'
    from basemap.run_controller import GpuLease
    lease=stack.enter_context(GpuLease(controller_id='structured-'+s['id']))
    coordinate(s);stack.callback(coordinate)
    return lease,tuple(fds)


def reconcile_orphans():
    # An independent supervisor path. A killed job monitor never allows an
    # inherited lease/worker to continue unobserved until its ordinary timeout.
    with locked('.admission.lock'):
        for p in (ROOT/'jobs').glob('*/state.json'):
            r=read(p)
            if r['status']!='running' or alive(r['controller']):continue
            if owned_group_alive(r):
                try:os.killpg(r['child']['pid'],signal.SIGTERM)
                except ProcessLookupError:pass
                time.sleep(1)
                try:os.killpg(r['child']['pid'],signal.SIGKILL)
                except ProcessLookupError:pass
            s=r['spec'];receipt=p.parent/'receipt.json'
            if not receipt.exists():
                write(receipt,dict(id=s['id'],phase=s['phase'],status='interrupted_requires_review',
                    reason='Independent controller stopped orphan process group; full reservation charged pending reconciliation.',
                    spec=bind(p.parent/'spec.json'),started_utc=r['started_utc'],ended_utc=now(),
                    charged_cpu_seconds=s['cpu_seconds_bound'],gpu_stage_seconds=s['gpu_seconds_bound'],outputs=[]))
            r.update(status=read(receipt)['status'],updated_utc=now());write(p,r)
            if s['gpu']:
                current=read(COORD).get('current',[])
                if current and current[0]['job_id']==s['id']:coordinate()


def run(path):
    s=read(path);folder=ROOT/'jobs'/s['id'];mkdir_durable(folder)
    child=None;started=None;reason=None;rc=None;lease=None;peak_ram=peak_device=peak_disk=0;gpu_started=None
    initial_children=resource.getrusage(resource.RUSAGE_CHILDREN);monitor_child_cpu=0.
    with ExitStack() as stack:
        with locked('.admission.lock'):
            queued=read(ROOT/'queue'/('gpu' if s['gpu'] else 'cpu')/(s['id']+'.json'))
            assert bind(path)==queued['spec'],'Executed spec differs from queued binding'
            validate(s)
            architecture.admitted_membership(s,path)
            assert not (folder/'state.json').exists(),'No automatic restart of an attempted job'
            active=[]
            for p in (ROOT/'jobs').glob('*/state.json'):
                r=read(p)
                if r['status']=='running':
                    assert alive(r['controller']) or alive(r.get('child',{})),f'Orphan attempt needs review: {p}'
                    active.append(r)
            disk_paths=[str(p) for p in canonical_scopes(s['disk_paths']+[str(folder)])]
            assert_disjoint_scopes(disk_paths,active)
            assert sum(r['spec']['workers'] for r in active)+s['workers']<=4,'Worker reservations'
            assert sum(r['spec']['memory_gib'] for r in active)+s['memory_gib']<=32,'Host reservations'
            local_card=architecture.authority(s)['cards'][s['card_id']]
            local_host=sum(r['spec']['memory_gib'] for r in active if r['spec']['card_id']==s['card_id'])+s['memory_gib']
            assert local_host<=local_card['host_gib_cap'],'Aggregate card host reservations'
            if 'new_host_gib_cap' in local_card:
                assert local_host<=local_card['new_host_gib_cap'],'Conservative full-process aggregate card new-host cap'
            assert memory_available()>(s['memory_gib']+4)*GIB,'Available RAM'
            cap=read(checked(architecture.authority(s)['ledger']))['budgets']['B']['physical_gib']
            assert cap==6
            phase_cap=cap
            if s['phase']=='B':
                assert owned_usage('A')<=6*GIB,'Retained controls ownership cap at B'
                cap=12
            remaining=sum(remaining_disk(r) for r in active)
            disk_bound=usage()+remaining+s['new_disk_gib']*GIB
            assert disk_bound<=cap*GIB,'Physical storage with outstanding reservations'
            assert owned_usage(s['phase'])+sum(remaining_disk(r) for r in active if r['phase']==s['phase'])+s['new_disk_gib']*GIB<=phase_cap*GIB,'Per-phase physical ownership'
            card=architecture.authority(s)['cards'][s['card_id']]
            card_scopes=architecture.card_paths(s['card_id'],[s])
            card_remaining=sum(remaining_disk(r) for r in active if r['spec']['card_id']==s['card_id'])
            assert scope_bytes(card_scopes)+card_remaining+s['new_disk_gib']*GIB<=card['physical_gib_cap']*GIB,'Complete card physical ownership'
            if s['kind']=='qualification':
                tranche=read(checked(s['registration']))['qualification_tranche']
                assert sum(r['spec']['workers'] for r in active)+s['workers']<=tranche['workers_cap'],'Probe worker reservations'
                assert sum(r['spec']['memory_gib'] for r in active)+s['memory_gib']<=tranche['host_gib_cap'],'Probe host reservations'
                probe_paths=tranche['owned_scratch_directories']+tranche['owned_retained_paths']
                probe_remaining=sum(remaining_disk(r) for r in active if r['spec'].get('tranche_id')==s['tranche_id'])
                probe_bound=scope_bytes(probe_paths)+probe_remaining+s['new_disk_gib']*GIB
                assert probe_bound<=tranche['scratch_gib_cap']*GIB+tranche.get('retained_artifacts_gib_cap',tranche['retained_receipts_mib_cap']/1024)*GIB,'Probe-owned physical reservation'
                all_probe_specs={v['id']:v for v in architecture.committed_specs([s]).values() if v.get('tranche_id')==s['tranche_id']}
                all_probe_specs[s['id']]=s
                assert sum(v['retained_gib_bound'] for v in all_probe_specs.values())<=tranche.get('retained_artifacts_gib_cap',tranche['retained_receipts_mib_cap']/1024)
                earlier=[read(p) for p in (ROOT/'jobs').glob('*/state.json') if read(p)['spec'].get('tranche_id')==s['tranche_id']]
                beginning=time.time()
                if earlier:
                    beginning=min(datetime.fromisoformat(v['started_utc']).timestamp() for v in earlier)
                    assert time.time()+s['seconds']+20<=beginning+tranche['wall_seconds_cap'],'Probe elapsed wall cap'
            for volume in ['/data','/data2']:
                # All numerical destinations in this execution are under ROOT
                # on /data2. Existing files have already reduced free bytes.
                incremental=remaining+s['new_disk_gib']*GIB if volume=='/data2' else 0
                assert shutil.disk_usage(volume).free>60*GIB+incremental,'Free-space floor'
            with locked('.state.lock'):
                state=read(ROOT/'state.json')
                clock=ROOT/'card-clocks'/(s['card_id']+'.json')
                assert clock.exists(),'Admission must persist the immutable card clock before queuing'
            deadline=state['phase_a_wall_stop_utc'] if s['phase']=='A' else s['deadline_utc']
            if s['kind']=='qualification':
                deadline=min(datetime.fromisoformat(deadline),datetime.fromtimestamp(beginning+tranche['wall_seconds_cap'],timezone.utc)).isoformat()
            assert time.time()+s['seconds']+20 < datetime.fromisoformat(deadline).timestamp(),'Wall stop'
            used={c for a in active for c in a['cpu_affinity']}
            cpus=sorted(set(os.sched_getaffinity(0))-used)[:s['workers']]
            assert len(cpus)==s['workers']
            immutable(folder/'spec.json',s)
            # Retain only bound source bytes, before launch. No recursive data hashing.
            for b in s['sources']:
                p=checked(b);dest=ROOT/'code'/b['sha256'];mkdir_durable(dest.parent)
                if not dest.exists():
                    temp=dest.with_name(dest.name+f'.{os.getpid()}.tmp');shutil.copyfile(p,temp)
                    assert sha(temp)==b['sha256']
                    with temp.open('rb') as stream:os.fsync(stream.fileno())
                    os.replace(temp,dest);sync_directory(dest.parent)
                assert sha(dest)==b['sha256'],'Corrupt source snapshot'
            record=dict(id=s['id'],phase=s['phase'],status='running',spec=s,controller=process(os.getpid()),cpu_affinity=cpus,started_utc=now(),updated_utc=now(),
                        disk_paths=disk_paths,initial_scope_bytes=scope_bytes(disk_paths))
            write(folder/'state.json',record)
            if s['gpu']:
                assert not any(a['spec']['gpu'] for a in active),'One GPU task'
                gpu_started=time.monotonic()
                lease,legacy=acquire_gpu(stack,s)
            else:legacy=()
        env=dict(os.environ,**{k:'1' for k in THREAD_KEYS},PYTHONUNBUFFERED='1',NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        env['CUDA_VISIBLE_DEVICES']='0' if s['gpu'] else ''
        env['STRUCTURED_JOB_ID']=s['id']
        fds=()
        if lease:
            env.update(BASEMAP_GPU_LEASE_FD=str(lease.fileno()),BASEMAP_GPU_LEASE_TOKEN=lease.token)
            fds=lease.pass_fds()+legacy
        argv=['taskset','--cpu-list',','.join(map(str,cpus)),'nice','-n','10','timeout','--signal=TERM','--kill-after=15s',str(s['seconds'])+'s',*s['argv']]
        before=resource.getrusage(resource.RUSAGE_SELF);started=time.monotonic()
        before_children=resource.getrusage(resource.RUSAGE_CHILDREN)
        monitor_child_cpu=before_children.ru_utime+before_children.ru_stime-initial_children.ru_utime-initial_children.ru_stime
        try:
            with (folder/'stdout.log').open('ab',buffering=0) as log:
                child=subprocess.Popen(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=fds)
            record['child']=process(child.pid);write(folder/'state.json',record)
            with (folder/'resources.jsonl').open('a',buffering=1) as samples:
                while child.poll() is None:
                    reason=stage_time_limit(s,started,gpu_started,deadline,monitor_child_cpu)
                    if reason:break
                    elapsed=time.monotonic()-started;members=group_members(child.pid);ram=sum(p['rss_bytes'] for p in members);peak_ram=max(peak_ram,ram)
                    physical=usage();peak_disk=max(peak_disk,physical)
                    sample=dict(utc=now(),elapsed_seconds=elapsed,rss_bytes=ram,physical_owned_bytes=physical,
                                phase_owned_bytes=owned_usage(s['phase']),job_scope_bytes=scope_bytes(disk_paths),
                                free_volume_bytes={v:shutil.disk_usage(v).free for v in ['/data','/data2']})
                    if lease:
                        measured_before=resource.getrusage(resource.RUSAGE_CHILDREN)
                        lease.verify_current();sample['gpu']=gpu_snapshot();peak_device=max(peak_device,sample['gpu']['memory_bytes']);coordinate(s)
                        measured_after=resource.getrusage(resource.RUSAGE_CHILDREN)
                        monitor_child_cpu+=measured_after.ru_utime+measured_after.ru_stime-measured_before.ru_utime-measured_before.ru_stime
                    samples.write(json.dumps(sample)+'\n')
                    reason=stage_time_limit(s,started,gpu_started,deadline,monitor_child_cpu)
                    if reason:break
                    if ram>s['memory_gib']*GIB:reason='host memory cap'
                    elif peak_device>s['device_gib']*GIB:reason='device memory cap'
                    elif usage()>cap*GIB:reason='physical storage cap'
                    elif owned_usage(s['phase'])>phase_cap*GIB:reason='per-phase physical storage cap'
                    elif owned_usage('B',non_task_only=True)>architecture.NON_TASK_RETAINED_GIB*GIB:reason='non-task retained metadata reserve'
                    elif scope_bytes(card_scopes)>card['physical_gib_cap']*GIB:reason='card physical storage cap'
                    elif min(shutil.disk_usage(v).free for v in ['/data','/data2'])<60*GIB:reason='free-space floor'
                    elif memory_available()<4*GIB:reason='host available floor'
                    if s['kind']=='qualification':
                        scratch=scope_bytes(tranche['owned_scratch_directories'])
                        probe_retained=scope_bytes(tranche['owned_retained_paths'])
                        if scratch>tranche['scratch_gib_cap']*GIB:reason='probe owned scratch cap'
                        if probe_retained>tranche.get('retained_artifacts_gib_cap',tranche['retained_receipts_mib_cap']/1024)*GIB:reason='probe owned retained cap'
                    reason=reason or stage_time_limit(s,started,gpu_started,deadline,monitor_child_cpu)
                    elapsed=time.monotonic()-started
                    if reason:break
                    record.update(updated_utc=now(),elapsed_seconds=elapsed,observed_group_members=members);write(folder/'state.json',record);time.sleep(s.get('sample_seconds',2))
            if reason:stop_group(child)
            rc=child.wait()
            if rc!=0:reason=reason or f'exit {rc}'
            for output in s['outputs']:
                if not Path(output).exists():reason=reason or f'missing {output}'
            for b in s['sources']:checked(b)
        except BaseException:
            reason=traceback.format_exc()
        finally:
            stop_group(child)
            try:outputs=[bind(p) for p in s['outputs'] if Path(p).exists()]
            except BaseException:
                outputs=[];reason=reason or 'Output identity failure: '+traceback.format_exc()
            # Release actual GPU ownership before stopping its charge clock.
            stack.close()
            elapsed=time.monotonic()-started;after=resource.getrusage(resource.RUSAGE_SELF)
            monitor_cpu=after.ru_utime+after.ru_stime
            children=resource.getrusage(resource.RUSAGE_CHILDREN)
            child_user=children.ru_utime-initial_children.ru_utime;child_system=children.ru_stime-initial_children.ru_stime
            receipt=dict(id=s['id'],phase=s['phase'],status='failed' if reason else 'complete',reason=reason,returncode=rc,
                card_id=s['card_id'],family_id=s['family_id'],bucket_id=s['bucket_id'],
                spec=bind(folder/'spec.json'),started_utc=record['started_utc'],ended_utc=now(),wall_seconds=elapsed,
                charged_cpu_seconds=cpu_charge(elapsed,s['workers'],monitor_cpu,monitor_child_cpu),gpu_stage_seconds=time.monotonic()-gpu_started if s['gpu'] else 0,
                measured_all_reaped_children_user_seconds=child_user,measured_all_reaped_children_system_seconds=child_system,measured_supervisor_cpu_seconds=monitor_cpu,
                measured_monitor_subprocess_cpu_seconds=monitor_child_cpu,child_maxrss_kib=children.ru_maxrss,
                cpu_charge_policy='Allocated single-thread worker cores for full stage wall time, plus measured supervisor and monitor-subprocess CPU and one second margin. All-reaped-child totals include monitor subprocesses and are diagnostic, not an additional charge. Failed/idle allocated intervals charged identically.',
                peak_sampled_rss_bytes=peak_ram,peak_sampled_device_bytes=peak_device,peak_sampled_physical_bytes=peak_disk,
                peak_measurement_scope='GroupRSS/device/physical samples at registered interval. child_maxrss is OS maximum of individual reaped child, not a simultaneous group peak. Producer working-set witnesses and complete memory bounds are additionally required for admission.',
                outputs=outputs)
            write(folder/'receipt.json',receipt);record.update(status=receipt['status'],reason=reason,updated_utc=now());write(folder/'state.json',record)
    return 1 if reason else 0


def brief(force=False):
    with locked('.state.lock'):
        state=read(ROOT/'state.json');last=datetime.fromisoformat(state['last_brief_utc'])
        if not force and (datetime.now(timezone.utc)-last).total_seconds()<5.5*3600:return
        stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z')
        receipts=[read(p) for p in sorted((ROOT/'jobs').glob('*/receipt.json'))]
        lines=['# Research brief — '+stamp,'',f"Phase: {state['phase']}. Controls complete: {state['phase_a_complete']}.",'',
               'This automated brief reports execution changes. Scientific conclusions require the linked question records and reviewed analyses.','']
        for phase in ['A','B']:
            rs=[r for r in receipts if r['phase']==phase]
            lines.append(f"- {phase}: {sum(r['gpu_stage_seconds'] for r in rs)/3600:.4f} GPU-stage h; {sum(r['charged_cpu_seconds'] for r in rs)/3600:.4f} allocated CPU-core h from terminal jobs. Outstanding reservations are in the execution snapshot.")
        lines += ['', 'Attempts since the preceding brief:']
        new=[r for r in receipts if datetime.fromisoformat(r['ended_utc'])>last]
        lines += [f"- {r['id']}: {r['status']}; {r.get('reason') or 'receipt available'}." for r in new] or ['- No new terminal attempt.']
        default_next=('Execute admitted architecture questions; preserve all eight families and mandatory dimension/density investigations.' if state['phase_b_numerical_authorized'] else 'Finish controls qualification, measured admission, four complete fits and matched analyses; obtain independent completion review.')
        lines += ['', 'Next: '+state.get('next_work',default_next), '', 'Changed conclusions and reviewer objections: see the dated [learning journal](../journal.md) and per-question records. A completed task receipt alone is not a scientific conclusion.', '', '[Questions](../questions.md) · [Resource rules](../resources.md) · [Research report](../report.md)']
        target=DOCS/'briefs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.md');target.write_text('\n'.join(lines)+'\n')
        state.update(last_brief_utc=now(),updated_utc=now());write(ROOT/'state.json',state)


def settle_setup_failure(s,error):
    """Settle only this exact supervisor; never overwrite a foreign attempt."""
    r=resource.getrusage(resource.RUSAGE_SELF)
    folder=ROOT/'jobs'/s['id']
    owner=read(folder/'state.json').get('controller',{}) if (folder/'state.json').exists() else {}
    current=process(os.getpid())
    owns_state=owner.get('pid')==current['pid'] and owner.get('start_ticks')==current['start_ticks']
    if not (folder/'receipt.json').exists() and owns_state:
        write(folder/'receipt.json',dict(id=s['id'],phase=s['phase'],status='failed_setup_requires_review',
            reason=error,spec=bind(folder/'spec.json'),started_utc=read(folder/'state.json')['started_utc'],ended_utc=now(),
            charged_cpu_seconds=s['cpu_seconds_bound'],gpu_stage_seconds=s['gpu_seconds_bound'],outputs=[],
            charge_basis='Conservative full reservation for incomplete setup settlement; no additional admission charge.'))
        state=read(folder/'state.json');state.update(status='failed_setup_requires_review',updated_utc=now());write(folder/'state.json',state)
    elif not owns_state:
        write(ROOT/'accounting'/f'admission-{s["id"]}-{os.getpid()}.json',dict(phase=s['phase'],cpu_seconds=r.ru_utime+r.ru_stime+1,
            gpu_stage_seconds=0,card_id=s['card_id'],family_id=s['family_id'],bucket_id=s['bucket_id'],tranche_id=s.get('tranche_id'),reason=error,basis='Failed preflight without this supervisor owning a running state; no numerical attempt by this supervisor. Foreign or prior state/receipt remains unchanged.',updated_utc=now()))


def launch_selected(spec,children,pending_specs,launch_failures):
    """Keep other children supervised when one ordinary launch/setup fails.

    No numerical receipt is invented. The measured controller CPU ledger
    includes this work. A durable launch hold blocks any automatic retry.
    Record a returned child before closing its log so even a close failure
    cannot orphan an already started supervisor.
    """
    try:
        folder=ROOT/'jobs'/spec['id'];mkdir_durable(folder)
        queued=read(ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(spec['id']+'.json'))
        item=checked(queued['spec'])
        assert read(item)==spec,'Queue identity changed between planning and launch'
        with (folder/'scheduler.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([PYTHON,'-B','-m',MODULE+'.operations_b_v2','run',str(item)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children[spec['id']]=child
            pending_specs[spec['id']]=spec
        return True
    except Exception:
        launch_failures[spec['id']]=dict(status='failed_launch_requires_review',updated_utc=now(),
            reason=traceback.format_exc(),spec_content_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True,allow_nan=False).encode()).hexdigest(),
            supervisor_returned=spec['id'] in children,
            retry_policy='No automatic retry. Independent disposition and a new reviewed task identity are required.',
            accounting='Measured controller CPU ledger; no numerical receipt or extra reservation debit.')
        return False


def persist_launch_holds(launch_failures):
    """If storage cannot persist a hold, supervise children but admit no work."""
    for ident,record in list(launch_failures.items()):
        try:write(ROOT/'launch-holds'/(ident+'.json'),record)
        except OSError as exc:
            print('Cannot persist launch hold; new launches suspended: '+ident+': '+str(exc),file=sys.stderr,flush=True)
        else:del launch_failures[ident]


def launch_is_held(ident,launch_failures):
    return bool(launch_failures) or (ROOT/'launch-holds'/(ident+'.json')).exists()


def controller():
    state=read(ROOT/'state.json')
    assert state['phase_a_complete'] and state['phase_b_numerical_authorized'],'Architecture controller cannot start before reviewed A closure'
    admission=read(checked(read(ROOT/'state.json')['controller_review']))
    assert admission['status']=='passed' and not admission['unresolved_material_objections']
    validate_controller_sources(admission)
    with (ROOT/'.controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        children={};pending_specs={};launch_failures={};initial=resource.getrusage(resource.RUSAGE_SELF);last_cpu=initial.ru_utime+initial.ru_stime
        while read(ROOT/'state.json')['goal_status']=='active':
            reconcile_orphans()
            for ident,p in list(children.items()):
                if p.poll() is not None:
                    del children[ident];pending_specs.pop(ident,None)
            persist_launch_holds(launch_failures)
            ready=[]
            for spec in outstanding():
                if spec['phase']!='B':continue
                folder=ROOT/'jobs'/spec['id']
                if launch_is_held(spec['id'],launch_failures):continue
                if spec['id'] in children or (folder/'state.json').exists():continue
                try:validate(spec)
                except Exception as exc:
                    write(ROOT/'admission-holds'/(spec['id']+'.json'),dict(updated_utc=now(),reason=str(exc)));continue
                ready.append(spec)
            active=[r['spec'] for p in (ROOT/'jobs').glob('*/state.json') if (r:=read(p))['status']=='running']
            occupied=dispatch.reservations(active,list(pending_specs.values()))
            caps={}
            for spec in dispatch.reservations(occupied,ready):
                card=architecture.authority(spec)['cards'][spec['card_id']]
                limits=dict(global_workers=4,global_host_gib=32.,card_host_gib=min(card['host_gib_cap'],card.get('new_host_gib_cap',card['host_gib_cap'])))
                if spec['kind']=='qualification':
                    tranche=read(checked(spec['registration']))['qualification_tranche']
                    limits.update(global_workers=min(4,tranche['workers_cap']),global_host_gib=min(32.,tranche['host_gib_cap']))
                caps[spec['id']]=limits
            selected,held=dispatch.plan(ready,occupied,caps)
            for ident,reason in held.items():
                write(ROOT/'admission-holds'/(ident+'.json'),dict(updated_utc=now(),status='resource_wait',reason=reason))
            for spec in selected:
                launch_selected(spec,children,pending_specs,launch_failures)
                persist_launch_holds(launch_failures)
                if launch_failures:break
            brief()
            usage_=resource.getrusage(resource.RUSAGE_SELF);total=usage_.ru_utime+usage_.ru_stime
            phase='B'
            charge=ROOT/'accounting'/('controller-'+phase+'.json');prior=read(charge)['cpu_seconds'] if charge.exists() else 0
            write(charge,dict(phase=phase,cpu_seconds=prior+total-last_cpu,gpu_stage_seconds=0,basis='Measured controller CPU only; job supervisors charged in their receipts.',updated_utc=now()));last_cpu=total
            write(ROOT/'execution.json',dict(updated_utc=now(),A=spending('A'),B=spending('B'),physical_bytes=usage(),outstanding=[s['id'] for s in outstanding()]))
            time.sleep(20)


if __name__=='__main__':
    try:result=globals()[sys.argv[1]](*sys.argv[2:])
    except BaseException:
        if sys.argv[1]=='run':settle_setup_failure(read(sys.argv[2]),traceback.format_exc())
        raise
    if isinstance(result,int):sys.exit(result)
