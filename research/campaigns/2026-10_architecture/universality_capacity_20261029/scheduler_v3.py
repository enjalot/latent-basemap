"""Bounded local benchmark jobs with shared CPU, memory, disk and GPU admission.

Job specs are immutable JSON: id, argv, threads, memory_gib, seconds, gpu,
disk_gib, is_fit, expected_outputs (optional), and env (optional).
The manager reviews specs before launch. This module never chooses experiments.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/data/latent-basemap/sandbox/universality-capacity-batch2-20261029')
REPO = Path('/home/enjalot/code/latent-basemap')
COORD = Path('/home/enjalot/code/latent-labs/coordination')
GIB = 1024 ** 3


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)


def read(path):
    return json.loads(Path(path).read_text())


def campaign_disk_used(root):
    from .common import SECONDARY, DOCS, RUNTIME
    return disk_used(root) + disk_used(DOCS) + disk_used(RUNTIME) + 1024**2


def working_disk_cap(root, cap):
    return cap['new_disk_bytes_cap']


def process(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return {'pid': int(pid), 'state': fields[0], 'ppid': int(fields[1]),
                'pgrp': int(fields[2]), 'start_ticks': int(fields[19]),
                'rss_bytes': int(fields[21]) * os.sysconf('SC_PAGE_SIZE')}
    except (OSError, ValueError, IndexError):
        return None


def alive(record):
    p = process(record.get('pid', -1))
    return bool(p and p['state'] != 'Z' and p['start_ticks'] == record.get('start_ticks'))


def memory_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def group_memory(pgid):
    total = 0
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            p = process(path.name)
            if p and p['pgrp'] == pgid:
                total += p['rss_bytes']
    return total


def disk_used(root):
    # Filesystem allocation, not apparent mmap lengths; symlinks are not followed.
    count = 0
    seen = set()
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in files:
            try:
                stat = os.lstat(Path(base) / name)
                identity = (stat.st_dev, stat.st_ino)
                if identity not in seen:
                    seen.add(identity)
                    count += stat.st_blocks * 512
            except FileNotFoundError:
                pass
    return count


def source_snapshot(root, repo=REPO):
    """Retain source bytes before execution, independently of mutable worktrees.

    Hashing at job completion alone can incorrectly attribute an in-flight job
    to a newer edit. Content-addressed copies retain both versions without
    duplicating unchanged files across jobs. External packages remain bound by
    the individual runner's environment receipts.
    """
    paths = set()
    for relative in ['basemap', 'experiments/benchmark_20261019', 'experiments/openalex',
                     'experiments/hierarchy', 'experiments/hierarchy_transfer', 'experiments/ranking_zoom_20261021', 'experiments/tile_zoom_20261022', 'experiments/tile_zoom_round2_20261022', 'experiments/openalex_windows_20261024', 'experiments/openalex_scale48_20261024', 'experiments/metrics', 'experiments/scale_explained_20261026', 'experiments/basemap_design_space_20261027', 'experiments/universality_capacity_20261028', 'experiments/universality_capacity_20261029']:
        paths.update((repo / relative).rglob('*.py'))
    for relative in ['experiments/sandbox/image_map_pipeline.py',
                     'experiments/sandbox/knobs_2m.py']:
        if (repo / relative).is_file():
            paths.add(repo / relative)
    objects = root / 'code' / 'objects'
    objects.mkdir(parents=True, exist_ok=True)
    files = {}
    for path in sorted(paths):
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        target = objects / digest
        if not target.exists():
            temporary = target.with_name(target.name + f'.{os.getpid()}.tmp')
            temporary.write_bytes(content)
            os.replace(temporary, target)
        files[str(path.relative_to(repo))] = digest
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    value = {'schema': 'benchmark-source-snapshot-v1', 'repo': str(repo),
             'files': files, 'identity_sha256': identity,
             'object_directory': str(objects)}
    manifest = root / 'code' / f'{identity}.json'
    if not manifest.exists():
        write(manifest, value)
    return {'path': str(manifest), 'identity_sha256': identity, 'files': files}


def gpu_snapshot():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                             '--format=csv,noheader,nounits'], text=True,
                            capture_output=True, timeout=10, check=True)
    values = result.stdout.strip().splitlines()[0].split(',')
    return {'memory_bytes': int(values[0]) * 1024 ** 2, 'utilization_pct': int(values[1])}


@contextmanager
def admission_lock(root):
    with open(root / '.admission.lock', 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def gpu_coord(job, active):
    path = COORD / 'gpu-basemap-universality-capacity.json'
    started = now()
    if path.exists():
        old = read(path).get('current', [])
        if old and old[0].get('job_id') == job['id']:
            started = old[0].get('started', started)
    eta = (datetime.fromisoformat(started) + timedelta(seconds=job['seconds'])).isoformat()
    write(path, {
        'agent': 'basemap-universality-capacity', 'updated': now(),
        'current': [{'job_id': job['id'], 'pid': os.getpid(), 'gpu_profile': 'saturating',
                     'vram_gb': 30, 'preemptible': bool(job.get('is_fit')), 'started': started, 'eta': eta,
                     'description': 'Universality and Capacity: '+job['id']}] if active else [],
        'pending': [], 'requests': [], 'responses': [],
        'notes': 'Owner-authorized36-hour Universality and Capacity batch; fixed maps and hierarchy/windows. '
                 'Dual legacy locks plus run_controller OFD lease; bounded jobs.'})


def validate(spec, contract):
    assert re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}', spec['id']), 'invalid job id'
    assert isinstance(spec['argv'], list) and spec['argv'], 'argv must be nonempty'
    assert all(isinstance(v, str) and '\0' not in v for v in spec['argv']), 'invalid argv'
    assert isinstance(spec['threads'], int) and 1 <= spec['threads'] <= 24
    for key in ['seconds', 'memory_gib', 'disk_gib']:
        assert math.isfinite(spec[key]) and spec[key] >= 0, f'invalid {key}'
    assert spec['seconds'] > 0 and spec['memory_gib'] > 0
    assert isinstance(spec['gpu'], bool)
    if 'is_fit' in spec:
        assert isinstance(spec['is_fit'], bool), 'is_fit must be boolean'
    fit_modules = {f'experiments.benchmark_20261019.{name}' for name in
                   ('native_fit', 'parametric_fit', 'run')}
    fit_modules |= {'experiments.universality_capacity_20261029.fits', 'experiments.universality_capacity_20261029.hierarchy_fit'}
    fit_modules |= {'experiments.openalex_windows_20261024.train', 'experiments.openalex_windows_20261024.small_parent', 'experiments.openalex_windows_20261024.fit'}
    fit_modules |= {f'experiments.openalex_scale48_20261024.{name}' for name in ('reference_layout', 'reference_occupancy', 'support_layout', 'neural_fit', 'adaptive_refine')}
    fit_modules |= {f'experiments.scale_explained_20261026.{name}' for name in ('dose_fit', 'reference_replication', 'umap_fit', 'umap_pilot')}
    fit_scripts = {str(REPO / Path(module.replace('.', '/')).with_suffix('.py'))
                   for module in fit_modules}
    # Fit jobs have an earlier admission cutoff. A missing/false label must
    # never silently admit a known training entrypoint as evaluation work.
    if any(arg in fit_modules or str((REPO / arg).resolve()) in fit_scripts
           for arg in spec['argv'][1:]):
        assert spec.get('is_fit') is True, 'training entrypoint requires is_fit=true'
    assert spec['memory_gib'] <= contract['resources']['host_memory_job_aggregate_gib']
    assert spec['threads'] <= contract['resources']['cpu_threads_total_cap']
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in spec.get('env', {}).items())
    forbidden = {'BASEMAP_GPU_LEASE_FD', 'BASEMAP_GPU_LEASE_TOKEN', 'BASEMAP_UNSAFE_NO_LEASE',
                 'HOME', 'CODEX_HOME', 'CUDA_VISIBLE_DEVICES'}
    assert not (forbidden & spec.get('env', {}).keys()), 'reserved environment override'
    assert spec['budget_category'] in {'preparation', 'experiment', 'diagnostic', 'closeout'}
    assert spec['card'] in {'shared', *CARDS}
    assert spec['experiment_id'].startswith('UC-')
    assert isinstance(spec['source_bindings'], list) and spec['source_bindings']
    for binding in [spec['registration'], *spec['source_bindings']]:
        assert hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest() == binding['sha256'], 'changed registered source/contract'
    assert spec['expected_outputs'], 'an experiment needs reviewable outputs'
    if 'disk_by_volume_gib' in spec:
        assert set(spec['disk_by_volume_gib']) <= {'/data','/data2'}
        assert all(x >= 0 and math.isfinite(x) for x in spec['disk_by_volume_gib'].values())
        assert sum(spec['disk_by_volume_gib'].values()) <= spec['disk_gib']+1e-9


CARDS = tuple('U'+str(i) for i in range(9))


def expenditure(root, active=(), candidate=None):
    """Actual terminal charges plus full outstanding reservations, exactly once."""
    records = []
    terminal_ids = set()
    active_ids = {s['id'] for s in active}
    for path in (root / 'jobs').glob('*/receipt.json'):
        r = read(path)
        s = read(path.parent / 'spec.json')
        terminal_ids.add(s['id'])
        records.append((s, charged_cpu_seconds(r, path.parent), r.get('gpu_stage_seconds', 0)))
    for path in (root / 'jobs').glob('*/state.json'):
        s = read(path)
        if s['id'] not in terminal_ids | active_ids and s['status'] != 'deferred':
            v = s['spec']
            records.append((v, (v['seconds']+20)*(v['threads']+1),
                            v['seconds']+20 if v['gpu'] else 0))
    for state in active:
        if state['id'] not in terminal_ids:
            v = state['spec']
            records.append((v, (v['seconds']+20)*(v['threads']+1),
                            v['seconds']+20 if v['gpu'] else 0))
    if candidate:
        v = candidate
        records.append((v, (v['seconds']+20)*(v['threads']+1),
                        v['seconds']+20 if v['gpu'] else 0))
    for path in (root / 'accounting').glob('*.json'):
        r = read(path)
        if 'cpu_seconds' in r:
            records.append((dict(budget_category=r['category'], card=r['card']),
                            r['cpu_seconds'], r.get('gpu_stage_seconds', 0)))
    totals = {'all': [0., 0.], 'screen_initial': [0., 0.],
              'screen_diagnostic': [0., 0.], 'screen': [0., 0.]}
    for card in CARDS:
        for category in ('screen', 'screen_initial', 'screen_diagnostic'):
            totals[card+':'+category] = [0., 0.]
    for v, cpu, gpu in records:
        assert cpu >= 0 and gpu >= 0 and math.isfinite(cpu+gpu)
        totals['all'][0] += cpu
        totals['all'][1] += gpu
        category = v['budget_category']
        if category.startswith('screen_'):
            for key in ('screen', category):
                totals[key][0] += cpu
                totals[key][1] += gpu
            cards = CARDS if v['card'] == 'shared' else (v['card'],)
            for card in cards:
                for key in ('screen', category):
                    totals[card+':'+key][0] += cpu/len(cards)
                    totals[card+':'+key][1] += gpu/len(cards)
    return totals


def portfolio_limit(spec, contract, root, active):
    totals = expenditure(root, active, spec)['all']
    cap=contract['resources']
    reserve=contract['closeout_reserve']['cpu_core_hours'] if spec['budget_category']!='closeout' else 0
    if totals[0]>(cap['cpu_core_hours_cap']-reserve)*3600: return 'CPU core-hour budget'
    if totals[1]>cap['gpu_stage_hours_cap']*3600: return 'GPU stage-hour budget'
    return None


def charge_admission(root, spec, outcome):
    own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
    measured=own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime
    path=root/'accounting'/('admission-'+spec['id']+'.json')
    prior=read(path) if path.exists() else {}
    write(path,dict(id='admission-'+spec['id'],category='preparation',card='shared',
        cpu_seconds=prior.get('cpu_seconds',0)+measured+.02,gpu_stage_seconds=0,
        attempts=prior.get('attempts',0)+1,last_outcome=outcome,
        basis='Measured scheduler startup/admission self and preflight-child CPU before numerical-stage accounting; .02CPU-second per-attempt exit/write margin. Deferred attempts launch no numerical child.',updated_utc=now()))


def charged_cpu_seconds(receipt, folder):
    """Preserve raw usage; failed process groups may lose orphan CPU usage.

    Affinity bounds the numerical group to spec threads; one additional core
    conservatively charges its controller for the whole wall interval.
    """
    measured = float(receipt.get('cpu_seconds', 0))
    if receipt.get('status') == 'complete':
        return measured
    spec = read(Path(folder) / 'spec.json')
    return max(measured, float(receipt.get('wall_seconds', 0)) * (spec['threads'] + 1))


def gpu_queue_rank(spec):
    # Native 3D is independent of selection/graph construction. Release its
    # primary evaluation promptly, then the other preregistered idea branches.
    return (int(spec.get('priority', spec.get('gpu_priority', 20))), spec['id'])


def ready_gpu_predecessor(spec, contract, root, active):
    rank = gpu_queue_rank(spec)
    for path in sorted((root/'queue').glob('*.json')):
        item = read(path)
        other = read(item['spec']['path'])
        if not other['gpu'] or other['id'] == spec['id'] or gpu_queue_rank(other) >= rank:
            continue
        folder = root/'jobs'/other['id']
        if (folder/'receipt.json').exists():
            continue
        if (folder/'state.json').exists() and read(folder/'state.json')['status'] != 'deferred':
            continue
        ready = True
        for dep in item['dependencies']:
            p = Path(dep['path'])
            if (not p.exists() or
                    (dep.get('status') is not None and read(p).get('status') != dep['status']) or
                    (dep.get('sha256') and hashlib.sha256(p.read_bytes()).hexdigest() != dep['sha256'])):
                ready = False
                break
        if not ready:
            continue
        try:
            validate(other, contract)
        except (AssertionError, OSError):
            continue
        # A higher-priority job that cannot fit its complete resource/deadline
        # bound must not indefinitely block independently admissible work.
        if limits(other, contract, root, active, check_queue_priority=False) is None:
            return other['id']
    return None


def ready_gpu_waiter(contract, root, return_spec=False, prefer_smallest=False):
    """Prevent new CPU experiments from continually occupying a ready GPU job's RAM."""
    candidates=[]
    for path in (root/'queue').glob('*.json'):
        item=read(path);other=read(item['spec']['path'])
        if not other['gpu']:continue
        folder=root/'jobs'/other['id']
        if (folder/'receipt.json').exists():continue
        if (folder/'state.json').exists() and read(folder/'state.json')['status']!='deferred':continue
        ready=True
        for dep in item['dependencies']:
            p=Path(dep['path'])
            if not p.exists() or (dep.get('status') is not None and read(p).get('status')!=dep['status']) or (dep.get('sha256') and hashlib.sha256(p.read_bytes()).hexdigest()!=dep['sha256']):
                ready=False;break
        if ready:candidates.append(other)
    order=(lambda v:(v['memory_gib'],v['threads'],gpu_queue_rank(v))) if prefer_smallest else gpu_queue_rank
    for other in sorted(candidates,key=order):
        try:validate(other,contract)
        except (AssertionError,OSError):continue
        if limits(other,contract,root,[],check_queue_priority=False) is None:return other if return_spec else other['id']
    return None


def limits(spec, contract, root, active, check_queue_priority=True):
    cap = contract['resources']
    problem = portfolio_limit(spec, contract, root, active)
    if problem:
        return problem
    boundary = (contract['deadline_utc'] if spec['budget_category'] == 'closeout'
                else contract['new_fit_cutoff_utc'] if spec.get('is_fit')
                else contract['new_work_cutoff_utc'])
    end = datetime.fromisoformat(boundary).timestamp()
    if time.time() + spec['seconds'] + 30 > end:
        return 'runtime bound does not fit deadline'
    if sum(v['spec']['threads'] for v in active) + spec['threads'] > cap['cpu_threads_total_cap']:
        return 'CPU reservations full'
    if sum(v['spec']['memory_gib'] for v in active) + spec['memory_gib'] > cap['host_memory_job_aggregate_gib']:
        return 'RAM reservations full'
    if memory_available() < (cap['host_available_floor_gib'] + spec['memory_gib']) * GIB:
        return 'available RAM below admission reserve'
    from .materialized_disk_v2 import usage as disk_usage_with_reservations
    disk_admission = disk_usage_with_reservations(root, active)
    for volume in ['/data', '/data2']:
        reserved_volume=sum(v['spec'].get('disk_by_volume_gib', {}).get(volume, v['spec']['disk_gib'] if volume=='/data' else 0) for v in active)
        candidate_volume=spec.get('disk_by_volume_gib', {}).get(volume, spec['disk_gib'] if volume=='/data' else 0)
        if shutil.disk_usage(volume).free < (cap['data_free_floor_gib']+reserved_volume+candidate_volume)*GIB:
            return volume+' free-space reserve' 
    if shutil.disk_usage('/').free < cap['root_free_floor_gib'] * GIB:
        return 'root free-space reserve'
    if disk_admission['peak_reserved_bytes'] + spec['disk_gib'] * GIB > cap['new_disk_bytes_cap']:
        return 'campaign disk budget'
    if disk_admission['peak_reserved_bytes'] + spec['disk_gib'] * GIB > working_disk_cap(root, cap):
        return 'working disk allowance; register a justified revision before expansion'
    if spec['gpu'] and any(v['spec']['gpu'] for v in active):
        return 'GPU already reserved'
    total_gpu_s = total_cpu_s = 0
    for path in (root / 'jobs').glob('*/receipt.json'):
        r = read(path)
        total_gpu_s += r.get('gpu_stage_seconds', 0)
        total_cpu_s += charged_cpu_seconds(r, path.parent)
    # Interrupted controllers without receipts remain charged at their full reservation.
    active_ids = {v['id'] for v in active}
    for path in (root / 'jobs').glob('*/state.json'):
        prior = read(path)
        if prior['id'] not in active_ids and prior['status'] != 'deferred' and not (path.parent / 'receipt.json').exists():
            old = prior['spec']
            total_gpu_s += (old['seconds']+20) if old['gpu'] else 0
            total_cpu_s += (old['seconds']+20)*(old['threads']+1)
    reserved_cpu_s = sum((v['spec']['seconds']+20)*(v['spec']['threads']+1) for v in active)
    if total_cpu_s + reserved_cpu_s + (spec['seconds']+20)*(spec['threads']+1) > cap['cpu_core_hours_cap']*3600:
        return 'remaining CPU core-hour budget'
    if spec['gpu'] and total_gpu_s + spec['seconds'] + 20 > cap['gpu_stage_hours_cap'] * 3600:
        return 'remaining GPU stage budget'
    if not spec['gpu'] and spec['budget_category'] in {'experiment','diagnostic'}:
        running_gpu=[v['spec'] for v in active if v['spec']['gpu']]
        waiter=ready_gpu_waiter(contract,root,return_spec=True,prefer_smallest=bool(running_gpu))
        if waiter:
            if not running_gpu:return 'preserve next ready GPU resource window: '+waiter['id']
            # A small projection lease must not let long CPU jobs consume RAM
            # needed for any already-ready next GPU job. The larger preferred
            # search may wait while an independent lower-memory fit advances;
            # it must not unnecessarily idle otherwise admissible CPU work.
            cpu_only=[v['spec'] for v in active if not v['spec']['gpu']]
            needed_ram=max(waiter['memory_gib'],max(v['memory_gib'] for v in running_gpu))
            needed_threads=max(waiter['threads'],max(v['threads'] for v in running_gpu))
            if sum(v['memory_gib'] for v in cpu_only)+spec['memory_gib']+needed_ram>cap['host_memory_job_aggregate_gib']:
                return 'preserve next ready GPU RAM transition: '+waiter['id']
            if sum(v['threads'] for v in cpu_only)+spec['threads']+needed_threads>cap['cpu_threads_total_cap']:
                return 'preserve next ready GPU CPU transition: '+waiter['id']
    if spec['gpu'] and check_queue_priority:
        predecessor = ready_gpu_predecessor(spec, contract, root, active)
        if predecessor:
            return 'ready GPU evaluation/earlier fit takes precedence: ' + predecessor
    return None


def acquire_gpu(stack, spec):
    legacy_fds = []
    for path in ['/data/latent-basemap/sandbox/.gpu.lock', '/data/latent-basemap/.gpu_lease']:
        handle = stack.enter_context(open(path, 'a'))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        legacy_fds.append(handle.fileno())
    for path in COORD.glob('gpu-*.json'):
        if path.name == 'gpu-basemap-universality-capacity.json':
            continue
        value = read(path)
        for job in value.get('current', []):
            p = process(job.get('pid', -1))
            if p and p['state'] != 'Z':
                raise RuntimeError(f'live GPU owner in {path.name}')
        stamp = datetime.fromisoformat(value['updated'].replace('Z', '+00:00')).timestamp()
        if time.time() - stamp < 2700:
            for job in value.get('pending', []):
                earliest = job.get('earliest_start')
                if not earliest or datetime.fromisoformat(earliest.replace('Z', '+00:00')).timestamp() < time.time() + spec['seconds']:
                    raise RuntimeError(f'overlapping pending GPU owner in {path.name}')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                    '--format=csv,noheader'], text=True, timeout=10)
    if apps.strip():
        raise RuntimeError('GPU has an existing compute process')
    sys.path.insert(0, str(REPO))
    from basemap.run_controller import GpuLease
    lease = stack.enter_context(GpuLease(controller_id='benchmark-' + spec['id']))
    gpu_coord(spec, True)
    stack.callback(gpu_coord, spec, False)
    return lease, tuple(legacy_fds)


def stop_group(child):
    if child is None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    # A failed or prematurely exiting parent must not leave detached work in its group.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def run(spec, root=ROOT):
    if (root/'retired-queue'/(spec['id']+'.json')).exists():
        print(json.dumps({'status':'retired_before_launch','id':spec['id']}))
        return 0
    from .operational import contract as effective_contract
    contract = effective_contract()
    from .common import checked
    checked(contract['predecessor_closure'])
    if (root/'reports/batch2-closeout-v1.json').exists():
        raise RuntimeError('The36-hour second batch is closed')
    validate(spec, contract)
    folder = root / 'jobs' / spec['id']
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    child = None
    started = None
    state = None
    peak_ram = peak_vram = 0
    utilization = []
    status, reason = 'failed', None
    cap = contract['resources']
    with ExitStack() as stack:
        with admission_lock(root):
            active = []
            for path in (root / 'jobs').glob('*/state.json'):
                value = read(path)
                if value['status'] == 'running' and (alive(value['controller']) or alive(value.get('child', {}))):
                    active.append(value)
            if folder.exists():
                prior = read(folder / 'state.json') if (folder / 'state.json').exists() else None
                if prior and prior.get('spec_sha256') == digest and prior['status'] == 'complete':
                    print(json.dumps({'status': 'already_complete', 'receipt': str(folder / 'receipt.json')}))
                    return 0
                if prior and prior['status'] != 'deferred':
                    raise RuntimeError('Job ID already used; use a new revision ID for retry')
            problem = limits(spec, contract, root, active)
            lease = None
            legacy_fds = ()
            if not problem and spec['gpu']:
                try:
                    lease, legacy_fds = acquire_gpu(stack, spec)
                except (RuntimeError, OSError) as exc:
                    problem = str(exc)
            folder.mkdir(parents=True, exist_ok=True)
            used_cpus = {cpu for v in active for cpu in v.get('cpu_affinity', [])}
            available_cpus = sorted(set(os.sched_getaffinity(0)) - used_cpus)
            cpus = available_cpus[:spec['threads']]
            if len(cpus) != spec['threads']:
                problem = 'CPU affinity slots unavailable'
            if not problem:
                from .materialized_disk_v2 import usage as disk_usage_with_reservations
                disk_admission = disk_usage_with_reservations(root, active)
                if disk_admission['peak_reserved_bytes'] + spec['disk_gib'] * GIB > working_disk_cap(root, cap):
                    problem = 'campaign disk budget at final admission snapshot'
            state = {'id': spec['id'], 'spec': spec, 'spec_sha256': digest,
                     'controller': process(os.getpid()), 'cpu_affinity': cpus,
                     'updated_utc': now(), 'status': 'deferred' if problem else 'running'}
            if problem:
                state['reason'] = problem
                write(folder / 'state.json', state)
                charge_admission(root, spec, 'deferred')
                print(json.dumps(state))
                return 75
            write(folder / 'spec.json', spec)
            write(root/'audits'/('disk-admission-'+spec['id']+'.json'), dict(
                status='admitted', id=spec['id'], observed_utc=now(),
                candidate_full_reservation_bytes=math.ceil(spec['disk_gib']*GIB),
                campaign_cap_bytes=working_disk_cap(root,cap), **disk_admission))
            write(folder / 'state.json', state)
        env = dict(os.environ)
        env.update(spec.get('env', {}))
        for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']:
            env[key] = str(spec['threads'])
        env['PYTHONUNBUFFERED'] = '1'
        env['CUDA_VISIBLE_DEVICES'] = '0' if spec['gpu'] else ''
        env['BENCHMARK_DEADLINE_UTC'] = contract['deadline_utc']
        env['BASEMAP_UNIVERSALITY_CAPACITY_ROOT'] = str(root)
        pass_fds = ()
        if lease:
            env['BASEMAP_GPU_LEASE_FD'] = str(lease.fileno())
            env['BASEMAP_GPU_LEASE_TOKEN'] = lease.token
            pass_fds = lease.pass_fds() + legacy_fds
        argv = ['taskset', '--cpu-list', ','.join(map(str, cpus)), 'nice', '-n', '10',
                'timeout', '--signal=TERM', '--kill-after=15s', f"{spec['seconds']}s", *spec['argv']]
        charge_admission(root, spec, 'admitted')
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        own_before = resource.getrusage(resource.RUSAGE_SELF)
        initial_sources = source_snapshot(root)
        state['source_snapshot_before'] = {k: v for k, v in initial_sources.items() if k != 'files'}
        started = time.monotonic()
        state['started_utc'] = now()
        try:
            log = stack.enter_context(open(folder / 'stdout.log', 'ab', buffering=0))
            child = subprocess.Popen(argv, cwd=str(REPO), env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True, pass_fds=pass_fds)
            state['child'] = process(child.pid)
            write(folder / 'state.json', state)
            boundary = (contract['deadline_utc'] if spec['budget_category'] == 'closeout'
                        else contract['new_fit_cutoff_utc'] if spec.get('is_fit')
                        else contract['new_work_cutoff_utc'])
            end = datetime.fromisoformat(boundary).timestamp()
            with open(folder / 'resources.jsonl', 'a', buffering=1) as samples:
                while child.poll() is None:
                    elapsed = time.monotonic() - started
                    rss = group_memory(child.pid)
                    free = memory_available()
                    peak_ram = max(peak_ram, rss)
                    sample = {'utc': now(), 'elapsed_seconds': elapsed, 'rss_bytes': rss,
                              'host_available_bytes': free, 'data_free_bytes': shutil.disk_usage(root).free}
                    if lease:
                        lease.verify_current()
                        gpu = gpu_snapshot()
                        sample['gpu'] = gpu
                        peak_vram = max(peak_vram, gpu['memory_bytes'])
                        utilization.append(gpu['utilization_pct'])
                        gpu_coord(spec, True)
                    samples.write(json.dumps(sample) + '\n')
                    if elapsed > spec['seconds'] + 20 or time.time() >= end:
                        reason = 'runtime/deadline exceeded'
                    elif rss > spec['memory_gib'] * GIB:
                        reason = 'job memory cap exceeded'
                    elif free < cap['host_available_floor_gib'] * GIB:
                        reason = 'host available memory floor reached'
                    elif peak_vram > cap['vram_cap_gib'] * GIB:
                        reason = 'VRAM cap exceeded'
                    elif sample['data_free_bytes'] < cap['data_free_floor_gib'] * GIB:
                        reason = 'data free-space floor reached'
                    elif min(shutil.disk_usage('/data').free, shutil.disk_usage('/data2').free) < cap['data_free_floor_gib'] * GIB:
                        reason = 'inherited data filesystem free-space floor reached'
                    elif shutil.disk_usage('/').free < cap['root_free_floor_gib'] * GIB:
                        reason = 'root free-space floor reached'
                    elif campaign_disk_used(root) > working_disk_cap(root, cap):
                        reason = 'campaign disk cap exceeded'
                    if reason:
                        stop_group(child)
                        break
                    state['updated_utc'] = now()
                    state['elapsed_seconds'] = elapsed
                    write(folder / 'state.json', state)
                    time.sleep(2)
            rc = child.wait()
            missing = [p for p in spec.get('expected_outputs', []) if not Path(p).exists()]
            if reason is None and rc == 0 and not missing:
                status = 'complete'
            elif reason is None:
                reason = f'exit_code={rc}, missing_outputs={missing}'
        except BaseException as exc:
            reason = repr(exc)
            stop_group(child)
        finally:
            stop_group(child)
            elapsed = time.monotonic() - started
            usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
            own_after = resource.getrusage(resource.RUSAGE_SELF)
            receipt = {'id': spec['id'], 'spec_sha256': digest, 'status': status, 'reason': reason,
                       'started_utc': state['started_utc'], 'ended_utc': now(), 'wall_seconds': elapsed,
                       'gpu_stage_seconds': elapsed if spec['gpu'] else 0,
                       'cpu_seconds': (usage_after.ru_utime + usage_after.ru_stime - usage_before.ru_utime - usage_before.ru_stime + own_after.ru_utime + own_after.ru_stime - own_before.ru_utime - own_before.ru_stime),
                       'peak_sampled_rss_bytes': peak_ram, 'peak_sampled_vram_bytes': peak_vram,
                       'mean_sampled_gpu_utilization_pct': sum(utilization) / len(utilization) if utilization else None,
                       'returncode': child.returncode if child else None,
                       'expected_outputs': spec.get('expected_outputs', []), 'log': str(folder / 'stdout.log')}
            receipt['charged_cpu_seconds'] = charged_cpu_seconds(receipt, folder)
            receipt['cpu_charge_policy'] = 'v2: completed measured; failed max(measured, wall*(affinity_threads+1)); raw receipts retained'
            final_sources = source_snapshot(root)
            changed = sorted(p for p in initial_sources['files'].keys() | final_sources['files'].keys()
                             if initial_sources['files'].get(p) != final_sources['files'].get(p))
            receipt.update(
                source_snapshot_before=state['source_snapshot_before'],
                source_snapshot_after={k: v for k, v in final_sources.items() if k != 'files'},
                source_files_changed_during_job=changed,
                source_review_policy='Changed files require review of whether they were used by this job; snapshots retain both source versions.')
            write(folder / 'receipt.json', receipt)
            state.update(status=status, reason=reason, updated_utc=now(), elapsed_seconds=elapsed)
            write(folder / 'state.json', state)
            print(json.dumps(receipt))
    return 0 if status == 'complete' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    raise SystemExit(run(read(args.spec), args.root))


if __name__ == '__main__':
    main()
