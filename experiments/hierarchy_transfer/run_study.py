"""Durable study monitor with bounded resources, frozen code and terminal receipts."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from common import H, now, read, write, sha, identity, alive, guard


def bounded_deadline(start, seconds, campaign_end, absolute_end=None):
    ends = [start + seconds, campaign_end]
    if absolute_end is not None:
        assert math.isfinite(absolute_end), 'finite absolute study deadline'
        ends.append(absolute_end)
    return min(ends)


def groups():
    result = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        record = identity(int(p.name))
        if not record or record['state'] == 'Z': continue
        try:
            rss = int(next(x.split()[1] for x in (p / 'status').read_text().splitlines()
                           if x.startswith('VmRSS:'))) * 1024
        except (OSError, StopIteration): continue
        result[record['process_group']] = result.get(record['process_group'], 0) + rss
    return result


def active():
    result = []
    for path in H.glob('*/launch.json'):
        if (path.parent / 'terminal.json').exists(): continue
        r = read(path)
        if alive(r['controller']): result.append(r)
    return result


def run(a):
    out = H / a.name; out.mkdir(exist_ok=False)
    release = Path(__file__).parent
    child = None; tick = time.monotonic(); peak = 0; aggregate_peak = 0
    resources = {}; min_available = 2**63; min_free = {v: 2**63 for v in ['/data', '/data2']}
    gpu_peak = 0; next_allocation = 0; allocated = 0
    def stop(*_): raise InterruptedError('owned study interrupted')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        for name, digest in read(release / 'manifest.json').items(): assert sha(release / name) == digest
        contract = read(H / 'contract.json')
        task_path = H / 'task-registry-v1' / (a.name + '.json')
        task = read(task_path) if task_path.exists() else {}
        if task:
            assert task['name'] == a.name and Path(task['release']) == release
            assert task['release_sha256'] == sha(release / 'manifest.json')
        deadline = bounded_deadline(time.time(), a.seconds,
            contract['deadline_timestamp'] if a.closeout else contract['fit_cutoff_timestamp'],
            task.get('absolute_deadline_timestamp'))
        os.environ['TRANSFER_DEADLINE'] = str(deadline)
        env = dict(os.environ, TRANSFER_OUT=str(out), TRANSFER_THREADS=str(a.threads),
                   OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
                   MKL_NUM_THREADS=str(a.threads), NUMEXPR_NUM_THREADS=str(a.threads),
                   NUMBA_NUM_THREADS=str(a.threads), PYTHONDONTWRITEBYTECODE='1',
                   NUMBA_CACHE_DIR=str(out / 'numba-cache'))
        if not a.gpu: env['CUDA_VISIBLE_DEVICES'] = ''
        guard()
        with (H / '.admission.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            live = active()
            assert sum(x['threads'] for x in live) + a.threads <= 26, 'aggregate reserved CPU threads'
            assert sum(x['rss_gib'] for x in live) + a.rss_gib <= 96, 'aggregate reserved RSS'
            with (out / 'worker.log').open('x') as log:
                worker_args = a.worker_args[1:] if a.worker_args[:1] == ['--'] else a.worker_args
                argv = [a.python, '-u', str(release / a.script)] + worker_args
                child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            record = {'utc': now(), 'controller': identity(os.getpid()), 'worker': identity(child.pid),
                'threads': a.threads, 'rss_gib': a.rss_gib, 'GPU': a.gpu,
                'deadline_timestamp': deadline, 'argv': argv,
                'release_manifest': str(release / 'manifest.json'), 'release_sha256': sha(release / 'manifest.json'),
                'contract_sha256': sha(H / 'contract.json'),
                'task_sha256': sha(task_path) if task else None,
                'absolute_deadline_timestamp': task.get('absolute_deadline_timestamp')}
            write(out / 'launch.json', record)
        while child.poll() is None:
            state = guard(); bygroup = groups(); own = bygroup.get(child.pid, 0)
            aggregate = sum(bygroup.get(x['worker']['process_group'], 0) for x in active())
            peak = max(peak, own); aggregate_peak = max(aggregate_peak, aggregate)
            assert own <= a.rss_gib * 2**30 and aggregate <= 96 * 2**30, 'actual RSS limits'
            min_available = min(min_available, state['available_host_bytes'])
            for v in min_free: min_free[v] = min(min_free[v], state['free_bytes'][v])
            if a.gpu:
                used = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True, timeout=10).strip()) * 2**20
                gpu_peak = max(gpu_peak, used); assert used < 30000000000, 'whole GPU30GB cap'
            if time.monotonic() >= next_allocation:
                allocated = 0; seen = set()
                for p in H.rglob('*'):
                    if not p.is_file(): continue
                    st = p.stat(); key = (st.st_dev, st.st_ino)
                    if key not in seen: allocated += st.st_blocks * 512; seen.add(key)
                assert allocated < 80 * 2**30, 'new campaign80GiB output ceiling'
                next_allocation = time.monotonic() + 60
            resources = {'utc': now(), 'seconds': time.monotonic()-tick, 'group_RSS_bytes': own,
                'peak_group_RSS_bytes': peak, 'aggregate_RSS_bytes': aggregate,
                'sampled_aggregate_peak_bytes': aggregate_peak, 'minimum_available_host_bytes': min_available,
                'minimum_free_bytes': min_free, 'peak_GPU_bytes': gpu_peak,
                'last_allocated_campaign_bytes': allocated, 'sample_interval_seconds': 5}
            write(out / 'resources.json', resources)
            time.sleep(5)
        child.wait(timeout=10)
        assert child.returncode == 0, f'worker exit {child.returncode}'
        summary = read(out / 'summary.json'); assert summary['status'] == 'complete'
        write(out / 'terminal.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
            'returncode': child.returncode, 'worker_exited': True, 'summary_sha256': sha(out / 'summary.json'),
            'resources': resources})
    except BaseException:
        error = traceback.format_exc()
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=15)
            except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
        write(out / 'terminal.json', {'status': 'failed_or_interrupted', 'utc': now(),
            'error': error, 'returncode': None if child is None else child.returncode,
            'seconds': time.monotonic()-tick, 'resources': resources})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--script', required=True)
    p.add_argument('--python', required=True); p.add_argument('--threads', type=int, required=True)
    p.add_argument('--rss-gib', type=float, required=True); p.add_argument('--seconds', type=int, required=True)
    p.add_argument('--gpu', action='store_true'); p.add_argument('--closeout', action='store_true')
    p.add_argument('worker_args', nargs=argparse.REMAINDER)
    run(p.parse_args())
