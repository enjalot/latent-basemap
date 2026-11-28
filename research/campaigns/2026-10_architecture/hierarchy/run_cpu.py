"""Monitor one durable CPU study, including its spawned process group."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from hierarchy_common import H, read, write, now, guard, process_identity, sha


def run(args):
    folder = H / args.name
    folder.mkdir(exist_ok=False)
    release = Path(__file__).parent
    manifest = read(release / 'manifest.json')
    for name, digest in manifest.items():
        assert sha(release / name) == digest
    contract = read(H / 'contract.json')
    deadline = min(time.time() + args.seconds, contract['fit_cutoff_timestamp'],
                   args.deadline_timestamp or float('inf'))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               NUMEXPR_NUM_THREADS=str(args.threads), NUMBA_NUM_THREADS=str(args.threads),
               PYTHONDONTWRITEBYTECODE='1', NUMBA_CACHE_DIR=str(folder / 'numba-cache'),
               HIERARCHY_STUDY_DEADLINE=str(deadline))
    if not args.gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    child = None
    started = time.monotonic()
    samples = []
    peak = 0
    min_free = {v: 2**63 for v in ['/data', '/data2']}
    min_available = 2**63
    def interrupt(*_):
        raise InterruptedError('study interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        guard(deadline)
        with (folder / 'worker.log').open('x') as log:
            child = subprocess.Popen([args.python, '-u', str(release / args.script)],
                                     stdout=log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
            identity = process_identity(child.pid)
            write(folder / 'launch.json', {'utc': now(), 'controller': process_identity(os.getpid()),
                  'worker': identity, 'deadline_timestamp': deadline,
                  'release_manifest_sha256': sha(release / 'manifest.json'),
                  'contract_sha256': sha(H / 'contract.json')})
            while child.poll() is None:
                available = guard(deadline)
                min_available = min(min_available, available)
                rss = 0
                group = []
                for proc in Path('/proc').iterdir():
                    if not proc.name.isdigit():
                        continue
                    member = process_identity(int(proc.name))
                    if member and member['process_group'] == child.pid and member['state'] != 'Z':
                        try:
                            lines = (proc / 'status').read_text().splitlines()
                            member['rss_bytes'] = int(next(line.split()[1] for line in lines if line.startswith('VmRSS:'))) * 1024
                            rss += member['rss_bytes']; group.append(member)
                        except (OSError, StopIteration):
                            pass
                import shutil
                for v in min_free:
                    min_free[v] = min(min_free[v], shutil.disk_usage(v).free)
                peak = max(peak, rss)
                assert rss <= args.rss_gib * 2**30, 'study process-group RSS limit'
                write(folder / 'resource-progress.json', {'status': 'running', 'utc': now(),
                      'seconds': time.monotonic() - started, 'processes': group,
                      'peak_group_RSS_bytes': peak, 'minimum_available_host_bytes': min_available,
                      'minimum_free_bytes': min_free})
                time.sleep(5)
            child.wait(timeout=10)
        assert child.returncode == 0, f'worker exit {child.returncode}'
        assert read(folder / 'summary.json')['status'] == 'complete'
        write(folder / 'terminal.json', {'status': 'complete', 'utc': now(),
              'worker_exited': True, 'returncode': child.returncode,
              'seconds': time.monotonic() - started, 'peak_group_RSS_bytes': peak,
              'minimum_available_host_bytes': min_available, 'minimum_free_bytes': min_free,
              'summary_sha256': sha(folder / 'summary.json'), 'GPU_used': args.gpu})
    except BaseException:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
        write(folder / 'terminal.json', {'status': 'failed_or_interrupted', 'utc': now(),
              'seconds': time.monotonic() - started, 'error': traceback.format_exc(),
              'returncode': None if child is None else child.returncode,
              'peak_group_RSS_bytes': peak, 'GPU_used': args.gpu})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--script', required=True)
    p.add_argument('--python', required=True); p.add_argument('--threads', type=int, required=True)
    p.add_argument('--rss-gib', type=float, required=True); p.add_argument('--seconds', type=int, required=True)
    p.add_argument('--deadline-timestamp', type=float)
    p.add_argument('--gpu', action='store_true')
    run(p.parse_args())
