"""Audit available initialization results after actual controller/worker exit."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'native-init-tsne-code-v2'))
from native_init_tsne_common import STUDY, read, now, checked, sha256, write_json, live, resource_reason


def run():
    directory = Path(__file__).parent
    admission = read(STUDY/'audit-execution.json')
    checked(directory/'manifest.json', admission['manifest_sha256'])
    for name, digest in read(directory/'manifest.json').items():
        checked(directory/name, digest)
    checked(STUDY/'execution-v2.json', admission['target_execution_sha256'])
    checked(STUDY/'launch-v2.json', admission['target_launch_sha256'])
    parent_pid = read(STUDY/'launch-v2.json')['pid']
    while True:
        reason = resource_reason(1792283127, rss_gib=8)
        if reason:
            raise RuntimeError(reason)
        progress = read(STUDY/'controller-progress.json')
        if progress['pid'] != parent_pid:
            raise ValueError('Target execution changed')
        pids = [parent_pid]+([progress['child_pid']] if progress.get('child_pid') else [])
        running = [pid for pid in pids if live(pid)]
        if not running:
            if not (STUDY/'terminal.json').exists():
                raise RuntimeError('Target controller disappeared without terminal receipt')
            break
        write_json(STUDY/'audit-progress.json', {'status': 'waiting_for_initialization_results',
            'pid': os.getpid(), 'live_target_pids': running, 'updated_utc': now()})
        time.sleep(5)
    summary = STUDY/'summary.json'
    if not summary.exists() or not read(summary)['candidates']:
        write_json(STUDY/'audit-terminal.json', {'status': 'no_available_quality_result',
            'completed_utc': now(), 'target_terminal_sha256': sha256(STUDY/'terminal.json')})
        return
    deadline = min(time.time()+300, read(STUDY/'window.json')['deadline_timestamp'], 1792283127)
    if deadline <= time.time():
        raise TimeoutError('Original program window exhausted before audit')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    with (STUDY/'result-audit.log').open('x') as log:
        child = subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-u',
            str(directory/'audit_native_init_result.py')], env=environment,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                reason = resource_reason(deadline, rss_gib=8)
                if reason:
                    raise RuntimeError(reason)
                write_json(STUDY/'audit-progress.json', {'status': 'auditing', 'pid': os.getpid(),
                    'worker_pid': child.pid, 'updated_utc': now()})
                time.sleep(2)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=20)
    if child.returncode or not (STUDY/'result-audit.json').exists():
        raise RuntimeError('Independent result audit failed')
    write_json(STUDY/'audit-terminal.json', {'status': 'passed', 'completed_utc': now(),
        'audit_sha256': sha256(STUDY/'result-audit.json'), 'all_audit_children_exited': True,
        'final_test_queries_used': False})


if __name__ == '__main__':
    try:
        run()
    except BaseException as exc:
        if not (STUDY/'audit-terminal.json').exists():
            write_json(STUDY/'audit-terminal.json', {'status': 'incomplete', 'error': repr(exc), 'utc': now()})
        raise
