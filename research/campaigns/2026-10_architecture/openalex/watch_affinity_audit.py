"""Run the independent audit after actual attraction-controller and child exit."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'affinity-training-code-v1'))
from affinity_study_common import STUDY, read, now, checked, sha256, write_json, resource_check
from audit_affinity_result import qualify_auditor

CHILD = None


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=20)
        except subprocess.TimeoutExpired:
            CHILD.kill()
            CHILD.wait(timeout=20)


def run():
    global CHILD
    execution = qualify_auditor()
    checked(STUDY/'launch.json', execution['target_launch_sha256'])
    parent_pid = read(STUDY/'launch.json')['pid']
    while True:
        deadline = read(STUDY/'window.json')['deadline_timestamp']
        resource_check(deadline, cpu_rss_gib=8)
        progress = read(STUDY/'controller-progress.json')
        assert progress['pid'] == parent_pid
        pids = [parent_pid] + [progress[key] for key in ['worker_pid', 'scorer_pid'] if progress.get(key)]
        running = [pid for pid in pids if live(pid)]
        if (STUDY/'terminal.json').exists() and not running:
            break
        if not live(parent_pid) and not (STUDY/'terminal.json').exists():
            raise RuntimeError('Attraction controller disappeared without a terminal receipt')
        write_json(STUDY/'audit-progress.json', {'status': 'waiting_for_complete_family',
            'pid': os.getpid(), 'live_target_pids': running, 'updated_utc': now()})
        time.sleep(5)
    terminal = read(STUDY/'terminal.json')
    if terminal['status'] != 'complete' or not (STUDY/'comparison.json').exists():
        write_json(STUDY/'audit-terminal.json', {'status': 'no_complete_final_family',
            'completed_utc': now(), 'target_terminal_sha256': sha256(STUDY/'terminal.json'),
            'partial_outputs_retained': True})
        return
    deadline = min(time.time()+execution['maximum_seconds'], deadline)
    resource_check(deadline, cpu_rss_gib=8)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
    with (STUDY/'result-audit.log').open('x') as log:
        CHILD = subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-u',
            str(Path(__file__).with_name('audit_affinity_result.py'))], env=environment,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while CHILD.poll() is None:
                resource_check(deadline, cpu_rss_gib=8)
                write_json(STUDY/'audit-progress.json', {'status': 'auditing', 'pid': os.getpid(),
                    'worker_pid': CHILD.pid, 'updated_utc': now()})
                time.sleep(2)
        finally:
            stop_child()
    if CHILD.returncode or not (STUDY/'result-audit.json').exists():
        raise RuntimeError('Attraction result audit failed')
    assert read(STUDY/'result-audit.json')['status'] == 'passed'
    write_json(STUDY/'audit-terminal.json', {'status': 'passed', 'completed_utc': now(),
        'result_audit_sha256': sha256(STUDY/'result-audit.json'), 'all_audit_children_exited': True,
        'final_test_queries_used': False})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Audit watcher interrupted')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        run()
    except BaseException as exc:
        stop_child()
        if not (STUDY/'audit-terminal.json').exists():
            write_json(STUDY/'audit-terminal.json', {'status': 'incomplete', 'error': repr(exc), 'utc': now()})
        raise
