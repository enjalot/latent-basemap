"""Project deferred original baselines after the already queued GPU qualification."""
import os
from pathlib import Path
import signal
import subprocess
import time
from deferred_density_common import (C, STUDY, PANEL, read, now, guard, qualify,
    sha256, write_json, live)

PYTHON = '/home/enjalot/code/latent-basemap/.venv/bin/python'
ACTIVE = None


def terminate():
    if ACTIVE is not None and ACTIVE.poll() is None:
        ACTIVE.terminate()
        try:
            ACTIVE.wait(timeout=20)
        except subprocess.TimeoutExpired:
            ACTIVE.kill()
            ACTIVE.wait(timeout=20)


def run():
    global ACTIVE
    plan = qualify()
    if (STUDY/'window.json').exists() or (STUDY/'terminal.json').exists():
        raise FileExistsError('Previous execution exists')
    prior = C/'affinity-sampler-gpu-v2'
    while True:
        guard()
        launch = read(prior/'launch.json')
        progress = read(prior/'controller-progress.json')
        pids = [launch['pid']]
        if progress.get('worker_pid'):
            pids.append(progress['worker_pid'])
        running = [p for p in pids if live(p)]
        if (prior/'terminal.json').exists() and not running:
            break
        write_json(STUDY/'controller-progress.json', {'status': 'waiting_for_affinity_qualification_exit',
            'pid': os.getpid(), 'live_prerequisite_pids': running, 'updated_utc': now()})
        time.sleep(5)
    original = C/'deferred-native-density-v1'
    original_window = read(original/'window.json')
    entered = original_window['started_timestamp']
    deadline = original_window['deadline_timestamp']
    projection_deadline = min(time.time()+600, deadline-180)
    if projection_deadline-time.time() < 60:
        raise RuntimeError('Insufficient remaining original program time')
    write_json(STUDY/'window.json', {'created_utc': now(), 'started_timestamp': entered,
        'recovery_started_timestamp': time.time(), 'projection_deadline_timestamp': projection_deadline,
        'deadline_timestamp': deadline, 'original_window_sha256': sha256(original/'window.json'),
        'contract_sha256': sha256(STUDY/'contract.json'),
        'prerequisite_terminal_sha256': sha256(prior/'terminal.json'),
        'all_prerequisite_processes_exited': True,
        'window_policy': 'Original1200-second overall deadline retained; explicit recovery repartitions remaining time, preserves failed import attempt'})
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    with (STUDY/'projection.log').open('x') as log:
        ACTIVE = subprocess.Popen([PYTHON, '-u', str(Path(__file__).with_name('project_deferred_density.py'))],
                                  env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while ACTIVE.poll() is None:
                guard(projection_deadline)
                write_json(STUDY/'controller-progress.json', {'status': 'projecting', 'pid': os.getpid(),
                    'worker_pid': ACTIVE.pid, 'updated_utc': now()})
                time.sleep(2)
        finally:
            terminate()
    if ACTIVE.returncode or not (STUDY/'projection-complete.json').exists():
        raise RuntimeError('Deferred projection failed')
    # The original frozen scorer already watches these registered endpoints.
    while not all((PANEL/'maps'/endpoint/'score.json').exists() for endpoint in plan['endpoints']):
        guard(deadline-60)
        progress = read(PANEL/'scoring-progress.json')
        if not live(progress['pid']) or any(endpoint in progress['failures'] for endpoint in plan['endpoints']):
            raise RuntimeError('Original density scorer is unavailable or rejected an endpoint')
        write_json(STUDY/'controller-progress.json', {'status': 'waiting_for_original_scorer',
            'pid': os.getpid(), 'scorer_pid': progress['pid'], 'updated_utc': now()})
        time.sleep(5)
    audit_env = dict(env, CUDA_VISIBLE_DEVICES='')
    with (STUDY/'audit.log').open('x') as log:
        ACTIVE = subprocess.Popen([PYTHON, '-u', str(Path(__file__).with_name('audit_deferred_density.py'))],
                                  env=audit_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while ACTIVE.poll() is None:
                guard(deadline)
                time.sleep(2)
        finally:
            terminate()
    if ACTIVE.returncode or read(STUDY/'result-audit.json')['status'] != 'passed':
        raise RuntimeError('Deferred density audit failed')
    write_json(STUDY/'terminal.json', {'status': 'complete', 'completed_utc': now(),
        'observed_seconds': time.time()-entered, 'audit_sha256': sha256(STUDY/'result-audit.json'),
        'all_children_exited': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Controller interrupted')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        run()
    except BaseException as exc:
        terminate()
        if not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json', {'status': 'incomplete', 'error': repr(exc), 'utc': now()})
        raise
