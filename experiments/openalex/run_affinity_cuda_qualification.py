"""Queue one bounded GPU qualification after the current normalization studies."""
import os
from pathlib import Path
import signal
import subprocess
import time
from affinity_cuda_common import C, STUDY, read, write_json, qualify_code, guard, now, sha256

ACTIVE = None


def terminate():
    if ACTIVE is not None and ACTIVE.poll() is None:
        os.killpg(ACTIVE.pid, signal.SIGTERM)
        try:
            ACTIVE.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(ACTIVE.pid, signal.SIGKILL)
            ACTIVE.wait(timeout=20)


def run():
    global ACTIVE
    qualify_code()
    recovery_terminal = C / 'normalization-runtime-recovery-v1/gpu-queue-terminal.json'
    density_terminal = C / 'normalization-density-v1/terminal.json'
    while True:
        guard()
        if recovery_terminal.exists():
            original = read(recovery_terminal)
            if original['reason'] != 'all_production_stages_complete' or original.get('failures'):
                raise RuntimeError('Current normalization GPU queue ended incompletely')
            if density_terminal.exists():
                break
        write_json(STUDY / 'controller-progress.json', {'status': 'waiting_for_normalization_and_density',
            'pid': os.getpid(), 'updated_utc': now()})
        time.sleep(5)
    guard()
    if (STUDY / 'gpu-window.json').exists():
        raise FileExistsError('Qualification GPU window already exists; no automatic retry')
    start = time.time()
    write_json(STUDY / 'gpu-window.json', {'status': 'admitted', 'created_utc': now(),
        'start_timestamp': start, 'deadline_timestamp': min(start+900, 1792283127),
        'normalization_terminal_sha256': sha256(recovery_terminal),
        'density_terminal_sha256': sha256(density_terminal),
        'density_status': read(density_terminal)['status'], 'actual_GPU_process_admission': 'GpuLease',
        'contract_sha256': sha256(STUDY / 'contract.json')})
    environment = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    started = time.monotonic()
    with (STUDY / 'worker.log').open('x') as log:
        ACTIVE = subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python',
            str(Path(__file__).with_name('qualify_affinity_cuda.py'))], env=environment,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while ACTIVE.poll() is None:
                guard(started)
                write_json(STUDY / 'controller-progress.json', {'status': 'running_qualification',
                    'pid': os.getpid(), 'worker_pid': ACTIVE.pid, 'seconds': time.monotonic()-started,
                    'updated_utc': now()})
                time.sleep(2)
        finally:
            terminate()
    if ACTIVE.returncode or not (STUDY / 'complete.json').exists() or read(STUDY / 'complete.json')['status'] != 'passed':
        raise RuntimeError(f'Qualification worker returned {ACTIVE.returncode}')
    write_json(STUDY / 'terminal.json', {'status': 'complete', 'completed_utc': now(),
        'worker_pid': ACTIVE.pid, 'returncode': ACTIVE.returncode,
        'observed_seconds': time.monotonic()-started, 'complete_sha256': sha256(STUDY / 'complete.json')})
    write_json(STUDY / 'controller-progress.json', {'status': 'complete', 'pid': os.getpid(), 'updated_utc': now()})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Qualification controller interrupted')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run()
    except Exception as exc:
        terminate()
        write_json(STUDY / 'terminal.json', {'status': 'incomplete', 'error': repr(exc), 'completed_utc': now()})
        write_json(STUDY / 'controller-progress.json', {'status': 'incomplete', 'error': repr(exc),
            'pid': os.getpid(), 'updated_utc': now()})
        raise
