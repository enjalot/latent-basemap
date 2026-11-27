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
    original = C / 'affinity-sampler-gpu-v1'
    old_window = read(original / 'gpu-window.json')
    if read(original / 'terminal.json')['status'] != 'incomplete':
        raise ValueError('Original failed attempt unavailable')
    if (STUDY / 'gpu-window.json').exists():
        raise FileExistsError('No automatic retry')
    if time.time() >= old_window['deadline_timestamp']:
        raise TimeoutError('Original900-second window expired')
    write_json(STUDY / 'gpu-window.json', {**old_window, 'recovery_created_utc': now(),
        'original_window_sha256': sha256(original / 'gpu-window.json'),
        'contract_sha256': sha256(STUDY / 'contract.json'),
        'window_policy': 'Same original start and deadline; no extension'})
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
