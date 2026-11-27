"""Wait for real training completion, then run bounded projection and scoring."""
import os
from pathlib import Path
import signal
import subprocess
import time
from normalization_density_common import (C, STUDY, NORMAL, read, write_json,
    sha256, qualify_code, qualify_models, guard, now)

PYTHON = '/home/enjalot/code/latent-basemap/.venv/bin/python'
ACTIVE = None


def stop_child():
    global ACTIVE
    if ACTIVE is not None and ACTIVE.poll() is None:
        os.killpg(ACTIVE.pid, signal.SIGTERM)
        try:
            ACTIVE.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(ACTIVE.pid, signal.SIGKILL)
            ACTIVE.wait(timeout=20)


def stage(name, filename, cap, cpu=False):
    global ACTIVE
    environment = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    if cpu:
        environment['CUDA_VISIBLE_DEVICES'] = ''
    started = time.monotonic()
    with (STUDY / f'{name}.log').open('x') as log:
        ACTIVE = subprocess.Popen([PYTHON, str(Path(__file__).with_name(filename))],
            env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while ACTIVE.poll() is None:
                guard(started, cap)
                write_json(STUDY / 'progress.json', {'status': 'running', 'stage': name,
                    'pid': os.getpid(), 'child_pid': ACTIVE.pid, 'seconds': time.monotonic()-started,
                    'updated_utc': now()})
                time.sleep(2)
            result = {'stage': name, 'pid': ACTIVE.pid, 'returncode': ACTIVE.returncode,
                      'observed_seconds': time.monotonic()-started}
            if ACTIVE.returncode:
                raise RuntimeError(f'{name} returned {ACTIVE.returncode}')
            return result
        finally:
            stop_child()


def run():
    plan = qualify_code()
    terminal = C / 'normalization-runtime-recovery-v1/gpu-queue-terminal.json'
    while True:
        guard()
        if terminal.exists():
            completed = read(terminal)
            if completed['reason'] != 'all_production_stages_complete' or completed.get('failures'):
                raise RuntimeError('Original normalization training queue ended incompletely')
            progress = read(C / 'normalization-runtime-recovery-v1/progress.json')
            children = {name: child for name, child in progress['children'].items() if name != 'score-watch'}
            if any(child['returncode'] not in (None, 0) for child in children.values()):
                raise RuntimeError('A GPU stage exited unsuccessfully')
            exited = all(child['returncode'] == 0 for child in children.values())
            if exited and (NORMAL / 'comparison.json').exists():
                break
            scorer = progress['children'].get('score-watch', {})
            if scorer.get('returncode') is not None and not (NORMAL / 'comparison.json').exists():
                raise RuntimeError('Original scorer exited without comparison')
        write_json(STUDY / 'progress.json', {'status': 'waiting_for_final_normalization',
            'pid': os.getpid(), 'updated_utc': now(), 'training_deadline_extended': False})
        time.sleep(5)
    inputs = qualify_models()
    if (STUDY / 'input-admission.json').exists():
        raise FileExistsError('Input admission already exists; do not overwrite an attempt')
    write_json(STUDY / 'input-admission.json', {'status': 'passed', 'admitted_utc': now(),
        'model_inputs_sha256': inputs, 'gpu_queue_terminal_sha256': sha256(terminal),
        'observed_gpu_children_exited': children, 'contract_sha256': sha256(STUDY / 'contract.json'),
        'execution_sha256': sha256(STUDY / 'execution.json'), 'actual_gpu_process_check': 'GpuLease at projection admission'})
    stages = [stage('projection', 'project_normalization_density.py', plan['gpu_projection_elapsed_cap_seconds'])]
    stages.append(stage('scoring', 'score_normalization_density.py', plan['cpu_scoring_elapsed_cap_seconds'], cpu=True))
    if read(STUDY / 'scoring-complete.json')['status'] != 'complete':
        raise RuntimeError('Scoring process exited without completion')
    write_json(STUDY / 'terminal.json', {'status': 'complete', 'stages': stages,
        'completed_utc': now(), 'comparison_sha256': sha256(STUDY / 'comparison.json')})
    write_json(STUDY / 'progress.json', {'status': 'complete', 'pid': os.getpid(), 'updated_utc': now()})


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('Controller interrupted; outputs retained')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run()
    except Exception as exc:
        stop_child()
        write_json(STUDY / 'terminal.json', {'status': 'incomplete', 'error': repr(exc), 'completed_utc': now()})
        write_json(STUDY / 'progress.json', {'status': 'incomplete', 'error': repr(exc),
            'pid': os.getpid(), 'updated_utc': now()})
        raise
