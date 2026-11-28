"""Admit and run the prospective eight-fit attraction comparison within one window."""
import os
from pathlib import Path
import signal
import subprocess
import time

from affinity_study_common import (C, STUDY, CUDA_STUDY, read, now, sha256, write_json,
    qualified_code, qualified_inputs, qualified_cuda, resource_check, cases, case_name)

PYTHON = '/home/enjalot/code/latent-basemap/.venv/bin/python'
GPU = None
SCORER = None


def live(pid):
    path = Path(f'/proc/{pid}/stat')
    try:
        return path.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def stop_child(process):
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=20)


def wait_prior():
    prior = C/'deferred-native-density-v2'
    while True:
        resource_check()
        launch = read(prior/'launch.json')
        progress = read(prior/'controller-progress.json')
        pids = [launch['pid']]
        if progress.get('worker_pid'):
            pids.append(progress['worker_pid'])
        running = [pid for pid in pids if live(pid)]
        if (prior/'terminal.json').exists() and not running:
            return prior/'terminal.json'
        write_json(STUDY/'controller-progress.json', {'status': 'waiting_for_prior_GPU_queue_exit',
            'pid': os.getpid(), 'live_prerequisite_pids': running, 'updated_utc': now()})
        time.sleep(5)


def admit(plan, previous):
    entered = time.time()
    qualified_inputs(plan, lambda: resource_check(entered+plan['gpu_fit_cap_seconds']))
    cuda = qualified_cuda(plan)
    fit_prediction = 0.
    per_dimension = {}
    for dimension in [2, 3]:
        name = f"{plan['recipe']}-{dimension}d-k300-weighted"
        measured = cuda['timing_cases'][name]
        if measured['successful_updates'] != 2048 or measured['completed_total'] != 202176:
            raise ValueError('Unexpected full-residency timing probe')
        rate = measured['successful_updates']/measured['seconds']
        if not 0 < rate < 1000:
            raise ValueError('Invalid measured update rate')
        per_dimension[str(dimension)] = {'weighted300_updates_per_second': rate,
                                         'four100K_fits_seconds_at_that_rate': 400000/rate}
        fit_prediction += 400000/rate
    forecast = plan['timing_multiplier']*fit_prediction + plan['setup_checkpoint_allowance_seconds']
    enough = 1792283127-entered >= plan['program_cap_seconds']
    admitted = forecast <= plan['gpu_fit_cap_seconds'] and enough
    result = {'status': 'passed' if admitted else 'rejected', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'),
        'cuda_complete_sha256': sha256(CUDA_STUDY/'complete.json'),
        'prior_terminal_sha256': sha256(previous), 'prior_terminal_status': read(previous)['status'],
        'prior_processes_exited': True, 'per_dimension': per_dimension,
        'measured_rate_fit_prediction_seconds': fit_prediction, 'budgeted_forecast_seconds': forecast,
        'gpu_fit_cap_seconds': plan['gpu_fit_cap_seconds'], 'program_cap_seconds': plan['program_cap_seconds'],
        'enough_campaign_time_for_full_registered_window': enough,
        'input_verification_seconds': time.time()-entered,
        'qualification_scope': 'Weighted300 timing extrapolation plus margin; not a guarantee for every variant.'}
    write_json(STUDY/'admission.json', result)
    if not admitted:
        raise RuntimeError('Prospective attraction fits fail runtime admission; no fit started')
    window = {'created_utc': now(), 'start_timestamp': entered,
        'fit_deadline_timestamp': entered+plan['gpu_fit_cap_seconds'],
        'deadline_timestamp': entered+plan['program_cap_seconds'],
        'admission_sha256': sha256(STUDY/'admission.json'),
        'scope': 'One window including input verification, all eight fits, checkpointing and scoring; never reset.'}
    write_json(STUDY/'window.json', window)
    return window


def run():
    global GPU, SCORER
    plan = qualified_code()
    if any((STUDY/name).exists() for name in ['admission.json', 'window.json', 'terminal.json']):
        raise FileExistsError('Preserve previous admission or execution; no automatic retry')
    previous = wait_prior()
    window = admit(plan, previous)
    environment = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    jobs = []
    with (STUDY/'scorer.log').open('x') as score_log:
        SCORER = subprocess.Popen([PYTHON, '-u', str(Path(__file__).with_name('score_affinity_study.py'))],
            env=dict(environment, CUDA_VISIBLE_DEVICES=''), stdout=score_log,
            stderr=subprocess.STDOUT, start_new_session=True)
        for dimension, width, weighted in cases():
            resource_check(window['fit_deadline_timestamp'])
            if SCORER.poll() is not None:
                raise RuntimeError('Scorer exited before the complete training family')
            name = case_name(dimension, width, weighted)
            arguments = [PYTHON, '-u', str(Path(__file__).with_name('train_affinity_study.py')),
                         '--dimension', str(dimension), '--width', str(width)]
            if weighted:
                arguments.append('--weighted')
            began = time.monotonic()
            with (STUDY/f'fit-{name}.log').open('x') as log:
                GPU = subprocess.Popen(arguments, env=environment, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    while GPU.poll() is None:
                        resource_check(window['fit_deadline_timestamp'])
                        if SCORER.poll() is not None and SCORER.returncode:
                            raise RuntimeError('Scoring failed; stop further training and preserve all states')
                        write_json(STUDY/'controller-progress.json', {'status': 'training',
                            'pid': os.getpid(), 'worker_pid': GPU.pid, 'scorer_pid': SCORER.pid,
                            'stage': name, 'completed_jobs': jobs, 'updated_utc': now()})
                        time.sleep(2)
                finally:
                    stop_child(GPU)
            if GPU.returncode or not (STUDY/'fits'/name/'complete.json').exists():
                raise RuntimeError(f'Attraction fit {name} ended incompletely')
            if read(STUDY/'fits'/name/'complete.json')['completed_total'] != 300000:
                raise ValueError('Wrong completed fit dose')
            jobs.append({'name': name, 'pid': GPU.pid, 'returncode': GPU.returncode,
                         'observed_seconds': time.monotonic()-began,
                         'complete_sha256': sha256(STUDY/'fits'/name/'complete.json')})
        write_json(STUDY/'gpu-terminal.json', {'status': 'complete', 'completed_utc': now(),
            'jobs': jobs, 'all_GPU_children_exited': True, 'final_test_queries_used': False})
        score_deadline = min(window['deadline_timestamp'], time.time()+plan['scoring_completion_grace_seconds'])
        while SCORER.poll() is None:
            resource_check(score_deadline)
            write_json(STUDY/'controller-progress.json', {'status': 'waiting_for_final_comparison',
                'pid': os.getpid(), 'scorer_pid': SCORER.pid, 'completed_jobs': jobs, 'updated_utc': now()})
            time.sleep(2)
    if SCORER.returncode or not (STUDY/'scoring-complete.json').exists():
        raise RuntimeError('Attraction comparison incomplete')
    checked_score = read(STUDY/'scoring-complete.json')
    if checked_score['status'] != 'complete' or checked_score['comparison_sha256'] != sha256(STUDY/'comparison.json'):
        raise ValueError('Final comparison binding mismatch')
    write_json(STUDY/'terminal.json', {'status': 'complete', 'completed_utc': now(),
        'all_children_exited': True, 'jobs': jobs, 'scorer_pid': SCORER.pid,
        'comparison_sha256': sha256(STUDY/'comparison.json'),
        'scientific_status': 'scored_pending_independent_result_audit',
        'elapsed_seconds_since_admission': time.time()-window['start_timestamp'],
        'final_test_queries_used': False})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Attraction supervisor interrupted')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run()
    except BaseException as exc:
        stop_child(GPU)
        stop_child(SCORER)
        if not (STUDY/'gpu-terminal.json').exists():
            write_json(STUDY/'gpu-terminal.json', {'status': 'incomplete', 'error': repr(exc), 'completed_utc': now()})
        if not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json', {'status': 'incomplete', 'error': repr(exc), 'completed_utc': now()})
        raise
