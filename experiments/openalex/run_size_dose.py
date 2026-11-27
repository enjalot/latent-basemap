"""Bounded matched-size study; explicit post-400K evidence review is required."""
import signal
import subprocess
from size_dose_common import *

CHILD = None
OWN_WINDOW = False


def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=45)
        except subprocess.TimeoutExpired:
            CHILD.kill(); CHILD.wait()


def run():
    global OWN_WINDOW
    if any((STUDY/name).exists() for name in ['window.json', 'admission.json', 'terminal.json']):
        raise FileExistsError('Preserve prior admission and execution')
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
        raise ValueError('GPU controller needs visible CUDA')
    plan = qualify(False); decision = require_decision()
    guard()
    forecast = read(C/'size-dose-feasibility-v1/complete.json')['forecast_with_20percent_margin_and_600seconds']
    assert forecast <= plan['fit_window_seconds']
    if time.time()+plan['program_window_seconds'] > 1792283127:
        raise TimeoutError('Insufficient campaign time for bounded study')
    created = time.time()
    write_json(STUDY/'admission.json', {'status': 'admitted', 'created_utc': now(),
        'decision_sha256': sha256(STUDY/'decision.json'), 'contract_sha256': sha256(STUDY/'contract.json'),
        'historical_forecast_with_headroom_seconds': forecast,
        'qualification_required_before_production_fits': True, 'no_automatic_further_extension': True})
    window = {'created_utc': now(), 'start_timestamp': created,
        'fit_deadline_timestamp': created+plan['fit_window_seconds'],
        'deadline_timestamp': created+plan['program_window_seconds'], 'controller': identity(os.getpid()),
        'contract_sha256': sha256(STUDY/'contract.json'), 'admission_sha256': sha256(STUDY/'admission.json')}
    write_json(STUDY/'window.json', window); OWN_WINDOW = True
    jobs = []
    environment = dict(os.environ, PYTHONPATH='/home/enjalot/code/latent-basemap',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
    def launch(name, script, args, deadline, cpu=False):
        global CHILD
        guard(deadline); started = time.monotonic()
        env = dict(environment, CUDA_VISIBLE_DEVICES='') if cpu else environment
        with (STUDY/f'{name}.log').open('x') as log:
            CHILD = subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-u', str(CODE/script), *args],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while CHILD.poll() is None:
                    guard(deadline)
                    write_json(STUDY/'progress.json', {'status': 'running', 'stage': name, 'pid': os.getpid(),
                        'worker_pid': CHILD.pid, 'updated_utc': now(), 'completed_jobs': jobs})
                    time.sleep(2)
            finally:
                stop_child()
        jobs.append({'stage': name, 'pid': CHILD.pid, 'returncode': CHILD.returncode,
                     'observed_seconds': time.monotonic()-started})
        if CHILD.returncode:
            raise RuntimeError('Matched-size stage failed: '+name)
    launch('qualification', 'qualify_size_dose_cuda.py', [], min(created+plan['qualification_seconds'], window['fit_deadline_timestamp']))
    qualification = read(STUDY/'cuda-qualification.json')
    assert qualification['status'] == 'passed'
    forecast = qualification['forecast_with_20percent_and_600seconds']
    if time.time()+forecast > window['fit_deadline_timestamp']:
        raise TimeoutError('Fresh measured fit rate does not fit the remaining registered window')
    write_json(STUDY/'fit-admission.json', {'status': 'admitted', 'created_utc': now(),
        'cuda_qualification_sha256': sha256(STUDY/'cuda-qualification.json'),
        'forecast_with_headroom_seconds': forecast, 'window_sha256': sha256(STUDY/'window.json')})
    launch('control-projections', 'project_size_dose_controls.py', [], window['fit_deadline_timestamp'])
    for target in DOSES:
        for d in [2, 3]:
            launch(f'fit-{d}d-{target}', 'train_size_dose.py', ['--dimension', str(d), '--target', str(target)],
                   window['fit_deadline_timestamp'])
            assert read(snapshot(d, target)/'complete.json')['completed_total'] == target
    write_json(STUDY/'gpu-terminal.json', {'status': 'complete', 'completed_utc': now(),
        'jobs': jobs, 'all_children_exited': True, 'final_test_queries_used': False})
    launch('score-and-audit', 'score_size_dose.py', [], window['deadline_timestamp'], cpu=True)
    assert read(STUDY/'result-audit.json')['status'] == 'passed'
    launch('render', 'render_size_dose.py', [], window['deadline_timestamp'], cpu=True)
    write_json(STUDY/'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'audit_sha256': sha256(STUDY/'result-audit.json'),
        'jobs': jobs, 'all_children_exited': True, 'seconds': time.time()-created,
        'no_automatic_further_extension': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('Matched-size controller interrupted')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        run()
    except BaseException as error:
        stop_child()
        if OWN_WINDOW and not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json', {'status': 'incomplete', 'error': repr(error), 'completed_utc': now(),
                'all_started_children_exited': CHILD is None or CHILD.poll() is not None})
        raise
