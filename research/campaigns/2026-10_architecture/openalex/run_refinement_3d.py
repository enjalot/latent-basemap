"""Run the prepared CPU refinement after predecessor completion and review."""
import signal
import subprocess
from refinement_3d_common import *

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
    if any((STUDY/name).exists() for name in ['window.json', 'terminal.json']):
        raise FileExistsError('Preserve previous CPU window')
    plan = qualify(False); decision = require_decision()
    guard()
    if time.time()+plan['program_window_seconds'] > 1792283127:
        raise TimeoutError('Insufficient remaining campaign time')
    created = time.time()
    w = {'created_utc': now(), 'start_timestamp': created,
        'fit_deadline_timestamp': created+plan['fit_window_seconds'],
        'deadline_timestamp': created+plan['program_window_seconds'], 'controller': identity(os.getpid()),
        'contract_sha256': sha256(STUDY/'contract.json'), 'decision_sha256': sha256(STUDY/'decision.json')}
    write_json(STUDY/'window.json', w); OWN_WINDOW = True
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='16',
        OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    jobs = []
    def launch(name, executable, script, deadline, threads):
        global CHILD
        guard(deadline); started = time.monotonic()
        env = dict(environment, OMP_NUM_THREADS=str(threads))
        with (STUDY/f'{name}.log').open('x') as log:
            CHILD = subprocess.Popen([str(executable), '-u', str(CODE/script)], env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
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
            raise RuntimeError('Refinement stage failed: '+name)
    launch('fit', C/'tsne-env/bin/python', 'fit_refinement_3d.py', w['fit_deadline_timestamp'], 16)
    assert read(STUDY/'fit/terminal.json')['status'] == 'complete'
    launch('score-and-audit', '/home/enjalot/code/latent-basemap/.venv/bin/python', 'score_refinement_3d.py', w['deadline_timestamp'], 4)
    assert read(STUDY/'result-audit.json')['status'] == 'passed'
    launch('render', '/home/enjalot/code/latent-basemap/.venv/bin/python', 'render_refinement_3d.py', w['deadline_timestamp'], 1)
    write_json(STUDY/'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'audit_sha256': sha256(STUDY/'result-audit.json'),
        'jobs': jobs, 'all_children_exited': True, 'seconds': time.time()-created,
        'no_automatic_further_extension': True, 'GPU_used': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('CPU refinement interrupted')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        run()
    except BaseException as error:
        stop_child()
        if OWN_WINDOW and not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json', {'status': 'incomplete', 'error': repr(error), 'completed_utc': now(),
                'all_started_children_exited': CHILD is None or CHILD.poll() is not None})
        raise
