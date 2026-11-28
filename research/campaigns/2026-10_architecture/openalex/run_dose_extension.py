"""Execute only after a recorded post-attraction decision; no automatic1M run."""
import signal
import subprocess
from dose_extension_common import *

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
        raise FileExistsError('Preserve the original execution window')
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
        raise ValueError('Controller was launched in a CPU-only environment')
    # This must precede branch mutation, window creation and any GPU child launch.
    plan = qualify(False); decision = require_decision(plan)
    elapsed = sum(read(parent(d)/'complete.json')['fit_seconds'] for d in [2, 3])
    forecast = 1.2*elapsed+600
    resource_check()
    assert forecast <= plan['fit_window_seconds']
    if time.time()+plan['program_window_seconds'] > 1792283127:
        raise TimeoutError('Insufficient campaign time for the complete bounded segment')
    created = time.time()
    write_json(STUDY/'admission.json', {'status': 'admitted', 'created_utc': now(),
        'decision_sha256': sha256(STUDY/'decision.json'), 'contract_sha256': sha256(STUDY/'contract.json'),
        'predicted_two_head_fit_seconds': elapsed, 'forecast_with_headroom_seconds': forecast,
        'target_total_updates': 400000, 'no_automatic_further_extension': True})
    window = {'created_utc': now(), 'start_timestamp': created,
        'fit_deadline_timestamp': created+plan['fit_window_seconds'],
        'deadline_timestamp': created+plan['program_window_seconds'],
        'controller': identity(os.getpid()), 'contract_sha256': sha256(STUDY/'contract.json'),
        'decision_sha256': sha256(STUDY/'decision.json'), 'admission_sha256': sha256(STUDY/'admission.json')}
    write_json(STUDY/'window.json', window)
    OWN_WINDOW = True
    qualify(True)
    jobs = []
    environment = dict(os.environ, PYTHONPATH='/home/enjalot/code/latent-basemap',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
    def launch(name, script, args, deadline, cpu=False):
        global CHILD
        resource_check(deadline)
        env = dict(environment, CUDA_VISIBLE_DEVICES='') if cpu else environment
        start = time.monotonic()
        with (STUDY/f'{name}.log').open('x') as log:
            CHILD = subprocess.Popen([str(Path('/home/enjalot/code/latent-basemap/.venv/bin/python')),
                '-u', str(script), *args], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while CHILD.poll() is None:
                    resource_check(deadline)
                    write_json(STUDY/'progress.json', {'status': 'running', 'stage': name,
                        'pid': os.getpid(), 'worker_pid': CHILD.pid, 'updated_utc': now(), 'completed_jobs': jobs})
                    time.sleep(2)
            finally:
                stop_child()
        jobs.append({'stage': name, 'pid': CHILD.pid, 'returncode': CHILD.returncode,
                     'observed_seconds': time.monotonic()-start})
        if CHILD.returncode:
            raise RuntimeError('Continuation stage failed: '+name)
    for dimension in [2, 3]:
        resource_check(window['fit_deadline_timestamp'])
        source, target = parent(dimension), branch(dimension)
        target.mkdir(exist_ok=False)
        # The frozen trainer uses atomic replacement for rolling checkpoint writes.
        # This hardlink begins with exactly the immutable300K bytes; later writes
        # replace the branch directory entry and cannot modify the source inode.
        os.link(source/'checkpoint.pt', target/'checkpoint.pt')
        checked(target/'checkpoint.pt', read(source/'complete.json')['files']['checkpoint.pt'])
        write_json(target/'contract.json', read(source.parent/'contract.json'))
        write_json(target/'branch-provenance.json', {'status': 'seeded_from_immutable_parent',
            'parent': str(source), 'checkpoint_sha256': sha256(target/'checkpoint.pt'),
            'extension_contract_sha256': sha256(STUDY/'contract.json'),
            'decision_sha256': sha256(STUDY/'decision.json'), 'initial_total_updates': 300000,
            'rolling301620_checkpoint_used': False})
        launch(f'fit-{dimension}d', FROZEN/'campaign_dose.py',
               ['--dimension', str(dimension), '--target', '400000', '--name', target.name], window['fit_deadline_timestamp'])
        result = read(target/'u0400000/complete.json')
        assert result['completed_total'] == 400000 and result['segment_start_updates'] == 300000
        checked(source/'checkpoint.pt', read(source/'complete.json')['files']['checkpoint.pt'])
        launch(f'project-{dimension}d', CODE/'project_dose_extension.py',
               ['--dimension', str(dimension)], window['fit_deadline_timestamp'])
    write_json(STUDY/'gpu-terminal.json', {'status': 'complete', 'all_children_exited': True,
        'completed_utc': now(), 'jobs': jobs, 'final_test_queries_used': False})
    launch('score-and-audit', CODE/'score_dose_extension.py', [], window['deadline_timestamp'], cpu=True)
    assert read(STUDY/'result-audit.json')['status'] == 'passed'
    launch('render', CODE/'render_dose_extension.py', [], window['deadline_timestamp'], cpu=True)
    write_json(STUDY/'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
        'jobs': jobs, 'all_children_exited': True, 'summary_sha256': sha256(STUDY/'summary.json'),
        'audit_sha256': sha256(STUDY/'result-audit.json'), 'seconds': time.time()-created,
        'no_automatic_further_extension': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupted(*_):
        raise InterruptedError('Continuation controller interrupted')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        run()
    except BaseException as error:
        stop_child()
        # Missing admission is a refusal, not a started scientific failure.
        if OWN_WINDOW and not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json', {'status': 'incomplete', 'error': repr(error),
                'completed_utc': now(), 'all_started_children_exited': CHILD is None or CHILD.poll() is not None})
        raise
