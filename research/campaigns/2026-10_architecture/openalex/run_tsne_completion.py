"""Admit a separate continuation only after terminal review and CPU queue exit."""
import signal
import subprocess
from tsne_completion_common import *

MAIN = '/home/enjalot/code/latent-basemap/.venv/bin/python'
TSNE = str(C/'tsne-env/bin/python')


def run():
    plan = qualified(inputs=False)
    # Refuse missing review before creating an execution window or fit artifact.
    decision = reviewed_parent(plan)
    if (STUDY/'window.json').exists() or (STUDY/'terminal.json').exists():
        raise FileExistsError('Preserve previous continuation attempt')
    while True:
        if time.time() >= DEADLINE:
            raise TimeoutError('Campaign ended while queued')
        active = [token for token in plan['native_init_processes'] if still_live(token)]
        progress = read(INIT/'controller-progress.json')
        child = process_token(progress.get('child_pid', -1))
        if not active and child is None:
            break
        write_json(STUDY/'controller-progress.json', {'status': 'waiting_for_native_init_exit',
            'pid': os.getpid(), 'active_prerequisites': active, 'child': child, 'updated_utc': now()})
        time.sleep(5)
    assert (INIT/'terminal.json').exists() or (INIT/'controller-error-v2.json').exists()
    qualified(); reviewed_parent(plan)
    entered = time.time()
    if DEADLINE-entered < 9000:
        raise TimeoutError('Insufficient campaign time for the declared program window')
    disk_guard(ROOT, 25*2**30)
    write_json(STUDY/'window.json', {'status': 'started', 'created_utc': now(), 'pid': os.getpid(),
        'start_timestamp': entered, 'fit_deadline_timestamp': entered+7200,
        'deadline_timestamp': entered+9000, 'contract_sha256': sha256(STUDY/'contract.json'),
        'decision_sha256': sha256(STUDY/'decision.json'),
        'prerequisite_evidence_sha256': {str(INIT/name): sha256(INIT/name) for name in
            ['terminal.json', 'controller-error-v2.json', 'summary.json', 'result-audit.json', 'audit-error.json']
            if (INIT/name).exists()}, 'all_prerequisite_processes_exited': True})
    stages, active_child, interrupted = [], None, False
    def stop(*_):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        for stage, interpreter, script, args in [
            ('qualify', TSNE, 'fit_tsne_completion.py', ['--stage', 'qualify']),
            ('fit', TSNE, 'fit_tsne_completion.py', ['--stage', 'fit']),
            ('audit-state', TSNE, 'audit_tsne_completion.py', ['--state']),
            ('score', MAIN, 'score_tsne_completion.py', []),
            ('render', MAIN, 'render_tsne_completion.py', [])]:
            deadline = entered+7200 if stage == 'fit' else min(time.time()+{'qualify': 300, 'audit-state': 180, 'score': 900, 'render': 60}[stage], entered+9000)
            if stage in ['audit-state', 'score'] and not (STUDY/'fit/complete.json').exists():
                break
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='16' if stage in ['qualify', 'fit'] else '4',
                       OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
            started = time.monotonic()
            with (STUDY/f'{stage}.log').open('x') as log:
                active_child = subprocess.Popen([interpreter, '-u', str(CODE/script), *args], env=env,
                    cwd='/home/enjalot/code/latent-basemap', stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                stopped_at, stop_reason = None, None
                while active_child.poll() is None:
                    reason = 'signal' if interrupted else resource_reason(deadline)
                    try:
                        status = Path(f'/proc/{active_child.pid}/status').read_text().splitlines()
                        rss = int(next(line.split()[1] for line in status if line.startswith('VmRSS:')))*1024
                    except (FileNotFoundError, StopIteration):
                        rss = 0
                    if rss > (48 if stage in ['qualify', 'fit', 'audit-state'] else 8)*2**30:
                        reason = 'child_rss_cap'
                    if sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file()) > 25*2**30:
                        reason = 'study_storage_cap'
                    stop_reason = stop_reason or reason
                    if stop_reason and stopped_at is None:
                        active_child.send_signal(signal.SIGTERM); stopped_at = time.monotonic()
                    if stopped_at is not None and time.monotonic()-stopped_at > 60:
                        active_child.kill()
                    write_json(STUDY/'controller-progress.json', {'status': 'running_'+stage,
                        'pid': os.getpid(), 'child_pid': active_child.pid, 'child_rss_bytes': rss,
                        'stop_reason': stop_reason, 'updated_utc': now()})
                    time.sleep(2)
                code = active_child.wait()
            stages.append({'stage': stage, 'returncode': code, 'stop_reason': stop_reason,
                           'seconds': time.monotonic()-started})
            if code or stop_reason:
                break
        complete = len(stages) == 5 and all(row['returncode'] == 0 and not row['stop_reason'] for row in stages)
        if complete:
            assert read(STUDY/'result-audit.json')['status'] == 'passed'
        write_json(STUDY/'terminal.json', {'status': 'complete' if complete else 'incomplete',
            'completed_utc': now(), 'stages': stages, 'seconds': time.time()-entered,
            'contract_sha256': sha256(STUDY/'contract.json'), 'all_children_exited': True,
            'figure_requires_visual_review': complete, 'final_test_queries_used': False})
    finally:
        if active_child is not None and active_child.poll() is None:
            active_child.terminate()
            try:
                active_child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                active_child.kill(); active_child.wait()


if __name__ == '__main__':
    try:
        run()
    except BaseException as error:
        window = STUDY/'window.json'
        if window.exists() and read(window).get('pid') == os.getpid() and not (STUDY/'controller-error.json').exists():
            write_json(STUDY/'controller-error.json', {'status': 'failed', 'error': repr(error), 'utc': now()})
        raise
