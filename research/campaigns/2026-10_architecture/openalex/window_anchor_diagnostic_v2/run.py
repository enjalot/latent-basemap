"""Monitor own diagnostic child, keeping scoring within the registered limits."""
import signal
import subprocess
import traceback
from window_diagnostic_common import *

CHILD = None


def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=10)
        except subprocess.TimeoutExpired:
            CHILD.kill()
            CHILD.wait(timeout=10)


def run():
    global CHILD
    started = time.monotonic()
    qualify()
    decision = read(STUDY / 'decision.json')
    assert decision['status'] == 'admit_fixed_existing_coordinate_diagnostic'
    for name in ['contract', 'window']:
        assert sha(STUDY / f'{name}.json') == decision[f'{name}_sha256']
    assert sha(CODE / 'manifest.json') == decision['manifest_sha256']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    peak, minimum_available, minimum_disk = 0, 2**63, 2**63
    with (STUDY / 'score.log').open('x') as log:
        CHILD = subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-u', str(CODE / 'score.py')],
                                 env=env, stdout=log, stderr=subprocess.STDOUT)
        write(STUDY / 'score-launch.json', {'pid': CHILD.pid, 'utc': now(), 'parent_pid': os.getpid(),
            'start_ticks': Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]})
        while CHILD.poll() is None:
            guard()
            try:
                lines = Path(f'/proc/{CHILD.pid}/status').read_text().splitlines()
            except FileNotFoundError:
                break
            rss = max([int(l.split()[1]) * 1024 for l in lines if l.startswith(('VmRSS:', 'VmHWM:'))] or [0])
            available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) * 1024
            peak = max(peak, rss)
            minimum_available = min(minimum_available, available)
            minimum_disk = min(minimum_disk, shutil.disk_usage(C).free)
            assert rss <= 4 * 2**30
            write(STUDY / 'progress.json', {'status': 'scoring', 'utc': now(), 'worker_pid': CHILD.pid,
                'seconds': time.monotonic() - started, 'peak_worker_RSS_bytes': peak})
            time.sleep(2)
        CHILD.wait(timeout=10)
    assert CHILD.returncode == 0, 'Scoring child failed'
    assert read(STUDY / 'result-audit.json')['status'] == 'passed'
    write(STUDY / 'terminal.json', {'status': 'complete', 'completed_utc': now(), 'worker_exited': True,
        'summary_sha256': sha(STUDY / 'summary.json'), 'audit_sha256': sha(STUDY / 'result-audit.json'),
        'seconds': time.monotonic() - started, 'peak_worker_RSS_bytes': peak,
        'minimum_available_host_bytes': minimum_available, 'minimum_free_disk_bytes': minimum_disk,
        'visual_review_pending': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own diagnostic controller interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        run()
    except BaseException:
        stop_child()
        if not (STUDY / 'terminal.json').exists():
            write(STUDY / 'terminal.json', {'status': 'incomplete', 'utc': now(),
                'traceback': traceback.format_exc(), 'all_started_children_exited': True})
        raise
