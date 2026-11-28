"""Own-child resource monitoring, then scoring only after the entire fit process exits."""
import signal
import subprocess
import traceback
from scale_common import *

CHILD = None


def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=20)
        except subprocess.TimeoutExpired:
            CHILD.kill()
            CHILD.wait(timeout=10)


def step(script, interpreter, name, deadline, rss_gib, threads):
    global CHILD
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    peak, minimum_available, minimum_disk = 0, 2**63, 2**63
    tick = time.monotonic()
    with (STUDY / f'{name}.log').open('x') as log:
        CHILD = subprocess.Popen([str(interpreter), '-u', str(CODE / script)], env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(STUDY / f'{name}-launch.json', {'pid': CHILD.pid, 'utc': now(), 'parent_pid': os.getpid(),
            'start_ticks': Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]})
        while CHILD.poll() is None:
            guard(deadline, 8)
            try:
                lines = Path(f'/proc/{CHILD.pid}/status').read_text().splitlines()
                rss = max([int(line.split()[1]) * 1024 for line in lines if line.startswith(('VmRSS:', 'VmHWM:'))] or [0])
            except FileNotFoundError:
                break
            available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024
            free = shutil.disk_usage(C).free
            peak, minimum_available, minimum_disk = max(peak, rss), min(minimum_available, available), min(minimum_disk, free)
            write_json(STUDY / 'progress.json', {'status': name, 'utc': now(), 'controller_pid': os.getpid(),
                'worker_pid': CHILD.pid, 'seconds': time.monotonic() - tick, 'peak_worker_RSS_bytes': peak,
                'minimum_available_host_bytes': minimum_available, 'minimum_free_disk_bytes': minimum_disk})
            assert rss <= rss_gib * 2**30, 'child RSS limit'
            time.sleep(2)
        CHILD.wait(timeout=10)
    assert CHILD.returncode == 0, f'{name} child failed with status {CHILD.returncode}'
    record = {'status': 'complete', 'completed_utc': now(), 'worker_exited': True,
        'seconds': time.monotonic() - tick, 'peak_worker_RSS_bytes': peak,
        'minimum_available_host_bytes': minimum_available, 'minimum_free_disk_bytes': minimum_disk}
    write_json(STUDY / f'{name}-resource-complete.json', record)
    return record


def run():
    started = time.monotonic()
    qualify(False)
    decision = read(STUDY / 'decision.json')
    checked(STUDY / 'contract.json', decision['contract_sha256'])
    checked(STUDY / 'preparation.json', decision['preparation_sha256'])
    checked(STUDY / 'window.json', decision['window_sha256'])
    assert decision['status'] == 'admit_qualification_then_conditionally_fixed_fit'
    # The active 4M fit owns the CPU fitting slot. Its scores are independent.
    launch_path = Path(decision['wait_for_fit_launch_path'])
    checked(launch_path, decision['wait_for_fit_launch_sha256'])
    prior = read(launch_path)
    waited = time.monotonic()
    while True:
        guard(window()['deadline_timestamp'], 8)
        process = Path('/proc', str(prior['pid']), 'stat')
        try:
            fields = process.read_text().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            break
        if fields[19] != str(prior['start_ticks']) or fields[0] == 'Z':
            break
        write_json(STUDY / 'progress.json', {'status': 'queued_for_cpu_fit_slot', 'utc': now(),
            'waiting_for_pid': prior['pid'], 'waiting_for_start_ticks': prior['start_ticks'],
            'dependency_kind': 'CPU resource only; no dependence on 4M scientific result or scoring',
            'seconds_waiting': time.monotonic() - waited})
        time.sleep(2)
    stamp = time.time()
    hard_end = window()['deadline_timestamp']
    fit_end = min(stamp + 10800, hard_end - 900)
    assert fit_end - stamp >= 7200, 'Too little remaining time for measured qualification and fixed family'
    new_window = {'created_utc': now(), 'fit_deadline_timestamp': fit_end,
        'deadline_timestamp': hard_end, 'fit_duration_limit_seconds': 10800,
        'minimum_scoring_reserve_seconds': 900, 'cpu_slot_wait_seconds': time.monotonic() - waited,
        'previous_fit_pid': prior['pid'], 'previous_fit_start_ticks': prior['start_ticks'],
        'previous_fit_process_exited': True, 'previous_fit_result_not_used': True}
    with (STUDY / 'fit-window.json').open('x') as stream:
        stream.write(json.dumps(new_window, indent=2) + '\n')
    w = window()
    records = {}
    records['fit'] = step('fit.py', C / 'tsne-env/bin/python', 'fit', w['fit_deadline_timestamp'], 64, 16)
    assert read(STUDY / 'fits/terminal.json')['status'] == 'complete'
    records['score'] = step('score.py', Path('/home/enjalot/code/latent-basemap/.venv/bin/python'), 'score', w['deadline_timestamp'], 8, 4)
    assert read(STUDY / 'result-audit.json')['status'] == 'passed'
    records['render'] = step('render.py', Path('/home/enjalot/code/latent-basemap/.venv/bin/python'), 'render', w['deadline_timestamp'], 8, 4)
    write_json(STUDY / 'terminal.json', {'status': 'complete', 'completed_utc': now(), 'all_children_exited': True,
        'summary_sha256': sha256(STUDY / 'summary.json'), 'audit_sha256': sha256(STUDY / 'result-audit.json'),
        'resource_stages': records, 'seconds': time.monotonic() - started,
        'visual_review_pending': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own affinity-scale controller interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        run()
    except BaseException:
        stop_child()
        if not (STUDY / 'terminal.json').exists():
            write_json(STUDY / 'terminal.json', {'status': 'incomplete', 'utc': now(),
                'traceback': traceback.format_exc(), 'all_started_children_exited': True,
                'partial_outputs_retained': True, 'final_test_queries_used': False})
        raise
