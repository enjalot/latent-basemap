"""One longer timing probe per arm, retaining the original normalization deadline."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'priority-code-v1'
sys.path.insert(0, str(FROZEN))
from common import ROOT, disk_guard, sha256, write_json

STUDY = C / 'normalization-v1'
RECOVERY = C / 'normalization-runtime-recovery-v1'


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def qualify():
    plan = read(RECOVERY / 'contract.json')
    execution = read(RECOVERY / 'execution.json')
    if sha256(RECOVERY / 'contract.json') != execution['contract_sha256']:
        raise ValueError('Recovery contract changed')
    manifest = Path(__file__).with_name('manifest.json')
    if sha256(manifest) != execution['manifest_sha256']:
        raise ValueError('Recovery code changed')
    for name, digest in read(manifest).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed recovery file')
    for path, digest in plan['input_sha256'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('Changed bound timing/experiment input: ' + path)
    for name, digest in read(FROZEN / 'manifest.json').items():
        if sha256(FROZEN / name) != digest:
            raise ValueError('Original frozen implementation changed')
    window = read(STUDY / 'gpu-window.json')
    if plan['unchanged_gpu_deadline_timestamp'] != window['deadline_timestamp']:
        raise ValueError('GPU deadline changed')
    original = read(STUDY / 'progress.json')
    if original['status'] != 'runtime_admission_failed' or Path(f"/proc/{original['pid']}").exists():
        raise ValueError('Original controller has not relinquished the GPU queue')
    arms = read(STUDY / 'restart-audits.json')['arms']
    if len(arms) != 6 or not all(a['status'] == 'passed' and a['exact_full_state_restart'] for a in arms):
        raise ValueError('Missing original restart qualification')
    for a in arms:
        directory = STUDY / f"fits/canary-{a['arm']}-{a['dimension']}d-full/u0200128"
        if sha256(directory / 'complete.json') != a['full_receipt_sha256']:
            raise ValueError('Changed original restart endpoint')
        receipt = read(directory / 'complete.json')
        for name, digest in receipt['files'].items():
            if sha256(directory / name) != digest:
                raise ValueError('Original qualified restart state changed')
    return plan, window


def run():
    plan, window = qualify()
    gpu_deadline = window['deadline_timestamp']
    campaign_deadline = datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp()
    stopped = False
    children, stages, failures = {}, [], []
    def stop(*unused):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def resource_reason():
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:'))) * 1024
        if available < 16 * 2**30:
            return 'host_memory_floor'
        try:
            disk_guard(ROOT)
        except RuntimeError:
            return 'disk_floor'
        return None
    def status(state, **detail):
        write_json(RECOVERY / 'progress.json', {'status': state, 'pid': os.getpid(), 'updated_utc': now(),
            'failures': failures, 'stages': stages, 'children': {k: {'pid': p.pid, 'returncode': p.poll()}
            for k, p in children.items()}, 'unchanged_gpu_deadline_timestamp': gpu_deadline, **detail})
    def terminate(child, urgent=False):
        if child.poll() is None:
            child.kill() if urgent else child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
    def launch(name, script, arguments=()):
        if stopped or time.time() >= gpu_deadline or resource_reason():
            raise RuntimeError('Resource/deadline prevents launch')
        for filename, digest in read(FROZEN / 'manifest.json').items():
            if sha256(FROZEN / filename) != digest:
                raise ValueError('Changed frozen code before launch')
        environment = {**os.environ, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                       'MKL_NUM_THREADS': '4', 'PYTHONPATH': '/home/enjalot/code/latent-basemap'}
        if name == 'score-watch':
            environment['CUDA_VISIBLE_DEVICES'] = ''
        with (RECOVERY / f'{name}.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(script), *arguments], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment)
        children[name] = child
        return child
    def stage(name, arguments, expected, limit):
        if expected.exists():
            raise ValueError('Unexpected preexisting recovery stage')
        started = time.monotonic()
        child = launch(name, FROZEN / 'campaign_normalization.py', arguments)
        reason = None
        while child.poll() is None and not stopped and time.time() < min(limit, gpu_deadline):
            reason = resource_reason()
            if reason:
                terminate(child, urgent=True); break
            status('running_gpu_stage', stage=name)
            time.sleep(2)
        terminate(child)
        stages.append({'stage': name, 'returncode': child.returncode, 'resource_stop_reason': reason,
                       'controller_observed_seconds': time.monotonic() - started})
        if child.returncode or reason or not expected.exists():
            failures.append(stages[-1]); return False
        return True
    def terminal(reason):
        write_json(RECOVERY / 'gpu-queue-terminal.json', {'status': 'terminal', 'reason': reason,
                    'updated_utc': now(), 'stages': stages, 'failures': failures})
    try:
        disk_guard(ROOT, 1.5 * 2**30)
        probe_window = {'created_utc': now(), 'start_timestamp': time.time(),
                        'deadline_timestamp': min(time.time() + 600, gpu_deadline),
                        'policy': 'One2048-update timing probe per arm; no additional probe retries or validation projection'}
        if (RECOVERY / 'probe-window.json').exists():
            raise ValueError('Recovery probe window already exists')
        write_json(RECOVERY / 'probe-window.json', probe_window)
        rates, receipts = [], []
        for dimension in [2, 3]:
            for arm in ['plain_bce', 'fixed_logit', 'learned_logit']:
                name = f'timing2048-{arm}-{dimension}d-v1'
                snapshot = STUDY / 'fits' / name / 'u0202048'
                arguments = ['--dimension', str(dimension), '--arm', arm, '--target', '202048',
                             '--name', name, '--no-project']
                if not stage(name, arguments, snapshot / 'complete.json', probe_window['deadline_timestamp']):
                    terminal('timing_probe_incomplete'); status('timing_probe_incomplete'); return
                receipt = read(snapshot / 'complete.json')
                if (receipt['segment_start_updates'] != 200000 or receipt['segment_successful_updates'] != 2048
                    or receipt['worker_sha256'] != sha256(FROZEN / 'campaign_normalization.py')
                    or receipt['window_sha256'] != sha256(STUDY / 'gpu-window.json')
                    or 'evaluation.f32.npy' in receipt['files']):
                    raise ValueError('Unexpected timing probe scope')
                for filename, digest in receipt['files'].items():
                    if sha256(snapshot / filename) != digest:
                        raise ValueError('Changed timing probe artifact')
                rates.append(2048 / receipt['fit_seconds'])
                receipts.append({'arm': arm, 'dimension': dimension,
                                 'fit_seconds': receipt['fit_seconds'], 'updates_per_second': rates[-1],
                                 'receipt': str(snapshot / 'complete.json'),
                                 'receipt_sha256': sha256(snapshot / 'complete.json')})
                write_json(RECOVERY / 'timing-probes.json', {'status': 'interim', 'results': receipts})
        required = sum(100000 / rate for rate in rates) * 1.15 + 600
        available = gpu_deadline - time.time()
        unique_files = {}
        for folder in (STUDY / 'fits').glob('timing2048-*-v1'):
            for path in folder.rglob('*'):
                if path.is_file():
                    stat = path.stat()
                    unique_files[stat.st_dev, stat.st_ino] = stat.st_size
        probe_bytes = sum(unique_files.values())
        if probe_bytes > 1.5 * 2**30:
            raise RuntimeError('Timing probe storage exceeds admission')
        write_json(RECOVERY / 'runtime-admission.json', {'status': 'passed' if required <= available else 'insufficient_time',
            'required_seconds': required, 'available_seconds': available, 'rates': rates,
            'formula': 'Sum100K/each2048-step full-probe rate, plus15percent and600s fixed overhead',
            'probe_receipts': receipts, 'original_failed_admission_sha256': sha256(STUDY / 'runtime-admission.json'),
            'original_window_sha256': sha256(STUDY / 'gpu-window.json'), 'window_extended': False,
            'all_six_full_doses_required': True, 'validation_scores_used_for_admission': False,
            'timing_probe_unique_stored_bytes': probe_bytes})
        if required > available:
            terminal('insufficient_time_after_longer_probes'); status('runtime_admission_failed'); return
        scorer = launch('score-watch', Path(__file__).with_name('score_normalization_recovery.py'))
        experiment = read(STUDY / 'contract.json')
        done = True
        for target in experiment['milestones_total_updates']:
            for dimension in [2, 3]:
                for arm in experiment['arms']:
                    name = f'{arm}-{dimension}d-{target}'
                    snapshot = STUDY / f'fits/{arm}-{dimension}d/u{target:07d}/complete.json'
                    if not stage(name, ['--dimension', str(dimension), '--arm', arm, '--target', str(target)],
                                 snapshot, gpu_deadline):
                        done = False; break
                if not done:
                    break
            if not done:
                break
        terminal('all_production_stages_complete' if done else 'production_incomplete')
        while scorer.poll() is None and not stopped and time.time() < campaign_deadline:
            reason = resource_reason()
            if reason:
                terminate(scorer, urgent=True); failures.append({'stage': 'scoring', 'reason': reason}); break
            status('gpu_queue_terminal_cpu_scoring')
            time.sleep(5)
        terminate(scorer)
        complete = (STUDY / 'comparison.json').exists() and read(STUDY / 'comparison.json')['status'] == 'complete'
        status('complete' if done and complete and scorer.returncode == 0 and not failures else 'incomplete')
    except BaseException as exc:
        failures.append({'stage': 'controller', 'error': repr(exc)})
        terminal('controller_failure'); status('failed')
        raise
    finally:
        for child in children.values():
            terminate(child)


if __name__ == '__main__':
    run()
