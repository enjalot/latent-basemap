"""Park the primary trajectory at matched300K, then run explanatory experiments."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import ROOT, disk_guard, sha256, write_json
from campaign_priority import CAMPAIGN, PRIORITY, read, identity, alive, verify_plan
from campaign_process_observation import active_primary_child


def run():
    plan = verify_plan()
    execution = read(PRIORITY / 'execution-observation-v3.json')
    here = Path(__file__).resolve().parent
    if (execution['contract_sha256'] != sha256(PRIORITY / 'contract.json') or
            execution['manifest_sha256'] != sha256(here / 'manifest.json')):
        raise ValueError('Changed priority execution binding')
    manifest = read(here / 'manifest.json')
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    stopped = False
    children, failures, stages = {}, [], []

    def stop(*args):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def in_time():
        return not stopped and time.time() < deadline

    def status(state, **extra):
        write_json(PRIORITY / 'progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'failures': failures,
            'stages': stages, 'children': {name: {'pid': child.pid, 'returncode': child.poll()}
                                         for name, child in children.items()}, **extra})

    def resources():
        disk_guard(ROOT)
        available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if available < 16 * 2**30:
            raise MemoryError('Host memory floor')

    def terminate(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def launch(name, script, arguments=(), executable=sys.executable, code=here):
        resources()
        code_manifest = read(code / 'manifest.json')
        for filename, digest in code_manifest.items():
            if sha256(code / filename) != digest:
                raise ValueError('Changed frozen worker')
        env = {**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
               'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'}
        with (PRIORITY / f'{name}.log').open('a') as log:
            child = subprocess.Popen([executable, '-u', str(code / script), *arguments],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=env)
        children[name] = child
        status('running', last_launch=name)
        return child

    def park_primary():
        primary = plan['primary_process']
        observed = {str(primary['pid']): primary}
        while in_time():
            progress = read(CAMPAIGN / 'progress.json')
            if progress['pid'] != primary['pid'] or str(progress['start_ticks']) != primary['start_ticks']:
                raise ValueError('Original primary supervisor identity changed')
            for name, child in progress.get('children', {}).items():
                item = active_primary_child(child, CAMPAIGN / 'code-v1')
                if item is not None:
                    observed[str(item['pid'])] = item
            ready = all((CAMPAIGN / f'dose/constant-{d}d/u0300000/complete.json').exists() for d in [2, 3])
            if ready:
                break
            if not alive(primary):
                raise RuntimeError('Primary exited before both300K checkpoints')
            status('waiting_for_matched_300k', primary=progress.get('active_gpu_stage'))
            time.sleep(1)
        if not in_time():
            return False
        write_json(PRIORITY / 'primary-before-stop.json', progress)
        # SIGTERM asks the unchanged supervisor/worker to checkpoint and release
        # the device. A next-segment race is preserved in its rolling checkpoint.
        if alive(primary):
            os.kill(primary['pid'], signal.SIGTERM)
        limit = min(deadline, time.time() + 120)
        while alive(primary) and time.time() < limit:
            latest = read(CAMPAIGN / 'progress.json')
            for child in latest.get('children', {}).values():
                item = active_primary_child(child, CAMPAIGN / 'code-v1')
                if item is not None:
                    observed[str(item['pid'])] = item
            status('waiting_for_primary_process_exit')
            time.sleep(1)
        if alive(primary) or any(alive(item) for item in observed.values()):
            raise RuntimeError('Primary processes have not exited; do not admit another GPU stage')
        final = read(CAMPAIGN / 'progress.json')
        if any(child['returncode'] is None for child in final.get('children', {}).values()):
            raise RuntimeError('Primary controller did not report every child exited')
        write_json(PRIORITY / 'primary-after-stop.json', final)
        receipts = {}
        for dimension in [2, 3]:
            path = CAMPAIGN / f'dose/constant-{dimension}d/u0300000/complete.json'
            result = read(path)
            if result['status'] != 'complete' or result['completed_total'] != 300000:
                raise ValueError('Invalid matched300K milestone')
            for filename in ['checkpoint.pt', 'model.pt', 'evaluation.f32.npy']:
                if sha256(path.parent / filename) != result['files'][filename]:
                    raise ValueError('Changed primary checkpoint artifact')
            receipts[str(dimension)] = sha256(path)
        write_json(PRIORITY / 'primary-relinquished.json', {
            'status': 'parked_after_matched_300k', 'updated_utc': datetime.now(timezone.utc).isoformat(),
            'priority_contract_sha256': sha256(PRIORITY / 'contract.json'),
            'exited_processes': list(observed.values()), 'milestone_receipts': receipts,
            'future_constant_updates': 'Deferred for review; neither scientifically failed nor completed1M',
            'rolling_checkpoints_preserved': True})
        return True

    try:
        # Superseded waiting controllers must be gone before this queue is armed.
        if any(alive(item) for item in plan['superseded_waiting_processes']):
            raise RuntimeError('A superseded waiting supervisor remains alive')
        if not park_primary():
            status('stopped_before_handoff')
            return
        launch('primary-score-watch', 'campaign_score.py', code=CAMPAIGN / 'code-v1')
        anneal = launch('anneal', 'run_fidelity_anneal_priority.py', code=CAMPAIGN / 'priority-code-v1')
        while anneal.poll() is None and in_time():
            resources()
            status('running_annealing_queue')
            time.sleep(5)
        terminate(anneal)
        anneal_status = read(CAMPAIGN / 'anneal-progress.json')
        stages.append({'stage': 'anneal', 'returncode': anneal.returncode,
                       'reported_status': anneal_status['status']})
        if anneal.returncode or anneal_status['status'] != 'complete':
            failures.append(stages[-1])
        child_pid = anneal_status.get('child_pid')
        if child_pid:
            child = identity(child_pid)
            if child and child['state'] != 'Z':
                raise RuntimeError('Annealing child remains alive; independent GPU work must wait')
        density_processes = []
        receipts = {}
        for stage, executable in [('truth', sys.executable), ('anchors', '/data/latent-basemap/cuml-env/bin/python')]:
            if not in_time():
                break
            folder = 'source-truth' if stage == 'truth' else 'anchor-search'
            expected = CAMPAIGN / f'density-2m-v1/{folder}/complete.json'
            child = launch(f'density-{stage}', 'campaign_density.py', ['--stage', stage],
                           executable=executable, code=CAMPAIGN / 'density-code-v1')
            saved = identity(child.pid)
            if saved:
                density_processes.append(saved)
            while child.poll() is None and in_time():
                resources()
                status('running_density_preparation', stage=stage)
                time.sleep(2)
            terminate(child)
            stages.append({'stage': f'density-{stage}', 'returncode': child.returncode})
            if child.returncode or not expected.exists():
                raise RuntimeError(f'Density preparation failed: {stage}')
            receipts[str(expected)] = sha256(expected)
        if not in_time():
            status('stopped_before_large_preparation')
            return
        write_json(PRIORITY / 'density-preparation-complete.json', {'status': 'complete',
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'receipts': receipts,
            'exited_processes': density_processes,
            'native1m_projection': 'Deferred; not required for source truth or independent t-SNE scoring'})
        project = launch('density-current-project', 'campaign_density_current.py', ['--stage', 'project'],
                         code=CAMPAIGN / 'priority-code-v2')
        project_limit = min(deadline, time.time() + 600)
        while project.poll() is None and in_time() and time.time() < project_limit:
            resources()
            status('projecting_fixed300k_density_controls')
            time.sleep(2)
        terminate(project)
        projected = CAMPAIGN / 'density-300k-v1/projection-complete.json'
        stages.append({'stage': 'density-current-project', 'returncode': project.returncode,
                       'projection_receipt_exists': projected.exists()})
        if project.returncode == 0 and projected.exists():
            launch('density-current-score', 'campaign_density_current.py', ['--stage', 'score'],
                   code=CAMPAIGN / 'priority-code-v2')
        else:
            failures.append(stages[-1])
        launch('density-score-watch', 'campaign_density_score.py', code=CAMPAIGN / 'density-code-v1')
        large = launch('large-tsne', 'run_fidelity_large_tsne_priority.py', code=CAMPAIGN / 'priority-code-v1')
        # Do not let normalization read the superseded controller's final status
        # in the short interval before the new controller first publishes state.
        while large.poll() is None and in_time():
            progress = read(CAMPAIGN / 'large-tsne-2m-v1/progress.json')
            if progress['pid'] == large.pid:
                break
            time.sleep(0.2)
        if large.poll() is not None:
            raise RuntimeError('Large-anchor controller exited before publishing its status')
        normalization = launch('normalization', 'run_fidelity_normalization_priority.py', code=CAMPAIGN / 'priority-code-v1')
        while in_time():
            resources()
            terminal = CAMPAIGN / 'normalization-v1/gpu-queue-terminal.json'
            state = 'priority_comparisons_running'
            if terminal.exists():
                progress = read(CAMPAIGN / 'normalization-v1/progress.json')
                gpu_live = any(name != 'score-watch' and job['returncode'] is None and
                    (item := identity(job['pid'])) and item['state'] != 'Z'
                    for name, job in progress.get('children', {}).items())
                if not gpu_live:
                    state = 'priority_gpu_finished_review_pending'
            status(state, further_constant_updates='Deferred; need an evidence-based continuation decision',
                   large_returncode=large.poll(), normalization_returncode=normalization.poll())
            time.sleep(15)
        status('stopped_by_signal' if stopped else 'deadline_reached')
    except BaseException as exc:
        failures.append({'stage': 'priority_controller', 'error': repr(exc)})
        status('failed')
        raise
    finally:
        for child in children.values():
            terminate(child)


if __name__ == '__main__':
    run()
