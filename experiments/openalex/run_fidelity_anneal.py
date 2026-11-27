"""Queue matched learning-rate branches only after both requested1M runs exit."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT, disk_guard, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    plan = json.loads((CAMPAIGN / 'anneal-contract.json').read_text())
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'manifest.json').read_text())
    def status(state, **kw):
        write_json(CAMPAIGN / 'anneal-progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), **kw})
    while time.time() < deadline:
        parent = json.loads((CAMPAIGN / 'progress.json').read_text())
        ready = True
        for dimension in [2, 3]:
            child = parent.get('children', {}).get(f'dose-{dimension}d-1000000')
            done = CAMPAIGN / f'dose/constant-{dimension}d/u1000000/complete.json'
            if not child or child['returncode'] is None or not done.exists():
                ready = False
            elif child['returncode']:
                status('dependency_failed', dependency=child)
                return
        if ready:
            break
        if parent['status'] in ['deadline_reached', 'stopped_by_signal']:
            status('dependency_stopped')
            return
        status('waiting_for_both_1m_trajectories')
        time.sleep(30)
    def stage(name, script, arguments, expected):
        if expected.exists():
            return True
        if time.time() >= deadline:
            return False
        for filename, digest in manifest.items():
            if sha256(here / filename) != digest:
                raise ValueError('Frozen follow-up worker changed')
        disk_guard(ROOT)
        env = {**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
               'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}
        with (CAMPAIGN / f'{name}.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(here / script), *arguments],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=env)
        while child.poll() is None and time.time() < deadline:
            status('running', stage=name, child_pid=child.pid)
            time.sleep(5)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        if child.returncode or not expected.exists():
            status('stage_incomplete', stage=name, returncode=child.returncode, expected=str(expected))
            return False
        return True
    for dimension in [2, 3]:
        resume = f'canary-{dimension}d-resume'
        full = f'canary-{dimension}d-full'
        for name, stop in [(resume, 100064), (resume, None), (full, None)]:
            args = ['--dimension', str(dimension), '--target', '100128', '--name', name, '--no-project']
            if stop:
                args += ['--stop-at', str(stop)]
            expected = CAMPAIGN / 'anneal' / name / ('checkpoint.pt' if stop else 'u0100128/complete.json')
            if not stage(f'anneal-{name}-{stop or 100128}', 'campaign_anneal.py', args, expected):
                return
        import torch
        import native
        states = [torch.load(CAMPAIGN / 'anneal' / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
                  for name in [resume, full]]
        if not native.equal_state(*states):
            status('restart_failed', dimension=dimension)
            return
        write_json(CAMPAIGN / f'anneal/restart-{dimension}d.json', {'status': 'passed',
            'exact_full_state_match': True, 'worker_sha256': manifest['campaign_anneal.py']})
        del states
    with (CAMPAIGN / 'anneal-score-watch.log').open('a') as log:
        scorer = subprocess.Popen([sys.executable, '-u', str(here / 'campaign_anneal_score.py'), '--watch'],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
            env={**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
                 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'})
    for target in [150000, 200000]:
        for dimension in [2, 3]:
            folder = CAMPAIGN / f'anneal/cosine-{dimension}d/u{target:07d}'
            if not stage(f'anneal-{dimension}d-{target}', 'campaign_anneal.py',
                ['--dimension', str(dimension), '--target', str(target)], folder / 'complete.json'):
                return
    while scorer.poll() is None and time.time() < deadline:
        status('gpu_queue_complete_cpu_scoring', child_pid=scorer.pid)
        time.sleep(5)
    if scorer.poll() is None:
        scorer.terminate(); scorer.wait(timeout=30)
    result = CAMPAIGN / 'anneal/comparison.json'
    if scorer.returncode or not result.exists() or json.loads(result.read_text())['status'] != 'complete':
        status('scoring_incomplete', returncode=scorer.returncode)
        return
    status('complete')


if __name__ == '__main__':
    run()
