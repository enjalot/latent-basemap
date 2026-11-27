"""Registered higher-perplexity follow-up after the initial t-SNE CPU queue."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from common import ROOT, disk_guard, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    plan = json.loads((CAMPAIGN / 'broad-tsne-contract.json').read_text())
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    here = Path(__file__).resolve().parent
    def status(state, **kw):
        write_json(CAMPAIGN / 'broad-tsne-progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), **kw})
    while time.time() < deadline:
        parent = json.loads((CAMPAIGN / 'progress.json').read_text())
        prior = parent.get('children', {}).get('tsne-p30-3d-s0')
        if prior and prior['returncode'] is not None:
            if prior['returncode'] or not (CAMPAIGN / 'tsne/p30-3d-s0/complete.json').exists():
                status('dependency_failed', dependency=prior)
                return
            break
        if parent['status'] in ['deadline_reached', 'stopped_by_signal']:
            status('dependency_stopped')
            return
        status('waiting_for_initial_tsne_queue')
        time.sleep(15)
    for dimension in [2, 3]:
        if time.time() >= deadline:
            break
        disk_guard(ROOT)
        for filename, digest in plan['code_sha256'].items():
            if sha256(here / filename) != digest:
                raise ValueError('Changed follow-up code')
        name = f'tsne-p100-{dimension}d-s0'
        expected = CAMPAIGN / f'tsne/p100-{dimension}d-s0/complete.json'
        if expected.exists():
            continue
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '16'}
        with (CAMPAIGN / f'{name}.log').open('a') as log:
            child = subprocess.Popen([str(CAMPAIGN / 'tsne-env/bin/python'), '-u',
                str(here / 'campaign_tsne.py'), '--dimension', str(dimension), '--perplexity', '100'],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=env)
        while child.poll() is None and time.time() < deadline:
            status('running', stage=name, child_pid=child.pid)
            time.sleep(15)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        if child.returncode or not expected.exists():
            status('stage_incomplete', stage=name, returncode=child.returncode)
            return
    status('complete' if time.time() < deadline else 'deadline_reached')


if __name__ == '__main__':
    run()
