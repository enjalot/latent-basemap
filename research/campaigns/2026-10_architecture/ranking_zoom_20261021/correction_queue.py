"""Bounded correction queue with independent review and concurrent CPU scoring."""
from __future__ import annotations
from datetime import datetime, timezone
import argparse
import json
import subprocess
import time
from .bootstrap import ROOT, OLD, REPO, write
from .scheduler import alive


def main(queue_path):
    queue = json.loads(queue_path.read_text())
    contract = json.loads((ROOT / 'campaign.json').read_text())
    progress = {'status': 'running', 'completed': [], 'current': None}
    for key in queue['jobs']:
        progress['current'] = key
        write(ROOT / 'correction-progress.json', progress)
        while True:
            assert datetime.now(timezone.utc) < datetime.fromisoformat(contract['new_fit_cutoff_utc'])
            sp = ROOT / 'jobs' / key / 'state.json'
            state = json.loads(sp.read_text()) if sp.exists() else {}
            if state.get('status') == 'complete':
                break
            if state.get('status') == 'failed':
                raise RuntimeError(f'{key}: {state.get("reason")}')
            if state.get('status') == 'running':
                assert alive(state['controller']) or alive(state.get('child', {})), f'orphaned job {key}'
                time.sleep(20)
                continue
            rc = subprocess.run([str(REPO / '.venv/bin/python'), '-m',
                                 'experiments.ranking_zoom_20261021.scheduler', '--spec',
                                 str(ROOT / 'specs' / f'{key}.job.json')], cwd=REPO).returncode
            if rc == 75:
                time.sleep(20)
            elif rc != 0:
                raise RuntimeError(f'{key}: scheduler exit {rc}')
        review = ROOT / 'reports' / f'{key}-review.json'
        if not review.exists():
            spec = json.loads((ROOT / 'specs' / f'{key}.json').read_text())
            job = dict(id=f'{key}-review', threads=2, memory_gib=4, seconds=600,
                       gpu=False, disk_gib=.01, expected_outputs=[str(review)],
                       argv=[str(REPO / '.venv/bin/python'), '-m',
                             'experiments.benchmark_20261019.review_parametric_fit',
                             '--fit', str(ROOT / 'correction' / key / 'fit_receipt.json'),
                             '--role-audit', str(OLD / 'reports/openalex-rowwise-role-independent-audit-v1.json'),
                             '--job', str(ROOT / 'jobs' / key / 'receipt.json'),
                             '--graph', str(__import__('pathlib').Path(spec['graph']['directory']) / 'graph_receipt.json'),
                             '--output', str(review)])
            jp = ROOT / 'specs' / f'{key}-review.job.json'
            write(jp, job)
            subprocess.run([str(REPO / '.venv/bin/python'), '-m',
                            'experiments.ranking_zoom_20261021.scheduler', '--spec', str(jp)],
                           cwd=REPO, check=True)
        assert json.loads(review.read_text())['status'] == 'passed', f'review failed {key}'
        if not (ROOT / 'reports' / f'{key}-score-plan.json').exists():
            subprocess.run(['systemd-run', '--user', f'--unit=score-{key}', '--collect',
                            '--property=Type=exec', f'--working-directory={REPO}',
                            str(REPO / '.venv/bin/python'), '-m',
                            'experiments.ranking_zoom_20261021.correction_scores', key], check=True)
        progress['completed'].append(key)
    progress.update(status='fits_reviewed_cpu_scoring_independent', current=None)
    write(ROOT / 'correction-progress.json', progress)


if __name__ == '__main__':
    try:
        from pathlib import Path
        p = argparse.ArgumentParser()
        p.add_argument('--queue', type=Path, default=ROOT / 'reports/correction-fit-queue-v2.json')
        main(p.parse_args().queue)
    except BaseException as exc:
        write(ROOT / 'correction-queue-error.json', dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise
