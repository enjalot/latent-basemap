"""Observe the recovery terminal marker while retaining frozen scientific scoring."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C / 'priority-code-v1'))
from common import ROOT, disk_guard, sha256, write_json
from campaign_density_score import truth_arrays
from campaign_normalization_score import STUDY, score_snapshot, practical_control, compare

RECOVERY = C / 'normalization-runtime-recovery-v1'


def run():
    plan = json.loads((STUDY / 'contract.json').read_text())
    execution = json.loads((RECOVERY / 'execution.json').read_text())
    manifest = Path(__file__).with_name('manifest.json')
    if sha256(manifest) != execution['manifest_sha256']:
        raise ValueError('Recovery scoring manifest changed')
    for name, digest in json.loads(manifest.read_text()).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Recovery scoring code changed')
    truth = truth_arrays(ROOT / 'validation/source-truth')
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    failures = {}
    while time.time() < deadline:
        disk_guard(ROOT)
        terminal = (RECOVERY / 'gpu-queue-terminal.json').exists()
        for dimension in [2, 3]:
            practical_control(dimension, truth)
            for arm in plan['arms']:
                for target in plan['milestones_total_updates']:
                    snapshot = STUDY / f'fits/{arm}-{dimension}d/u{target:07d}'
                    if (snapshot / 'complete.json').exists() and not (snapshot / 'scoring-complete.json').exists() and str(snapshot) not in failures:
                        try:
                            score_snapshot(snapshot, truth)
                        except Exception as exc:
                            failures[str(snapshot)] = repr(exc)
                            write_json(snapshot / 'scoring-error.json', {'status': 'failed', 'error': repr(exc)})
        ready = all((STUDY / f'fits/{arm}-{d}d/u0300000/scoring-complete.json').exists()
                    for arm in plan['arms'] for d in [2, 3])
        if ready:
            compare(plan)
        write_json(RECOVERY / 'scoring-progress.json', {'status': 'complete' if ready else ('incomplete' if terminal else 'watching'),
                    'pid': os.getpid(), 'failures': failures, 'updated_utc': datetime.now(timezone.utc).isoformat(),
                    'scientific_scoring': 'Unchanged frozen priority-code-v1 scoring functions'})
        if ready or terminal:
            if failures:
                raise RuntimeError('One or more recovery snapshots failed scoring')
            return
        time.sleep(5)


if __name__ == '__main__':
    run()
