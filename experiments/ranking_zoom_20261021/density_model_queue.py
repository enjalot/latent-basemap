"""Run the frozen density comparison when each corrected model is reviewed."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .bootstrap import ROOT, sha, write
from . import compare_density_models as density


def main():
    registration = json.loads(density.REGISTRATION.read_text())
    deadline = datetime.fromisoformat(json.loads((ROOT/'campaign.json').read_text())['deadline_utc'])
    done = []
    for key in density.TARGETS:
        review = ROOT/'reports'/f'{key}-review.json'
        write(ROOT/'density-model-progress.json', dict(completed=done, current=key, status='waiting_for_fit_review'))
        while not review.exists():
            assert datetime.now(timezone.utc) < deadline
            time.sleep(20)
        assert json.loads(review.read_text())['status'] == 'passed'
        for record in registration['models'][key].values():
            assert sha(record['path']) == record['sha256']
        assert density.bind(ROOT/'reports/research-cohort-registry-v1.json') == registration['cohort_registry']
        write(ROOT/'density-model-progress.json', dict(completed=done, current=key, status='scoring'))
        density.stage(key)
        done.append(key)
    write(ROOT/'density-model-progress.json', dict(completed=done, current=None, status='complete'))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        write(ROOT/'density-model-queue-error.json', dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise
