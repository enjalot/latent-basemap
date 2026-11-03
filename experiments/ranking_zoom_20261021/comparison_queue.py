"""Produce paired reports as independently reviewed score pairs become ready."""
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import json
import time
from .bootstrap import ROOT, REPO, write
from .correction_scores import run_job


def finish_pair(key):
    comparison = ROOT/'reports'/f'{key}-ranking-comparison-v1.json'
    decision = ROOT/'reports'/f'{key}-decision-review-v1.json'
    for suffix, module, args, output in (
            ('compare-v1', 'compare_ranking', [key+'-ranking-v1', key+'-control-v1'], comparison),
            ('decision-review-v1', 'review_ranking_decision', [key], decision)):
        if output.exists():
            assert json.loads(output.read_text())['status'] in ('complete', 'passed')
            continue
        job = dict(id=f'{key}-{suffix}', threads=2, memory_gib=4, seconds=1800,
                   gpu=False, disk_gib=.03,
                   argv=[str(REPO/'.venv/bin/python'), '-m',
                         'experiments.ranking_zoom_20261021.'+module, *args],
                   expected_outputs=[str(output)])
        path = ROOT/'specs'/f'{key}-{suffix}.job.json'
        if path.exists():
            assert json.loads(path.read_text()) == job
        else:
            write(path, job)
        result = run_job(str(path))
        assert result['returncode'] == 0, result
    return dict(status='complete', key=key)


def main():
    registry=json.loads((ROOT/'reports/research-parent-registry-v1.json').read_text())
    deadline=datetime.fromisoformat(json.loads((ROOT/'campaign.json').read_text())['deadline_utc'])
    pending={r['key']:r for r in registry};running={};done=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        while pending or running:
            assert datetime.now(timezone.utc)<deadline
            for key,r in list(pending.items()):
                reviews=[ROOT/'reports/score-reviews'/(key+s)/'review.json' for s in ('-ranking-v1','-control-v1')]
                if not all(p.exists() for p in reviews):continue
                assert all(json.loads(p.read_text())['status']=='passed' for p in reviews)
                output=ROOT/'reports'/f'{key}-ranking-comparison-v1.json'
                decision=ROOT/'reports'/f'{key}-decision-review-v1.json'
                if output.exists() and decision.exists():
                    assert json.loads(output.read_text())['status']=='complete'
                    assert json.loads(decision.read_text())['status']=='passed'
                    done.append(key);del pending[key];continue
                running[key]=pool.submit(finish_pair,key);del pending[key]
            for key,future in list(running.items()):
                if future.done():
                    result=future.result();assert result['status']=='complete',result
                    done.append(key);del running[key]
            write(ROOT/'comparison-progress.json',dict(completed=done,pending=list(pending),running=list(running)))
            if pending or running:time.sleep(20)


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        write(ROOT/'comparison-queue-error.json', dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise
