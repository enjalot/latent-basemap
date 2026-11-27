"""Finish existing source-excess diagnostics on already scored public maps."""
from .common import *
from .stage_benchmarks import job
from . import score_diagnostics
import sys

REG = ROOT/'registrations/metric-source-excess-completion-v1.json'


def stage():
    assert not REG.exists()
    pointer = read(ROOT/'reports/metric-inventory-v5-latest.json')
    assert bind(pointer['inventory']['path']) == pointer['inventory']
    inventory = read(pointer['inventory']['path'])
    qualification = ROOT/'reports/score-diagnostics-qualification-v2.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(score_diagnostics.__file__)
    occupied = set()
    for path in (ROOT/'queue').glob('*.json'):
        item = read(path)
        if (ROOT/'queue-cancelled'/(item['id']+'.json')).exists():
            continue
        occupied.update(read(item['job']['path'])['expected_outputs'])
    rows = []
    for record in inventory['scores']:
        if record.get('source_distance_excess'):
            continue
        assert record['family'] == 'reference_refitted'
        assert record['query_role'] == 'dev_queries'
        assert bind(record['summary']['path']) == record['summary']
        score = read(record['summary']['path'])
        assert score['status'] == 'complete' and not score['sealed_test_opened']
        assert score['scalar_ranks_and_top15_passed']
        name, method, panel = score_diagnostics.paths(score)
        output = ROOT/'reports/scale-source-excess'/name/method/(panel+'.json')
        assert not output.exists() and str(output) not in occupied
        rows.append(dict(score=record['summary'], output=str(output),
            id='source-excess-tail-'+record['summary']['sha256'][:24]))
    assert len(rows) == 55
    immutable(REG, dict(status='registered', records=rows, inventory=pointer['inventory'],
        producer=bind(score_diagnostics.__file__), qualification=bind(qualification),
        source=bind(__file__), scope='Existing exact map-top15 source-distance excess; public development queries only. No new fit, placement, source-neighbor truth or admission gate.',
        registered_utc=now()))
    for row in rows:
        job(row['id'], [PYTHON, '-m', MODULE+'.score_diagnostics', 'excess', row['score']['path']],
            seconds=300, threads=2, memory=4, disk=.002, outputs=[row['output']],
            dependencies=[REG, qualification, row['score']['path']], priority=32)
    print('Admitted',len(rows),'existing source-distance diagnostics',flush=True)


if __name__ == '__main__':
    {'stage':stage}[sys.argv[1]]()
