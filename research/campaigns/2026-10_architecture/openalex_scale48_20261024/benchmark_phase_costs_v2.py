"""Add audited aggregate phase times for sequential component spectral solves."""
from .common import *
from . import benchmark_phase_costs as previous
import csv
import re
import sys


QUAL = ROOT/'reports/benchmark-phase-costs-qualification-v2.json'
SPECTRAL = Path('/data/latent-basemap/umap06dev-env/lib/python3.12/site-packages/umap/spectral.py')
FIELDS = ['before_spectral', 'spectral_total', 'eigensolver_total',
          'spectral_other', 'layout_optimizer', 'after_embedding']


def parse(log, start, end):
    events = []
    for line in log.splitlines():
        match = re.match(r'^([A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d\d:\d\d:\d\d \d{4}) (.*)$', line)
        if match and match[2] in previous.MARKERS:
            moment = datetime.strptime(match[1], '%a %b %d %H:%M:%S %Y').replace(tzinfo=timezone.utc)
            events.append((previous.MARKERS.index(match[2]), moment))
    counts = [sum(k == i for k, _ in events) for i in range(5)]
    missing = dict(status='unavailable_incomplete_or_ambiguous_markers', marker_counts=counts)
    if not events:
        return dict(status='unavailable_no_phase_markers', marker_counts=counts)
    times = [start]+[t for _, t in events]+[end]
    if any(a > b for a, b in zip(times, times[1:])):
        return dict(missing, reason='Nonmonotone or out-of-job phase timestamp')
    if counts[0] < 1 or counts[3:] != [1, 1] or counts[1] != counts[2]:
        return dict(missing, reason='Missing or repeated outer markers, or unmatched solve count')
    if events[0][0] != 0 or [k for k, _ in events[-2:]] != [3, 4]:
        return dict(missing, reason='Spectral markers do not precede the single optimizer interval')
    active = None; intervals = []
    for kind, moment in events[:-2]:
        if kind == 0:
            if active is not None:
                return dict(missing, reason='Component check nested inside an unfinished solve')
        elif kind == 1:
            if active is not None:
                return dict(missing, reason='Overlapping or duplicate eigensolver start')
            active = moment
        elif kind == 2:
            if active is None:
                return dict(missing, reason='Eigensolver finish without start')
            intervals.append(dict(started_utc=active.isoformat(), ended_utc=moment.isoformat(),
                                  seconds=(moment-active).total_seconds()))
            active = None
        else:
            return dict(missing, reason='Unexpected layout marker inside spectral sequence')
    if active is not None:
        return dict(missing, reason='Unfinished eigensolver interval')
    first, optimizer, finished = events[0][1], events[-2][1], events[-1][1]
    spectral = (optimizer-first).total_seconds()
    eigen = sum(x['seconds'] for x in intervals)
    assert 0 <= eigen <= spectral
    seconds = dict(before_spectral=(first-start).total_seconds(), spectral_total=spectral,
                   eigensolver_total=eigen, spectral_other=spectral-eigen,
                   layout_optimizer=(finished-optimizer).total_seconds(), after_embedding=(end-finished).total_seconds())
    assert abs(sum(seconds[k] for k in ['before_spectral', 'spectral_total', 'layout_optimizer', 'after_embedding'])
               - (end-start).total_seconds()) < 1e-6
    return dict(status='available', marker_counts=counts, intervals=intervals, seconds=seconds,
                scheduler_span_seconds=(end-start).total_seconds(),
                interpretation='Spectral total includes all component checks and all sequential solves. Eigensolver total is a subset; do not add both totals. Marker counts do not identify graph component sizes or the total number of components.')


def inputs():
    pointer = read(ROOT/'reports/benchmark-phase-costs-latest.json')
    assert bind(pointer['report']['path']) == pointer['report']
    report = read(pointer['report']['path'])
    assert report['source'] == bind(previous.__file__)
    return pointer, report


def qualify():
    start = datetime(2026, 10, 24, 23, 59, 50, tzinfo=timezone.utc)
    from datetime import timedelta
    end = start+timedelta(seconds=20)
    def fixture(events):
        return '\n'.join((start+timedelta(seconds=second)).strftime('%a %b %d %H:%M:%S %Y')+' '+previous.MARKERS[k]
                         for second, k in events)
    single = [(1,0), (2,1), (5,2), (6,3), (18,4)]
    a = parse(fixture(single), start, end)
    assert a['status'] == 'available' and a['seconds'] == dict(before_spectral=1, spectral_total=5,
        eigensolver_total=3, spectral_other=2, layout_optimizer=12, after_embedding=2)
    multiple = [(1,0), (2,0), (3,1), (7,2), (7,0), (7,1), (7,2), (8,0), (9,1), (11,2), (12,3), (18,4)]
    b = parse(fixture(multiple), start, end)
    assert b['status'] == 'available' and b['marker_counts'] == [4,3,3,1,1]
    assert b['seconds']['eigensolver_total'] == 6 and b['seconds']['spectral_total'] == 11
    bad = [single[:-1], single+[single[-1]], [(1,0),(2,1),(3,1),(4,2),(5,2),(6,3),(18,4)],
           [(1,0),(2,2),(3,1),(6,3),(18,4)], [(1,0),(2,1),(3,0),(5,2),(6,3),(18,4)],
           [(1,0),(4,1),(3,2),(6,3),(18,4)]]
    assert all(parse(fixture(x), start, end)['status'].startswith('unavailable') for x in bad)
    assert parse('no timestamps', start, end)['status'] == 'unavailable_no_phase_markers'
    pointer, report = inputs(); replay = []; component_cases = []
    for row in report['records']:
        if 'job' not in row:
            continue
        assert bind(row['job']['path']) == row['job']; job = read(row['job']['path'])
        assert bind(row['log']['path']) == row['log']
        value = parse(Path(row['log']['path']).read_text(), datetime.fromisoformat(job['started_utc']), datetime.fromisoformat(job['ended_utc']))
        if row['status'] == 'available':
            old = row['phase']['seconds']; new = value['seconds']
            assert new['before_spectral'] == old['before_component_check']
            assert new['eigensolver_total'] == old['eigensolver']
            assert new['spectral_other'] == old['component_check']+old['eigenvector_ordering_to_optimizer']
            assert all(new[k] == old[k] for k in ['layout_optimizer', 'after_embedding'])
            replay.append(row['log'])
        elif value['status'] == 'available':
            component_cases.append(dict(log=row['log'], result=value))
    assert len(replay) >= 4 and component_cases
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), previous=bind(previous.__file__),
        spectral_marker_source=bind(SPECTRAL), original_inventory=pointer['report'],
        single_and_multiple_solve_fixtures=True, midnight_and_zero_second_intervals=True,
        malformed_and_overlapping_intervals_unavailable=True, original_available_phase_replays=replay,
        newly_resolved_logs=component_cases, numerical_benchmark_changes=False, completed_utc=now()))
    print(json.dumps(dict(qualified=True, original_replays=len(replay), newly_resolved=len(component_cases))))


def run():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    assert q['previous'] == bind(previous.__file__) and q['spectral_marker_source'] == bind(SPECTRAL)
    pointer, previous_report = inputs(); records = []
    for old in previous_report['records']:
        row = dict(old)
        if 'job' in row:
            assert bind(row['job']['path']) == row['job']; job = read(row['job']['path'])
            assert bind(row['log']['path']) == row['log']
            value = parse(Path(row['log']['path']).read_text(), datetime.fromisoformat(job['started_utc']), datetime.fromisoformat(job['ended_utc']))
            if value['status'] == 'available':
                assert abs(value['scheduler_span_seconds']-job['wall_seconds']) < .1
            row.update(original_phase_status=old['status'], status=value['status'], phase=value)
        records.append(row)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = ROOT/'reports/benchmark-phase-costs-v2'/(stamp+'.json')
    immutable(report, dict(status='complete', records=records, previous_inventory=pointer['report'],
        qualification=bind(QUAL), source=bind(Path(__file__)), protected_roles_opened=False, observed_utc=now()))
    columns = ['dataset', 'method', 'training_rows', 'status', 'reported_fit_seconds', 'scheduler_wall_seconds']+FIELDS
    table = ROOT/'delivery/benchmark-phase-costs-v2.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader()
        for r in records:
            writer.writerow(dict({k:r.get(k) for k in columns if k not in FIELDS},
                                 **{k:r.get('phase',{}).get('seconds',{}).get(k) for k in FIELDS}))
    resolved = [r for r in records if r['status'] == 'available']
    lines = ['# UMAP phase costs with component solves', '',
        'Phase boundaries use second-resolution log timestamps. Spectral initialization runs from the first component check to the optimizer start. '
        'Its eigensolver subset sums complete sequential start/finish pairs; all other spectral work remains separate. '
        'The spectral total and eigensolver subset must not be added together. Missing, overlapping or ambiguous sequences remain unavailable.', '',
        '| Dataset | Method | Support | Spectral total (min) | Eigensolver subset (min) | Solves logged | Layout (min) | Fit total (min) |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in resolved:
        p = r['phase']; s = p['seconds']
        lines.append(f"| {r['dataset']} | {r['method']} | {r['training_rows']:,} | {s['spectral_total']/60:.2f} | "
                     f"{s['eigensolver_total']/60:.2f} | {len(p['intervals'])} | {s['layout_optimizer']/60:.2f} | {r['reported_fit_seconds']/60:.2f} |")
    lines += ['', 'The parser replays every previously available phase exactly. Repeated component checks are allowed only outside an active solve, '
        'and each compute marker must have one following finish before the next solve. Log counts do not reveal component sizes or the total number of graph components.', '',
        'Historical nonverbose logs remain unavailable. No missing phase is imputed and no phase scaling exponent is inferred. '
        'These successful-fit durations exclude failed attempts, preparation, insertion and scoring. CPU contention and graph convergence can affect them. '
        'U2-n60 increases the negative-sample rate to 60 while retaining 15 nonself source neighbors.', '',
        '[All conditions](benchmark-phase-costs-v2.csv) · [Original strict-marker audit](benchmark-phase-costs.md)', '']
    document = ROOT/'delivery/benchmark-phase-costs-v2.md'; document.write_text('\n'.join(lines))
    write(ROOT/'reports/benchmark-phase-costs-v2-latest.json', dict(report=bind(report), csv=bind(table), document=bind(document), observed_utc=now()))
    print(json.dumps(dict(report=str(report), available=len(resolved), conditions=len(records))))


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
