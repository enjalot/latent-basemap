"""Descriptive wall-clock phases from accepted UMAP fit logs, when available."""
from .common import *
import csv
import io
import re
import sys


MARKERS = [
    'Checking components for spectral layout...',
    'Computing Eigenvectors...',
    'Eigenvectors computed, ordering them...',
    'Using adam layout optimizer',
    'Finished embedding',
]
PHASES = ['before_component_check', 'component_check', 'eigensolver',
          'eigenvector_ordering_to_optimizer', 'layout_optimizer', 'after_embedding']
QUAL = ROOT/'reports/benchmark-phase-costs-qualification-v1.json'


def parse(log, start, end):
    found = [[] for _ in MARKERS]
    for line in log.splitlines():
        match = re.match(r'^([A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d\d:\d\d:\d\d \d{4}) (.*)$', line)
        if match and match[2] in MARKERS:
            moment = datetime.strptime(match[1], '%a %b %d %H:%M:%S %Y').replace(tzinfo=timezone.utc)
            found[MARKERS.index(match[2])].append(moment)
    counts = list(map(len, found))
    if counts == [0]*5:
        return dict(status='unavailable_no_phase_markers', marker_counts=counts)
    if counts != [1]*5:
        return dict(status='unavailable_incomplete_or_ambiguous_markers', marker_counts=counts)
    points = [start]+[v[0] for v in found]+[end]
    seconds = [(b-a).total_seconds() for a,b in zip(points,points[1:])]
    assert min(seconds) >= 0, 'Nonmonotone or out-of-job phase timestamp'
    return dict(status='available', marker_counts=counts,
        markers_utc=[v[0].isoformat() for v in found],
        seconds=dict(zip(PHASES,seconds)), scheduler_span_seconds=(end-start).total_seconds())


def qualify():
    start=datetime(2026,10,24,23,59,56,tzinfo=timezone.utc)
    end=datetime(2026,10,25,0,0,3,tzinfo=timezone.utc)
    times=['Sat Oct 24 23:59:57 2026','Sat Oct 24 23:59:58 2026',
           'Sun Oct 25 00:00:00 2026','Sun Oct 25 00:00:01 2026','Sun Oct 25 00:00:02 2026']
    lines=[t+' '+m for t,m in zip(times,MARKERS)]
    result=parse('\n'.join(lines),start,end)
    assert list(result['seconds'].values()) == [1,1,2,1,1,1]
    assert sum(result['seconds'].values()) == 7
    assert parse('nonverbose summary',start,end)['status']=='unavailable_no_phase_markers'
    for bad in [lines[:-1],lines+[lines[0]]]:
        assert parse('\n'.join(bad),start,end)['status']=='unavailable_incomplete_or_ambiguous_markers'
    bad=lines.copy(); bad[1]=times[4]+' '+MARKERS[1]
    try: parse('\n'.join(bad),start,end)
    except AssertionError: pass
    else: raise AssertionError('Nonmonotone clock accepted')
    immutable(QUAL,dict(status='passed',midnight_rollover=True,exact_phase_sum=True,
        missing_and_duplicate_markers_explicit=True,nonmonotone_rejected=True,
        source=bind(Path(__file__)),completed_utc=now()))


def run():
    q=read(QUAL); assert q['status']=='passed' and q['source']==bind(Path(__file__))
    forecast=ROOT/'registrations/benchmark-fit-cost-forecast-v1.json'
    records=[]
    for family in read(forecast)['records']:
        if not family['method'].startswith('U'): continue
        conditions=[(v['training_rows'],v['fit']['path'],v['review']['path']) for v in family['historical']]
        conditions.append((4000000,family['target_fit'],family['target_review']))
        for n,fit_path,review_path in conditions:
            row=dict(dataset=family['dataset'],method=family['method'],training_rows=n,
                     fit_path=fit_path,review_path=review_path,status='pending_independent_review')
            if not Path(review_path).exists(): records.append(row); continue
            fit,review=read(fit_path),read(review_path)
            assert fit['status']=='complete' and review['status']=='passed' and not review['failures']
            assert review['fit_receipt']==bind(fit_path)
            jb=review.get('job_receipt',review.get('scheduler_receipt')); assert bind(jb['path'])==jb
            job=read(jb['path']); assert job['status']=='complete' and job['returncode']==0
            log=job['log']; log_path=log['path'] if isinstance(log,dict) else log
            if isinstance(log,dict): assert bind(log_path)==log
            result=parse(Path(log_path).read_text(),datetime.fromisoformat(job['started_utc']),datetime.fromisoformat(job['ended_utc']))
            if result['status']=='available':
                assert abs(result['scheduler_span_seconds']-job['wall_seconds'])<.1
            row.update(status=result['status'],phase=result,fit=bind(fit_path),review=bind(review_path),job=jb,
                       log=bind(log_path),reported_fit_seconds=fit['fit_seconds'],scheduler_wall_seconds=job['wall_seconds'])
            records.append(row)
    assert len(records)==50
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path=ROOT/'reports/benchmark-phase-costs'/(stamp+'.json')
    interpretation=('Second-resolution log boundaries describe wall-clock phases of accepted UMAP fits. '
        'The eigensolver interval excludes component checking and layout optimization. '
        'Phase timings are unavailable for historical nonverbose fits; no missing phase is inferred and no phase scaling exponent is fitted. '
        'CPU contention, graph structure and spectral convergence affect these intervals. '
        'Failed attempts, preparation, projection and scoring are excluded from this per-successful-fit table and remain in campaign cost accounting.')
    immutable(path,dict(status='complete',records=records,forecast=bind(forecast),qualification=bind(QUAL),
        interpretation=interpretation,source=bind(Path(__file__)),protected_roles_opened=False,observed_utc=now()))
    flat=[]
    for row in records:
        item={k:row.get(k) for k in ['dataset','method','training_rows','status','reported_fit_seconds','scheduler_wall_seconds','fit_path','review_path']}
        item.update({name+'_seconds':row.get('phase',{}).get('seconds',{}).get(name) for name in PHASES}); flat.append(item)
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    csv_path=ROOT/'delivery/benchmark-phase-costs.csv';csv_path.write_text(stream.getvalue())
    available=[r for r in records if r['status']=='available']
    lines=['# UMAP fit phase costs','',interpretation,'',f'Observed {now()}. {len(available)} fits have complete phase timestamps.','',
        '| Dataset | Method | Support | Eigensolver minutes | Layout minutes | Total fit minutes |','| --- | --- | ---: | ---: | ---: | ---: |']
    for row in available:
        phases=row['phase']['seconds'];lines.append(f"| {row['dataset']} | {row['method']} | {row['training_rows']:,} | {phases['eigensolver']/60:.2f} | {phases['layout_optimizer']/60:.2f} | {row['reported_fit_seconds']/60:.2f} |")
    lines += ['', 'U2-n60 changes negative-sample rate to 60; it retains 15 nonself source neighbors. Phase boundaries have one-second timestamp resolution.',
              '', '[All conditions and missingness](benchmark-phase-costs.csv).','']
    document=ROOT/'delivery/benchmark-phase-costs.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/benchmark-phase-costs-latest.json',dict(report=bind(path),csv=bind(csv_path),document=bind(document)))
    print(json.dumps(dict(report=str(path),conditions=len(records),available=len(available),historical_unavailable=sum(r['status'].startswith('unavailable') for r in records))))


if __name__=='__main__': {'qualify':qualify,'run':run}[sys.argv[1]]()
