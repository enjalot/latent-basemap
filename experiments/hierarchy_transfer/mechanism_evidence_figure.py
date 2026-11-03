"""Display-only label repair from completed matrix data."""
import os
from pathlib import Path
import time
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from audit_validation_preparation import Audit
from mechanism_evidence_refresh import csv_rows, plot

def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary = a.stage('mechanism-evidence-matrix-v3')
    intent = read(root/'intent.json'); a.bind(root/'intent.json')
    display = csv_rows(root/'displayed-responses-and-original-intervals.csv')
    for r in display:
        r['dimension'] = int(r['dimension'])
        for f in ['delta_pp', 'CI_low_pp', 'CI_high_pp']: r[f] = float(r[f]) if r[f] else None
    plot(out, intent, display)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'source_summary_sha256': sha(root/'summary.json'), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.png', '.svg']},
        'scope': 'Display-only column-label wrapping; same saved128cells andalloriginalconfidenceintervals. No data,inferenceorclassification changed.'})

if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
