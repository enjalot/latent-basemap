"""32 full-density parent-prefix/flat fits, with no held-out scoring."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from monet_fit_canary import fit, VENDOR

OUT = H / 'monet-parent-fits-v1'
CANARY = H / 'monet-parent-prefix-canary-v1'
GRAPHS = H / 'monet-local-graphs-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def one(spec):
    d, w = spec
    while not (GRAPHS / f'{d}d-w{w:02d}/complete.json').exists():
        check()
        if (GRAPHS / 'terminal.json').exists(): assert read(GRAPHS / 'terminal.json')['status'] == 'complete'
        time.sleep(5)
    return fit(d, w, OUT / f'{d}d-w{w:02d}', False)


def run():
    start = time.monotonic(); plan = read(H / 'monet-hierarchy-comparison-intent-v1.json')
    write(OUT / 'contract.json', plan)
    checked(CANARY / 'summary.json', plan['canary_summary_sha256'])
    assert read(CANARY / 'terminal.json')['status'] == 'complete'
    for row in read(CANARY / 'summary.json')['dimensions']:
        assert row['flat200_bit_exact_to_scalar200_API'] and row['actual_optimizer_loops_at_snapshots'] == [100, 200]
    checked(VENDOR / 'manifest.json', plan['vendor_manifest_sha256'])
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR / name, digest)
    checked(C / 'local-window-preflight-code-v2/local_math.py', plan['local_math_sha256'])
    results = []
    for d in [2, 3]:
        previous = CANARY / f'{d}d-w00'; record = read(previous / 'complete.json')
        dest = OUT / previous.name; dest.mkdir()
        for name, digest in record['files'].items():
            checked(previous / name, digest); os.link(previous / name, dest / name)
        record['canary_reused'] = True
        record['canary_receipt_sha256'] = sha(previous / 'complete.json')
        write(dest / 'complete.json', record); results.append(record)
    cases = [(d, w) for d in [2, 3] for w in range(1, 16)]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, spec) for spec in cases]
        for future in as_completed(pending):
            record = future.result(); results.append(record)
            write(OUT / 'progress.json', {'status': 'fitting_parent_and_flat_views', 'utc': now(),
                  'completed': len(results), 'total': 32, 'canary_reused': 2,
                  'seconds': time.monotonic()-start})
    assert len(results) == 32
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'windows': sorted(results, key=lambda r: (r['dimension'], r['window'])), 'canary_reused': 2,
          'contract_sha256': sha(OUT / 'contract.json'), 'candidate_quality_computed': False,
          'next_stage': 'Exact child graphs from parent100 training geometry; then71-epoch child fits and matched unseen placement.'})


if __name__ == '__main__': run()
