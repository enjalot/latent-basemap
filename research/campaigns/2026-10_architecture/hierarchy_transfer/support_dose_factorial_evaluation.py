"""Fixed 2x2 training-support/schedule effects on original source truth."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from common import H, guard, now, read, sha, write
from followup_stats import analyze
from projection import project
from scaled_math import bound, placement_check, timing_gate
from score_math import map_recall, audit
from support_dose_factorial_math import BUDGETS, CONTRAST_NAMES, contrasts


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic()
    key = f'{name}-{dimension}d'
    folder = out / key
    folder.mkdir()
    fitroot = H / 'support-dose-factorial-maps-v1' / key
    fr = read(fitroot / 'complete.json')
    source = H / 'source-search-v1' / name
    sr = read(source / 'complete.json')
    truth = [bound(source, f, sr) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    cells, records = {}, {}
    for label, stage, stem in [('small800', 'dose-evaluation-v1', 'small800'),
                                ('large200', 'large-evaluation-v1', 'coarse200')]:
        root = H / stage / key
        r = read(root / 'complete.json')
        cells[label] = bound(root, stem + '-recall.f64.npy', r)
        mean = r['arms'][stem]['means'] if label == 'small800' else r['maps'][stem]['means']
        np.testing.assert_allclose(cells[label].mean(0), mean, rtol=0, atol=2e-13)
        np.save(folder / (label + '-recall.f64.npy'), cells[label])
        records[label] = {'reused_receipt_sha256': sha(root / 'complete.json'),
                           'score_sha256': sha(root / (stem + '-recall.f64.npy')),
                           'means': cells[label].mean(0).tolist(), 'incremental_projection_seconds': 0}
    for label, search_stage in [('small200', 'source-search-v1'), ('large800', 'large-source-search-v1')]:
        guard()
        source_root = H / search_stage / name
        source_record = read(source_root / 'complete.json')
        nearest = bound(source_root, 'nearest-support.i32.npy', source_record)
        cosine = bound(source_root, 'support-cosine.f64.npy', source_record)
        fixed = bound(fitroot, label + '.f32.npy', fr)
        indices, expected, check = placement_check(fixed, nearest, cosine)
        def progress(done, count):
            write(folder / 'progress.json', {'status': 'factorial_projection', 'utc': now(), 'cell': label,
                                             'rows': done, 'total': count})
        start = time.monotonic()
        points = project(fixed, nearest, cosine, batch=256, parallel=True, progress=progress)
        seconds = time.monotonic() - start
        np.testing.assert_array_equal(points[indices], expected)
        values, ties = map_recall(points[:262144], points[262144:], *truth, workers=2)
        witnesses = audit(points[:262144], points[262144:], *truth, values)
        np.save(folder / (label + '-projected.f32.npy'), points)
        np.save(folder / (label + '-recall.f64.npy'), values)
        cells[label] = values
        records[label] = {'means': values.mean(0).tolist(), 'projection_seconds': seconds,
                          'placement_check': check, 'full_distance_witnesses': witnesses, 'ties': ties,
                          'source_receipt_sha256': sha(source_root / 'complete.json'),
                          'fit_sha256': sha(fitroot / (label + '.f32.npy'))}
    delta = contrasts(cells)
    assert delta.shape == (2048, 20)
    columns = [{'contrast': name, 'budget': b} for name in CONTRAST_NAMES for b in BUDGETS]
    inference = analyze(name, key, delta, columns, 202610182520, folder)
    np.save(folder / 'query-delta.f64.npy', delta)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
              'cells': records, 'inference': inference, 'fit_receipt_sha256': sha(fitroot / 'complete.json'),
              'original_source_truth_receipt_sha256': sha(source / 'complete.json'),
              'original_role_receipt_sha256': sha(H / 'evaluation-panels-v1' / name / 'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'seconds': time.monotonic() - tick,
              'scope': 'Crossed support size and continuous training schedule. Epoch-dependent pruning/decay and update count change together; unchanged source truth and development roles, not fresh validation.'}
    write(folder / 'complete.json', result)
    return {'name': name, 'dimension': dimension, 'seconds': result['seconds'],
            'receipt_sha256': sha(folder / 'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H / 'support-dose-factorial-intent-v1.json')
    write(out / 'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*cases[0], str(out))]
    gate = timing_gate(records[0]['seconds'], sum(d / 2 for _, d in cases[1:]), 2, 7200)
    write(out / 'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(pending):
            records.append(future.result())
            write(out / 'progress.json', {'status': 'factorial_evaluation', 'utc': now(), 'complete': len(records), 'total': 16})
    total_bytes = sum(p.stat().st_size for root in [out, H / 'support-dose-factorial-maps-v1']
                      for p in root.rglob('*') if p.is_file())
    assert total_bytes < intent['resources']['extra_artifact_cap_gib'] * 2**30
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - tick,
                                 'cases': records, 'first_case_timing_gate': gate, 'artifact_bytes': total_bytes})


if __name__ == '__main__':
    run()
