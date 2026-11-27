"""Crossed local schedules with fixed within-parent routing and source truth."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from projection import project
from scaled_math import bound, placement_check, view_scores, timing_gate
from followup_stats import analyze
from hierarchy_duration_math import CELLS, NEW, BASE, columns, contrasts, bytes_guard


def one(name, d, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(output))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    old = H/'scaled-evaluation-v1'/key
    original = read(old/'complete.json')
    truthroot = H/'source-search-v1'/name
    truth = [bound(truthroot, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    bindings = {str(old/'complete.json'): sha(old/'complete.json'), str(truthroot/'complete.json'): sha(truthroot/'complete.json')}
    fine, policies, records = {}, {}, {}
    for cell in CELLS:
        if cell not in NEW:
            fine[cell] = bound(old/cell, 'fine-recall.f64.npy')
            policies[cell] = bound(old, cell+'-recall.f64.npy', original)
            records[cell] = {'reused': True, 'incremental_projection_seconds': 0., 'receipt_sha256': sha(old/cell/'complete.json')}
            bindings[str(old/cell/'complete.json')] = sha(old/cell/'complete.json')
        else:
            base = BASE[cell]
            source = H/'scaled-local-source-v1'/key/base
            sr = read(source/'complete.json')
            fits = H/'hierarchy-duration-maps-v1'/key/cell
            fr = read(fits/'complete.json')
            route = bound(source, 'route.u8.npy', sr)
            points = np.empty((264192, d), np.float32)
            values, coverage = np.empty((2048, 2)), np.empty(2048)
            seen = np.zeros(264192, np.uint8)
            records_window, seconds = [], 0.
            for w in range(16):
                guard()
                root = source/f'w{w:02d}'
                wr = read(root/'complete.json')
                assert wr == sr['windows'][w]
                assert fr['fits'][w]['ancestry']['bindings'][str(root/'complete.json')] == sha(root/'complete.json')
                positions = bound(root, 'assigned-positions.i32.npy', wr)
                np.testing.assert_array_equal(positions, np.flatnonzero(route == w))
                nn, cosine = bound(root, 'nearest.i32.npy', wr), bound(root, 'support-cosine.f64.npy', wr)
                fixed = bound(fits, f'w{w:02d}-raw.f32.npy', fr)
                chosen, expected, check = placement_check(fixed, nn, cosine)
                start = time.monotonic()
                mapped = project(fixed, nn, cosine, batch=256, parallel=True)
                seconds += time.monotonic()-start
                np.testing.assert_array_equal(mapped[chosen], expected)
                points[positions] = mapped
                seen[positions] += 1
                refids = positions[positions < 262144]
                qids = positions[positions >= 262144]-262144
                if len(qids):
                    score, cov, witness = view_scores(refids, mapped[:len(refids)], qids, mapped[len(refids):], *truth)
                    values[qids], coverage[qids] = score, cov
                else:
                    witness = {'no_queries': True}
                records_window.append({'window': w, 'placement_check': check, 'score_audit': witness,
                                       'source_receipt_sha256': sha(root/'complete.json')})
                write(folder/'progress.json', {'status': 'hierarchy_duration_projection', 'utc': now(), 'cell': cell, 'windows_complete': w+1})
            assert np.all(seen == 1) and np.isfinite(points).all() and np.isfinite(values).all()
            expected_coverage = bound(old/base, 'source-route-coverage.f64.npy')
            np.testing.assert_array_equal(coverage, expected_coverage)
            assert np.all(values <= coverage[:, None]+1e-13)
            parent = 'parent100' if cell.startswith('parent100_') else 'parent200'
            parent_scores = bound(old, parent+'-recall.f64.npy', original)
            fine[cell] = values
            policies[cell] = np.column_stack([values[:, 0], parent_scores[:, 1:]])
            np.testing.assert_array_equal(policies[cell][:, 1:], bound(old, base+'-recall.f64.npy', original)[:, 1:])
            np.save(folder/(cell+'-per-view.f32.npy'), points)
            records[cell] = {'windows': records_window, 'incremental_projection_seconds': seconds,
                             'mean_source_route_coverage': float(coverage.mean()), 'within_parent_coverage_and_broad_policy_bitexact': True}
            for root in [source, fits, old/base]:
                bindings[str(root/'complete.json')] = sha(root/'complete.json')
        np.save(folder/(cell+'-fine-recall.f64.npy'), fine[cell])
        np.save(folder/(cell+'-recall.f64.npy'), policies[cell])
    policies['flat263_long'] = bound(old, 'flat263_long-recall.f64.npy', original)
    np.save(folder/'flat263_long-recall.f64.npy', policies['flat263_long'])
    delta = contrasts(fine, policies)
    inference = analyze(name, key, delta, columns(), 202610182700, folder)
    np.save(folder/'query-delta.f64.npy', delta)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'inference': inference,
        'fine_means': {c: v.mean(0).tolist() for c, v in fine.items()},
        'policy_means': {c: v.mean(0).tolist() for c, v in policies.items()}, 'cells': records,
        'bindings': bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'seconds': time.monotonic()-tick,
        'scope': 'Within-parent local schedule comparisons. Between-parent recipe includes geometry/partitions/routes/initialization. Exposed development query families, multi-view policies, no fresh/fullcorpus claim.'}
    write(folder/'complete.json', record)
    bytes_guard()
    return {'name': name, 'dimension': d, 'seconds': record['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'hierarchy-duration-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    records = [one(*cases[0], str(out))]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(pending):
            records.append(future.result())
            write(out/'progress.json', {'status': 'hierarchy_duration_evaluation', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    run()
