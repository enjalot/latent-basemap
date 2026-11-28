"""Two new insertion frames complete a fixed scale by rigid-frame factorial."""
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
from assembly_math import transform, qualify_transform
from scaled_math import bound, placement_check, timing_gate
from placement_mechanism import fine_score
from placement_mechanism_math import remap, remap_audit
from placement_frame_math import CELLS, NEW, BUDGETS, frames, columns, deltas, fixture, bytes_guard
from score_math import map_recall, audit
from followup_stats import analyze

ENDPOINTS = {'raw': 'D_raw_sorted_then_align', 'full': 'C_local_aligned'}


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    roots = {label: H/stage/key for label, stage in [
        ('parent', 'parent-maps-v2'), ('local', 'local-maps-v2'),
        ('neighbor', 'zoom-neighbors-v1'), ('zoom', 'zoom-evaluation-v1'),
        ('mechanism', 'placement-mechanism-v1')]}
    rr = {label: read(root/'complete.json') for label, root in roots.items()}
    for label in ['parent', 'local', 'neighbor', 'zoom']:
        expected = rr['mechanism']['input_receipts'][label]
        assert expected['path'] == str(roots[label]/'complete.json')
        assert expected['sha256'] == sha(roots[label]/'complete.json')
    source = H/'source-search-v1'/name
    sr = read(source/'complete.json')
    assert rr['mechanism']['source_receipt_sha256'] == sha(source/'complete.json')
    truth = tuple(bound(source, f, sr) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
    route_path = roots['neighbor']/'route.u8.npy'
    assert sha(route_path) == rr['neighbor']['route_sha256']
    route = np.load(route_path)
    coverage = bound(roots['zoom'], 'source-route-coverage.f64.npy', rr['zoom'])
    oldpoints = {arm: bound(roots['mechanism'], label+'-projected.f32.npy', rr['mechanism']) for arm, label in ENDPOINTS.items()}
    outputs = {arm: np.empty((264192, d), np.float32) for arm in NEW}
    seen = np.zeros(264192, np.uint8)
    times = {arm: {'projection': 0., 'delivery_transform': 0.} for arm in NEW}
    windows = []
    for w in range(16):
        guard()
        root = roots['neighbor']/f'w{w:02d}'
        nr = read(root/'complete.json')
        pos = bound(root, 'assigned-positions.i32.npy', nr)
        np.testing.assert_array_equal(pos, np.flatnonzero(route == w))
        nn, cos = bound(root, 'nearest.i32.npy', nr), bound(root, 'cosine.f64.npy', nr)
        ids = bound(roots['parent'], f'window{w:02d}-ids.i32.npy', rr['parent'])
        assert nr['training_window_ids_sha256'] == sha(roots['parent']/f'window{w:02d}-ids.i32.npy')
        order, sorted_ids, local_nn, global_nn = remap(ids, nn)
        remapping = remap_audit(ids, nn, order, sorted_ids, local_nn, global_nn)
        raw = bound(roots['local'], f'w{w:02d}-raw.f32.npy', rr['local'])
        aligned = bound(roots['local'], f'w{w:02d}-aligned.f64.npy', rr['local'])
        parameters = rr['local']['fits'][w]['alignment']
        np.testing.assert_array_equal(transform(raw, parameters), aligned)
        raw = raw[order]
        replays, checks = {}, {}
        for arm in ['raw', 'full']:
            before, after = frames(parameters, arm)
            reference = transform(raw, before).astype(np.float32)
            if arm == 'raw':
                np.testing.assert_array_equal(reference, raw)
            else:
                np.testing.assert_array_equal(reference, aligned[order].astype(np.float32))
            chosen, expected, check = placement_check(reference, local_nn, cos)
            delivered = transform(expected, after).astype(np.float32)
            np.testing.assert_array_equal(delivered, oldpoints[arm][pos[chosen]])
            replays[arm] = {'placement_canary': check, 'original_delivered_points_bitexact': True}
        for arm in NEW:
            before, after = frames(parameters, arm)
            reference64 = transform(raw, before)
            geometry = qualify_transform(raw, before, observed=reference64)
            reference = reference64.astype(np.float32)
            chosen, expected, check = placement_check(reference, local_nn, cos)
            start = time.monotonic()
            points = project(reference, local_nn, cos, batch=256, parallel=True)
            times[arm]['projection'] += time.monotonic()-start
            np.testing.assert_array_equal(points[chosen], expected)
            start = time.monotonic()
            delivered64 = transform(points, after)
            delivery = qualify_transform(points, after, observed=delivered64)
            outputs[arm][pos] = delivered64.astype(np.float32)
            times[arm]['delivery_transform'] += time.monotonic()-start
            checks[arm] = {'before_geometry': geometry, 'placement_canary': check,
                          'production_canary_bitexact': True, 'delivery_geometry': delivery}
        seen[pos] += 1
        windows.append({'window': w, 'positions': len(pos), 'alignment': parameters,
                        'source_receipt_sha256': sha(root/'complete.json'),
                        'remapping': remapping, 'endpoint_replays': replays, 'new_arms': checks})
        write(folder/'progress.json', {'status': 'placement_frame_windows', 'utc': now(), 'complete': w+1, 'total': 16})
    assert np.all(seen == 1)
    global_scores, fine_scores, score_checks = {}, {}, {}
    for arm in CELLS:
        if arm in ENDPOINTS:
            for suffix in ['-recall.f64.npy', '-fine-recall.f64.npy']:
                source_path = roots['mechanism']/(ENDPOINTS[arm]+suffix)
                assert sha(source_path) == rr['mechanism']['files'][source_path.name]
                os.link(source_path, folder/(arm+suffix))
            global_scores[arm] = np.load(folder/(arm+'-recall.f64.npy'))
            fine_scores[arm] = np.load(folder/(arm+'-fine-recall.f64.npy'))
            score_checks[arm] = {'exact_reuse_of_completed_endpoint_scores': True}
        else:
            points = outputs[arm]
            assert np.isfinite(points).all()
            global_scores[arm], ties = map_recall(points[:262144], points[262144:], *truth, workers=2)
            global_check = audit(points[:262144], points[262144:], *truth, global_scores[arm])
            fine_scores[arm], fine_check = fine_score(points, route, truth, coverage)
            score_checks[arm] = {'global_distance_witnesses': global_check, 'fine_distance_witnesses': fine_check, 'ties': ties}
            for filename, a in [(arm+'-projected.f32.npy', points), (arm+'-recall.f64.npy', global_scores[arm]),
                                (arm+'-fine-recall.f64.npy', fine_scores[arm])]:
                np.save(folder/filename, a)
    delta = deltas(global_scores, fine_scores)
    assert delta.shape == (2048, 30)
    np.save(folder/'query-delta.f64.npy', delta)
    intent = read(H/'placement-frame-intent-v1.json')
    inference = analyze(name, key, delta, columns(), intent['inference']['seed'], folder)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
        'means': {'global': {k: v.mean(0).tolist() for k, v in global_scores.items()},
                  'exclusive_fine': {k: v.mean(0).tolist() for k, v in fine_scores.items()}},
        'inference': inference, 'windows': windows, 'score_checks': score_checks,
        'new_fits': 0, 'new_source_searches': 0, 'new_placement_times': times,
        'bindings': {str(p/'complete.json'): sha(p/'complete.json') for p in [*roots.values(), source]},
        'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'seconds': time.monotonic()-tick, 'scope': intent['scope']}
    write(folder/'complete.json', record)
    bytes_guard()
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json'), 'seconds': record['seconds']}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'placement-frame-intent-v1.json')
    for p, digest in intent['bindings'].items():
        assert sha(p) == digest
    for stage in ['placement-mechanism-v1', 'policy-comparisons-placement-v1', 'placement-frame-preflight-v1']:
        terminal = read(H/stage/'terminal.json')
        assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(H/stage/'summary.json')
    write(out/'intent.json', intent)
    write(out/'mathematical-fixtures.json', fixture())
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*jobs[0], out)]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in jobs[1:]), 2, 7200)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in jobs[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'placement_frame_cases', 'utc': now(), 'complete': len(records), 'total': len(jobs)})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    run()
