"""Compare assembling before global insertion with assembling after local insertion."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from assembly_math import transform, qualify_transform, fixture
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze


def bound(root, filename, receipt=None):
    receipt = read(root/'complete.json') if receipt is None else receipt
    assert sha(root/filename) == receipt['files'][filename]
    return np.load(root/filename)


def one(name, d, out):
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'source-search-v1'/name
    sr = read(source/'complete.json')
    ip, ids, mass = [bound(source, x, sr) for x in
                    ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    zoom, neighbor = H/'zoom-evaluation-v1'/key, H/'zoom-neighbors-v1'/key
    zr, nr = read(zoom/'complete.json'), read(neighbor/'complete.json')
    assert zr['source_search_receipt_sha256'] == sha(source/'complete.json')
    assert zr['zoom_neighbor_receipt_sha256'] == sha(neighbor/'complete.json')
    assert sha(neighbor/'route.u8.npy') == nr['route_sha256']
    route = np.load(neighbor/'route.u8.npy')
    raw = bound(zoom, 'per-view-raw.f32.npy', zr)
    assert raw.shape == (264192, d) and route.shape == (264192,) and route.max() < 16
    parent, local, frames = (H/s/key for s in ['parent-maps-v2', 'local-maps-v2', 'frame-fits-v1'])
    pr, lr, fr = (read(x/'complete.json') for x in [parent, local, frames])
    assert fr['parent_receipt_sha256'] == sha(parent/'complete.json')
    assert fr['local_receipt_sha256'] == sha(local/'complete.json')
    owner = bound(parent, 'owner.i16.npy', pr)
    assembled = np.empty_like(raw, dtype=np.float64)
    training = np.empty((65536, d), np.float64)
    seen = np.zeros(65536, np.uint8)
    qualifications = []
    similarity_seconds = 0.
    for fit in lr['fits']:
        guard()
        w, parameters = fit['window'], fit['alignment']
        train_raw = bound(local, f'w{w:02d}-raw.f32.npy', lr)
        aligned = transform(train_raw, parameters)
        saved = bound(local, f'w{w:02d}-aligned.f64.npy', lr)
        np.testing.assert_allclose(aligned, saved, atol=2e-12, rtol=0)
        core = bound(parent, f'window{w:02d}-core.i32.npy', pr)
        window_ids = bound(parent, f'window{w:02d}-ids.i32.npy', pr)
        np.testing.assert_array_equal(window_ids[:len(core)], core)
        assert np.all(owner[core] == w)
        training[core] = aligned[:len(core)]
        seen[core] += 1
        positions = np.flatnonzero(route == w)
        assert len(positions) > 32
        start = time.monotonic()
        assembled[positions] = transform(raw[positions], parameters)
        similarity_seconds += time.monotonic()-start
        qualifications.append({'window': w, 'rows': len(positions),
                               'training_alignment_max_error': float(abs(aligned-saved).max()),
                               **qualify_transform(raw[positions], parameters)})
    assert np.all(seen == 1) and np.isfinite(assembled).all()
    np.testing.assert_allclose(training, bound(local, 'stitched.f64.npy', lr), atol=2e-12, rtol=0)
    arms = [('local_stitch', 'stitched', None),
            ('local_source_frame', 'source-frame-1', 'source-frame-1'),
            ('local_overlap_frame', 'overlap-frame-1', 'overlap-frame-1')]
    static, frame_eval = H/'static-evaluation-v2'/key, H/'frame-evaluation-v1'/key
    br, er = read(static/'complete.json'), read(frame_eval/'complete.json')
    assert br['source_search_receipt_sha256'] == sha(source/'complete.json')
    assert er['source_receipt_sha256'] == sha(source/'complete.json')
    assert er['fit_receipt_sha256'] == sha(frames/'complete.json')
    scores = {'whole250': bound(static, 'whole250-recall.f64.npy', br)}
    maps, columns, delta = {}, [], []
    for label, control, shifted in arms:
        guard()
        start = time.monotonic()
        shift = np.zeros((16, d)) if shifted is None else bound(frames, f'{shifted}-translations.f64.npy', fr)
        expected_training = bound(local, 'stitched.f64.npy', lr) if shifted is None else bound(frames, f'{shifted}.f64.npy', fr)
        np.testing.assert_allclose(training+shift[owner], expected_training, atol=3e-12, rtol=0)
        value64 = assembled+shift[route]
        points = value64.astype(np.float32)
        rounding = np.linalg.norm(points.astype(np.float64)-value64, axis=1)
        actual_geometry = []
        for fit in lr['fits']:
            w = fit['window']
            positions = np.flatnonzero(route == w)
            parameters = {**fit['alignment'], 'offset': (np.asarray(fit['alignment']['offset'])+shift[w]).tolist()}
            actual_geometry.append({'window': w, **qualify_transform(raw[positions], parameters, observed=value64[positions])})
        np.save(folder/f'{label}-projected.f32.npy', points)
        assembly_seconds = time.monotonic()-start
        values, ties = map_recall(points[:262144], points[262144:], ip, ids, mass, workers=2)
        witness = audit(points[:262144], points[262144:], ip, ids, mass, values)
        np.save(folder/f'{label}-recall.f64.npy', values)
        scores[label] = values
        scores[control] = bound(static if shifted is None else frame_eval, f'{control}-recall.f64.npy', br if shifted is None else er)
        maps[label] = {'means': values.mean(0).tolist(), 'assembly_seconds_excludes_initial_similarity': assembly_seconds,
                       'ties': ties, 'full_distance_witnesses': witness,
                       'actual_transformed_and_translated_geometry': actual_geometry,
                       'FP32_rounding_norm_quantiles': np.quantile(rounding, [0, .5, .9, .99, 1]).tolist(),
                       'training_assembly_replayed': True}
        for baseline in [control, 'whole250']:
            delta.append(values-scores[baseline])
            columns.extend({'candidate': label, 'control': baseline, 'budget': b} for b in BUDGETS)
        write(folder/'progress.json', {'status': 'static_local_assembly', 'utc': now(), 'arm': label})
    differences = np.concatenate(delta, axis=1)
    assert differences.shape == (2048, 24)
    inference = analyze(name, key, differences, columns, 202610182040, folder)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': BUDGETS,
              'maps': maps, 'means': {k: v.mean(0).tolist() for k, v in scores.items()}, 'inference': inference,
              'alignment_qualification': qualifications,
              'source_receipt_sha256': sha(source/'complete.json'),
              'input_receipts': {str(x/'complete.json'): sha(x/'complete.json') for x in [zoom, neighbor, parent, local, frames, static, frame_eval]},
              'reused_local_projection_seconds': zr['projection_seconds'],
              'initial_similarity_seconds': similarity_seconds,
              'same_training_row_epochs': 250*65536, 'one_map_coordinate_payload_bytes': raw.nbytes,
              'extra_fits': 0, 'extra_source_searches': 0, 'extra_placement_updates': 0,
              'seconds': time.monotonic()-tick, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'scope': 'One static global map with all references eligible. Local insertion changes neighborhoods and negative context together. Conditional development evidence.'}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'local-assembly-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', fixture())
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'local_assembly', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
