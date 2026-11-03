"""Matched whole-region restart and four-child hierarchy, on fixed training roles."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from monet_fit_canary import umap, parameters, similarity, VENDOR

OUT = H / 'monet-hierarchy-fits-v1'
PARENTS = H / 'monet-parent-fits-v1'
GRAPHS = H / 'monet-child-graphs-v2'
REGIONS = H / 'monet-local-graphs-v1'
ROLES = H / 'monet-regional-roles-v1'
D = Path('/data2/monet')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def local_fit(data, target, center, d, seed, epochs, knn, distances, destination):
    check(); centered = target-target.mean(0)
    initial = (centered/abs(centered).max()*10).astype(np.float32)
    kwargs = parameters(d, seed, initial); kwargs.update(n_epochs=epochs, negative_sample_rate=60)
    tick = time.monotonic()
    with threadpool_limits(limits=4):
        model = umap.UMAP(**kwargs, precomputed_knn=(knn.copy(), distances.copy(), None))
        local = np.asarray(model.fit_transform(data), np.float32)
    seconds = time.monotonic()-tick
    assert local.shape == target.shape and np.isfinite(local).all()
    np.testing.assert_array_equal(model._knn_indices, knn); np.testing.assert_array_equal(model._knn_dists, distances)
    radius = np.linalg.norm(target-center, axis=1); bandwidth = float(np.median(radius))
    assert bandwidth > 0
    aligned, transform = similarity(local, target, np.exp(-(radius/bandwidth)**2))
    destination.mkdir()
    np.save(destination / 'local.f32.npy', local); np.save(destination / 'aligned.f64.npy', aligned)
    record = {'status': 'complete', 'utc': now(), 'rows': len(data), 'dimension': d, 'epochs': epochs,
              'negative_sample_rate': 60, 'seed': seed, 'fit_seconds': seconds, 'alignment': transform,
              'source_vectors_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(data)).cast('B')).hexdigest(),
              'files': {p.name: sha(p) for p in destination.glob('*.npy')}, 'query_features_used_in_fit': False}
    write(destination / 'complete.json', record)
    del model; gc.collect()
    return aligned, record


def one(spec):
    d, w = spec; key = f'{d}d-w{w:02d}'; tick = time.monotonic()
    while not (GRAPHS / key / 'complete.json').exists():
        check()
        if (GRAPHS / 'terminal.json').exists(): assert read(GRAPHS / 'terminal.json')['status'] == 'complete'
        time.sleep(5)
    graph = GRAPHS / key; graph_record = read(graph / 'complete.json')
    parent = PARENTS / key; parent_record = read(parent / 'complete.json')
    checked(parent / 'complete.json', graph_record['parent_fit_receipt_sha256'])
    checked(parent / 'parent100-aligned.f64.npy', parent_record['files']['parent100-aligned.f64.npy'])
    for name, digest in graph_record['files'].items(): checked(graph / name, digest)
    target = np.load(parent / 'parent100-aligned.f64.npy')
    region = REGIONS / key; r = read(region / 'complete.json')
    ids = np.load(ROLES / key / 'reference-fullpos.u32.npy'); data = np.empty((len(ids), 512), np.float32)
    for part, mask, offset in [('pool-20m', ids < 19344847, 0), ('pool-complement-88m', ids >= 19344847, 19344847)]:
        mm = np.load(D / part / 'clip512.f32.npy', mmap_mode='r'); data[mask] = mm[ids[mask]-offset]; del mm
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    assert np.isfinite(data).all()
    assert hashlib.sha256(memoryview(data).cast('B')).hexdigest() == r['reference_vectors_sha256']
    for name in ['neighbors-with-self.i32.npy', 'cosdist-with-self.f32.npy']: checked(region / name, r['files'][name])
    knn = np.load(region / 'neighbors-with-self.i32.npy')[:, :15].copy()
    dist = np.load(region / 'cosdist-with-self.f32.npy')[:, :15].copy()
    destination = OUT / key; destination.mkdir()
    seed = 2026101890+d*100+w
    restart, restart_record = local_fit(data, target, target.mean(0), d, seed, 100, knn, dist, destination / 'restart100')
    centers = np.load(graph / 'centers.f64.npy'); owner = np.load(graph / 'owner.i8.npy')
    stitched = target.copy(); seen = np.zeros(len(data), np.uint8); children = []
    for j in range(4):
        check(); sub = graph / f'child{j}'; record = read(sub / 'complete.json')
        for name, digest in record['files'].items(): checked(sub / name, digest)
        idx = np.load(sub / 'parent-indices.u32.npy')
        child_data = np.ascontiguousarray(data[idx])
        assert hashlib.sha256(memoryview(child_data).cast('B')).hexdigest() == record['source_vector_sha256']
        nn = np.load(sub / 'neighbors-with-self.i32.npy')[:, :15].copy()
        dd = np.load(sub / 'cosdist-with-self.f32.npy')[:, :15].copy()
        aligned, fitted = local_fit(child_data, target[idx], centers[j], d, seed+10000*(j+1), 71, nn, dd,
                                    destination / f'child{j}')
        take = owner[idx] == j
        assert not seen[idx[take]].any()
        stitched[idx[take]] = aligned[take]; seen[idx[take]] += 1
        children.append(fitted)
    np.testing.assert_array_equal(seen, (owner >= 0).astype(np.uint8))
    np.testing.assert_array_equal(stitched[owner < 0], target[owner < 0])
    np.save(destination / 'hierarchy-aligned.f64.npy', stitched)
    costs = {'flat_row_epochs': 200*len(ids), 'restart_row_epochs': 100*len(ids)+restart_record['epochs']*restart_record['rows'],
             'hierarchy_row_epochs': 100*len(ids)+sum(c['rows']*c['epochs'] for c in children)}
    assert costs == graph_record['row_epoch_budget']
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'rows': len(ids),
              'parent_fit_receipt_sha256': sha(parent / 'complete.json'),
              'child_graph_receipt_sha256': sha(graph / 'complete.json'),
              'hierarchy_sha256': sha(destination / 'hierarchy-aligned.f64.npy'),
              'restart': restart_record, 'children': children, 'row_epoch_budget': costs,
              'covered_once': int(seen.sum()), 'uncovered_keep_parent': int((owner < 0).sum()),
              'all_owned_rows_stitched_once': True, 'seconds': time.monotonic()-tick,
              'query_features_used_in_fit': False, 'candidate_quality_computed': False}
    write(destination / 'complete.json', result); del data; gc.collect()
    return result


def run():
    start = time.monotonic(); intent = H / 'monet-hierarchy-fit-execution-v1.json'; plan = read(intent)
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(Path(path), digest)
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR / name, digest)
    results = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, (d, w)) for d in [2, 3] for w in range(16)]
        for future in as_completed(pending):
            results.append(future.result())
            write(OUT / 'progress.json', {'status': 'fitting_hierarchy_and_restart_control', 'utc': now(),
                  'completed': len(results), 'total': 32, 'seconds': time.monotonic()-start})
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'regions': sorted(results, key=lambda r: (r['dimension'], r['window'])),
          'contract_sha256': sha(OUT / 'contract.json'), 'candidate_quality_computed': False,
          'scope': 'Training-only flat/restart/hierarchy artifacts; held-out placement and scoring remain separate.'})


if __name__ == '__main__': run()
