"""Replay qualified coverage prefix, then search one mixed 65K support."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import time
import gc
import mmap
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from gpu import Lease
from profiles import nearest, metrics, spectrum
from wide_source import qualify_normalization
from source_search import support_neighbors
from representative_math import unit64, greedy, coverage, distance_witness
from support_dose_factorial_math import exclusion_check
from scaled_math import bound, timing_gate
from mixture_support_math import select, fixtures, bytes_guard


def distance_summary(squared, mask):
    v = np.sqrt(np.maximum(0, squared[mask]))
    assert len(v) and np.isfinite(v).all()
    return {'rows': len(v), 'mean': float(v.mean()),
            'quantiles': np.quantile(v, [0, .1, .25, .5, .75, .9, 1]).tolist()}


def one(name, out, lease):
    tick = time.monotonic()
    guard()
    folder = out/name
    folder.mkdir()
    excluded = exclusion_check(name)
    training = H/'training-panels-v1'/name
    tr = read(training/'complete.json')
    assert sha(training/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
    reservoir = np.load(training/'vectors.f32.npy', mmap_mode='r')
    old = H/'representative-selection-v1'/name
    oldr = read(old/'complete.json')
    assert oldr['training_receipt_sha256'] == sha(training/'complete.json')
    old_order = bound(old, 'farthest-selection-order.i32.npy', oldr)
    normalized = unit64(reservoir)
    reservoir._mmap.madvise(mmap.MADV_DONTNEED)
    prefix, _, qualification = greedy(normalized, 16384, 'cuda', lease.check,
                                      folder, float(os.environ['TRANSFER_DEADLINE']))
    np.testing.assert_array_equal(prefix, old_order[:16384])
    indices, uniform = select(prefix)
    mixed_distance = coverage(normalized, indices, 'cuda', lease.check)
    witness = distance_witness(normalized, indices, mixed_distance)
    common = bound(old, 'common-unselected.bool.npy', oldr)
    common[indices] = False
    old_distances = {a: bound(old, a+'-minimum-squared-distance.f64.npy', oldr)
                     for a in ['uniform', 'farthest_first']}
    all_distances = {**old_distances, 'mixed25': mixed_distance}
    coverage_report = {a: {'all_reservoir': distance_summary(v, np.ones(len(v), bool)),
                           'common_unselected': distance_summary(v, common)}
                       for a, v in all_distances.items()}
    for filename, value in [('coverage-prefix.i32.npy', prefix), ('uniform-remainder.i32.npy', uniform),
                            ('indices.i32.npy', indices), ('minimum-squared-distance.f64.npy', mixed_distance),
                            ('common-unselected.bool.npy', common)]:
        np.save(folder/filename, value)
    del normalized, mixed_distance, old_distances, all_distances
    gc.collect()
    torch.cuda.empty_cache()
    x = np.array(reservoir[indices], np.float32)
    selected_sha = array_sha(x)
    del reservoir
    start = time.monotonic()
    graph_nn, graph_cos, graph_check = nearest(x, 50, lease, folder)
    graph_seconds = time.monotonic()-start
    assert graph_check['max_cosine_discrepancy'] <= 1e-12
    np.save(folder/'neighbors.i32.npy', graph_nn)
    np.save(folder/'cosine.f64.npy', graph_cos)
    geometry, _ = metrics(x, graph_nn, graph_cos)
    geometry['spectrum'], eigenvalues = spectrum(x)
    np.save(folder/'covariance-eigenvalues.f64.npy', eigenvalues)
    del graph_nn, graph_cos
    roles = H/'evaluation-panels-v1'/name
    rr = read(roles/'complete.json')
    query = np.concatenate([bound(roles, 'reference-vectors.f32.npy', rr),
                            bound(roles, 'query-vectors.f32.npy', rr)])
    assert len(query) == 264192
    start = time.monotonic()
    nn, cosine, placement_qualification = support_neighbors(x, query, lease, folder)
    search_seconds = time.monotonic()-start
    assert placement_qualification['max_score_error'] <= 1e-12
    np.save(folder/'nearest-support.i32.npy', nn)
    np.save(folder/'support-cosine.f64.npy', cosine)
    distances = np.sqrt(np.maximum(0, 2-2*cosine[262144:, 0]))
    np.save(folder/'query-nearest-support-distance.f64.npy', distances)
    original = H/'source-search-v1'/name
    orig = read(original/'complete.json')
    assert orig['role_receipt_sha256'] == sha(roles/'complete.json')
    old_cos = bound(original, 'support-cosine.f64.npy', orig)
    old_query = np.sqrt(np.maximum(0, 2-2*old_cos[262144:, 0]))
    record = {'status': 'complete', 'utc': now(), 'name': name, 'support_rows': 65536,
        'selected_vectors_sha256': selected_sha, 'fresh_exclusion': excluded,
        'greedy_prefix_qualification': qualification, 'prefix_replay_bitexact': True,
        'coverage_witness': witness, 'coverage': coverage_report,
        'graph_qualification': graph_check, 'placement_search_qualification': placement_qualification,
        'training_geometry': geometry, 'graph_seconds': graph_seconds,
        'placement_search_seconds': search_seconds,
        'query_mean_nearest_support_distance': float(distances.mean()),
        'query_mean_nearest_support_distance_delta': float((distances-old_query).mean()),
        'logical_greedy_row_distance_updates': 262144*16384,
        'bindings': {str(p): sha(p) for p in [training/'complete.json', old/'complete.json',
                    roles/'complete.json', original/'complete.json']},
        'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'seconds': time.monotonic()-tick, 'map_quality_scored': False}
    write(folder/'complete.json', record)
    bytes_guard()
    return {'name': name, 'seconds': record['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'mixture-support-intent-v1.json')
    write(out/'intent.json', intent)
    checks = fixtures()
    normalization = qualify_normalization()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with Lease('hierarchy-transfer-mixture-support') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in intent['panels']:
            records.append(one(name, out, lease))
            if len(records) == 1:
                dims = [np.load(H/'training-panels-v1'/n/'vectors.f32.npy', mmap_mode='r').shape[1]
                        for n in intent['panels']]
                gate = timing_gate(records[0]['seconds'], sum(d/dims[0] for d in dims[1:]), 1, 14400)
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
            write(out/'progress.json', {'status': 'mixed_support_source', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'fixtures': checks, 'normalization': normalization,
        'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard(), 'map_quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
