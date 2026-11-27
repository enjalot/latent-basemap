"""Qualified graphs and placement neighbors for alternative equal-size supports."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from gpu import Lease
from profiles import nearest, metrics, spectrum
from wide_source import qualify_normalization
import source_search as kernels


def hardlink_bound(source, filename, destination, receipt):
    assert sha(source/filename) == receipt['files'][filename]
    os.link(source/filename, destination/filename)


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'representative-support-intent-v1.json')
    write(out/'intent.json', intent)
    normalization = qualify_normalization()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with Lease('hierarchy-transfer-representative-source') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in intent['panels']:
            selection = H/'representative-selection-v1'/name
            sel = read(selection/'complete.json')
            training = H/'training-panels-v1'/name
            tr = read(training/'complete.json')
            assert sel['training_receipt_sha256'] == sha(training/'complete.json')
            assert sha(training/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
            reservoir = np.load(training/'vectors.f32.npy', mmap_mode='r')
            roles = H/'evaluation-panels-v1'/name
            rr = read(roles/'complete.json')
            for filename in ['reference-vectors.f32.npy', 'query-vectors.f32.npy']:
                assert sha(roles/filename) == rr['files'][filename]
            query = np.concatenate([np.load(roles/'reference-vectors.f32.npy'), np.load(roles/'query-vectors.f32.npy')])
            original_search = H/'source-search-v1'/name
            original = read(original_search/'complete.json')
            assert original['role_receipt_sha256'] == sha(roles/'complete.json')
            assert sha(original_search/'support-cosine.f64.npy') == original['files']['support-cosine.f64.npy']
            original_cosine = np.load(original_search/'support-cosine.f64.npy', mmap_mode='r')
            for arm in intent['arms']:
                guard()
                folder = out/name/arm
                folder.mkdir(parents=True)
                path = selection/f'{arm}-indices.i32.npy'
                assert sha(path) == sel['files'][path.name]
                indices = np.load(path)
                assert len(indices) == 65536 and np.all(np.diff(indices) > 0)
                x = np.array(reservoir[indices], np.float32)
                assert array_sha(x) == sel['coverage'][arm]['selected_source_vector_sha256']
                identity = np.array_equal(indices, np.arange(65536))
                arm_tick = time.monotonic()
                if identity:
                    profile = H/'profiles-v1'/name
                    pr = read(profile/'complete.json')
                    for filename in ['neighbors.i32.npy', 'cosine.f64.npy', 'covariance-eigenvalues.f64.npy']:
                        hardlink_bound(profile, filename, folder, pr)
                    for filename in ['nearest-support.i32.npy', 'support-cosine.f64.npy']:
                        hardlink_bound(original_search, filename, folder, original)
                    graph_check = pr['source_neighbor_qualification']
                    placement_check = original['neighbor_qualification']
                    geometry = {'identity_profile_receipt_sha256': sha(profile/'complete.json')}
                    search_seconds, graph_seconds = 0., 0.
                else:
                    start = time.monotonic()
                    graph_nn, graph_cos, graph_check = nearest(x, 50, lease, folder)
                    graph_seconds = time.monotonic()-start
                    assert graph_check['max_cosine_discrepancy'] <= 1e-12
                    np.save(folder/'neighbors.i32.npy', graph_nn)
                    np.save(folder/'cosine.f64.npy', graph_cos)
                    geometry, _ = metrics(x, graph_nn, graph_cos)
                    geometry['spectrum'], eigenvalues = spectrum(x)
                    np.save(folder/'covariance-eigenvalues.f64.npy', eigenvalues)
                    start = time.monotonic()
                    nn, cosine, placement_check = kernels.support_neighbors(x, query, lease, folder)
                    search_seconds = time.monotonic()-start
                    assert placement_check['max_score_error'] <= 1e-12
                    np.save(folder/'nearest-support.i32.npy', nn)
                    np.save(folder/'support-cosine.f64.npy', cosine)
                    del nn, cosine, graph_nn, graph_cos
                cosine = np.load(folder/'support-cosine.f64.npy', mmap_mode='r')
                query_distance = np.sqrt(np.maximum(0, 2-2*cosine[262144:, 0]))
                old_distance = np.sqrt(np.maximum(0, 2-2*original_cosine[262144:, 0]))
                np.save(folder/'query-nearest-support-distance.f64.npy', query_distance)
                record = {'status': 'complete', 'utc': now(), 'name': name, 'arm': arm,
                          'support_rows': 65536, 'identity_to_uniform': identity,
                          'graph_qualification': graph_check, 'placement_search_qualification': placement_check,
                          'training_geometry': geometry, 'graph_seconds': graph_seconds, 'placement_search_seconds': search_seconds,
                          'query_mean_nearest_support_distance_delta': float((query_distance-old_distance).mean()),
                          'selection_receipt_sha256': sha(selection/'complete.json'),
                          'selected_positions_sha256': sha(path), 'selected_vectors_sha256': array_sha(x),
                          'role_receipt_sha256': sha(roles/'complete.json'),
                          'original_truth_receipt_sha256': sha(original_search/'complete.json'),
                          'seconds': time.monotonic()-arm_tick, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                          'map_quality_scored': False}
                write(folder/'complete.json', record)
                records.append({'name': name, 'arm': arm, 'receipt_sha256': sha(folder/'complete.json')})
                write(out/'progress.json', {'status': 'representative_source', 'utc': now(), 'completed': len(records), 'total': 16})
                del x, cosine
            del query, reservoir, original_cosine
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'cases': records, 'normalization_qualification': normalization, 'map_quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
