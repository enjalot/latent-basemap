"""Same16 view routers, with local insertion neighbors only for extra references."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from gpu import Lease
from wide_source import qualify_normalization
import source_search as kernels


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'wide-reference-intent-v1.json')
    write(out/'intent.json', intent)
    qualification = qualify_normalization()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with Lease('hierarchy-transfer-wide-zoom-neighbors') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in intent['panels']:
            source = H/'wide-source-v2'/name
            sr = read(source/'complete.json')
            assert sha(source/'small-nearest.i32.npy') == sr['files']['small-nearest.i32.npy']
            nn = np.load(source/'small-nearest.i32.npy', mmap_mode='r')[:, :15]
            extra_root = H/'wide-roles-v2'/name
            er = read(extra_root/'complete.json')
            assert sha(extra_root/'extra-vectors.f32.npy') == er['files']['extra-vectors.f32.npy']
            vectors = np.load(extra_root/'extra-vectors.f32.npy', mmap_mode='r')
            training = np.load(H/'training-panels-v1'/name/'vectors.f32.npy', mmap_mode='r')[:65536]
            for d in [2, 3]:
                guard()
                key = f'{name}-{d}d'
                folder = out/key
                folder.mkdir()
                parent = H/'parent-maps-v2'/key
                pr = read(parent/'complete.json')
                assert sha(parent/'owner.i16.npy') == pr['files']['owner.i16.npy']
                owner = np.load(parent/'owner.i16.npy')
                labels = owner[nn]
                counts = np.column_stack([(labels == window).sum(1) for window in range(16)])
                route = np.argmax(counts, axis=1).astype(np.uint8)
                old = H/'zoom-neighbors-v1'/key
                assert sha(old/'route.u8.npy') == read(old/'complete.json')['route_sha256']
                original_route = np.load(old/'route.u8.npy')
                np.testing.assert_array_equal(route[:262144], original_route[:262144])
                np.testing.assert_array_equal(route[1048576:], original_route[262144:])
                np.save(folder/'route.u8.npy', route)
                windows = []
                for window in range(16):
                    part = folder/f'w{window:02d}'
                    part.mkdir()
                    positions = np.flatnonzero(route[262144:1048576] == window).astype(np.int32)+262144
                    filename = f'window{window:02d}-ids.i32.npy'
                    assert sha(parent/filename) == pr['files'][filename]
                    ids = np.load(parent/filename)
                    assert len(positions) >= 16
                    nearest, cosine, checked = kernels.support_neighbors(training[ids], vectors[positions-262144], lease, part)
                    assert checked['max_score_error'] <= 1e-12
                    for filename, value in [('extra-positions.i32.npy', positions), ('nearest.i32.npy', nearest), ('cosine.f64.npy', cosine)]:
                        np.save(part/filename, value)
                    record = {'status': 'complete', 'utc': now(), 'window': window, 'extra_references': len(positions),
                              'qualification': checked, 'training_window_ids_sha256': sha(parent/f'window{window:02d}-ids.i32.npy'),
                              'files': {p.name: sha(p) for p in part.glob('*.npy')}}
                    write(part/'complete.json', record)
                    windows.append(record)
                    write(folder/'progress.json', {'status': 'extra_reference_local_neighbors', 'utc': now(), 'windows_complete': window+1})
                assert sum(x['extra_references'] for x in windows) == 786432
                record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'windows': windows,
                          'source_receipt_sha256': sha(source/'complete.json'), 'route_sha256': sha(folder/'route.u8.npy'),
                          'original_reference_and_query_routing_bitexact': True, 'map_quality_scored': False}
                write(folder/'complete.json', record)
                records.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')})
                write(out/'progress.json', {'status': 'wide_zoom_source_cases', 'utc': now(), 'completed': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'cases': records, 'normalization_qualification': qualification})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
