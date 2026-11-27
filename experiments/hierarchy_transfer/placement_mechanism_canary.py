"""Small actual-data qualification before the full placement-mechanism sweep."""
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, PRIOR, guard, read, write, sha, now
from scaled_math import bound, placement_check
from assembly_math import transform
from placement_mechanism_math import remap, remap_audit, initialization_probe, fixture


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'placement-mechanism-intent-v1.json')
    write(out/'intent.json', intent)
    for root in [PRIOR/'code-v120', C/'window-umap-source-v1']:
        for name, digest in read(root/'manifest.json').items():
            assert sha(root/name) == digest
    records = []
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        pure = fixture()
        for name in intent['panels']:
            for d in intent['dimensions']:
                key = f'{name}-{d}d'
                parent, local = H/'parent-maps-v2'/key, H/'local-maps-v2'/key
                pr, lr = read(parent/'complete.json'), read(local/'complete.json')
                global_coordinate = bound(local, 'stitched.f64.npy', lr).astype(np.float32)
                for w in [0, 15]:
                    guard()
                    neighbor = H/'zoom-neighbors-v1'/key/f'w{w:02d}'
                    nr = read(neighbor/'complete.json')
                    nn, cosine = bound(neighbor, 'nearest.i32.npy', nr), bound(neighbor, 'cosine.f64.npy', nr)
                    pick = np.unique(np.r_[np.arange(4), np.arange(len(nn)-4, len(nn))])
                    nn, cosine = nn[pick], cosine[pick]
                    ids = bound(parent, f'window{w:02d}-ids.i32.npy', pr)
                    core = bound(parent, f'window{w:02d}-core.i32.npy', pr)
                    order, sorted_ids, local_nn, global_nn = remap(ids, nn)
                    mapping = remap_audit(ids, nn, order, sorted_ids, local_nn, global_nn)
                    sliced = global_coordinate[sorted_ids]
                    initialization = initialization_probe(global_coordinate, sliced, sorted_ids, global_nn, local_nn, cosine)
                    raw = bound(local, f'w{w:02d}-raw.f32.npy', lr)
                    aligned = bound(local, f'w{w:02d}-aligned.f64.npy', lr)
                    np.testing.assert_array_equal(aligned, transform(raw, lr['fits'][w]['alignment']))
                    np.testing.assert_array_equal(aligned[:len(core)].astype(np.float32), global_coordinate[core])
                    canaries = []
                    for coordinate, nearest in [(global_coordinate, global_nn), (sliced, local_nn),
                                                (aligned[order].astype(np.float32), local_nn), (raw[order], local_nn)]:
                        _, _, check = placement_check(coordinate, nearest, cosine)
                        canaries.append(check)
                    records.append({'name': name, 'dimension': d, 'window': w, 'actual_neighbor_rows': pick.tolist(),
                                    'mapping': mapping, 'initialization': initialization, 'placement_canaries': canaries,
                                    'local_fit_receipt_sha256': sha(local/'complete.json'),
                                    'neighbor_receipt_sha256': sha(neighbor/'complete.json'),
                                    'core_coordinates_bit_exact': True, 'raw_alignment_replay_bit_exact': True})
                    write(out/'progress.json', {'status': 'actual_placement_mechanism_canaries', 'utc': now(), 'complete': len(records), 'total': 32})
    assert len(records) == 32
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'pure_fixtures': pure, 'actual_windows': records, 'map_quality_scored': False,
                              'scope': 'Eight actual inputs from each of two windows per representation/dimension; every full-sweep window rechecks the same invariants.'})


if __name__ == '__main__':
    run()
