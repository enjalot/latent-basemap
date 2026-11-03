"""Actual-runtime endpoint replay before admitting the new frame factorial."""
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from scaled_math import bound, placement_check
from placement_mechanism_math import remap
from placement_frame_math import CELLS, frames, fixture, columns
from assembly_math import transform, qualify_transform
from report_policy_comparisons import specification, Scores


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'placement-frame-intent-v1.json')
    assert specification('placement_frame', intent) == columns()
    checks = []
    for d in [2, 3]:
        key = f'monet-clip512-{d}d'
        parent, local, neighbor, mechanism = [H/s/key for s in [
            'parent-maps-v2', 'local-maps-v2', 'zoom-neighbors-v1', 'placement-mechanism-v1']]
        root = neighbor/'w00'
        ids = bound(parent, 'window00-ids.i32.npy')
        nn, cos = bound(root, 'nearest.i32.npy'), bound(root, 'cosine.f64.npy')
        pos = bound(root, 'assigned-positions.i32.npy')
        chosen = np.r_[np.flatnonzero(pos < 262144)[:4], np.flatnonzero(pos >= 262144)[:4]]
        assert len(chosen) == 8
        order, _, local_nn, _ = remap(ids, nn[chosen])
        parameters = read(local/'complete.json')['fits'][0]['alignment']
        raw = bound(local, 'w00-raw.f32.npy')[order]
        for arm in CELLS:
            before, after = frames(parameters, arm)
            reference = transform(raw, before).astype(np.float32)
            ix, result, witness = placement_check(reference, local_nn, cos[chosen])
            np.testing.assert_array_equal(ix, np.arange(8))
            delivered = transform(result, after)
            qualify_transform(result, after, observed=delivered)
            if arm in ['raw', 'full']:
                original = 'D_raw_sorted_then_align' if arm == 'raw' else 'C_local_aligned'
                old = bound(mechanism, original+'-projected.f32.npy')
                np.testing.assert_array_equal(delivered.astype(np.float32), old[pos[chosen]])
            checks.append({'dimension': d, 'cell': arm, 'old_endpoint_bitexact': arm in ['raw', 'full'],
                'canary': witness, 'real_reference_queries': [4, 4],
                'mechanism_receipt_sha256': sha(mechanism/'complete.json')})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'mathematical_fixtures': fixture(), 'actual_input_checks': checks,
        'old_endpoint_replays': 4, 'actual_new_arm_canaries': 4,
        'interpretation': 'New-arm points used solely for numerical qualification; no new-arm quality scores computed.',
        'fresh_validation_vectors_or_quality_read': False})


if __name__ == '__main__':
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
