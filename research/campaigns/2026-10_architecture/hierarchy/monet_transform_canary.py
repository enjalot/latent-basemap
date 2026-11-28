"""Numerical qualification only; no quality score or confirmation labels."""
import os
import time
import numpy as np
import numba
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from umap_frozen_transform import VENDOR, insert, wrapper_single, scalar_gradient_fixture

OUT = H / 'monet-transform-canary-v1'
INTENT = H / 'monet-transform-canary-intent-v1.json'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    start = time.monotonic(); plan = read(INTENT)
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR / name, digest)
    fixture = scalar_gradient_fixture(); results = []
    for d in [2, 3]:
        key = f'{d}d-w00'; graph = H / f'monet-local-graphs-v1/{key}'; parent = H / f'monet-parent-fits-v1/{key}'
        record = read(graph / 'complete.json')
        for name, digest in record['files'].items(): checked(graph / name, digest)
        nn = np.load(graph / 'development-nearest.i32.npy')[:8]
        cos = np.load(graph / 'development-cosine.f64.npy')[:8]
        dd = np.load(graph / 'cosdist-with-self.f32.npy')
        parent_record = read(parent / 'complete.json')
        for name, digest in parent_record['files'].items(): checked(parent / name, digest)
        raw = np.load(parent / 'flat200-local.f32.npy')
        result = {'dimension': d, 'region': key, 'modes': {}}
        for mode in ['standard', 'symmetric30']:
            check(); tick = time.monotonic()
            points, audit = insert(raw, nn, cos, mode=mode, reference_distances=dd, check=check)
            order = np.array([7, 2, 0, 5, 1, 6, 4, 3])
            permuted, _ = insert(raw, nn[order], cos[order], mode=mode, reference_distances=dd, check=check)
            np.testing.assert_array_equal(points[order], permuted)
            single = []
            for i in range(8):
                one, _ = insert(raw, nn[i:i+1], cos[i:i+1], mode=mode, reference_distances=dd, check=check)
                np.testing.assert_array_equal(one[0], points[i]); single.append(one[0])
            api_error = None
            if mode == 'standard':
                api = np.concatenate([wrapper_single(raw, nn[i:i+1], cos[i:i+1]) for i in range(8)])
                np.testing.assert_allclose(api, points, atol=3e-5, rtol=2e-6)
                api_error = float(abs(api-points).max())
            np.save(OUT / f'{d}d-{mode}.f32.npy', points)
            result['modes'][mode] = {'batch_and_permutation_bit_exact': True, 'fixed_reference_unchanged': audit['fixed_reference_unchanged'],
                  'public_single_query_transform_max_error': api_error, 'seconds_including_replays': time.monotonic()-tick}
        results.append(result)
        write(OUT / 'progress.json', {'status': 'qualifying_frozen_UMAP_insertion', 'utc': now(), 'dimensions_complete': len(results)})
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'dimensions': results, 'scalar_gradient_fixture': fixture,
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'candidate_quality_computed': False, 'confirmation_quality_opened': False,
          'scope': 'Frozen-reference UMAP compatibility-SGD qualification. Fits usedAdam; this is not the same optimizer. Standard membership matches single-query vendor transform; symmetric30 is an explicit incoming-edge approximation. No metric selection.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
