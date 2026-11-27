"""Prepare nested200K/1M eligible geometric windows; graph qualification next."""
import gc
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_roles import header

OUT = H/'monet-scale-windows-v1'
S = Path('/data/latent-basemap/sandbox')
WINDOWS = [0, 4, 8, 12]
SIZES = [200000, 1000000]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-windows-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    source = H/'monet-global-coverage-v1'; sr = read(source/'summary.json')
    checked(source/'eligible-reference.bool.npy', sr['files']['eligible-reference.bool.npy'])
    eligible = np.load(source/'eligible-reference.bool.npy')
    positions = np.flatnonzero(eligible).astype(np.uint32)
    assert len(positions) == sr['reference_rows']
    results = []
    expected_headers = read(H/'monet-regional-roles-v1/summary.json')['map_headers']
    for d in [2, 3]:
        check(); tick = time.monotonic()
        path = S/('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905')/'coords.f32.npy'
        before = header(path); assert before == next(r for r in expected_headers if r['path'] == str(path))
        radius_record = read(H/f'monet-global-radius-v1/{d}d/complete.json')
        checked(path, radius_record['fullmap_sha256'])
        mm = np.load(path, mmap_mode='r'); coords = mm[positions].astype(np.float64); del mm
        centers = np.load(H/f'monet-scale-geometry/clip4m-{d}d/centers.f64.npy')
        write(OUT/'progress.json', {'status': 'building_eligible_fullmap_tree', 'utc': now(), 'dimension': d, 'rows': len(coords)})
        tree = cKDTree(coords, leafsize=64, compact_nodes=False, balanced_tree=False)
        for w in WINDOWS:
            check(); key = f'{d}d-w{w:02d}'; folder = OUT/key; folder.mkdir()
            dist, idx = tree.query(centers[w], k=1000001, workers=4)
            radius = dist[999999]; tolerance = 8*np.finfo(np.float64).eps*max(1, radius)
            candidate = np.asarray(tree.query_ball_point(centers[w], radius+tolerance, workers=4), np.int64)
            exact = np.linalg.norm(coords[candidate]-centers[w], axis=1)
            ordered = np.lexsort((positions[candidate], exact)); selected = positions[candidate[ordered[:1000000]]]
            distances = exact[ordered[:1000000]]
            assert len(np.unique(selected)) == 1000000 and eligible[selected].all()
            original = H/'monet-regional-roles-v1'/key; rr = read(original/'roles.json')
            for name, digest in rr['files'].items(): checked(original/name, digest)
            oldref = np.load(original/'reference-fullpos.u32.npy')
            assert np.isin(oldref, selected[:200000]).all()
            np.save(folder/'reference-1000000-fullpos.u32.npy', selected)
            np.save(folder/'reference-200000-fullpos.u32.npy', selected[:200000])
            for role in ['development', 'confirmation']:
                os.link(original/f'{role}-fullpos.u32.npy', folder/f'{role}-fullpos.u32.npy')
            cuts = distances[np.array(SIZES)-1]; eps = 8*np.finfo(np.float64).eps*np.maximum(1, cuts)
            strict = np.zeros(2, np.int64); inclusive = np.zeros(2, np.int64)
            for begin in range(0, len(coords), 524288):
                check(); dd = np.linalg.norm(coords[begin:begin+524288]-centers[w], axis=1)
                strict += (dd[:, None] <= cuts-eps).sum(0); inclusive += (dd[:, None] <= cuts+eps).sum(0)
            assert np.all(strict < SIZES) and np.all(inclusive >= SIZES)
            selected_strict = np.array([(distances[:n] <= cut-tol).sum() for n, cut, tol in zip(SIZES, cuts, eps)])
            np.testing.assert_array_equal(selected_strict, strict)
            result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'sizes': SIZES,
                      'center': centers[w].tolist(), 'radii': cuts.tolist(),
                      'whole_population_boundary_counts': {'strict': strict.tolist(), 'inclusive': inclusive.tolist()},
                      'all_strictly_closer_points_included_independent_exhaustive_check': True,
                      'original_regional_reference_rows': len(oldref), 'original_reference_nested_in_200K': True,
                      'selection': 'Eligible globalrows;FP64nativeEuclidean order thenfullposition;complete1Mboundary candidates',
                      'input_roles_receipt_sha256': sha(original/'roles.json'),
                      'global_eligibility_sha256': sr['files']['eligible-reference.bool.npy'],
                      'reference_role_status': 'ID/family eligible;exact_query_vector_exclusion_and_source_graph_accuracy_pending',
                      'training_admitted': False, 'candidate_quality_computed': False, 'confirmation_quality_opened': False,
                      'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
            write(folder/'complete.json', result); results.append(result)
            write(OUT/'progress.json', {'status': 'qualified_geometric_size_windows', 'utc': now(),
                  'dimension': d, 'window': w, 'completed_regions': len(results), 'total_regions': 8})
        assert header(path) == before; del tree, coords; gc.collect()
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': results, 'training_admitted': False, 'confirmation_quality_opened': False,
          'scope': 'Geometry/identity preparation only for fixed8regions200K/1M scale tests. Same olddevelopmentandconfirmation identities;no queryfeatures read. Exact vector exclusion and sourcegraphs must qualify beforefit. No embeddingcache.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
