"""Same4M support/search and conditional placement for both admitted2D variants."""
import gc
import time
from pathlib import Path
from threadpoolctl import threadpool_limits
from openalex_evaluation import *
from openalex_placement import input_binding

OUT = H / 'openalex-strong-parent-scores-v1'
FIT = H / 'openalex-strong-parent-full-v1'
SEARCH = C / 'support4m-graph-v1/placement-search'
CASES = ['hard', 'taper']


def progress(status, **kw):
    write(OUT / 'progress.json', {'status': status, 'utc': now(), **kw})


def geometry_audit():
    path = FIT / 'fits/2d'; record = read(path / 'complete.json')
    for name, digest in record['files'].items(): checked(path / name, digest)
    owner = np.load(path / 'owner.i16.npy')
    parent = np.load(C / 'support4m-refinement-v2/fits/2d/i00050/anchors.f64.npy')
    checked(C / 'support4m-refinement-v2/fits/2d/i00050/anchors.f64.npy', record['parent_sha256'])
    frame = read(C / 'support4m-projection-v1/complete-2d.json')
    scale = frame['scale']; center = np.asarray(frame['mean_native_coordinates'])
    arrays = {name: np.load(path / f'{name}-anchors.f64.npy') for name in CASES}
    count = np.zeros(len(owner), np.uint8)
    for w in range(128):
        check(); folder = FIT / f'2d-w{w:03d}'; local_record = read(folder / 'complete.json')
        checked(folder / 'complete.json', record['window_receipts'][w]['receipt_sha256'])
        for name, digest in local_record['files'].items(): checked(folder / name, digest)
        rows = np.load(C / f'window-graph-v1/graphs/2d-c{w:03d}/anchor_indices.u32.npy')
        local = np.load(folder / 'local.f32.npy').astype(np.float64); a = local_record['alignment']
        aligned = a['scale']*local @ np.asarray(a['rotation'])+a['offset']
        baseline = parent[rows]/scale+center
        taper = np.load(folder / 'taper.f64.npy')
        for name, coordinates in [('hard', aligned), ('taper', baseline+taper[:, None]*(aligned-baseline))]:
            chosen = owner[rows] == w
            np.testing.assert_array_equal((coordinates[chosen]-center)*scale, arrays[name][rows[chosen]])
        count[rows[chosen]] += 1
    np.testing.assert_array_equal(count, (owner >= 0).astype(np.uint8))
    for array in arrays.values():
        np.testing.assert_array_equal(array[2000000:], parent[2000000:])
        np.testing.assert_array_equal(array[:2000000][owner < 0], parent[:2000000][owner < 0])
    audit = {'all_owned_rows_rebuilt_exactly': True, 'covered_first2M': int(count.sum()),
             'additional2M_and_uncovered_unchanged_exactly': True, 'fit_receipt_sha256': sha(path / 'complete.json')}
    write(OUT / 'geometry-audit.json', audit)
    return arrays, center, scale


def make_map(case, anchors, center, scale, matrix, nearest, cosine):
    check(); tick = time.monotonic(); d = 2
    base = np.load(controls(d)['native'][0])
    native = np.load(C / 'support4m-projection-v1/native-2d.f32.npy').astype(np.float64)
    motion = anchors/scale+center-native
    assert native.shape == motion.shape == (4000000, 2)
    assert base.shape == (2005000, 2)
    math = math_module(2); folder = OUT / f'maps/{case}/affine'; folder.mkdir(parents=True)
    path = folder / 'coordinates.f32.npy'
    affine = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=base.shape)
    raw = np.lib.format.open_memmap(folder / 'pre-totalcap.f32.npy', mode='w+', dtype=np.float32, shape=base.shape)
    clipped_count = 0; linear_clipped = 0; excess_max = -float('inf')
    for begin in range(0, len(base), 8192):
        check(); end = min(begin+8192, len(base)); nn = nearest[begin:end]; cos = cosine[begin:end]; b = base[begin:end]
        proposed, stats = math.affine_displacement(b, native, motion, nn, cos, .1)
        assert np.all(stats['linear_norm'] <= stats['cap_limit']+1e-12)
        raw[begin:end] = proposed; affine[begin:end], clipped = totalcap(b, proposed)
        clipped_count += int(clipped.sum()); linear_clipped += int(stats['cap_active'].sum())
        weights = np.exp((cos.astype(np.float64)-cos.astype(np.float64).max(1, keepdims=True))/.05)
        weights /= weights.sum(1, keepdims=True); change = motion[nn]
        mean = np.sum(weights[:, :, None]*change, axis=1)
        variance = np.sum(weights*np.sum((change-mean[:, None])**2, axis=2), axis=1)
        excess = np.linalg.norm(proposed.astype(np.float64)-b-mean, axis=1)-2*np.sqrt(variance)
        slack = 8*np.finfo(np.float32).eps*np.maximum(1, np.maximum(abs(proposed), abs(b))).max(axis=1)
        assert np.all(excess <= slack); excess_max = max(excess_max, float(excess.max()))
        assert np.linalg.norm(affine[begin:end].astype(np.float64)-b, axis=1).max() <= 5
    raw.flush(); affine.flush()
    witness = np.unique(np.r_[[0, 271, 249999, 250000, 1999999, 2000000, 2000271, 2004999],
                             np.argsort(np.linalg.norm(raw.astype(np.float64)-base, axis=1))[-20:]])
    oracle = math.scalar_lstsq(base[witness], native, motion, nearest[witness], cosine[witness], .1)
    np.testing.assert_allclose(oracle, raw[witness], atol=2e-6, rtol=1e-7)
    np.testing.assert_allclose(scalar_cap(base[witness], oracle), affine[witness], atol=2e-6, rtol=1e-7)
    write(folder / 'complete.json', {'status': 'complete', 'utc': now(), 'case': case,
          'coordinate_sha256': sha(path), 'pre_totalcap_sha256': sha(folder / 'pre-totalcap.f32.npy'),
          'maximum_intermediate_bound_excess': excess_max, 'linear_clipped': linear_clipped,
          'totalcap_clipped': clipped_count, 'scalar_witnesses': witness.tolist(),
          'scalar_max_error': float(abs(oracle-raw[witness]).max()), 'seconds': time.monotonic()-tick,
          'contract_sha256': sha(OUT / 'contract.json')})
    progress('conditional_placement', case=case, updates=0)
    reference, shift = pc.fixed_reference(anchors); fixed = pc.array_sha(reference)
    initial = (affine.astype(np.float64)-center)*scale-shift
    partial = pc.new_partial(initial, reference, matrix)
    folder = OUT / f'maps/{case}/conditional'; folder.mkdir(parents=True)
    begin = time.monotonic()
    for step in range(5, 101, 5):
        check(); pc.optimize(partial, 5)
        assert np.isfinite(partial).all() and fixed == pc.array_sha(reference)
        pc.save_state(folder / 'rolling.npz', partial, step)
        progress('conditional_placement', case=case, updates=step, seconds=time.monotonic()-begin)
    proposed = ((np.asarray(partial)+shift)/scale+center).astype(np.float32)
    points, clipped = totalcap(base, proposed)
    np.testing.assert_allclose(scalar_cap(base[witness], proposed[witness]), points[witness], atol=2e-6, rtol=1e-7)
    replay = pc.new_partial(initial[witness], reference, matrix[witness])
    for _ in range(0, 100, 5): check(); pc.optimize(replay, 5)
    np.testing.assert_allclose(replay, partial[witness], atol=1e-12, rtol=0)
    np.save(folder / 'coordinates.f32.npy', points)
    write(folder / 'complete.json', {'status': 'complete', 'utc': now(), 'case': case, 'updates': 100,
          'coordinate_sha256': sha(folder / 'coordinates.f32.npy'), 'state_sha256': sha(folder / 'rolling.npz'),
          'fixed_reference_unchanged': True, 'fixed_reference_sha256': fixed,
          'independent_batch_max_error': float(abs(replay-partial[witness]).max()),
          'max_native_displacement': float(np.linalg.norm(points.astype(np.float64)-base, axis=1).max()),
          'native_totalcap5_clipped': int(clipped.sum()), 'seconds': time.monotonic()-begin,
          'center': center.tolist(), 'scale': scale, 'shift': shift.tolist(),
          'support_count': 4000000, 'same4M_search_as_selected': True, 'final_test_queries_used': False})
    del reference, partial, matrix, native, motion, raw, affine; gc.collect()


def analyze(plan):
    metadata = read(ROOT / 'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C / 'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT / 'validation/source-truth'),
              'density2m': truth_arrays(C / 'density-2m-v1/source-truth', nested=True)}
    values = {}; records = {}
    for control, (path, folder) in controls(2).items():
        check(); points = np.load(path)
        checked(path, read(folder / 'original250k/score.json')['binding']['coordinate_sha256'])
        values[control], records[control], _ = verify_metrics(folder, points, metadata, truths, check)
    for case in CASES:
        for method in ['affine', 'conditional']:
            check(); key = f'{case}/{method}'; progress('scoring', case=case, method=method)
            path = OUT / f'maps/{key}/coordinates.f32.npy'; points = np.load(path)
            folder = OUT / f'scores/{key}'; folder.mkdir(parents=True)
            values[key], records[key] = score(points, folder,
                {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(path.parent / 'complete.json')}, metadata, truths, check)
            np.save(folder / 'values.f64.npy', values[key])
            write(folder / 'complete.json', {'status': 'complete', 'utc': now(),
                  'values_sha256': sha(folder / 'values.f64.npy'), 'coordinate_sha256': sha(path),
                  'scores': {p: sha(folder / p / 'score.json') for p in BUDGETS}})
    base = np.load(controls(2)['native'][0])[-5000:].astype(np.float64)
    centers = np.load(C / 'hierarchical-preflight-v1/centers-2d.f64.npy')
    dist = np.sort(np.linalg.norm(base[:, None]-centers, axis=2), axis=1)[:, :2]
    seam = dist[:, 0]/dist[:, 1] > .8; masks = {'seam': seam, 'interior': ~seam}
    families = {}
    for method in ['affine', 'conditional']:
        delta = np.concatenate([values[f'{case}/{method}']-values[c] for case in CASES for c in CONTROLS], axis=1)
        assert delta.shape == (5000, 54); seed = plan['families'][method]['bootstrap_seed']
        progress('bootstrap', method=method); boot = paired_bootstrap(delta, 100000, seed, check)
        interval = np.quantile(boot, [.025/54, 1-.025/54], axis=0).T
        replay = explicit_bootstrap(delta, 256, seed, check)
        np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
        np.save(OUT / f'{method}-differences.f64.npy', delta); np.save(OUT / f'{method}-bootstrap.f64.npy', boot)
        contrasts = []
        for i, case in enumerate(CASES):
            for k, control in enumerate(CONTROLS):
                offset = i*27+k*9; change = delta[:, offset:offset+9]; mean = change.mean(0); ci = interval[offset:offset+9]
                worst = macro(records[f'{case}/{method}'], records[control])
                boundary = {name: change[mask].mean(0).tolist() for name, mask in masks.items()}
                keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
                gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
                contrasts.append({'case': case, 'control': control, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(),
                      'minimum_cohort_macro_difference': worst, 'boundary_differences': boundary,
                      'retention_passed': bool(keep), 'tight_gain_passed': bool(gain), 'screen_passed': bool(keep and gain)})
        families[method] = {'family_size': 54, 'seed': seed, 'bootstrap_draws': 100000,
              'independent256draw_max_error': float(abs(replay-boot[:256]).max()), 'comparisons': contrasts}
    return {'means': {name: array.mean(0).tolist() for name, array in values.items()}, 'families': families,
            'boundary_counts': {name: int(mask.sum()) for name, mask in masks.items()}}


def run():
    start = time.monotonic(); plan = read(H / 'openalex-strong-parent-score-intent-v1.json')
    write(OUT / 'contract.json', plan); input_binding(plan)
    write(OUT / 'qualification.json', {'status': 'passed', 'utc': now(), 'old_selected32row_replay': qualify_old_kernel(2),
          'force_fixture': pc.scalar_force_fixture(), 'candidate_quality_used': False})
    while not (FIT / 'fits/2d/complete.json').exists():
        check(); progress('waiting_for_training_geometry')
        if (FIT / 'terminal.json').exists(): assert read(FIT / 'terminal.json')['status'] == 'complete'
        time.sleep(5)
    arrays, center, scale = geometry_audit()
    nn = np.load(SEARCH / 'nearest.u32.npy', mmap_mode='r'); cos = np.load(SEARCH / 'cosine.f32.npy', mmap_mode='r')
    matrix = csr(nn, cos, 4000000)
    write(OUT / 'affinity.json', {'shape': list(matrix.shape), 'nnz': matrix.nnz,
          'data_sha256': pc.array_sha(matrix.data), 'indices_sha256': pc.array_sha(matrix.indices),
          'indptr_sha256': pc.array_sha(matrix.indptr)})
    for case in CASES: make_map(case, arrays[case], center, scale, matrix, nn, cos)
    del matrix, arrays; gc.collect(); result = analyze(plan)
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, **result,
          'dimension': 2, 'map_rows': 2005000, 'support_rows': 4000000, 'source_search_k': 30,
          'scope': 'Original5K development only. First2M supports locally refitted; additional2M unchanged. Same4M search and same conditional schedule as incumbent.',
          'final_test_queries_used': False, 'new_confirmation_used': False, 'production_promotion': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
