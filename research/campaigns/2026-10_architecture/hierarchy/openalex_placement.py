"""Matched affine and conditional placement of the fixed nsr60 window pair."""
import gc
import time
from pathlib import Path
from threadpoolctl import threadpool_limits
from openalex_evaluation import *


def progress(stage, **extra):
    write(OUT / 'progress.json', {'status': stage, 'utc': now(), **extra})


def input_binding(plan):
    for folder, digest in plan['dependency_manifests'].items():
        directory = Path(folder)
        checked(directory / 'manifest.json', digest)
        for name, value in read(directory / 'manifest.json').items():
            checked(directory / name, value)
    for path, digest in plan['input_sha256'].items():
        check(); checked(Path(path), digest)


def assembly_audit(d):
    folder = FIT / f'fits/{d}d'; receipt = read(folder / 'complete.json')
    assert receipt['status'] == 'complete' and receipt['negative_sample_rate'] == 60
    checked(folder / 'stitched.f64.npy', receipt['stitched_sha256'])
    checked(folder / 'owner.i16.npy', receipt['owner_sha256'])
    native = np.load(C / f'training-generalization-v1/native-{d}d-training.f32.npy')
    final = np.load(folder / 'stitched.f64.npy'); owner = np.load(folder / 'owner.i16.npy')
    count = np.zeros(len(native), np.uint8)
    for window in range(128):
        check(); case = FIT / f'{d}d-w{window:03d}-nsr60'
        record = read(case / 'complete.json')
        for name in ['local.f32.npy', 'aligned.f64.npy']:
            checked(case / name, record['files'][name])
        ids = np.load(C / f'window-graph-v1/graphs/{d}d-c{window:03d}/anchor_indices.u32.npy')
        local = np.load(case / 'local.f32.npy').astype(np.float64)
        a = record['alignment']
        expected = a['scale'] * local @ np.asarray(a['rotation']) + a['offset']
        chosen = owner[ids] == window
        np.testing.assert_array_equal(expected[chosen], final[ids[chosen]])
        count[ids[chosen]] += 1
    np.testing.assert_array_equal(count, (owner >= 0).astype(np.uint8))
    np.testing.assert_array_equal(final[owner < 0], native[owner < 0])
    return native.astype(np.float64), final, {'covered_once': int(count.sum()),
         'uncovered_unchanged': True, 'all_owned_rows_reconstructed': True,
         'fit_receipt_sha256': sha(folder / 'complete.json')}


def make_maps(d, matrix, nearest, cosine):
    check(); started = time.monotonic()
    base = np.load(controls(d)['native'][0]); native, final, audit = assembly_audit(d)
    assert base.shape == (2005000, d) and native.shape == final.shape == (2000000, d)
    math = math_module(d); motion = final-native
    maps = {}; diagnostics = {}
    for case in ['translation', 'affine']:
        folder = OUT / f'maps/{d}d/{case}'; folder.mkdir(parents=True)
        maps[case] = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=base.shape)
        diagnostics[case] = {'clipped': 0, 'max_native_displacement': 0.}
    rawpath = OUT / f'maps/{d}d/affine/pre-totalcap.f32.npy'
    raw = np.lib.format.open_memmap(rawpath, mode='w+', dtype=np.float32, shape=base.shape)
    linear_clipped = 0; maximum_excess = -float('inf')
    for begin in range(0, len(base), 8192):
        check(); end = min(begin+8192, len(base)); nn = nearest[begin:end]; cos = cosine[begin:end]; b = base[begin:end]
        prop, _ = transport(b, motion, nn, cos)
        maps['translation'][begin:end], active = totalcap(b, prop)
        diagnostics['translation']['clipped'] += int(active.sum())
        prop, stats = math.affine_displacement(b, native, motion, nn, cos, .1)
        assert np.all(stats['linear_norm'] <= stats['cap_limit']+1e-12)
        linear_clipped += int(stats['cap_active'].sum()); raw[begin:end] = prop
        maps['affine'][begin:end], active = totalcap(b, prop)
        diagnostics['affine']['clipped'] += int(active.sum())
        # Independently reconstruct the intermediate bound from the saved FP32 proposal.
        w = np.exp((cos.astype(np.float64)-cos.astype(np.float64).max(1, keepdims=True))/.05); w /= w.sum(1, keepdims=True)
        change = motion[nn]; mean = np.sum(w[:, :, None]*change, axis=1)
        variance = np.sum(w*np.sum((change-mean[:, None])**2, axis=2), axis=1)
        excess = np.linalg.norm(prop.astype(np.float64)-b-mean, axis=1)-2*np.sqrt(variance)
        slack = 8*np.finfo(np.float32).eps*np.maximum(1, np.maximum(abs(prop), abs(b))).max(axis=1)
        assert np.all(excess <= slack); maximum_excess = max(maximum_excess, float(excess.max()))
        for case in maps:
            maximum = float(np.linalg.norm(maps[case][begin:end].astype(np.float64)-b, axis=1).max())
            assert maximum <= 5; diagnostics[case]['max_native_displacement'] = max(maximum, diagnostics[case]['max_native_displacement'])
    raw.flush()
    witness = np.unique(np.r_[[0, 271, 249999, 250000, 1999999, 2000000, 2000271, 2004999],
                        np.argsort(np.linalg.norm(raw.astype(np.float64)-base, axis=1))[-20:]])
    oracle = math.scalar_lstsq(base[witness], native, motion, nearest[witness], cosine[witness], .1)
    np.testing.assert_allclose(oracle, raw[witness], atol=2e-6, rtol=1e-7)
    oracle = scalar_cap(base[witness], oracle)
    np.testing.assert_allclose(oracle, maps['affine'][witness], atol=2e-6, rtol=1e-7)
    audit.update({'scalar_witnesses': witness.tolist(), 'scalar_max_error': float(abs(oracle-maps['affine'][witness]).max()),
                  'intermediate_max_bound_excess': maximum_excess, 'linear_clipped': linear_clipped})
    for case in maps:
        maps[case].flush(); folder = OUT / f'maps/{d}d/{case}'
        write(folder / 'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d,
              'case': case, 'coordinate_sha256': sha(folder / 'coordinates.f32.npy'),
              'contract_sha256': sha(OUT / 'contract.json'), 'geometry': diagnostics[case],
              'assembly_and_scalar_audit': audit, 'seconds_both_placements': time.monotonic()-started,
              'final_test_queries_used': False})
    # Same native-to-tSNE scale as the selected4M control. Local training anchors
    # stay fixed; every reference and query is placed independently.
    frame = read(C / f'support4m-projection-v1/complete-{d}d.json')
    center = np.asarray(frame['mean_native_coordinates']); scale = frame['scale']
    reference, shift = pc.fixed_reference((final-center)*scale)
    fixed = pc.array_sha(reference)
    initial = (maps['affine'].astype(np.float64)-center)*scale-shift
    np.testing.assert_allclose((initial+shift)/scale+center, maps['affine'], atol=1e-12, rtol=0)
    partial = pc.new_partial(initial, reference, matrix)
    folder = OUT / f'maps/{d}d/conditional'; folder.mkdir(parents=True)
    target = 100 if d == 2 else 10
    begin = time.monotonic()
    for step in range(5, target+1, 5):
        check(); pc.optimize(partial, 5)
        assert np.isfinite(partial).all() and pc.array_sha(reference) == fixed
        pc.save_state(folder / 'rolling.npz', partial, step)
        progress('conditional_placement', dimension=d, updates=step, target=target, seconds=time.monotonic()-begin)
    proposal = ((np.asarray(partial)+shift)/scale+center).astype(np.float32)
    points, clipped = totalcap(base, proposal)
    np.save(folder / 'coordinates.f32.npy', points)
    np.testing.assert_allclose(scalar_cap(base[witness], proposal[witness]), points[witness], atol=2e-6, rtol=1e-7)
    # Independent point batch checks that no query-query forces entered the fit.
    independent = pc.new_partial(initial[witness], reference, matrix[witness])
    for _ in range(0, target, 5):
        check(); pc.optimize(independent, 5)
    np.testing.assert_allclose(independent, partial[witness], atol=1e-12, rtol=0)
    write(folder / 'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d,
          'updates': target, 'coordinate_sha256': sha(folder / 'coordinates.f32.npy'),
          'state_sha256': sha(folder / 'rolling.npz'), 'contract_sha256': sha(OUT / 'contract.json'),
          'fixed_reference_sha256': fixed, 'fixed_reference_unchanged': True,
          'independent_point_batch_max_difference': float(abs(independent-partial[witness]).max()),
          'center': center.tolist(), 'scale': scale, 'shift': shift.tolist(),
          'native_totalcap5_clipped_rows': int(clipped.sum()),
          'max_native_displacement': float(np.linalg.norm(points.astype(np.float64)-base, axis=1).max()),
          'seconds': time.monotonic()-begin, 'final_test_queries_used': False})
    return audit


def analyze(plan):
    metadata = read(ROOT / 'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C / 'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT / 'validation/source-truth'),
              'density2m': truth_arrays(C / 'density-2m-v1/source-truth', nested=True)}
    values, records, boundaries, audits = {}, {}, {}, {}
    for d in [2, 3]:
        values[d], records[d], audits[d] = {}, {}, {}
        base = np.load(controls(d)['native'][0])
        centers = np.load(C / f'hierarchical-preflight-v1/centers-{d}d.f64.npy')
        dist = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)[:, :2]
        assert np.all(dist[:, 1] > 0)
        seam = dist[:, 0]/dist[:, 1] > .8
        boundaries[d] = {'seam': seam, 'interior': ~seam}
        for name, (path, folder) in controls(d).items():
            check(); points = np.load(path)
            # Bind the actual coordinates, not only saved score arrays.
            checked(path, read(folder / 'original250k/score.json')['binding']['coordinate_sha256'])
            values[d][name], records[d][name], audits[d][name] = verify_metrics(folder, points, metadata, truths, check)
        for case in ['translation', 'affine', 'conditional']:
            progress('scoring', dimension=d, case=case)
            path = OUT / f'maps/{d}d/{case}/coordinates.f32.npy'; points = np.load(path)
            folder = OUT / f'scores/{d}d/{case}'; folder.mkdir(parents=True)
            values[d][case], records[d][case] = score(points, folder,
                {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(path.parent / 'complete.json')}, metadata, truths, check)
            # The scorer already performs exhaustive recall and continuity witnesses.
            audits[d][case] = {p: {'exhaustive_recall': records[d][case][p]['exhaustive_witnesses'],
                                  'exhaustive_continuity': records[d][case][p]['continuity_witnesses']} for p in BUDGETS}
            np.save(folder / 'values.f64.npy', values[d][case])
            write(folder / 'complete.json', {'status': 'complete', 'utc': now(),
                  'coordinate_sha256': sha(path), 'values_sha256': sha(folder / 'values.f64.npy'),
                  'scores': {p: sha(folder / p / 'score.json') for p in BUDGETS}})
    results = {}
    for case in ['affine', 'conditional']:
        delta = np.concatenate([values[d][case]-values[d][c] for d in [2, 3] for c in CONTROLS], axis=1)
        assert delta.shape == (5000, 54)
        seed = plan['families'][case]['bootstrap_seed']; progress('bootstrap', case=case)
        boot = paired_bootstrap(delta, 100000, seed, check)
        ci = np.quantile(boot, [.025/54, 1-.025/54], axis=0).T
        np.save(OUT / f'{case}-differences.f64.npy', delta)
        np.save(OUT / f'{case}-bootstrap.f64.npy', boot)
        # The qualified bootstrap kernel is unchanged. Replay256 draws with the
        # independent explicit-index implementation, not another full100K job.
        replay = explicit_bootstrap(delta, 256, seed, check)
        np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
        contrasts = []
        for di, d in enumerate([2, 3]):
            for k, control in enumerate(CONTROLS):
                offset = di*27+k*9; mean = delta[:, offset:offset+9].mean(0); interval = ci[offset:offset+9]
                worst = macro(records[d][case], records[d][control])
                boundary = {label: (values[d][case][mask]-values[d][control][mask]).mean(0).tolist()
                            for label, mask in boundaries[d].items()}
                keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
                gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
                contrasts.append({'dimension': d, 'control': control, 'difference': mean.tolist(),
                    'family95_intervals': interval.tolist(), 'minimum_cohort_macro_difference': worst,
                    'boundary_differences': boundary, 'retention_passed': bool(keep),
                    'tight_gain_passed': bool(gain), 'screen_passed': bool(keep and gain)})
        results[case] = {'family_size': 54, 'bootstrap_resamples': 100000, 'seed': seed,
                        'independent_256_draw_replay_max_difference': float(abs(replay-boot[:256]).max()),
                        'comparisons': contrasts}
    return {'means': {str(d): {c: v.mean(0).tolist() for c, v in values[d].items()} for d in [2, 3]},
            'families': results, 'metric_witnesses': audits,
            'boundary_counts': {str(d): {k: int(v.sum()) for k, v in masks.items()} for d, masks in boundaries.items()}}


def run():
    start = time.monotonic()
    plan = read(H / 'openalex-nsr60-placement-intent-v1.json'); write(OUT / 'contract.json', plan)
    input_binding(plan); progress('qualification')
    qualification = {'status': 'passed', 'utc': now(), 'force_fixture': pc.scalar_force_fixture(),
                     'old_recipe': [qualify_old_kernel(d) for d in [2, 3]], 'candidate_quality_used': False}
    write(OUT / 'qualification.json', qualification)
    nearest = np.load(SEARCH / 'nearest.u32.npy', mmap_mode='r')
    cosine = np.load(SEARCH / 'cosine.f32.npy', mmap_mode='r')
    matrix = csr(nearest, cosine, 2000000)
    write(OUT / 'affinity.json', {'shape': list(matrix.shape), 'nnz': matrix.nnz,
          'data_sha256': pc.array_sha(matrix.data), 'indices_sha256': pc.array_sha(matrix.indices),
          'indptr_sha256': pc.array_sha(matrix.indptr), 'source_inputs_bound_in_contract': True})
    assembly = {}
    for d in [2, 3]:
        while not (FIT / f'fits/{d}d/complete.json').exists():
            check(); progress('waiting_for_training_fit', dimension=d)
            if (FIT / 'terminal.json').exists():
                assert read(FIT / 'terminal.json')['status'] == 'complete'
            time.sleep(5)
        progress('mapping', dimension=d); assembly[str(d)] = make_maps(d, matrix, nearest, cosine)
        gc.collect()
    del matrix; gc.collect()
    result = analyze(plan)
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
        'contract_sha256': sha(OUT / 'contract.json'), 'metrics': METRICS, **result,
        'assembly_audit': assembly, 'qualification_sha256': sha(OUT / 'qualification.json'),
        'scope': 'Adaptive reused-development comparison; two prospectively separate54-contrast families. Translation is diagnostic. Fresh confirmation required before promotion.',
        'final_test_queries_used': False, 'GPU_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
