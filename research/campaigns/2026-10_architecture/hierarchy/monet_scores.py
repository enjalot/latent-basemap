"""Unseen-query regional evaluation with matched placement and three controls."""
import gc
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from monet_roles import header
from openalex_evaluation import pc, csr, math_module, totalcap, scalar_cap, paired_bootstrap, explicit_bootstrap
from score_validation import map_recall

OUT = H / 'monet-hierarchy-scores-v1'
FITS = H / 'monet-hierarchy-fits-v1'
PARENTS = H / 'monet-parent-fits-v1'
GRAPHS = H / 'monet-child-graphs-v2'
REGIONS = H / 'monet-local-graphs-v1'
ROLES = H / 'monet-regional-roles-v1'
META = H / 'monet-identity-metadata-v1'
S = Path('/data/latent-basemap/sandbox')
CASES = ['native', 'parent100', 'flat200', 'restart100', 'hierarchy']
CONTROLS = ['flat200', 'restart100', 'native']
BUDGETS = [15, 250, 2000]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def exhaustive_recall(reference, queries, offsets, indices, mass):
    """All128 query rows independently use exhaustive map-distance partitions."""
    result = np.empty((len(queries), len(BUDGETS)), np.float64)
    for i, q in enumerate(queries.astype(np.float64)):
        check(); distances = np.linalg.norm(reference.astype(np.float64)-q, axis=1)
        lo, hi = int(offsets[i]), int(offsets[i+1]); true_dist = distances[indices[lo:hi]]
        for bi, budget in enumerate(BUDGETS):
            boundary = np.partition(distances, budget-1)[budget-1]
            tol = 8*np.finfo(np.float64).eps*max(1, boundary)
            inside = int((distances <= boundary-tol).sum()) if boundary-tol >= 0 else 0
            total = int((distances <= boundary+tol).sum())
            assert inside <= budget <= total and total > inside
            credit = np.where(true_dist <= boundary-tol, 1.,
                              np.where(true_dist <= boundary+tol, (budget-inside)/(total-inside), 0.))
            result[i, bi] = sum(float(a)*float(b) for a, b in zip(mass[lo:hi], credit))/15
    return result


def bind_geometry(d, w):
    key = f'{d}d-w{w:02d}'; fitted = FITS / key; parent = PARENTS / key; graph = GRAPHS / key
    fr = read(fitted / 'complete.json'); pr = read(parent / 'complete.json'); gr = read(graph / 'complete.json')
    assert fr['status'] == pr['status'] == gr['status'] == 'complete'
    checked(parent / 'complete.json', fr['parent_fit_receipt_sha256'])
    checked(graph / 'complete.json', fr['child_graph_receipt_sha256'])
    for name, digest in pr['files'].items(): checked(parent / name, digest)
    for name, digest in gr['files'].items(): checked(graph / name, digest)
    checked(fitted / 'hierarchy-aligned.f64.npy', fr['hierarchy_sha256'])
    for name, digest in fr['restart']['files'].items(): checked(fitted / 'restart100' / name, digest)
    target = np.load(parent / 'parent100-aligned.f64.npy'); final = np.load(fitted / 'hierarchy-aligned.f64.npy')
    owner = np.load(graph / 'owner.i8.npy'); seen = np.zeros(len(target), np.uint8)
    for j, child in enumerate(fr['children']):
        for name, digest in child['files'].items(): checked(fitted / f'child{j}' / name, digest)
        idx = np.load(graph / f'child{j}/parent-indices.u32.npy'); take = owner[idx] == j
        local = np.load(fitted / f'child{j}/local.f32.npy').astype(np.float64); a = child['alignment']
        rebuilt = a['scale']*local @ np.asarray(a['rotation'])+a['offset']
        np.testing.assert_array_equal(rebuilt, np.load(fitted / f'child{j}/aligned.f64.npy'))
        np.testing.assert_array_equal(rebuilt[take], final[idx[take]])
        seen[idx[take]] += 1
    np.testing.assert_array_equal(seen, (owner >= 0).astype(np.uint8))
    np.testing.assert_array_equal(final[owner < 0], target[owner < 0])
    return {'parent100': target, 'flat200': np.load(parent / 'flat200-aligned.f64.npy'),
            'restart100': np.load(fitted / 'restart100/aligned.f64.npy'), 'hierarchy': final}, {
                'fit_receipt_sha256': sha(fitted / 'complete.json'), 'all_owned_rows_rebuilt_exactly': True,
                'uncovered_unchanged': True, 'row_epoch_budget': fr['row_epoch_budget']}


def region(d, w):
    tick = time.monotonic(); key = f'{d}d-w{w:02d}'; folder = OUT / key; folder.mkdir()
    geometries, audit = bind_geometry(d, w)
    rp = ROLES / key; gr = REGIONS / key; record = read(gr / 'complete.json')
    for name, digest in record['files'].items(): checked(gr / name, digest)
    role = read(rp / 'roles.json')
    for name, digest in role['files'].items(): checked(rp / name, digest)
    ids = np.load(rp / 'reference-fullpos.u32.npy'); qids = np.load(rp / 'development-fullpos.u32.npy')
    path = S / ('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905') / 'coords.f32.npy'
    mm = np.load(path, mmap_mode='r'); native = mm[ids].astype(np.float64); queries = mm[qids].astype(np.float64); del mm
    center = native.mean(0); scale = 10/abs(native-center).max()
    base = ((queries-center)*scale).astype(np.float32); native = (native-center)*scale
    geometries = {'native': native, **{name: (a-center)*scale for name, a in geometries.items()}}
    nn = np.load(gr / 'development-nearest.i32.npy'); cos = np.load(gr / 'development-cosine.f64.npy')
    assert nn.shape == cos.shape == (128, 30)
    matrix = csr(nn, cos, len(native))
    truth = [np.load(gr / name) for name in ['truth-indptr.u32.npy', 'truth-indices.u32.npy', 'truth-weights.f64.npy']]
    labels = np.load(META / 'source.u8.npy', mmap_mode='r')[qids]
    np.save(folder / 'query-source.u8.npy', labels)
    values = {}; records = {}; math = math_module(d)
    witness = np.array([0, 63, 64, 127])
    for name in CASES:
        check(); begin = time.monotonic(); target = geometries[name]
        proposed, stats = math.affine_displacement(base, native, target-native, nn, cos, .1)
        assert np.all(stats['linear_norm'] <= stats['cap_limit']+1e-12)
        independent = math.scalar_lstsq(base, native, target-native, nn, cos, .1)
        np.testing.assert_allclose(independent, proposed, atol=2e-6, rtol=1e-7)
        affine, clipped_affine = totalcap(base, proposed)
        np.testing.assert_allclose(scalar_cap(base, independent), affine, atol=2e-6, rtol=1e-7)
        reference, shift = pc.fixed_reference(target); fixed = pc.array_sha(reference)
        initial = affine.astype(np.float64)-shift
        partial = pc.new_partial(initial, reference, matrix)
        updates = 100 if d == 2 else 10
        for _ in range(0, updates, 5): check(); pc.optimize(partial, 5)
        assert pc.array_sha(reference) == fixed and np.isfinite(partial).all()
        conditional, clipped_conditional = totalcap(base, (np.asarray(partial)+shift).astype(np.float32))
        separate = pc.new_partial(initial[witness], reference, matrix[witness])
        for _ in range(0, updates, 5): check(); pc.optimize(separate, 5)
        np.testing.assert_allclose(separate, partial[witness], atol=1e-12, rtol=0)
        dest = folder / name; dest.mkdir()
        pc.save_state(dest / 'conditional-state.npz', partial, updates)
        np.save(dest / 'queries-affine.f32.npy', affine); np.save(dest / 'queries-conditional.f32.npy', conditional)
        values[name] = {}; tie_records = {}; witness_errors = {}
        for placement, points in [('affine', affine), ('conditional', conditional)]:
            check(); scores, ties = map_recall(target, points, *truth, 15, BUDGETS)
            oracle = exhaustive_recall(target, points, *truth)
            np.testing.assert_allclose(oracle, scores, atol=1e-14, rtol=0)
            np.save(dest / f'{placement}-recall.f64.npy', scores)
            values[name][placement] = scores; tie_records[placement] = ties
            witness_errors[placement] = float(abs(oracle-scores).max())
        record_case = {'status': 'complete', 'utc': now(), 'case': name, 'dimension': d, 'window': w,
              'canonical_center': center.tolist(), 'canonical_scale': scale, 'query_updates': updates,
              'training_reference_canonical_sha256': array_sha(target), 'fixed_reference_sha256': fixed,
              'fixed_reference_unchanged': True, 'independent_batch_max_error': float(abs(separate-partial[witness]).max()),
              'all128_affine_scalar_rows_passed': True, 'all128_exhaustive_map_witnesses_max_error': witness_errors,
              'movement_max': {k: float(np.linalg.norm(a.astype(np.float64)-base, axis=1).max())
                               for k, a in [('affine', affine), ('conditional', conditional)]},
              'cap_counts': {'affine': int(clipped_affine.sum()), 'conditional': int(clipped_conditional.sum())},
              'recall_means': {k: a.mean(0).tolist() for k, a in values[name].items()},
              'map_ties': tie_records, 'seconds': time.monotonic()-begin,
              'files': {p.name: sha(p) for p in dest.iterdir() if p.is_file()},
              'development_only': True, 'confirmation_quality_opened': False}
        write(dest / 'complete.json', record_case); records[name] = record_case
        write(OUT / 'progress.json', {'status': 'scoring_unseen_regional_queries', 'utc': now(),
              'dimension': d, 'window': w, 'case': name, 'seconds_case': time.monotonic()-begin})
        del reference, partial, separate; gc.collect()
    # Native direct is the native affine endpoint because its displacement is zero.
    np.testing.assert_array_equal(np.load(folder / 'native/queries-affine.f32.npy'), base)
    write(folder / 'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
          'cases': records, 'geometry_audit': audit, 'roles_receipt_sha256': sha(rp / 'roles.json'),
          'source_graph_receipt_sha256': sha(gr / 'complete.json'), 'seconds': time.monotonic()-tick,
          'confirmation_quality_opened': False})
    return values, labels, records


def run():
    start = time.monotonic(); plan = read(H / 'monet-hierarchy-score-execution-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(Path(path), digest)
    # Force sign/scaling and affine math were qualified already; replay the small
    # source fixture here and check region-specific scalar/batch behavior above.
    write(OUT / 'kernel-qualification.json', {'status': 'passed', 'utc': now(), 'force_fixture': pc.scalar_force_fixture()})
    roles = read(ROLES / 'summary.json')
    for record in roles['map_headers']: assert header(Path(record['path'])) == record
    source_names = read(META / 'summary.json')['source_names']
    values = {2: {}, 3: {}}; labels = {2: {}, 3: {}}
    for d in [2, 3]:
        for w in range(16):
            while not (FITS / f'{d}d-w{w:02d}/complete.json').exists():
                check()
                if (FITS / 'terminal.json').exists(): assert read(FITS / 'terminal.json')['status'] == 'complete'
                time.sleep(5)
            values[d][w], labels[d][w], _ = region(d, w)
    region_deltas = []; query_differences = {}
    for d in [2, 3]:
        for control in CONTROLS:
            difference = [values[d][w]['hierarchy']['conditional']-values[d][w][control]['conditional'] for w in range(16)]
            region_deltas.append(np.stack([v.mean(0) for v in difference]))
            query_differences[(d, control)] = np.concatenate(difference)
    delta = np.concatenate(region_deltas, axis=1); assert delta.shape == (16, 18)
    boot = paired_bootstrap(delta, 100000, 2026101891, check)
    ci = np.quantile(boot, [.025/18, 1-.025/18], axis=0).T
    replay = explicit_bootstrap(delta, 256, 2026101891, check)
    np.testing.assert_allclose(replay, boot[:256], atol=1e-14, rtol=0)
    np.save(OUT / 'regional-differences.f64.npy', delta); np.save(OUT / 'bootstrap-regional-differences.f64.npy', boot)
    comparisons = []
    for di, d in enumerate([2, 3]):
        source = np.concatenate([labels[d][w] for w in range(16)])
        for k, control in enumerate(CONTROLS):
            offset = di*9+k*3; change = delta[:, offset:offset+3]; mean = change.mean(0); interval = ci[offset:offset+3]
            query = query_differences[(d, control)]
            cohort = {source_names[int(s)]: {'queries': int((source == s).sum()), 'difference': query[source == s].mean(0).tolist()}
                      for s in np.unique(source) if (source == s).sum() >= 20}
            macro = np.mean([r['difference'] for r in cohort.values()], axis=0)
            nonnegative = int((change[:, 0] >= 0).sum())
            tight = mean[0] >= .01 and interval[0, 0] > 0
            keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and nonnegative >= 12
            comparisons.append({'dimension': d, 'control': control, 'difference': mean.tolist(),
                  'family95_intervals': interval.tolist(), 'source_cohorts': cohort,
                  'source_cohort_macro_difference': macro.tolist(), 'nonnegative_regions': nonnegative,
                  'tight_gain_passed': bool(tight), 'retention_and_region_consistency_passed': bool(keep),
                  'screen_passed': bool(tight and keep)})
    means = {str(d): {case: {method: np.concatenate([values[d][w][case][method] for w in range(16)]).mean(0).tolist()
                             for method in ['affine', 'conditional']} for case in CASES} for d in [2, 3]}
    for record in roles['map_headers']: assert header(Path(record['path'])) == record
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'means': means, 'comparisons': comparisons, 'primary_family_size': 18, 'bootstrap_draws': 100000,
          'bootstrap_seed': 2026101891, 'bootstrap_unit': 'paired means of16preselected regions per dimension',
          'bootstrap_256_draw_independent_max_error': float(abs(replay-boot[:256]).max()),
          'budgets': BUDGETS, 'development_queries': 4096, 'confirmation_quality_opened': False,
          'final_test_queries_scored': False, 'scope': 'Within-region unseen-query fidelity at actual full-corpus density. References were fitted. Resampling describes these16views, not a corpus-wide confidence guarantee. No full103.8M map comparison or production promotion.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
