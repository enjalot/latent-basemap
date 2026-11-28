"""Transductive fitted geometry versus self-excluded frozen-map reinsertion."""
import gc
import itertools
import mmap
import time
from pathlib import Path
import numba
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked
from monet_followup_common import check, data, WINDOWS
from monet_scale_graphs import norm, array_sha
from monet_roles import header
from monet_pinned_core import align
from umap_frozen_transform import insert, wrapper_single, VENDOR

OUT = H/'monet-fit-insertion-diagnostic-v1'
D = Path('/data2/monet')
CASES = ['parent100', 'full200', 'default200', 'full_unit', 'block_full_unit']
PANELS = ['uniform1m_training', 'inner_outer_core_training']
BUDGETS = [15, 250, 2000]


def probes(ctx, d, w):
    audit = np.load(ctx['graph']/'audit-query-local.u32.npy').astype(np.int32)
    original = np.load(H/f'monet-scale-geometry/clip4m-{d}d/full103m-nearest50k.u32.npy')[w]
    ids = ctx['ids']['1m']; order = np.argsort(ids); ordered = ids[order]
    rng = np.random.default_rng(2026101988+d*100+w); core = []
    for band in [original[:25000], original[25000:]]:
        eligible = band[np.isin(band, ctx['ids']['48k'])]
        selected = rng.choice(eligible, 64, replace=False)
        index = np.searchsorted(ordered, selected); np.testing.assert_array_equal(ordered[index], selected)
        core.extend(order[index].tolist())
    core = np.array(core, np.int32); assert len(np.unique(core)) == 128 and len(audit) == 128
    union, inverse = np.unique(np.r_[audit, core], return_inverse=True)
    return union, {PANELS[0]: inverse[:128], PANELS[1]: inverse[128:]}


def gather(ids):
    arrays = [np.load(D/p/'clip512.f32.npy', mmap_mode='r') for p in ['pool-20m', 'pool-complement-88m']]
    result = np.empty((len(ids), 512), np.float32)
    for begin in range(0, len(ids), 65536):
        check(); end = min(begin+65536, len(ids)); rows = ids[begin:end]; take = rows < 19344847
        chunk = np.empty((len(rows), 512), np.float32)
        chunk[take] = arrays[0][rows[take]]; chunk[~take] = arrays[1][rows[~take]-19344847]
        result[begin:end] = norm(chunk)
        for a in arrays: a._mmap.madvise(mmap.MADV_DONTNEED)
    return result


def truth(features, rows, graph, panel, folder):
    start = time.monotonic(); wide = features.astype(np.float64)
    nearest = np.empty((len(rows), 30), np.int32); cosine = np.empty((len(rows), 30), np.float64)
    offsets = [0]; indices = []; weights = []; boundaries = []; quality = np.empty((len(rows), 2))
    saved_neighbors = np.load(graph/'neighbors-with-self.i32.npy', mmap_mode='r')
    maximum_error = 0.
    for begin in range(0, len(rows), 16):
        check(); chosen = rows[begin:begin+16]
        score = np.ascontiguousarray((wide @ wide[chosen].T).T)
        if begin == 0:
            for i in range(min(4, len(chosen))):
                oracle = np.einsum('nd,d->n', features, features[chosen[i]], dtype=np.float64)
                error = float(abs(oracle-score[i]).max()); assert error <= 1e-12; maximum_error = max(maximum_error, error)
        score[np.arange(len(chosen)), chosen] = -np.inf
        for i, (q, values) in enumerate(zip(chosen, score)):
            top = np.argsort(-values, kind='stable')[:30]; assert q not in top
            nearest[begin+i] = top; cosine[begin+i] = values[top]
            for j, k in enumerate([14, 30]):
                boundary = values[top[k-1]]; strict = values > boundary+1e-12; band = abs(values-boundary) <= 1e-12
                assert strict.sum() < k <= strict.sum()+band.sum()
                found = saved_neighbors[q, 1:1+k]
                quality[begin+i, j] = (strict[found].sum()+band[found].sum()*(k-strict.sum())/band.sum())/k
            boundary = values[top[14]]; strict = np.flatnonzero(values > boundary+1e-12); band = np.flatnonzero(abs(values-boundary) <= 1e-12)
            assert len(strict) < 15 <= len(strict)+len(band) and q not in strict and q not in band
            selected = np.r_[strict, band]; mass = np.r_[np.ones(len(strict)), np.full(len(band), (15-len(strict))/len(band))]
            assert abs(mass.sum()-15) < 1e-10
            indices.extend(selected.tolist()); weights.extend(mass.tolist()); offsets.append(len(indices)); boundaries.append(float(boundary))
        write(folder/'progress.json', {'status': 'exact_training_probe_truth', 'utc': now(), 'completed_queries': min(begin+16, len(rows)), 'queries': len(rows)})
    np.testing.assert_allclose(quality[panel[PANELS[0]]], np.load(graph/'audit-recall.f64.npy'), atol=1e-14, rtol=0)
    arrays = {'nearest.i32.npy': nearest, 'cosine.f64.npy': cosine, 'truth-indptr.u32.npy': np.array(offsets, np.uint32),
              'truth-indices.u32.npy': np.array(indices, np.uint32), 'truth-weights.f64.npy': np.array(weights, np.float64),
              'truth-boundary.f64.npy': np.array(boundaries), 'graph-recovery.f64.npy': quality}
    for name, a in arrays.items(): np.save(folder/name, a)
    del wide; gc.collect()
    return nearest, cosine, (arrays['truth-indptr.u32.npy'], arrays['truth-indices.u32.npy'], arrays['truth-weights.f64.npy']), {
        'seconds': time.monotonic()-start, 'original128_graph_audit_reproduced': True, 'independent_full_reference_dot_witnesses': 4,
        'maximum_FP64_dot_difference': maximum_error, 'source_self_excluded': True, 'tie_tolerance': 1e-12}


def map_recovery(reference, queries, excluded, offsets, indices, mass):
    """Full-distance scores with a separate once-built tree oracle excluding self."""
    tree = cKDTree(reference, balanced_tree=True, compact_nodes=True)
    nearest_distance, nearest = tree.query(queries, k=2001, workers=1)
    result = np.empty((len(queries), 3)); maximum_error = 0.
    for q, query in enumerate(queries):
        check(); distance = np.linalg.norm(reference-query, axis=1); self_distance = distance[excluded[q]]; distance[excluded[q]] = np.inf
        lo, hi = offsets[q:q+2]; truthids = indices[lo:hi]; weight = mass[lo:hi]; assert excluded[q] not in truthids
        filtered = nearest_distance[q][nearest[q] != excluded[q]]; assert len(filtered) >= 2000
        for j, budget in enumerate(BUDGETS):
            threshold = np.partition(distance, budget-1)[budget-1]; tolerance = 8*np.finfo(np.float64).eps*max(1., threshold)
            inside = int((distance <= threshold-tolerance).sum()) if threshold-tolerance >= 0 else 0
            total = int((distance <= threshold+tolerance).sum()); assert inside < budget <= total
            credit = np.where(distance[truthids] <= threshold-tolerance, 1., np.where(distance[truthids] <= threshold+tolerance, (budget-inside)/(total-inside), 0.))
            result[q, j] = sum(float(a)*float(b) for a, b in zip(weight, credit))/15
            boundary = float(filtered[budget-1]); tol = 8*np.finfo(np.float64).eps*max(1., boundary)
            lower = len(tree.query_ball_point(query, boundary-tol))-int(self_distance <= boundary-tol) if boundary-tol >= 0 else 0
            upper = len(tree.query_ball_point(query, boundary+tol))-int(self_distance <= boundary+tol)
            assert lower < budget <= upper
            dt = np.linalg.norm(reference[truthids]-query, axis=1)
            oracle = sum(float(weight[k])*(1. if v <= boundary-tol else (budget-lower)/(upper-lower) if v <= boundary+tol else 0.) for k, v in enumerate(dt))/15
            error = abs(oracle-result[q, j]); assert error <= 1e-14; maximum_error = max(maximum_error, error)
    return result, maximum_error


def region(d, w):
    start = time.monotonic(); ctx = data(d, w); folder = OUT/ctx['key']; folder.mkdir()
    rows, panels = probes(ctx, d, w); n = len(ctx['ids']['1m']); assert n == 1000000
    np.save(folder/'probe-local.u32.npy', rows.astype(np.uint32)); np.save(folder/'probe-fullpos.u32.npy', ctx['ids']['1m'][rows])
    for name, index in panels.items(): np.save(folder/f'{name}-union-rows.u32.npy', index.astype(np.uint32))
    write(folder/'probe-roles.json', {'utc': now(), 'panels': {p: len(a) for p, a in panels.items()}, 'union_queries': len(rows),
          'selection_seed_core': 2026101988+d*100+w, 'all_queries_are_existing_training_references': True, 'fit_quality_not_opened_yet': True})
    features = gather(ctx['ids']['1m']); expected = read(ctx['graph']/'complete.json')['reference_vectors_sha256']; assert array_sha(features) == expected
    nn, cos, source, truth_record = truth(features, rows, ctx['graph'], panels, folder); del features; gc.collect()
    source_meta = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    np.save(folder/'source-cohort.u8.npy', source_meta[ctx['ids']['1m'][rows]])
    values = {panel: {} for panel in PANELS}; records = {}; numba.set_num_threads(1)
    native = (ctx['native']['1m']-ctx['center'])*ctx['scale']
    native_score, native_error = map_recovery(native, native[rows], rows, *source)
    for panel, take in panels.items():
        values[panel]['native_fitted'] = native_score[take]; np.save(folder/f'{panel}-native_fitted-recall.f64.npy', native_score[take])
    for case in CASES:
        check(); tick = time.monotonic(); raw = np.load(ctx['fit']/f'{case}-local.f32.npy'); before = array_sha(raw)
        a = ctx['fr']['cases'][case]['alignment']; aligned = align(raw, a)
        np.testing.assert_array_equal(aligned, np.load(ctx['fit']/f'{case}-aligned.f64.npy'))
        reference = (aligned-ctx['center'])*ctx['scale']; fitted = reference[rows]; reinserted = np.empty((len(rows), d), np.float32)
        for q, excluded in enumerate(rows):
            check(); reference_without_self = np.delete(raw, excluded, axis=0); remapped = nn[q:q+1]-(nn[q:q+1] > excluded)
            assert excluded not in nn[q] and remapped.min() >= 0 and remapped.max() < n-1
            restored = remapped+(remapped >= excluded); np.testing.assert_array_equal(restored, nn[q:q+1])
            placed, receipt = insert(reference_without_self, remapped, cos[q:q+1], mode='standard', check=check)
            assert receipt['fixed_reference_unchanged']; reinserted[q] = placed[0]
            if q == 0:
                public = wrapper_single(reference_without_self, remapped, cos[q:q+1]); np.testing.assert_array_equal(placed, public)
            del reference_without_self
        assert array_sha(raw) == before
        query = (align(reinserted, a)-ctx['center'])*ctx['scale']
        np.save(folder/f'{case}-reinsertion-raw.f32.npy', reinserted); np.save(folder/f'{case}-reinsertion-canonical.f64.npy', query)
        np.save(folder/f'{case}-fitted-canonical.f64.npy', fitted)
        errors = {}
        for placement, points in [('fitted', fitted), ('reinserted', query)]:
            scores, error = map_recovery(reference, points, rows, *source); errors[placement] = error
            for panel, take in panels.items():
                key = case+'_'+placement; values[panel][key] = scores[take]; np.save(folder/f'{panel}-{key}-recall.f64.npy', scores[take])
        records[case] = {'seconds': time.monotonic()-tick, 'reference_raw_sha256': before,
                         'every_query_deleted_from_insertion_reference': True, 'all_neighbor_indices_remap_back_exactly': True,
                         'all_references_fixed': True, 'first_query_public_transform_bitexact': True, 'tree_full_distance_error': errors,
                         'median_canonical_reinsertion_displacement': float(np.median(np.linalg.norm(query-fitted, axis=1)))}
        write(folder/'progress.json', {'status': 'fitted_vs_self_excluded_insertion', 'utc': now(), 'completed_case': case})
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-start,
          'query_rows': len(rows), 'source_vector_sha256': expected, 'source_truth': truth_record, 'cases': records,
          'native_tree_full_distance_error': native_error, 'graph_receipt_sha256': sha(ctx['graph']/'complete.json'),
          'fit_receipt_sha256': sha(ctx['fit']/'complete.json'), 'prior_score_receipt_sha256': sha(ctx['old']/'complete.json'),
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_opened': False,
          'scope': 'Transductive reference geometry with self excluded from truth, scoring and reinsertion references. Reference map was originally fitted including probes; this is not leave-one-out refitting or heldout validation. Core probes may belong to native training; original unseen means are descriptive context only.'})
    return values


def design():
    out = []
    for d in [2, 3]:
        for panel in PANELS:
            for case in CASES: out.append({'dimension': d, 'panel': panel, 'effect': 'fitted_minus_reinserted', 'case': case,
                                           'coefficients': {case+'_fitted': 1, case+'_reinserted': -1}})
            for placement in ['fitted', 'reinserted']:
                out.append({'dimension': d, 'panel': panel, 'effect': 'block_minus_whole', 'placement': placement,
                            'coefficients': {'block_full_unit_'+placement: 1, 'full_unit_'+placement: -1}})
                out.append({'dimension': d, 'panel': panel, 'effect': 'full_unit_minus_default', 'placement': placement,
                            'coefficients': {'full_unit_'+placement: 1, 'default200_'+placement: -1}})
    assert len(out)*3 == 108
    return out


def analyze(values):
    specifications = design(); deltas = []; differences = []
    for spec in specifications:
        arrays = [sum(coefficient*values[spec['dimension']][w][spec['panel']][case] for case, coefficient in spec['coefficients'].items()) for w in WINDOWS]
        deltas.append(np.stack([a.mean(0) for a in arrays])); differences.append(np.concatenate(arrays))
    delta = np.concatenate(deltas, axis=1); draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8)
    boot = delta[draws].mean(1); ci = np.quantile(boot, [.025/108, 1-.025/108], axis=0).T
    for name, array in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', boot)]: np.save(OUT/name, array)
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, spec in enumerate(specifications):
        labels = []
        for w in WINDOWS:
            root = OUT/f"{spec['dimension']}d-w{w:02d}"; labels.extend(np.load(root/'source-cohort.u8.npy')[np.load(root/f"{spec['panel']}-union-rows.u32.npy")])
        labels = np.array(labels); cohorts = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': differences[i][labels == s].mean(0).tolist()}
                                            for s in np.unique(labels) if (labels == s).sum() >= 20}
        mean = deltas[i].mean(0); interval = ci[3*i:3*i+3]
        results.append({**spec, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(), 'source_cohorts_min20': cohorts,
                        'placement_loss_lead': bool(spec['effect'] == 'fitted_minus_reinserted' and mean[0] >= .02 and interval[0, 0] > 0)})
    means = {str(d): {p: {case: np.concatenate([values[d][w][p][case] for w in WINDOWS]).mean(0).tolist()
                         for case in values[d][WINDOWS[0]][p]} for p in PANELS} for d in [2, 3]}
    unseen = {str(d): {case: np.concatenate([np.load(H/f'monet-scale-scores1m-v1/{d}d-w{w:02d}/{case}-free-regional1m-recall.f64.npy') for w in WINDOWS]).mean(0).tolist() for case in CASES} for d in [2, 3]}
    return {'family_size': 108, 'comparisons': results, 'means': means, 'old_unseen_regional_means_context_only': unseen}


def run():
    started = time.monotonic(); plan = read(H/'monet-fit-insertion-diagnostic-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (H/'openalex-full3d-fits-v1/terminal.json').exists(): check(); time.sleep(5)
    assert read(H/'openalex-full3d-fits-v1/terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    headers = read(H/'monet-regional-roles-v1/summary.json')['source_headers']
    for record in headers: assert header(Path(record['path'])) == record
    values = {2: {}, 3: {}}
    for d in [2, 3]:
        for w in WINDOWS:
            values[d][w] = region(d, w)
            write(OUT/'progress.json', {'status': 'fit_vs_insertion_mechanism', 'utc': now(), 'completed_regions': sum(len(v) for v in values.values()), 'total_regions': 8})
    result = analyze(values)
    for record in headers: assert header(Path(record['path'])) == record
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'confirmation_opened': False, 'production_promotion': False, 'source_headers_unchanged': True,
          'scope': 'Two training-probe panels perregion, samefive1Mfits andfreecanonicalgeometry. Queryselfremovedexactlyfromsource truth,allmaprankings,andfixedinsertiontensor. This is transductivemechanism evidence, notheldoutconfirmation. Paired108metricfamily usesfourfixedregionalunits per dimension, all256resamples. Oldunseenquerymeans arecontext, notpairedcomparisons. No newfit orreservedquality; geometry+fullsample source/score checks and publicinsertionwitnesses precedereport.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
