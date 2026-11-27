"""Add a consistent reference movement bound to the existing capped-query maps."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import multiprocessing as mp
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
from monet_followup_common import check, admitted, data, case_reference, WINDOWS, PANELS
from monet_scale_scores1m import CASES
from monet_zoom_scores import map_recall, exhaustive

OUT = H/'monet-reference-cap-v1'


def cap(reference, native):
    # Preserve every unclipped FP64 coordinate exactly. No reference rounding arm.
    delta = reference-native; length = np.linalg.norm(delta, axis=1); active = length > 5
    result = reference.copy()
    result[active] = native[active]+delta[active]*(np.nextafter(5., 0.)/length[active])[:, None]
    np.testing.assert_array_equal(result[~active], reference[~active])
    assert np.linalg.norm(result-native, axis=1).max() <= 5+1e-12
    return result, active


def scalar_witness(reference, native, result, indices):
    for i in indices:
        vector = [float(a)-float(b) for a, b in zip(reference[i], native[i])]
        length = sum(v*v for v in vector)**.5
        expected = reference[i] if length <= 5 else np.array([float(b)+v*np.nextafter(5., 0.)/length for b, v in zip(native[i], vector)])
        np.testing.assert_allclose(result[i], expected, atol=2e-14, rtol=1e-14)


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    started = time.monotonic(); ctx = data(d, w); folder = OUT/ctx['key']; folder.mkdir()
    scores = {panel: {} for panel in PANELS}; measurements = {}
    for case in CASES:
        check(); reference, native, pop = case_reference(ctx, case); bounded, active = cap(reference, native)
        witnesses = np.unique(np.r_[np.linspace(0, len(reference)-1, 33, dtype=int), np.flatnonzero(active)[:8], np.flatnonzero(~active)[:8]])
        scalar_witness(reference, native, bounded, witnesses)
        np.save(folder/f'{case}-reference-witness-rows.u32.npy', witnesses.astype(np.uint32))
        np.save(folder/f'{case}-reference-witness.f64.npy', bounded[witnesses])
        query = np.load(ctx['old']/f'{case}-capped-queries.npy')
        assert np.linalg.norm(query.astype(np.float64)-ctx['base'], axis=1).max() <= 5
        errors = {}
        for panel in PANELS:
            selected = query if panel == 'regional1m' else query[ctx['local']]
            truth = ctx['source'][panel][pop]
            # Replay the entire existing query-only cap score before changing references.
            old = np.load(ctx['old']/f'{case}-capped-{panel}-recall.f64.npy')
            replay, _ = map_recall(reference, selected, *truth, 15, [15, 250, 2000])
            np.testing.assert_allclose(old, replay, atol=1e-14, rtol=0)
            result, _ = map_recall(bounded, selected, *truth, 15, [15, 250, 2000])
            direct = exhaustive(bounded, selected, *truth)
            np.testing.assert_allclose(result, direct, atol=1e-14, rtol=0)
            if panel == 'global': assert np.all(result <= ctx['coverage'][pop][:, None]+1e-14)
            scores[panel]['new_'+case] = result; scores[panel]['old_'+case] = old
            np.save(folder/f'{case}-{panel}-recall.f64.npy', result)
            errors[panel] = float(abs(result-direct).max())
        measurements[case] = {'reference_population': pop, 'rows': len(reference), 'clipped_reference_rows': int(active.sum()),
             'fraction_references_clipped': float(active.mean()), 'maximum_reference_movement': float(np.linalg.norm(bounded-native, axis=1).max()),
             'capped_reference_array_sha256': hashlib.sha256(memoryview(bounded).cast('B')).hexdigest(),
             'existing_capped_query_sha256': sha(ctx['old']/f'{case}-capped-queries.npy'), 'direct_score_error': errors,
             'unclipped_reference_bytes_unchanged': True}
        write(folder/'progress.json', {'status': 'scoring_reference_cap', 'utc': now(), 'completed_case': case})
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
          'seconds': time.monotonic()-started, 'measurements': measurements, 'old_score_receipt_sha256': sha(ctx['old']/'complete.json'),
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'new_fit_or_queries': False})
    return d, w, scores


def specs():
    result = []
    for d in [2, 3]:
        for panel in PANELS:
            for case in CASES:
                result.append({'dimension': d, 'panel': panel, 'effect': 'reference_cap_effect', 'case': case,
                               'coefficients': {'new_'+case: 1, 'old_'+case: -1}})
            for control in ['full_unit', 'default200', 'whole200k', 'oldwhole100']:
                result.append({'dimension': d, 'panel': panel, 'effect': 'bounded_block_vs_control', 'control': control,
                               'coefficients': {'new_block_full_unit': 1, 'new_'+control: -1}})
    assert len(result)*3 == 228
    return result


def analyze(values):
    design = specs(); regional = []; full = []
    for spec in design:
        arrays = [sum(c*values[spec['dimension']][w][spec['panel']][case] for case, c in spec['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([a.mean(0) for a in arrays])); full.append(np.concatenate(arrays))
    delta = np.concatenate(regional, axis=1); assert delta.shape == (4, 228)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); bootstrap = delta[draws].mean(1)
    intervals = np.quantile(bootstrap, [.025/228, 1-.025/228], axis=0).T
    for name, a in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', bootstrap)]: np.save(OUT/name, a)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, spec in enumerate(design):
        labels = []
        for w in WINDOWS:
            key = f"{spec['dimension']}d-w{w:02d}"
            ids = np.load(H/'monet-regional-roles-v1'/key/'development-fullpos.u32.npy')
            if spec['panel'] == 'global': ids = ids[np.load(H/'monet-scale-scores1m-v1'/key/'global-development-local.u32.npy')]
            labels.extend(source[ids])
        labels = np.array(labels); minimum = 8 if spec['panel'] == 'global' else 20
        cohorts = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': full[i][labels == s].mean(0).tolist()} for s in np.unique(labels) if (labels == s).sum() >= minimum}
        assert cohorts
        macro = np.mean([v['difference'] for v in cohorts.values()], axis=0)
        mean = regional[i].mean(0); ci = intervals[3*i:3*i+3]; consistent = int((regional[i][:, 0] >= 0).sum())
        result = {**spec, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(), 'source_cohorts': cohorts,
                  'source_macro_difference': macro.tolist(), 'nonnegative_regions': consistent}
        if spec['effect'] == 'bounded_block_vs_control':
            gain = mean[0] >= .01 and ci[0, 0] > 0; keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and consistent >= 3
            result.update(tight_gain_passed=bool(gain), retention_passed=bool(keep), diagnostic_screen_passed=bool(gain and keep))
        results.append(result)
    return {'comparisons': results, 'family_size': 228,
            'means': {str(d): {panel: {case: np.concatenate([values[d][w][panel][case] for w in WINDOWS]).mean(0).tolist() for case in values[d][WINDOWS[0]][panel]} for panel in PANELS} for d in [2, 3]}}


def run():
    started = time.monotonic(); admitted(OUT, 'monet-reference-cap-intent-v1.json'); values = {2: {}, 3: {}}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in WINDOWS]
        for future in as_completed(futures):
            d, w, score = future.result(); values[d][w] = score
            write(OUT/'progress.json', {'status': 'reference_cap_diagnostic', 'utc': now(), 'completed_regions': sum(len(v) for v in values.values()), 'total_regions': 8})
    result = analyze(values)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Reference-only change on existingcapped-query maps; everyreference andquery now withinradius5 ofnativecanonicalpoint. ReferenceFP64 preservesunclippedbytes; queryFP32 unchanged. All15cases/eightfixedregions, same144oldqueries/globalprobes each, missingglobaltruthcounts0. Fixedregionaldiagnostic, notstitchedglobalmap/exportprecisionqualification ornewconfirmation. Independent audit required.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
