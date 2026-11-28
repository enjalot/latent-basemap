"""Fixed-query 1M scale, range/strength factorial and hierarchy comparisons."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import align
from monet_zoom_scores import bound_record, exhaustive, map_recall, totalcap, scalar_cap
from monet_scale_scores import remap_truth
from umap_frozen_transform import insert, VENDOR
from monet_roles import header

OUT = H/'monet-scale-scores1m-v1'
FIT = H/'monet-scale-fits1m-v1'
GRAPH = H/'monet-scale-graphs1m-v1'
GLOBAL = H/'monet-global-coverage-v1'
ROLES = H/'monet-regional-roles-v1'
S = Path('/data/latent-basemap/sandbox')
WINDOWS = [0, 4, 8, 12]
FINAL = ['full200', 'default200', 'full_unit', 'full_corrected', 'local_unit', 'local_corrected', 'block_full_unit']
CASES = ['native1m', 'parent100']+FINAL+['native200k', 'flat200k', 'whole200k', 'native48k', 'oldflat200', 'oldwhole100']
MODES = ['capped', 'free']
PANELS = ['regional1m', 'global']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    started = time.monotonic(); key = f'{d}d-w{w:02d}'
    while not (FIT/key/'complete.json').exists():
        check()
        if (FIT/'terminal.json').exists(): assert read(FIT/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    folder = OUT/key; folder.mkdir()
    graph = GRAPH/key; gr = bound_record(graph); fit = FIT/key; fr = bound_record(fit)
    checked(graph/'complete.json', fr['graph_receipt_sha256']); assert gr['training_admitted']
    g200 = H/'monet-scale-graphs200k-v1'/key; bound_record(g200)
    f200 = H/'monet-scale-fits200k-v1'/key; r200 = bound_record(f200)
    oldgraph = H/'monet-local-graphs-v1'/key; bound_record(oldgraph)
    rp = ROLES/key; rr = read(rp/'roles.json')
    for name, digest in rr['files'].items(): checked(rp/name, digest)
    ids = {'1m': np.load(graph/'reference-fullpos.u32.npy'), '200k': np.load(g200/'reference-fullpos.u32.npy'),
           '48k': np.load(rp/'reference-fullpos.u32.npy')}
    qids = np.load(graph/'development-fullpos.u32.npy')
    for directory in [g200, rp]: np.testing.assert_array_equal(qids, np.load(directory/'development-fullpos.u32.npy'))
    assert np.isin(ids['48k'], ids['200k']).all() and np.isin(ids['200k'], ids['1m']).all()
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    mm = np.load(S/name/'coords.f32.npy', mmap_mode='r')
    native = {population: mm[positions].astype(np.float64) for population, positions in ids.items()}
    nq = mm[qids].astype(np.float64); del mm
    frame = read(H/f'monet-hierarchy-scores-v1/{key}/parent100/complete.json')
    center = native['48k'].mean(0); scale = 10/abs(native['48k']-center).max()
    np.testing.assert_array_equal(center, frame['canonical_center']); assert scale == frame['canonical_scale']
    base = ((nq-center)*scale).astype(np.float32)
    neighbors = {population: (np.load(path/'development-nearest.i32.npy'), np.load(path/'development-cosine.f64.npy'))
                 for population, path in [('1m', graph), ('200k', g200), ('48k', oldgraph)]}
    offsets = np.load(graph/'truth-indptr.u32.npy'); truth = np.load(graph/'truth-indices.u32.npy'); mass = np.load(graph/'truth-weights.f64.npy')
    specs = read(GLOBAL/'query-roles.json')
    select = np.array([i for i, item in enumerate(specs) if item['dimension'] == d and item['window'] == w], int)
    local = np.array([specs[i]['development_local_row'] for i in select]); assert len(local) == 16
    np.testing.assert_array_equal(qids[local], np.load(GLOBAL/'query-fullpos.u32.npy')[select])
    global_arrays = [np.load(GLOBAL/name) for name in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy']]
    source = {panel: {} for panel in PANELS}; coverage = {}
    for population, positions in ids.items():
        source['global'][population], coverage[population] = remap_truth(positions, *global_arrays, select)
        source['regional1m'][population], _ = remap_truth(positions, ids['1m'][truth], mass, offsets, np.arange(128))
        np.save(folder/f'{population}-global-source-coverage.f64.npy', coverage[population])
    for actual, expected in zip(source['regional1m']['1m'], [offsets, truth, mass]): np.testing.assert_array_equal(actual, expected)
    np.save(folder/'global-development-local.u32.npy', local.astype(np.uint32))
    oldparent = H/'monet-parent-fits-v1'/key; oldpr = bound_record(oldparent)
    oldcontext = H/'monet-full-context-fits-v1'/key/'whole100'; oldcr = bound_record(oldcontext)
    previous = H/'monet-scale-scores200k-v2'/key; previous_record = bound_record(previous)
    scores = {mode: {panel: {} for panel in PANELS} for mode in MODES}; records = {}
    replay_cases = {'native200k': 'native200k', 'flat200k': 'flat200', 'whole200k': 'whole100',
                    'native48k': 'native48k', 'oldflat200': 'oldflat200', 'oldwhole100': 'oldwhole100'}
    for case in CASES:
        check(); tick = time.monotonic()
        population = '200k' if case in ['native200k', 'flat200k', 'whole200k'] else '48k' if case in ['native48k', 'oldflat200', 'oldwhole100'] else '1m'
        record = {'candidate_population': len(ids[population]), 'witness_max_error': {}}
        if case.startswith('native'):
            reference = (native[population]-center)*scale; queries = {'capped': base, 'free': base.astype(np.float64)}
            record['cap_clipped'] = 0
        else:
            if case == 'oldflat200':
                raw = np.load(oldparent/'flat200-local.f32.npy'); aligned_file = oldparent/'flat200-aligned.f64.npy'; a = oldpr['alignment']['flat200']
            elif case == 'oldwhole100':
                raw = np.load(oldcontext/'local.f32.npy'); aligned_file = oldcontext/'aligned.f64.npy'; a = oldcr['alignment']
            elif case in ['flat200k', 'whole200k']:
                oldcase = replay_cases[case]; raw = np.load(f200/f'{oldcase}-local.f32.npy')
                aligned_file = f200/f'{oldcase}-aligned.f64.npy'; a = r200['cases'][oldcase]['alignment']
            else:
                raw = np.load(fit/f'{case}-local.f32.npy'); aligned_file = fit/f'{case}-aligned.f64.npy'; a = fr['cases'][case]['alignment']
            aligned = align(raw, a); np.testing.assert_array_equal(aligned, np.load(aligned_file))
            if case == 'block_full_unit':
                owner = np.load(fit/'complete-owner.i8.npy'); rebuilt = np.empty_like(raw)
                for j in range(4): rebuilt[owner == j] = np.load(fit/f'block_full_unit-core{j}.f32.npy')
                np.testing.assert_array_equal(rebuilt, raw)
            nn, cos = neighbors[population]; placed, report = insert(raw, nn, cos, mode='standard', check=check)
            replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], mode='standard', check=check)
            np.testing.assert_array_equal(replay, placed[[0, 127]]); assert report['fixed_reference_unchanged']
            proposed = (align(placed, a)-center)*scale
            capped, active = totalcap(base, proposed.astype(np.float32))
            np.testing.assert_allclose(scalar_cap(base, proposed.astype(np.float32)), capped, atol=2e-6, rtol=1e-7)
            queries = {'capped': capped, 'free': proposed}; record['cap_clipped'] = int(active.sum())
            record['fixed_reference_unchanged'] = True; reference = (aligned-center)*scale
        assert np.linalg.norm(queries['capped'].astype(np.float64)-base, axis=1).max() <= 5
        for mode, query in queries.items():
            np.save(folder/f'{case}-{mode}-queries.npy', query)
            for panel in PANELS:
                selected_query = query if panel == 'regional1m' else query[local]
                tr = source[panel][population]
                result, _ = map_recall(reference, selected_query, *tr, 15, [15, 250, 2000])
                direct = exhaustive(reference, selected_query, *tr)
                np.testing.assert_allclose(direct, result, atol=1e-14, rtol=0)
                record['witness_max_error'][f'{mode}-{panel}'] = float(abs(direct-result).max())
                if panel == 'global': assert np.all(result <= coverage[population][:, None]+1e-14)
                if mode == 'capped' and panel == 'global' and case in replay_cases:
                    np.testing.assert_allclose(result, np.load(previous/f'{replay_cases[case]}-global-recall.f64.npy'), atol=1e-14, rtol=0)
                scores[mode][panel][case] = result; np.save(folder/f'{case}-{mode}-{panel}-recall.f64.npy', result)
        record['seconds'] = time.monotonic()-tick; records[case] = record
        write(folder/'progress.json', {'status': 'scoring1M_scale_and_free_views', 'utc': now(), 'completed_case': case})
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-started,
              'means': {mode: {panel: {case: a.mean(0).tolist() for case, a in cases.items()} for panel, cases in panels.items()} for mode, panels in scores.items()},
              'global_source_coverage': {name: float(a.mean()) for name, a in coverage.items()}, 'measurements': records,
              'common_canonical_center': center.tolist(), 'common_canonical_scale': scale,
              'fit_receipt_sha256': sha(fit/'complete.json'), 'graph_receipt_sha256': sha(graph/'complete.json'),
              'oldscale_receipt_sha256': sha(previous/'complete.json'), 'oldparent_receipt_sha256': sha(oldparent/'complete.json'),
              'oldwhole_receipt_sha256': sha(oldcontext/'complete.json'), 'fit200k_receipt_sha256': sha(f200/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return d, w, scores, result


def contrasts():
    specs = []
    for d in [2, 3]:
        for mode in MODES:
            for case in FINAL:
                for control in ['flat200k', 'whole200k', 'oldwhole100']:
                    specs.append({'dimension': d, 'mode': mode, 'panel': 'global', 'kind': 'candidate', 'candidate': case, 'control': control, 'coefficients': {case: 1, control: -1}})
            for panel in PANELS:
                for control in ['full200', 'full_unit']:
                    specs.append({'dimension': d, 'mode': mode, 'panel': panel, 'kind': 'candidate', 'candidate': 'block_full_unit', 'control': control, 'coefficients': {'block_full_unit': 1, control: -1}})
                specs.append({'dimension': d, 'mode': mode, 'panel': panel, 'kind': 'candidate', 'candidate': 'full200', 'control': 'default200', 'coefficients': {'full200': 1, 'default200': -1}})
                for effect, coefficients in [
                    ('local_minus_full_range', {'local_unit': .5, 'local_corrected': .5, 'full_unit': -.5, 'full_corrected': -.5}),
                    ('corrected_minus_unit_strength', {'full_corrected': .5, 'local_corrected': .5, 'full_unit': -.5, 'local_unit': -.5}),
                    ('range_strength_interaction', {'local_corrected': 1, 'local_unit': -1, 'full_corrected': -1, 'full_unit': 1})]:
                    specs.append({'dimension': d, 'mode': mode, 'panel': panel, 'kind': 'factorial_effect', 'effect': effect, 'coefficients': coefficients})
    assert len(specs)*3 == 396
    return specs


def analyze(values):
    specs = contrasts(); full = []; differences = []
    for item in specs:
        d, mode, panel = item['dimension'], item['mode'], item['panel']
        rows = [sum(coefficient*values[d][w][mode][panel][case] for case, coefficient in item['coefficients'].items()) for w in WINDOWS]
        full.append(np.concatenate(rows)); differences.append(np.stack([a.mean(0) for a in rows]))
    delta = np.concatenate(differences, axis=1); assert delta.shape == (4, 396)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); bootstrap = delta[draws].mean(1)
    ci = np.quantile(bootstrap, [.025/396, 1-.025/396], axis=0).T
    np.save(OUT/'regional-differences.f64.npy', delta); np.save(OUT/'bootstrap-exact-regional.f64.npy', bootstrap); np.save(OUT/'bootstrap-draws.u8.npy', draws)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, item in enumerate(specs):
        d, panel = item['dimension'], item['panel']; difference = differences[i]; mean = difference.mean(0); interval = ci[i*3:i*3+3]
        labels = []
        for w in WINDOWS:
            one = source[np.load(ROLES/f'{d}d-w{w:02d}/development-fullpos.u32.npy')]
            if panel == 'global': one = one[np.load(OUT/f'{d}d-w{w:02d}/global-development-local.u32.npy')]
            labels.append(one)
        labels = np.concatenate(labels); minimum = 8 if panel == 'global' else 20
        cohort = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': full[i][labels == s].mean(0).tolist()}
                  for s in np.unique(labels) if (labels == s).sum() >= minimum}
        assert cohort; macro = np.mean([r['difference'] for r in cohort.values()], axis=0); n = int((difference[:, 0] >= 0).sum())
        result = {**item, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(), 'nonnegative_regions': n,
                  'cohort_minimum_rows': minimum, 'source_cohorts': cohort, 'source_macro_difference': macro.tolist()}
        if item['kind'] == 'candidate':
            gain = mean[0] >= .01 and interval[0, 0] > 0; keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 3
            result.update(pilot_tight_gain_passed=bool(gain), pilot_retention_passed=bool(keep), pilot_followup_admitted=bool(gain and keep))
        results.append(result)
    return {'means': {str(d): {mode: {panel: {case: np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0).tolist()
                      for case in CASES} for panel in PANELS} for mode in MODES} for d in [2, 3]},
            'comparisons': results, 'family_size': 396, 'bootstrap': 'Exact enumeration of all4^4=256 regional resamples; four regional units per dimension, pilot only.'}


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-score1m-intent-v1.json'); write(OUT/'contract.json', plan)
    # Start scoring each finished region while other fit workers continue.
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    for name, digest in read(GLOBAL/'summary.json')['files'].items(): checked(GLOBAL/name, digest)
    headers = read(ROLES/'summary.json')['map_headers']
    for row in headers: assert header(Path(row['path'])) == row
    values = {2: {}, 3: {}}; records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in WINDOWS]
        for future in as_completed(futures):
            d, w, scores, record = future.result(); values[d][w] = scores; records.append(record)
            write(OUT/'progress.json', {'status': 'scoring1M_context_and_zoom', 'utc': now(), 'completed_regions': len(records), 'total_regions': 8})
    result = analyze(values)
    for row in headers: assert header(Path(row['path'])) == row
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])), 'confirmation_quality_opened': False,
          'production_promotion': False, 'global_truth_summary_sha256': sha(GLOBAL/'summary.json'),
          'scope': 'Same1024 old development queries and128 fixed full-corpus source probes. Regional1M truth fixed across all populations. All sizes share original48K canonical frame. Capped mode imposes native radius5; free mode allows standard local insertion for EVERY control and candidate. Free results are separate regional views, not a bounded global map. Four regions per dimension cannot establish production readiness.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
