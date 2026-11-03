"""Measure 200K layouts against fixed regional and full-corpus source truth."""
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
from umap_frozen_transform import insert, VENDOR
from monet_roles import header

OUT = H/'monet-scale-scores200k-v1'
FIT = H/'monet-scale-fits200k-v1'
GRAPH = H/'monet-scale-graphs200k-v1'
GLOBAL = H/'monet-global-coverage-v1'
ROLES = H/'monet-regional-roles-v1'
S = Path('/data/latent-basemap/sandbox')
WINDOWS = [0, 4, 8, 12]
BUDGETS = [15, 250, 2000]
CASES = ['native200k', 'parent100', 'flat200', 'whole100', 'block100', 'native48k', 'oldflat200', 'oldwhole100']


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def remap_truth(reference_positions, source_positions, mass, offsets, query_rows):
    order = np.argsort(reference_positions); sorted_ids = reference_positions[order]
    reference_set = set(reference_positions.tolist())
    idx, weights, ptr, coverage = [], [], [0], []
    for q in query_rows:
        begin, end = offsets[q:q+2]; selected = source_positions[begin:end]; weight = mass[begin:end]
        where = np.searchsorted(sorted_ids, selected)
        hit = (where < len(sorted_ids)) & (sorted_ids[np.minimum(where, len(sorted_ids)-1)] == selected)
        idx.extend(order[where[hit]].tolist()); weights.extend(weight[hit].tolist()); ptr.append(len(idx))
        coverage.append(float(weight[hit].sum()/15))
        # Independent set-membership witness also checks source-to-reference index mapping.
        np.testing.assert_array_equal(reference_positions[order[where[hit]]], selected[hit])
        assert abs(sum(float(v) for p, v in zip(selected, weight) if int(p) in reference_set)/15-coverage[-1]) < 1e-14
    return (np.asarray(ptr, np.uint32), np.asarray(idx, np.uint32), np.asarray(weights, np.float64)), np.asarray(coverage)


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    started = time.monotonic(); check(); key = f'{d}d-w{w:02d}'; folder = OUT/key; folder.mkdir()
    graph = GRAPH/key; gr = bound_record(graph); fit = FIT/key; fr = bound_record(fit)
    checked(graph/'complete.json', fr['graph_receipt_sha256']); assert gr['training_admitted']
    ids = np.load(graph/'reference-fullpos.u32.npy'); qids = np.load(graph/'development-fullpos.u32.npy')
    rp = ROLES/key; rr = read(rp/'roles.json')
    for name, digest in rr['files'].items(): checked(rp/name, digest)
    oldids = np.load(rp/'reference-fullpos.u32.npy')
    np.testing.assert_array_equal(qids, np.load(rp/'development-fullpos.u32.npy')); assert np.isin(oldids, ids).all()
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    mm = np.load(S/name/'coords.f32.npy', mmap_mode='r')
    native = mm[ids].astype(np.float64); oldnative = mm[oldids].astype(np.float64); nq = mm[qids].astype(np.float64); del mm
    # Keep exactly the old48K frame/cap, so larger populations do not get larger permitted movement.
    frame = read(H/f'monet-hierarchy-scores-v1/{key}/parent100/complete.json')
    center = oldnative.mean(0); scale = 10/abs(oldnative-center).max()
    np.testing.assert_array_equal(center, frame['canonical_center']); assert scale == frame['canonical_scale']
    base = ((nq-center)*scale).astype(np.float32)
    nn = np.load(graph/'development-nearest.i32.npy'); cos = np.load(graph/'development-cosine.f64.npy')
    offsets = np.load(graph/'truth-indptr.u32.npy'); truth = np.load(graph/'truth-indices.u32.npy'); mass = np.load(graph/'truth-weights.f64.npy')
    region_source_positions = ids[truth]
    specs = read(GLOBAL/'query-roles.json')
    select = np.array([i for i, item in enumerate(specs) if item['dimension'] == d and item['window'] == w], int)
    local = np.array([specs[i]['development_local_row'] for i in select]); assert len(local) == 16
    np.testing.assert_array_equal(qids[local], np.load(GLOBAL/'query-fullpos.u32.npy')[select])
    global_arrays = [np.load(GLOBAL/name) for name in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy']]
    global_by_population = {}
    regional_by_population = {}
    coverage = {}
    for population, positions in [('200k', ids), ('48k', oldids)]:
        global_by_population[population], coverage[population] = remap_truth(positions, *global_arrays, select)
        regional_by_population[population], _ = remap_truth(positions, region_source_positions, mass, offsets, np.arange(128))
        np.save(folder/f'{population}-global-source-coverage.f64.npy', coverage[population])
    np.testing.assert_array_equal(regional_by_population['200k'][0], offsets)
    np.testing.assert_array_equal(regional_by_population['200k'][1], truth)
    np.testing.assert_array_equal(regional_by_population['200k'][2], mass)
    np.save(folder/'global-development-local.u32.npy', local.astype(np.uint32))
    scores = {'regional200k': {}, 'global': {}}; records = {}
    old = H/f'monet-zoom-scores-v1/{key}/standard'; bound_record(old)
    oldparent = H/'monet-parent-fits-v1'/key; bound_record(oldparent)
    oldcontext = H/'monet-full-context-fits-v1'/key/'whole100'; bound_record(oldcontext)
    oldscore = H/'monet-full-context-scores-v1'/key; bound_record(oldscore)
    for case in CASES:
        check(); tick = time.monotonic(); population = '48k' if case in ['native48k', 'oldflat200', 'oldwhole100'] else '200k'
        clipped = 0
        if case == 'native200k': reference = (native-center)*scale; query = base
        elif case == 'native48k': reference = (oldnative-center)*scale; query = base
        elif case == 'oldflat200':
            reference = (np.load(oldparent/'flat200-aligned.f64.npy')-center)*scale
            query = np.load(old/'flat200-queries.f32.npy')
        elif case == 'oldwhole100':
            reference = (np.load(oldcontext/'aligned.f64.npy')-center)*scale
            query = np.load(oldscore/'whole100-queries.f32.npy')
        else:
            raw = np.load(fit/f'{case}-local.f32.npy'); a = fr['cases'][case]['alignment']
            aligned = align(raw, a); np.testing.assert_array_equal(aligned, np.load(fit/f'{case}-aligned.f64.npy'))
            if case == 'block100':
                owner = np.load(fit/'complete-owner.i8.npy'); rebuilt = np.empty_like(raw)
                for j in range(4): rebuilt[owner == j] = np.load(fit/f'block100-core{j}.f32.npy')
                np.testing.assert_array_equal(rebuilt, raw)
            placed, report = insert(raw, nn, cos, mode='standard', check=check)
            replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], mode='standard', check=check)
            np.testing.assert_array_equal(replay, placed[[0, 127]]); assert report['fixed_reference_unchanged']
            proposed = ((align(placed, a)-center)*scale).astype(np.float32)
            query, active = totalcap(base, proposed); clipped = int(active.sum())
            np.testing.assert_allclose(scalar_cap(base, proposed), query, atol=2e-6, rtol=1e-7)
            reference = (aligned-center)*scale
        assert np.linalg.norm(query.astype(np.float64)-base, axis=1).max() <= 5
        records[case] = {'candidate_population': len(reference), 'cap_clipped': clipped, 'seconds': None, 'witness_max_error': {}}
        for panel in ['regional200k', 'global']:
            selected_query = query if panel == 'regional200k' else query[local]
            source_truth = regional_by_population[population] if panel == 'regional200k' else global_by_population[population]
            scores[panel][case], ties = map_recall(reference, selected_query, *source_truth, 15, BUDGETS)
            direct = exhaustive(reference, selected_query, *source_truth)
            np.testing.assert_allclose(direct, scores[panel][case], atol=1e-14, rtol=0)
            records[case]['witness_max_error'][panel] = float(abs(direct-scores[panel][case]).max())
            np.save(folder/f'{case}-{panel}-recall.f64.npy', scores[panel][case])
        np.save(folder/f'{case}-queries.f32.npy', query); records[case]['seconds'] = time.monotonic()-tick
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-started,
              'means': {panel: {case: array.mean(0).tolist() for case, array in cases.items()} for panel, cases in scores.items()},
              'global_source_coverage': {name: float(a.mean()) for name, a in coverage.items()},
              'measurements': records, 'common_canonical_center': center.tolist(), 'common_canonical_scale': scale,
              'common_frame_from_original48K': True, 'fit_receipt_sha256': sha(fit/'complete.json'),
              'graph_receipt_sha256': sha(graph/'complete.json'), 'oldflat_receipt_sha256': sha(old/'complete.json'),
              'oldwhole_receipt_sha256': sha(oldscore/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return d, w, scores, result


def analyze(values):
    specs = [(d, 'regional200k', 'block100', control) for d in [2, 3] for control in ['flat200', 'whole100']]
    specs += [(d, 'global', case, control) for d in [2, 3] for case in ['flat200', 'whole100', 'block100'] for control in ['oldflat200', 'oldwhole100']]
    differences = [np.stack([(values[d][w][panel][case]-values[d][w][panel][control]).mean(0) for w in WINDOWS]) for d, panel, case, control in specs]
    delta = np.concatenate(differences, axis=1); assert delta.shape == (4, 48)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8)
    bootstrap = delta[draws].mean(1); ci = np.quantile(bootstrap, [.025/48, 1-.025/48], axis=0).T
    np.save(OUT/'regional-differences.f64.npy', delta); np.save(OUT/'bootstrap-exact-regional.f64.npy', bootstrap)
    np.save(OUT/'bootstrap-draws.u8.npy', draws)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, (d, panel, case, control) in enumerate(specs):
        difference = differences[i]; mean = difference.mean(0); interval = ci[i*3:i*3+3]
        labels = []; rows = []
        for w in WINDOWS:
            labels_one = source[np.load(ROLES/f'{d}d-w{w:02d}/development-fullpos.u32.npy')]
            if panel == 'global': labels_one = labels_one[np.load(OUT/f'{d}d-w{w:02d}/global-development-local.u32.npy')]
            labels.append(labels_one); rows.append(values[d][w][panel][case]-values[d][w][panel][control])
        labels = np.concatenate(labels); rows = np.concatenate(rows); minimum = 20 if panel == 'regional200k' else 8
        cohort = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': rows[labels == s].mean(0).tolist()}
                  for s in np.unique(labels) if (labels == s).sum() >= minimum}
        assert cohort; macro = np.mean([r['difference'] for r in cohort.values()], axis=0)
        n = int((difference[:, 0] >= 0).sum()); gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 3
        results.append({'dimension': d, 'panel': panel, 'candidate': case, 'control': control,
              'difference': mean.tolist(), 'family95_intervals': interval.tolist(), 'nonnegative_regions': n,
              'cohort_minimum_rows': minimum, 'source_cohorts': cohort, 'source_macro_difference': macro.tolist(),
              'pilot_tight_gain_passed': bool(gain), 'pilot_retention_passed': bool(keep), 'pilot_followup_admitted': bool(gain and keep)})
    return {'means': {str(d): {panel: {case: np.concatenate([values[d][w][panel][case] for w in WINDOWS]).mean(0).tolist()
                      for case in CASES} for panel in ['regional200k', 'global']} for d in [2, 3]},
            'comparisons': results, 'family_size': 48, 'bootstrap': 'Exactenumeration ofall4^4=256regionalresamples;pilotintervals,notconfirmation',
            'windows_per_dimension': 4}


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-score200k-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (FIT/'terminal.json').exists():
        check(); write(OUT/'progress.json', {'status': 'waiting_for200Kfits', 'utc': now()}); time.sleep(5)
    assert read(FIT/'terminal.json')['status'] == 'complete'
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
            write(OUT/'progress.json', {'status': 'scoring200K_vs48K_context', 'utc': now(), 'completed_regions': len(records), 'total_regions': 8})
    result = analyze(values)
    for row in headers: assert header(Path(row['path'])) == row
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])), 'confirmation_quality_opened': False,
          'production_promotion': False, 'global_truth_summary_sha256': sha(GLOBAL/'summary.json'),
          'scope': 'Same1024olddevelopmentqueries;regional200Ktruthheldfixedacrossallviews,plus128fixedfullcorpusprobequeries. Fullcorpusneighborrecoverywithregionalcandidateuniverses,notglobalmapretrieval. Old48Kframeandcapheldfixed;fourregionsperdimensiononlypilot. Confirmationremainssealed.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
