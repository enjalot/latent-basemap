"""Frozen UMAP insertion, static hierarchy, and fixed-budget child zoom views."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from umap_frozen_transform import insert, VENDOR
from monet_roles import header

for name in ['priority-code-v1', 'native-local-cap-code-v1', 'affine-totalcap-3d200-code-v1']:
    sys.path.insert(0, str(C / name))
from score_validation import map_recall
from local_cap_geometry import paired_bootstrap
from totalcap import totalcap, scalar_cap

OUT = H / 'monet-zoom-scores-v1'
S = Path('/data/latent-basemap/sandbox')
PARENTS = H / 'monet-parent-fits-v1'
FITS = H / 'monet-hierarchy-fits-v1'
GRAPHS = H / 'monet-child-graphs-v2'
REGIONS = H / 'monet-local-graphs-v1'
ROLES = H / 'monet-regional-roles-v1'
OLD = H / 'monet-hierarchy-scores-v1'
MODES = ['standard', 'symmetric30']
CANDIDATES = ['static_hierarchy', 'zoom1', 'zoom2']
CONTROLS = ['flat200', 'restart100']
BUDGETS = [15, 250, 2000]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bound_record(folder):
    record = read(folder / 'complete.json')
    assert record['status'] == 'complete'
    for name, digest in record.get('files', {}).items(): checked(folder / name, digest)
    return record


def exhaustive(reference, queries, offsets, truth, mass):
    result = np.empty((len(queries), 3))
    for q, query in enumerate(queries):
        distance = np.linalg.norm(reference-query.astype(np.float64), axis=1)
        lo, hi = offsets[q:q+2]; selected = distance[truth[lo:hi]]
        for k, budget in enumerate(BUDGETS):
            threshold = np.partition(distance, budget-1)[budget-1]
            tol = 8*np.finfo(np.float64).eps*max(1, threshold)
            inside = int((distance <= threshold-tol).sum()) if threshold-tol >= 0 else 0
            total = int((distance <= threshold+tol).sum())
            credit = np.where(selected <= threshold-tol, 1., np.where(selected <= threshold+tol, (budget-inside)/(total-inside), 0.))
            result[q, k] = sum(float(a)*float(b) for a, b in zip(mass[lo:hi], credit))/15
    return result


def rank_credit(rank, truth, mass):
    result = np.empty(3)
    for k, budget in enumerate(BUDGETS):
        threshold = np.partition(rank, budget-1)[budget-1]
        assert np.isfinite(threshold)
        inside = int((rank < threshold).sum()); tied = int((rank == threshold).sum())
        assert inside < budget <= inside+tied
        weight = (budget-inside)/tied
        result[k] = np.dot(mass, np.where(rank[truth] < threshold, 1., np.where(rank[truth] == threshold, weight, 0.)))/15
    return result


def zoom_recall(raw, queries, parent_ids, routes, count, n, offsets, truth, mass):
    scores = np.empty((len(routes), 3)); coverage = np.empty(len(routes)); sizes = np.empty(len(routes), np.int32)
    witness_error = 0.
    for q in range(len(routes)):
        check(); selected = routes[q, :count]
        ranks = np.full(n, np.inf); included = np.zeros(n, bool); oracle_lists = []
        for j in selected:
            ids = parent_ids[j]; included[ids] = True
            distances = np.linalg.norm(raw[j].astype(np.float64)-queries[j][q].astype(np.float64), axis=1)
            ordered = np.sort(distances); boundary = ordered[BUDGETS[-1]-1]
            tol = 8*np.finfo(np.float64).eps*max(1, boundary)
            members = np.flatnonzero(distances <= boundary+tol)
            lower = distances[members]-8*np.finfo(np.float64).eps*np.maximum(1, distances[members])
            rank = np.searchsorted(ordered, lower, side='right')+1
            ranks[ids[members]] = np.minimum(ranks[ids[members]], rank)
            if q in [0, 63, 64, 127]:
                # Independent full-child ordering, not the pruned candidate set.
                order = np.argsort(distances, kind='stable')
                oracle_lists.append([(int(ids[i]), int(np.searchsorted(distances[order], distances[i]-8*np.finfo(np.float64).eps*max(1, distances[i]), side='right')+1)) for i in order])
        lo, hi = offsets[q:q+2]
        coverage[q] = mass[lo:hi][included[truth[lo:hi]]].sum()/15; sizes[q] = included.sum()
        scores[q] = rank_credit(ranks, truth[lo:hi], mass[lo:hi])
        if count == 1:
            j = selected[0]; ids = parent_ids[j]
            inverse = np.full(n, -1, np.int32); inverse[ids] = np.arange(len(ids))
            local = inverse[truth[lo:hi]]; take = local >= 0
            independent = exhaustive(raw[j].astype(np.float64), queries[j][q:q+1], np.array([0, take.sum()]), local[take], mass[lo:hi][take])[0]
            np.testing.assert_allclose(independent, scores[q], atol=1e-14, rtol=0)
            witness_error = max(witness_error, float(abs(independent-scores[q]).max()))
        if oracle_lists:
            merged = {}
            for sequence in oracle_lists:
                for identity, rank in sequence: merged[identity] = min(rank, merged.get(identity, float('inf')))
            values = sorted(merged.values()); oracle = []
            for budget in BUDGETS:
                cut = values[budget-1]; low = sum(v < cut for v in values); ties = sum(v == cut for v in values)
                weights = [1. if merged.get(int(i), float('inf')) < cut else ((budget-low)/ties if merged.get(int(i), float('inf')) == cut else 0.) for i in truth[lo:hi]]
                oracle.append(sum(float(a)*float(b) for a, b in zip(mass[lo:hi], weights))/15)
            np.testing.assert_allclose(oracle, scores[q], atol=1e-14, rtol=0)
            witness_error = max(witness_error, float(abs(np.asarray(oracle)-scores[q]).max()))
    assert np.all(scores <= coverage[:, None]+1e-14)
    return scores, {'mean_source15_route_coverage': float(coverage.mean()), 'mean_candidate_population': float(sizes.mean()),
                    'independent_retrieval_witness_max_error': witness_error,
                    'coverage': coverage, 'population': sizes}


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    tick = time.monotonic(); key = f'{d}d-w{w:02d}'; destination = OUT / key; destination.mkdir()
    region = REGIONS / key; gr = bound_record(region)
    parent = PARENTS / key; pr = bound_record(parent)
    fitted = FITS / key; fr = read(fitted / 'complete.json')
    checked(parent / 'complete.json', fr['parent_fit_receipt_sha256'])
    checked(GRAPHS / key / 'complete.json', fr['child_graph_receipt_sha256'])
    checked(fitted / 'hierarchy-aligned.f64.npy', fr['hierarchy_sha256'])
    bound_record(GRAPHS / key); rr = bound_record(fitted / 'restart100')
    role = read(ROLES / key / 'roles.json')
    for name, digest in role['files'].items(): checked(ROLES / key / name, digest)
    ids = np.load(ROLES / key / 'reference-fullpos.u32.npy'); qids = np.load(ROLES / key / 'development-fullpos.u32.npy')
    map_path = S / ('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905') / 'coords.f32.npy'
    mm = np.load(map_path, mmap_mode='r'); native = mm[ids].astype(np.float64); nq = mm[qids].astype(np.float64); del mm
    frame = read(OLD / key / 'parent100/complete.json')
    center = np.asarray(frame['canonical_center']); scale = frame['canonical_scale']
    np.testing.assert_array_equal(center, native.mean(0)); assert scale == 10/abs(native-center).max()
    base = ((nq-center)*scale).astype(np.float32)
    route_root = H / f'monet-hierarchy-diagnostics-v1/{key}'; route_record = read(route_root / 'complete.json')
    checked(route_root / 'parent-query-routes.i8.npy', route_record['files']['parent-query-routes.i8.npy'])
    routes = np.load(route_root / 'parent-query-routes.i8.npy')
    nn = np.load(region / 'development-nearest.i32.npy'); cos = np.load(region / 'development-cosine.f64.npy')
    dd = np.load(region / 'cosdist-with-self.f32.npy')
    offsets = np.load(region / 'truth-indptr.u32.npy'); truth = np.load(region / 'truth-indices.u32.npy'); mass = np.load(region / 'truth-weights.f64.npy')
    raw = {'parent100': np.load(parent / 'parent100-local.f32.npy'), 'flat200': np.load(parent / 'flat200-local.f32.npy'),
           'restart100': np.load(fitted / 'restart100/local.f32.npy')}
    alignment = {**pr['alignment'], 'restart100': rr['alignment']}
    aligned = {name: np.asarray(a['scale'])*points.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']
               for name, points in raw.items() for a in [alignment[name]]}
    for name in ['parent100', 'flat200']: np.testing.assert_array_equal(aligned[name], np.load(parent / f'{name}-aligned.f64.npy'))
    np.testing.assert_array_equal(aligned['restart100'], np.load(fitted / 'restart100/aligned.f64.npy'))
    hierarchy = (np.load(fitted / 'hierarchy-aligned.f64.npy')-center)*scale
    child_raw = []; child_alignment = []; child_nn = []; child_cos = []; child_dd = []; child_ids = []
    for j in range(4):
        sub = GRAPHS / key / f'child{j}'; bound_record(sub)
        cr = bound_record(fitted / f'child{j}')
        child_raw.append(np.load(fitted / f'child{j}/local.f32.npy')); child_alignment.append(cr['alignment'])
        child_nn.append(np.load(sub / 'development-nearest.i32.npy')); child_cos.append(np.load(sub / 'development-cosine.f64.npy'))
        child_dd.append(np.load(sub / 'cosdist-with-self.f32.npy')); child_ids.append(np.load(sub / 'parent-indices.u32.npy'))
    all_scores = {}; mode_records = {}
    for mode in MODES:
        check(); mode_root = destination / mode; mode_root.mkdir(); scores = {}; points = {}; records = {}
        for name in ['parent100', 'flat200', 'restart100']:
            begin = time.monotonic()
            q, audit = insert(raw[name], nn, cos, mode=mode, reference_distances=dd, check=check)
            a = alignment[name]
            proposed = ((a['scale']*q.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']-center)*scale).astype(np.float32)
            canonical, clipped = totalcap(base, proposed)
            np.testing.assert_allclose(scalar_cap(base, proposed), canonical, atol=2e-6, rtol=1e-7)
            reference = (aligned[name]-center)*scale
            scores[name], ties = map_recall(reference, canonical, offsets, truth, mass, 15, BUDGETS)
            witness = exhaustive(reference, canonical, offsets, truth, mass)
            np.testing.assert_allclose(witness, scores[name], atol=1e-14, rtol=0)
            points[name] = canonical
            np.save(mode_root / f'{name}-queries.f32.npy', canonical)
            records[name] = {'seconds_insertion_and_scoring': time.monotonic()-begin, 'clipped': int(clipped.sum()),
                             'fixed_reference_unchanged': audit['fixed_reference_unchanged'],
                             'all128_exhaustive_map_witness_max_error': float(abs(witness-scores[name]).max()), 'map_ties': ties}
        child_query_raw = []; child_query_canonical = []; child_seconds = []
        for j in range(4):
            begin = time.monotonic()
            q, audit = insert(child_raw[j], child_nn[j], child_cos[j], mode=mode, reference_distances=child_dd[j], check=check)
            a = child_alignment[j]; rotation = np.asarray(a['rotation']); offset = np.asarray(a['offset'])
            canonical, clipped = totalcap(base, ((a['scale']*q.astype(np.float64) @ rotation+offset-center)*scale).astype(np.float32))
            # Rank in the child's own view after the same native-frame cap.
            returned_raw = ((canonical.astype(np.float64)/scale+center-offset) @ rotation.T)/a['scale']
            child_query_raw.append(returned_raw); child_query_canonical.append(canonical)
            np.save(mode_root / f'child{j}-queries-canonical.f32.npy', canonical)
            np.save(mode_root / f'child{j}-queries-raw.f64.npy', returned_raw)
            replay, _ = insert(child_raw[j], child_nn[j][[0, 127]], child_cos[j][[0, 127]], mode=mode,
                               reference_distances=child_dd[j], check=check)
            np.testing.assert_array_equal(replay, q[[0, 127]])
            child_seconds.append(time.monotonic()-begin)
        routed = np.stack(child_query_canonical)[routes[:, 0], np.arange(128)]
        np.save(mode_root / 'static_hierarchy-queries.f32.npy', routed)
        scores['static_hierarchy'], ties = map_recall(hierarchy, routed, offsets, truth, mass, 15, BUDGETS)
        oracle = exhaustive(hierarchy, routed, offsets, truth, mass)
        np.testing.assert_allclose(oracle, scores['static_hierarchy'], atol=1e-14, rtol=0)
        records['static_hierarchy'] = {'all128_exhaustive_map_witness_max_error': float(abs(oracle-scores['static_hierarchy']).max()), 'map_ties': ties}
        for nroute in [1, 2]:
            name = f'zoom{nroute}'
            scores[name], audit = zoom_recall(child_raw, child_query_raw, child_ids, routes, nroute, len(ids), offsets, truth, mass)
            np.save(mode_root / f'{name}-source-coverage.f64.npy', audit.pop('coverage'))
            np.save(mode_root / f'{name}-population.i32.npy', audit.pop('population'))
            records[name] = audit
        for name, value in scores.items(): np.save(mode_root / f'{name}-recall.f64.npy', value)
        mode_record = {'status': 'complete', 'utc': now(), 'mode': mode,
            'means': {name: value.mean(0).tolist() for name, value in scores.items()}, 'measurements': records,
            'child_seconds_all4_including_twoquery_replays': child_seconds,
            'parent_routing_fixed_from_prior_conditional_map': True,
            'files': {p.name: sha(p) for p in mode_root.glob('*.npy')}, 'confirmation_quality_opened': False}
        write(mode_root / 'complete.json', mode_record); mode_records[mode] = mode_record
        all_scores[mode] = scores
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-tick,
              'modes': mode_records, 'fit_receipt_sha256': sha(fitted / 'complete.json'),
              'source_receipt_sha256': sha(region / 'complete.json'), 'roles_receipt_sha256': sha(ROLES / key / 'roles.json'),
              'row_epoch_budget': fr['row_epoch_budget'], 'confirmation_quality_opened': False}
    write(destination / 'complete.json', result); gc.collect()
    return d, w, all_scores, result


def analyze(values):
    contrasts = [(d, mode, candidate, control) for d in [2,3] for mode in MODES for candidate in CANDIDATES for control in CONTROLS]
    changes = []
    for d, mode, candidate, control in contrasts:
        changes.append(np.stack([(values[d][w][mode][candidate]-values[d][w][mode][control]).mean(0) for w in range(16)]))
    delta = np.concatenate(changes, axis=1); assert delta.shape == (16, 72)
    boot = paired_bootstrap(delta, 100000, 2026101897, check)
    ci = np.quantile(boot, [.025/72,1-.025/72], axis=0).T
    rng = np.random.default_rng(2026101897); replay = delta[rng.integers(0, 16, size=(256,16))].mean(1)
    np.testing.assert_allclose(replay, boot[:256], atol=1e-14, rtol=0)
    np.save(OUT / 'regional-differences.f64.npy', delta); np.save(OUT / 'bootstrap-regional-differences.f64.npy', boot)
    source = np.load(H / 'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H / 'monet-identity-metadata-v1/summary.json')['source_names']
    labels = {d: np.concatenate([source[np.load(ROLES / f'{d}d-w{w:02d}/development-fullpos.u32.npy')] for w in range(16)]) for d in [2,3]}
    results = []
    for i, (d, mode, candidate, control) in enumerate(contrasts):
        mean = delta[:, i*3:i*3+3].mean(0); interval = ci[i*3:i*3+3]
        difference = np.concatenate([values[d][w][mode][candidate]-values[d][w][mode][control] for w in range(16)])
        cohort = {names[int(s)]: {'n': int((labels[d] == s).sum()), 'difference': difference[labels[d] == s].mean(0).tolist()}
                  for s in np.unique(labels[d]) if (labels[d] == s).sum() >= 20}
        macro = np.mean([v['difference'] for v in cohort.values()], axis=0)
        regions = int((delta[:, i*3] >= 0).sum())
        gain = mean[0] >= .01 and interval[0, 0] > 0
        retain = min(mean[1:]) >= -.01 and min(macro) >= -.02 and regions >= 12
        results.append({'dimension': d, 'mode': mode, 'candidate': candidate, 'control': control,
              'difference': mean.tolist(), 'family95_intervals': interval.tolist(), 'source_cohorts': cohort,
              'source_macro_difference': macro.tolist(), 'nonnegative_regions': regions,
              'tight_gain_passed': bool(gain), 'retention_passed': bool(retain), 'screen_passed': bool(gain and retain)})
    return {'means': {str(d): {mode: {case: np.concatenate([values[d][w][mode][case] for w in range(16)]).mean(0).tolist()
                     for case in ['parent100', *CONTROLS, *CANDIDATES]} for mode in MODES} for d in [2,3]},
            'comparisons': results, 'family_size': 72, 'bootstrap_draws': 100000, 'bootstrap_seed': 2026101897,
            'bootstrap256draw_independent_max_error': float(abs(replay-boot[:256]).max())}


def run():
    start = time.monotonic(); plan = read(H / 'monet-zoom-intent-v1.json'); write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    checked(Path(__file__).parent / 'umap_frozen_transform.py', plan['transform_source_sha256'])
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR / name, digest)
    source_headers = read(ROLES / 'summary.json')['map_headers']
    for record in source_headers: assert header(Path(record['path'])) == record
    values = {2: {}, 3: {}}; records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d,w)) for d in [2,3] for w in range(16)]
        for future in as_completed(futures):
            d, w, result, record = future.result(); values[d][w] = result; records.append(record)
            write(OUT / 'progress.json', {'status': 'scoring_frozen_UMAP_and_child_zoom', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 32, 'seconds': time.monotonic()-start})
    result = analyze(values)
    for record in source_headers: assert header(Path(record['path'])) == record
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, **result,
          'regions': sorted(records, key=lambda r: (r['dimension'],r['window'])),
          'confirmation_quality_opened': False, 'final_test_queries_used': False,
          'bootstrap_unit': '16preselected regional paired means per dimension; not corpus probability sample',
          'scope': 'Regional unseen-query evaluation. Static hierarchy is a single map; zoom1/2 are separately routed views scored against full regional source truth. Zoom2 merges distinct IDs by best within-child rank, fractional ties, exactly B candidate mass. Same fit budget; extra routing/search/placement cost is not equalized.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
