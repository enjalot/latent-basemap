"""Unseen placement tests for free/pinned raw-frame hierarchy and restart."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import align
from monet_zoom_scores import bound_record, exhaustive, zoom_recall, map_recall, paired_bootstrap, totalcap, scalar_cap
from umap_frozen_transform import insert, VENDOR
from monet_roles import header

OUT = H/'monet-pinned-scores-v1'
FITS = H/'monet-pinned-fits-v1'
GRAPHS = H/'monet-child-graphs-v2'
REGIONS = H/'monet-local-graphs-v1'
ROLES = H/'monet-regional-roles-v1'
S = Path('/data/latent-basemap/sandbox')
CONTROLS = ['flat200', 'restart100', 'raw_restart100']
CANDIDATES = ['free_static', 'free_zoom1', 'pinned_static', 'pinned_zoom1']
BUDGETS = [15, 250, 2000]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    check(); started = time.monotonic(); key = f'{d}d-w{w:02d}'
    folder = OUT/key; folder.mkdir()
    fitted = FITS/key; fr = bound_record(fitted)
    regional = REGIONS/key; bound_record(regional)
    graph = GRAPHS/key; bound_record(graph)
    checked(graph/'complete.json', fr['child_graph_receipt_sha256'])
    parent = H/'monet-parent-fits-v1'/key; pr = bound_record(parent)
    checked(parent/'complete.json', fr['parent_fit_receipt_sha256'])
    roles = read(ROLES/key/'roles.json')
    for name, digest in roles['files'].items(): checked(ROLES/key/name, digest)
    ids = np.load(ROLES/key/'reference-fullpos.u32.npy'); qids = np.load(ROLES/key/'development-fullpos.u32.npy')
    path = S/('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905')/'coords.f32.npy'
    mm = np.load(path, mmap_mode='r'); native = mm[ids].astype(np.float64); nq = mm[qids].astype(np.float64); del mm
    frame = read(H/f'monet-hierarchy-scores-v1/{key}/parent100/complete.json')
    center = np.asarray(frame['canonical_center']); scale = frame['canonical_scale']
    np.testing.assert_array_equal(center, native.mean(0)); assert scale == 10/abs(native-center).max()
    base = ((nq-center)*scale).astype(np.float32)
    route_root = H/f'monet-hierarchy-diagnostics-v1/{key}'; route_record = read(route_root/'complete.json')
    checked(route_root/'parent-query-routes.i8.npy', route_record['files']['parent-query-routes.i8.npy'])
    routes = np.load(route_root/'parent-query-routes.i8.npy')
    offsets = np.load(regional/'truth-indptr.u32.npy'); truth = np.load(regional/'truth-indices.u32.npy')
    mass = np.load(regional/'truth-weights.f64.npy')
    source_nn = np.load(regional/'development-nearest.i32.npy'); source_cos = np.load(regional/'development-cosine.f64.npy')
    source_dd = np.load(regional/'cosdist-with-self.f32.npy')
    old = H/f'monet-zoom-scores-v1/{key}/standard'; old_record = bound_record(old)
    scores = {}; records = {}
    for name in ['flat200', 'restart100']:
        scores[name] = np.load(old/f'{name}-recall.f64.npy')
        np.testing.assert_allclose(scores[name].mean(0), old_record['means'][name], atol=1e-14, rtol=0)
        records[name] = {'reused_qualified_standard_transform_control': True,
                         'source_record_sha256': sha(old/'complete.json'),
                         'source_score_sha256': sha(old/f'{name}-recall.f64.npy')}
    child_ids = []; child_nn = []; child_cos = []; child_dd = []
    owner = np.load(graph/'owner.i8.npy'); parent_raw = np.load(parent/'parent100-local.f32.npy')
    parent_aligned = np.load(parent/'parent100-aligned.f64.npy')
    transform = pr['alignment']['parent100']; np.testing.assert_array_equal(align(parent_raw, transform), parent_aligned)
    for j in range(4):
        child = graph/f'child{j}'; bound_record(child)
        child_ids.append(np.load(child/'parent-indices.u32.npy'))
        child_nn.append(np.load(child/'development-nearest.i32.npy')); child_cos.append(np.load(child/'development-cosine.f64.npy'))
        child_dd.append(np.load(child/'cosdist-with-self.f32.npy'))
    def insert_one(name, raw, nn, cos, dd):
        tick = time.monotonic()
        proposed, audit = insert(raw, nn, cos, mode='standard', reference_distances=dd, check=check)
        canonical_proposal = ((align(proposed, transform)-center)*scale).astype(np.float32)
        canonical, clipped = totalcap(base, canonical_proposal)
        np.testing.assert_allclose(scalar_cap(base, canonical_proposal), canonical, atol=2e-6, rtol=1e-7)
        replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], mode='standard', reference_distances=dd, check=check)
        np.testing.assert_array_equal(replay, proposed[[0, 127]])
        np.save(folder/f'{name}-queries.f32.npy', canonical)
        returned_raw = ((canonical.astype(np.float64)/scale+center-np.asarray(transform['offset'])) @ np.asarray(transform['rotation']).T)/transform['scale']
        return canonical, returned_raw, {'seconds': time.monotonic()-tick, 'clipped': int(clipped.sum()),
                                       'fixed_reference_unchanged': audit['fixed_reference_unchanged'], 'twoquery_batch_replay_exact': True}
    rawroot = fitted/'raw_restart100'; bound_record(rawroot)
    raw = np.load(rawroot/'local.f32.npy'); aligned = align(raw, transform)
    np.testing.assert_array_equal(aligned, np.load(rawroot/'aligned.f64.npy'))
    q, _, records['raw_restart100'] = insert_one('raw_restart100', raw, source_nn, source_cos, source_dd)
    reference = (aligned-center)*scale
    scores['raw_restart100'], ties = map_recall(reference, q, offsets, truth, mass, 15, BUDGETS)
    independent = exhaustive(reference, q, offsets, truth, mass)
    np.testing.assert_allclose(independent, scores['raw_restart100'], atol=1e-14, rtol=0)
    records['raw_restart100'].update(all128_exhaustive_map_witness_max_error=float(abs(independent-scores['raw_restart100']).max()), map_ties=ties)
    for mode in ['free', 'pinned']:
        check(); raw_children = []; canonical_queries = []; raw_queries = []; insertion_records = []
        stitched = parent_aligned.copy(); count = np.zeros(len(ids), np.uint8)
        for j in range(4):
            child = fitted/mode/f'child{j}'; cr = bound_record(child)
            assert cr['alignment'] == transform
            raw = np.load(child/'local.f32.npy'); aligned = align(raw, transform)
            np.testing.assert_array_equal(aligned, np.load(child/'aligned.f64.npy'))
            rows = child_ids[j]; core = owner[rows] == j
            if mode == 'pinned': np.testing.assert_array_equal(raw[~core], parent_raw[rows[~core]])
            stitched[rows[core]] = aligned[core]; count[rows[core]] += 1
            canonical, returned_raw, item = insert_one(f'{mode}-child{j}', raw, child_nn[j], child_cos[j], child_dd[j])
            raw_children.append(raw); canonical_queries.append(canonical); raw_queries.append(returned_raw); insertion_records.append(item)
        np.testing.assert_array_equal(count, (owner >= 0).astype(np.uint8))
        np.testing.assert_array_equal(stitched, np.load(fitted/f'{mode}-hierarchy-aligned.f64.npy'))
        q = np.stack(canonical_queries)[routes[:, 0], np.arange(128)]
        name = f'{mode}_static'; np.save(folder/f'{name}-queries.f32.npy', q)
        reference = (stitched-center)*scale
        scores[name], ties = map_recall(reference, q, offsets, truth, mass, 15, BUDGETS)
        independent = exhaustive(reference, q, offsets, truth, mass)
        np.testing.assert_allclose(independent, scores[name], atol=1e-14, rtol=0)
        records[name] = {'all128_exhaustive_map_witness_max_error': float(abs(independent-scores[name]).max()),
                         'map_ties': ties, 'child_insertion': insertion_records, 'assembled_reference_exact': True}
        name = f'{mode}_zoom1'
        scores[name], audit = zoom_recall(raw_children, raw_queries, child_ids, routes, 1, len(ids), offsets, truth, mass)
        np.save(folder/f'{name}-source-coverage.f64.npy', audit.pop('coverage'))
        np.save(folder/f'{name}-population.i32.npy', audit.pop('population')); records[name] = audit
    for name, values in scores.items(): np.save(folder/f'{name}-recall.f64.npy', values)
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-started,
              'means': {name: values.mean(0).tolist() for name, values in scores.items()}, 'measurements': records,
              'fit_receipt_sha256': sha(fitted/'complete.json'), 'regional_truth_receipt_sha256': sha(regional/'complete.json'),
              'roles_receipt_sha256': sha(ROLES/key/'roles.json'), 'routing_receipt_sha256': sha(route_root/'complete.json'),
              'row_epoch_budget': fr['row_epoch_budget'], 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'confirmation_quality_opened': False}
    write(folder/'complete.json', result); gc.collect()
    return d, w, scores, result


def analyze(values, plan):
    contrasts = [(d, case, control) for d in [2, 3] for case in CANDIDATES for control in CONTROLS]
    contrasts += [(d, f'pinned_{view}', f'free_{view}') for d in [2, 3] for view in ['static', 'zoom1']]
    differences = [np.stack([(values[d][w][case]-values[d][w][control]).mean(0) for w in range(16)]) for d, case, control in contrasts]
    delta = np.concatenate(differences, axis=1); assert delta.shape == (16, 84)
    seed = plan['bootstrap_seed']; boot = paired_bootstrap(delta, 100000, seed, check)
    intervals = np.quantile(boot, [.025/84, 1-.025/84], axis=0).T
    rng = np.random.default_rng(seed); replay = delta[rng.integers(0, 16, size=(256, 16))].mean(1)
    np.testing.assert_allclose(replay, boot[:256], atol=1e-14, rtol=0)
    np.save(OUT/'regional-differences.f64.npy', delta); np.save(OUT/'bootstrap-regional-differences.f64.npy', boot)
    sources = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    source_names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    labels = {d: np.concatenate([sources[np.load(ROLES/f'{d}d-w{w:02d}/development-fullpos.u32.npy')] for w in range(16)]) for d in [2, 3]}
    results = []
    for i, (d, case, control) in enumerate(contrasts):
        mean = delta[:, i*3:i*3+3].mean(0); ci = intervals[i*3:i*3+3]
        perquery = np.concatenate([values[d][w][case]-values[d][w][control] for w in range(16)])
        cohort = {source_names[int(s)]: {'n': int((labels[d] == s).sum()), 'difference': perquery[labels[d] == s].mean(0).tolist()}
                  for s in np.unique(labels[d]) if (labels[d] == s).sum() >= 20}
        macro = np.mean([v['difference'] for v in cohort.values()], axis=0)
        nonnegative = int((delta[:, i*3] >= 0).sum())
        gain = mean[0] >= .01 and ci[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and nonnegative >= 12
        results.append({'dimension': d, 'candidate': case, 'control': control,
              'role': 'pinning_mechanism' if control.startswith('free_') else 'matched_budget_quality',
              'difference': mean.tolist(), 'family95_intervals': ci.tolist(), 'source_cohorts': cohort,
              'source_macro_difference': macro.tolist(), 'nonnegative_regions': nonnegative,
              'tight_gain_passed': bool(gain), 'retention_passed': bool(keep), 'screen_passed': bool(gain and keep)})
    return {'means': {str(d): {case: np.concatenate([values[d][w][case] for w in range(16)]).mean(0).tolist()
                     for case in [*CONTROLS, *CANDIDATES]} for d in [2, 3]},
            'comparisons': results, 'family_size': 84, 'bootstrap_draws': 100000, 'bootstrap_seed': seed,
            'bootstrap256draw_independent_max_error': float(abs(replay-boot[:256]).max())}


def run():
    started = time.monotonic(); plan = read(H/'monet-pinned-score-intent-v1.json')
    write(OUT/'contract.json', plan)
    while not (FITS/'terminal.json').exists():
        check(); write(OUT/'progress.json', {'status': 'waiting_for_fit_exit', 'utc': now()}); time.sleep(5)
    assert read(FITS/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    source_headers = read(ROLES/'summary.json')['map_headers']
    for record in source_headers: assert header(Path(record['path'])) == record
    records = []; values = {2: {}, 3: {}}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in range(16)]
        for f in as_completed(futures):
            d, w, scores, record = f.result(); values[d][w] = scores; records.append(record)
            write(OUT/'progress.json', {'status': 'scoring_free_and_pinned_hierarchy', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 32, 'seconds': time.monotonic()-started})
    result = analyze(values, plan)
    for record in source_headers: assert header(Path(record['path'])) == record
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])), 'confirmation_quality_opened': False,
          'bootstrap_unit': '16preselected regional paired means per dimension, not corpus probability sample',
          'scope': '4096previouslyopened development queries. Static andzoom1 standard UMAP insertion;fixed priorparentrouting andnativecap5. Same rowepochbudget, different measured graph/runtime cost. Regional truth; fullcorpusglobalcoverage is separate.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
