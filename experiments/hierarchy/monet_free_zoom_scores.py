"""Unrestricted local zoom insertion, explicitly separate from bounded static maps."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_zoom_scores import bound_record, exhaustive, map_recall, zoom_recall, paired_bootstrap, totalcap
from monet_scale_scores import remap_truth
from monet_pinned_core import align
from umap_frozen_transform import insert, VENDOR

OUT = H/'monet-free-zoom-scores-v1'
ROLES = H/'monet-regional-roles-v1'
GLOBAL = H/'monet-global-coverage-v1'
CASES = ['flat200', 'whole100', 'parent_zoom1', 'source_zoom1', 'source_zoom2']
BUDGETS = [15, 250, 2000]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    started = time.monotonic(); check(); key = f'{d}d-w{w:02d}'; folder = OUT/key; folder.mkdir()
    graph = H/'monet-local-graphs-v1'/key; gr = bound_record(graph)
    parent = H/'monet-parent-fits-v1'/key; pr = bound_record(parent)
    whole = H/'monet-full-context-fits-v1'/key/'whole100'; wr = bound_record(whole)
    childgraph = H/'monet-child-graphs-v2'/key; bound_record(childgraph)
    childfit = H/'monet-hierarchy-fits-v1'/key; bound_record(childfit)
    role = read(ROLES/key/'roles.json')
    for name, digest in role['files'].items(): checked(ROLES/key/name, digest)
    ids = np.load(ROLES/key/'reference-fullpos.u32.npy'); qids = np.load(ROLES/key/'development-fullpos.u32.npy')
    truth = [np.load(graph/name) for name in ['truth-indptr.u32.npy', 'truth-indices.u32.npy', 'truth-weights.f64.npy']]
    nn = np.load(graph/'development-nearest.i32.npy'); cos = np.load(graph/'development-cosine.f64.npy')
    oldroute = H/'monet-hierarchy-diagnostics-v1'/key; bound_record(oldroute)
    parent_routes = np.load(oldroute/'parent-query-routes.i8.npy')
    specs = read(GLOBAL/'query-roles.json')
    chosen = np.array([i for i, r in enumerate(specs) if r['dimension'] == d and r['window'] == w])
    local = np.array([specs[i]['development_local_row'] for i in chosen]); assert len(local) == 16
    np.testing.assert_array_equal(qids[local], np.load(GLOBAL/'query-fullpos.u32.npy')[chosen])
    global_truth, coverage = remap_truth(ids, np.load(GLOBAL/'truth-indices.u32.npy'),
        np.load(GLOBAL/'truth-weights.f64.npy'), np.load(GLOBAL/'truth-indptr.u32.npy'), chosen)
    np.save(folder/'global-development-local.u32.npy', local.astype(np.uint32))
    np.save(folder/'parent-global-source-coverage.f64.npy', coverage)
    scores = {'regional': {}, 'global': {}}; measurements = {}; flat_queries = {}; bindings = {}
    oldscores = H/f'monet-zoom-scores-v1/{key}/standard'; bound_record(oldscores)
    oldwhole = H/'monet-full-context-scores-v1'/key; bound_record(oldwhole)
    frame = read(H/f'monet-hierarchy-scores-v1/{key}/parent100/complete.json')
    center, scale = np.asarray(frame['canonical_center']), frame['canonical_scale']
    # Saved native-affine queries are exactly the original native query baseline.
    native_case = H/f'monet-hierarchy-scores-v1/{key}/native'; bound_record(native_case)
    base = np.load(native_case/'queries-affine.f32.npy')
    for case, path, a in [('flat200', parent/'flat200-local.f32.npy', pr['alignment']['flat200']),
                           ('whole100', whole/'local.f32.npy', wr['alignment'])]:
        tick = time.monotonic(); raw = np.load(path)
        q, audit = insert(raw, nn, cos, mode='standard', check=check)
        replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], mode='standard', check=check)
        np.testing.assert_array_equal(replay, q[[0, 127]]); assert audit['fixed_reference_unchanged']
        proposed = ((align(q, a)-center)*scale).astype(np.float32); capped, active = totalcap(base, proposed)
        expected = np.load(oldscores/'flat200-queries.f32.npy') if case == 'flat200' else np.load(oldwhole/'whole100-queries.f32.npy')
        np.testing.assert_array_equal(capped, expected)
        flat_queries[case] = q
        for panel, select, source_truth in [('regional', np.arange(128), truth), ('global', local, global_truth)]:
            scores[panel][case], _ = map_recall(raw, q[select], *source_truth, 15, BUDGETS)
            direct = exhaustive(raw.astype(np.float64), q[select], *source_truth)
            np.testing.assert_allclose(direct, scores[panel][case], atol=1e-14, rtol=0)
        np.save(folder/f'{case}-queries-raw.f32.npy', q)
        measurements[case] = {'seconds': time.monotonic()-tick, 'old_capped_query_replay_bitexact': True,
                              'previously_clipped_queries': int(active.sum()), 'fixed_reference_unchanged': True}
        bindings[str(path)] = sha(path)
    raw_children = []; child_queries = []; child_ids = []; members = np.zeros((len(ids), 4), bool)
    for j in range(4):
        gc = childgraph/f'child{j}'; bound_record(gc); fc = childfit/f'child{j}'; cr = bound_record(fc)
        raw = np.load(fc/'local.f32.npy'); child_ids.append(np.load(gc/'parent-indices.u32.npy')); members[child_ids[-1], j] = True
        child_nn = np.load(gc/'development-nearest.i32.npy'); child_cos = np.load(gc/'development-cosine.f64.npy')
        q, audit = insert(raw, child_nn, child_cos, mode='standard', check=check)
        replay, _ = insert(raw, child_nn[[0, 127]], child_cos[[0, 127]], mode='standard', check=check)
        np.testing.assert_array_equal(replay, q[[0, 127]]); assert audit['fixed_reference_unchanged']
        a = cr['alignment']; proposed = ((align(q, a)-center)*scale).astype(np.float32)
        capped, _ = totalcap(base, proposed)
        np.testing.assert_array_equal(capped, np.load(oldscores/f'child{j}-queries-canonical.f32.npy'))
        raw_children.append(raw); child_queries.append(q)
        np.save(folder/f'child{j}-queries-raw.f32.npy', q); bindings[str(fc/'complete.json')] = sha(fc/'complete.json')
    weights = np.exp((cos-cos.max(1, keepdims=True))/.05); weights /= weights.sum(1, keepdims=True)
    votes = np.einsum('qk,qkj->qj', weights, members[nn].astype(np.float64))
    parent_rank = np.argsort(parent_routes, axis=1)
    source_routes = np.array([np.lexsort((parent_rank[q], -votes[q])) for q in range(128)], np.int8)
    child_sets = [set(a.tolist()) for a in child_ids]
    for q in [0, 63, 64, 127]:
        oracle = np.array([sum(float(weight) for neighbor, weight in zip(nn[q], weights[q]) if neighbor in child_sets[j]) for j in range(4)])
        np.testing.assert_allclose(oracle, votes[q], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(np.lexsort((parent_rank[q], -oracle)), source_routes[q])
    np.save(folder/'source-query-routes.i8.npy', source_routes); np.save(folder/'source-query-votes.f64.npy', votes)
    for case, routes, count in [('parent_zoom1', parent_routes, 1), ('source_zoom1', source_routes, 1), ('source_zoom2', source_routes, 2)]:
        measurements[case] = {}
        for panel, select, source_truth in [('regional', np.arange(128), truth), ('global', local, global_truth)]:
            scores[panel][case], audit = zoom_recall(raw_children, [q[select] for q in child_queries], child_ids,
                routes[select], count, len(ids), *source_truth)
            np.save(folder/f'{case}-{panel}-source-coverage.f64.npy', audit.pop('coverage'))
            np.save(folder/f'{case}-{panel}-population.i32.npy', audit.pop('population'))
            measurements[case][panel] = audit
    for panel in scores:
        for case, array in scores[panel].items(): np.save(folder/f'{case}-{panel}-recall.f64.npy', array)
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-started,
              'means': {panel: {case: a.mean(0).tolist() for case, a in arrays.items()} for panel, arrays in scores.items()},
              'measurements': measurements, 'source_route_first_agreement': float((source_routes[:, 0] == parent_routes[:, 0]).mean()),
              'input_bindings': bindings, 'old_parent_route_sha256': sha(oldroute/'parent-query-routes.i8.npy'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return d, w, scores, result


def analyze(values):
    specs = [(d, panel, case, control) for d in [2, 3] for panel in ['regional', 'global']
             for case in ['parent_zoom1', 'source_zoom1', 'source_zoom2'] for control in ['flat200', 'whole100']]
    changes = [np.stack([(values[d][w][panel][case]-values[d][w][panel][control]).mean(0) for w in range(16)]) for d, panel, case, control in specs]
    delta = np.concatenate(changes, axis=1); assert delta.shape == (16, 72)
    boot = paired_bootstrap(delta, 100000, 2026101951, check); ci = np.quantile(boot, [.025/72, 1-.025/72], axis=0).T
    rng = np.random.default_rng(2026101951); replay = delta[rng.integers(0, 16, size=(256, 16))].mean(1)
    np.testing.assert_allclose(replay, boot[:256], atol=1e-14, rtol=0)
    np.save(OUT/'regional-differences.f64.npy', delta); np.save(OUT/'bootstrap-regional-differences.f64.npy', boot)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, (d, panel, case, control) in enumerate(specs):
        mean = changes[i].mean(0); interval = ci[i*3:i*3+3]; labels = []; rows = []
        for w in range(16):
            label = source[np.load(ROLES/f'{d}d-w{w:02d}/development-fullpos.u32.npy')]
            if panel == 'global': label = label[np.load(OUT/f'{d}d-w{w:02d}/global-development-local.u32.npy')]
            labels.append(label); rows.append(values[d][w][panel][case]-values[d][w][panel][control])
        labels = np.concatenate(labels); rows = np.concatenate(rows); minimum = 20 if panel == 'regional' else 8
        cohort = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': rows[labels == s].mean(0).tolist()}
                  for s in np.unique(labels) if (labels == s).sum() >= minimum}
        macro = np.mean([r['difference'] for r in cohort.values()], axis=0); n = int((changes[i][:, 0] >= 0).sum())
        gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 12
        results.append({'dimension': d, 'panel': panel, 'candidate': case, 'control': control, 'difference': mean.tolist(),
              'family95_intervals': interval.tolist(), 'source_cohorts': cohort, 'source_macro_difference': macro.tolist(),
              'cohort_minimum_rows': minimum, 'nonnegative_regions': n, 'tight_gain_passed': bool(gain),
              'retention_passed': bool(keep), 'zoom_followup_admitted': bool(gain and keep)})
    return {'means': {str(d): {panel: {case: np.concatenate([values[d][w][panel][case] for w in range(16)]).mean(0).tolist()
                      for case in CASES} for panel in ['regional', 'global']} for d in [2, 3]}, 'comparisons': results,
            'family_size': 72, 'bootstrap_seed': 2026101951, 'bootstrap_draws': 100000,
            'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max())}


def run():
    started = time.monotonic(); plan = read(H/'monet-free-zoom-score-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    for name, digest in read(GLOBAL/'summary.json')['files'].items(): checked(GLOBAL/name, digest)
    values = {2: {}, 3: {}}; records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in range(16)]
        for future in as_completed(futures):
            d, w, score, record = future.result(); values[d][w] = score; records.append(record)
            write(OUT/'progress.json', {'status': 'scoring_unrestricted_zoom_and_matched_controls', 'utc': now(), 'completed_regions': len(records), 'total_regions': 32})
    result = analyze(values)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])), 'confirmation_quality_opened': False,
          'bounded_static_production_promotion': False,
          'scope': 'Separateunrestrictedlocalzoomviewswithmatcheduncappedflat/wholecontrols. Same4096olddevand512globalprobequeries. Everyoldcappedqueryreplayedbitexactbeforefreeviewscoring. Fullcorpusgroundtruthbutregionalcandidatepopulations;notoneboundedglobalmap. Parent/sourcevoteroutes;twochildunionusesoneBbudget.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
