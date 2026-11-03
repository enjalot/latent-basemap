"""Fixed maps evaluated on all old development queries against global source truth."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import multiprocessing as mp
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked
from monet_followup_common import check, data, case_reference, WINDOWS
from monet_pinned_core import align
from monet_reference_cap import cap
from monet_scale_scores import remap_truth
from monet_zoom_scores import map_recall, exhaustive, totalcap, bound_record
from monet_scale_graphs import array_sha

OUT = H/'monet-expanded-global-scores-v1'
TRUTH = H/'monet-expanded-global-truth-v1'
FEEDBACK = H/'monet-feedback-sweeps-v1'
CASES = ['oldwhole100', 'whole200k', 'full_unit', 'block_full_unit', 'graph_block', 'graph_two_sweeps', 'whole_two_sweeps']
MODES = ['free', 'bothcap']


def wait(folder):
    while not (folder/'terminal.json').exists(): check(); time.sleep(5)
    t = read(folder/'terminal.json'); assert t['status'] == 'complete'
    checked(folder/'summary.json', t['summary_sha256']); return read(folder/'summary.json')


def points(ctx, case):
    if case in ['graph_block', 'graph_two_sweeps', 'whole_two_sweeps']:
        folder = (H/'monet-graph-core-maps-v1' if case == 'graph_block' else FEEDBACK)/ctx['key']
        bound_record(folder)
        name = 'graph_block-local.f32.npy' if case == 'graph_block' else f'{case}-sweep1-local.f32.npy'
        raw = np.load(folder/name); a = ctx['fr']['cases']['parent100']['alignment']
        reference = (align(raw, a)-ctx['center'])*ctx['scale']
        native = (ctx['native']['1m']-ctx['center'])*ctx['scale']; pop = '1m'
        free = np.load(folder/f'{case}-free-queries.npy')
    else:
        reference, native, pop = case_reference(ctx, case)
        free = np.load(ctx['old']/f'{case}-free-queries.npy')
    bounded, _ = cap(reference, native); query, _ = totalcap(ctx['base'], free.astype(np.float32))
    if case in ['oldwhole100', 'block_full_unit']:
        record = bound_record(H/'monet-reference-cap-v1'/ctx['key'])
        previous = np.load(ctx['old']/f'{case}-capped-queries.npy')
    else:
        record = bound_record(FEEDBACK/ctx['key'])
        previous = np.load(FEEDBACK/ctx['key']/f'{case}-bothcap-queries.npy')
    assert array_sha(bounded) == record['measurements'][case]['capped_reference_array_sha256']
    np.testing.assert_array_equal(query, previous)
    return pop, reference, bounded, free, query


def old_scores(ctx, case, mode):
    if case not in ['oldwhole100', 'block_full_unit']:
        return np.load(FEEDBACK/ctx['key']/f'{case}-{mode}-global-recall.f64.npy')
    if mode == 'free': return np.load(ctx['old']/f'{case}-free-global-recall.f64.npy')
    return np.load(H/'monet-reference-cap-v1'/ctx['key']/f'{case}-global-recall.f64.npy')


def region(d, w):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2): return region_impl(d, w)


def region_impl(d, w):
    tick = time.monotonic(); ctx = data(d, w); folder = OUT/ctx['key']; folder.mkdir()
    specs = read(TRUTH/'query-roles.json'); select = np.array([i for i, x in enumerate(specs) if x['dimension'] == d and x['window'] == w])
    assert len(select) == 128
    np.testing.assert_array_equal([specs[i]['development_local_row'] for i in select], np.arange(128))
    np.testing.assert_array_equal(ctx['qids'], np.load(TRUTH/'query-fullpos.u32.npy')[select])
    arrays = [np.load(TRUTH/n) for n in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy']]
    source = {}; coverage = {}
    for pop, rows in ctx['ids'].items():
        source[pop], coverage[pop] = remap_truth(rows, *arrays, select)
        np.testing.assert_array_equal(coverage[pop][ctx['local']], ctx['coverage'][pop])
        np.save(folder/f'{pop}-coverage.f64.npy', coverage[pop])
    values = {m: {} for m in MODES}; records = {}
    for case in CASES:
        check(); pop, free, bounded, qfree, qcap = points(ctx, case)
        records[case] = {'population': pop, 'reference_rows': len(free), 'free_reference_array_sha256': array_sha(free), 'capped_reference_array_sha256': array_sha(bounded), 'free_query_array_sha256': array_sha(qfree), 'capped_query_array_sha256': array_sha(qcap)}
        for mode, ref, q in [('free', free, qfree), ('bothcap', bounded, qcap)]:
            result, _ = map_recall(ref, q, *source[pop], 15, [15, 250, 2000])
            np.testing.assert_allclose(result, exhaustive(ref, q, *source[pop]), atol=1e-14, rtol=0)
            np.testing.assert_array_equal(result[ctx['local']], old_scores(ctx, case, mode))
            assert np.all(result <= coverage[pop][:, None]+1e-14)
            np.save(folder/f'{case}-{mode}-recall.f64.npy', result); values[mode][case] = result
        write(folder/'progress.json', {'status': 'expanded_global_scoring', 'utc': now(), 'completed_case': case})
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-tick,
          'queries': 128, 'old_queries_replayed_per_case_and_mode': 16, 'all_queries_exhaustive_tree_checked': True,
          'measurements': records, 'truth_summary_sha256': sha(TRUTH/'summary.json'),
          'feedback_receipt_sha256': sha(FEEDBACK/ctx['key']/'complete.json'),
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_opened': False})
    return d, w, values


def analyze(values, specs):
    regions = []; full = []
    for s in specs:
        pieces = [sum(c*values[s['dimension']][w][s['mode']][case] for case, c in s['coefficients'].items()) for w in WINDOWS]
        regions.append(np.stack([x.mean(0) for x in pieces])); full.append(np.concatenate(pieces))
    delta = np.concatenate(regions, axis=1); assert delta.shape == (4, 72)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); boot = delta[draws].mean(1)
    ci = np.quantile(boot, [.025/72, 1-.025/72], axis=0).T
    for name, a in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', boot)]: np.save(OUT/name, a)
    labels = {}; source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    for d in [2, 3]: labels[d] = np.concatenate([source[np.load(H/'monet-regional-roles-v1'/f'{d}d-w{w:02d}'/'development-fullpos.u32.npy')] for w in WINDOWS])
    comparisons = []
    for i, s in enumerate(specs):
        lab = labels[s['dimension']]; mean = regions[i].mean(0); interval = ci[3*i:3*i+3]
        cohorts = {names[int(k)]: {'n': int((lab == k).sum()), 'difference': full[i][lab == k].mean(0).tolist()} for k in np.unique(lab) if (lab == k).sum() >= 20}
        macro = np.mean([x['difference'] for x in cohorts.values()], axis=0) if cohorts else None
        count = int((regions[i][:, 0] >= 0).sum())
        item = {**s, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(), 'source_cohorts': cohorts, 'source_macro_difference': None if macro is None else macro.tolist(), 'nonnegative_regions': count}
        if s['effect'] != 'schedule_by_block_interaction':
            gain = mean[0] >= .01 and interval[0, 0] > 0; keep = macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3
            item.update(tight_gain_passed=bool(gain), retention_passed=bool(keep), diagnostic_screen_passed=bool(gain and keep))
        comparisons.append(item)
    means = {str(d): {mode: {case: np.concatenate([values[d][w][mode][case] for w in WINDOWS]).mean(0).tolist() for case in CASES} for mode in MODES} for d in [2, 3]}
    return {'family_size': 72, 'comparisons': comparisons, 'means': means}


def run():
    tick = time.monotonic(); intent = read(H/'monet-expanded-global-scores-intent-v1.json'); write(OUT/'contract.json', intent)
    for path, digest in intent['input_sha256'].items(): check(); checked(path, digest)
    truth = wait(TRUTH); feedback_audit = wait(H/'monet-feedback-sweeps-audit-v1')
    assert truth['old_global_queries_replayed_exactly'] == 128 and feedback_audit['all_gates_reproduced']
    values = {2: {}, 3: {}}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, d, w) for d in [2, 3] for w in WINDOWS]
        for future in as_completed(futures):
            d, w, value = future.result(); values[d][w] = value
            write(OUT/'progress.json', {'status': 'expanded_global_scoring', 'utc': now(), 'completed_regions': sum(map(len, values.values())), 'total_regions': 8})
    spec = read(H/'monet-expanded-global-prespec-v1.json'); result = analyze(values, spec['family']['specifications'])
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-tick, **result,
          'queries': 1024, 'reference_rows': truth['reference_rows'], 'old_queries_replayed_per_case_mode': 128,
          'truth_summary_sha256': sha(TRUTH/'summary.json'), 'feedback_audit_sha256': sha(H/'monet-feedback-sweeps-audit-v1/summary.json'),
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'All old development queries in eight fixed1Mregions, same frozen maps/query placements. Expanded exact global source truth reduces probe sampling noise, not region count or development exposure. Missing truth earns zero. No freshconfirmation or full103Mmap.'})


if __name__ == '__main__': run()
