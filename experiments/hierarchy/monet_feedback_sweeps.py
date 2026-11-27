"""Two synchronous 50-epoch core sweeps versus matched whole-map restarts."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import multiprocessing as mp
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
from monet_followup_common import check, data, case_reference, WINDOWS, PANELS
from monet_graph_partition import inputs
from monet_full_context_core import continue_core
from monet_pinned_core import align, continue_layout
from monet_zoom_scores import map_recall, exhaustive, totalcap, scalar_cap, bound_record
from monet_reference_cap import cap
from umap_frozen_transform import insert, wrapper_single, digest, VENDOR

OUT = H/'monet-feedback-sweeps-v1'
ONCE = H/'monet-graph-core-maps-v1'
PART = H/'monet-graph-partition-v2'
CASES = ['graph_two_sweeps', 'whole_two_sweeps', 'graph_block', 'full_unit', 'whole200k']
NEW = CASES[:2]
MODES = ['free', 'bothcap']


def wait(folder):
    while not (folder/'terminal.json').exists(): check(); time.sleep(5)
    terminal = read(folder/'terminal.json'); assert terminal['status'] == 'complete'
    checked(folder/'summary.json', terminal['summary_sha256']); return read(folder/'summary.json')


def fit_case(parent, graph, owner, case, whole_seed, core_seed, folder, check=check,
             *, epochs=50, order=(0, 1, 2, 3)):
    assert case in NEW and sorted(order) == [0, 1, 2, 3]
    n = len(parent); original_sha = digest(parent); current = parent.copy(); stages = []
    for sweep in range(2):
        tick = time.monotonic(); initial_sha = digest(current)
        if case == 'whole_two_sweeps':
            seed = whole_seed+100000*sweep
            final, continuation = continue_layout(current, graph, epochs, seed, None, check,
                negative_range=n, negative_scale=1., adaptation_samples=0)
            record = {'continuation': continuation, 'seed': seed, 'row_epochs': n*epochs}
        else:
            final = np.empty_like(current); owned = np.zeros(n, np.uint8); cores = []
            for j in order:
                rows = np.flatnonzero(owner == j).astype(np.int32); seed = core_seed+10000*j+100000*sweep
                assert digest(current) == initial_sha
                points, c = continue_core(current, graph, rows, epochs, seed, check,
                    negative_range=n, negative_scale=1., adaptation_samples=0)
                assert digest(current) == initial_sha
                final[rows] = points; owned[rows] += 1
                c.update(child=j, seed=seed, initial_sha256=initial_sha)
                np.save(folder/f'{case}-sweep{sweep}-core{j}.f32.npy', points); cores.append(c)
            assert np.all(owned == 1)
            assert sum(c['directed_core_edges'] for c in cores) == cores[0]['parent_directed_edges']
            assert sum(c['core_row_epochs'] for c in cores) == n*epochs
            record = {'cores': sorted(cores, key=lambda c: c['child']), 'all_rows_owned_once': True,
                      'row_epochs': n*epochs, 'within_sweep_initial_fixed_exactly': True}
        assert digest(current) == initial_sha and digest(parent) == original_sha and np.isfinite(final).all()
        np.save(folder/f'{case}-sweep{sweep}-local.f32.npy', final)
        record.update(sweep=sweep, initial_sha256=initial_sha, final_sha256=digest(final), seconds=time.monotonic()-tick)
        stages.append(record); current = final
    assert stages[0]['initial_sha256'] == original_sha and stages[1]['initial_sha256'] == stages[0]['final_sha256']
    return current, {'stages': stages, 'parent_sha256': original_sha, 'continuation_row_epochs': 2*epochs*n,
                     'total_row_epochs_including_parent100': (100+2*epochs)*n, 'parent_unchanged': True}


def region(d, w):
    numba.set_num_threads(4)
    with threadpool_limits(limits=4): return region_impl(d, w)


def region_impl(d, w):
    tick = time.monotonic(); ctx = data(d, w); folder = OUT/ctx['key']; folder.mkdir()
    pr = bound_record(PART/ctx['key']); owner = np.load(PART/ctx['key']/'source-owner.i8.npy')
    _, graphroot, fitroot, gr, fr, _, graph, _ = inputs(d, w)
    from monet_scale_graphs import array_sha
    for name, a in [('indptr', graph.indptr), ('indices', graph.indices), ('data', graph.data)]: assert array_sha(a) == pr['float_graph_array_sha256'][name]
    parent = np.load(ctx['fit']/'parent100-local.f32.npy'); n = len(parent); a = fr['cases']['parent100']['alignment']
    raw = {}; fits = {}; fitstart = time.monotonic()
    for case in NEW:
        raw[case], fits[case] = fit_case(parent, graph, owner, case, fr['cases']['full_unit']['seed'], fr['fit_seed']+50000, folder)
        write(folder/'progress.json', {'status': 'two50_sweeps_fitted', 'utc': now(), 'completed_case': case})
    fitseconds = time.monotonic()-fitstart; del graph, parent
    while not (ONCE/ctx['key']/'complete.json').exists():
        check()
        if (ONCE/'terminal.json').exists(): assert read(ONCE/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    oldrecord = bound_record(ONCE/ctx['key']); caproot = H/'monet-reference-cap-v1'/ctx['key']; caprecord = bound_record(caproot)
    nn = np.load(ctx['graph']/'development-nearest.i32.npy'); cosine = np.load(ctx['graph']/'development-cosine.f64.npy')
    numba.set_num_threads(1); values = {mode: {panel: {} for panel in PANELS} for mode in MODES}; measures = {}
    for case in CASES:
        check()
        if case in NEW:
            placed, insertion = insert(raw[case], nn, cosine, check=check)
            public = wrapper_single(raw[case], nn[:1], cosine[:1]); np.testing.assert_array_equal(public, placed[:1])
            replay, _ = insert(raw[case], nn[[0, 127]], cosine[[0, 127]], check=check); np.testing.assert_array_equal(replay, placed[[0, 127]])
            np.save(folder/f'{case}-query-raw.f32.npy', placed)
            reference = (align(raw[case], a)-ctx['center'])*ctx['scale']; free = (align(placed, a)-ctx['center'])*ctx['scale']
            native = (ctx['native']['1m']-ctx['center'])*ctx['scale']; population = '1m'
            fits[case]['insertion'] = {**{k: insertion[k] for k in ['fixed_reference_sha256', 'fixed_reference_unchanged', 'a', 'b']},
                                      'mode': 'standard', 'epochs': 100, 'negative_sample_rate': 60, 'seed': 42,
                                      'first_public_query_and_split_batch_exact': True}
        elif case == 'graph_block':
            reference = (align(np.load(ONCE/ctx['key']/'graph_block-local.f32.npy'), a)-ctx['center'])*ctx['scale']
            native = (ctx['native']['1m']-ctx['center'])*ctx['scale']; population = '1m'; free = np.load(ONCE/ctx['key']/'graph_block-free-queries.npy')
        else:
            reference, native, population = case_reference(ctx, case); free = np.load(ctx['old']/f'{case}-free-queries.npy')
        bounded, clipped = cap(reference, native); capped, query_clipped = totalcap(ctx['base'], free.astype(np.float32))
        np.testing.assert_allclose(scalar_cap(ctx['base'], free.astype(np.float32)), capped, atol=2e-6, rtol=1e-7)
        if case not in NEW:
            previous_queries = ONCE/ctx['key']/'graph_block-bothcap-queries.npy' if case == 'graph_block' else ctx['old']/f'{case}-capped-queries.npy'
            np.testing.assert_array_equal(capped, np.load(previous_queries))
            expected_hash = oldrecord['measurements'][case]['capped_reference_array_sha256'] if case == 'graph_block' else caprecord['measurements'][case]['capped_reference_array_sha256']
            assert array_sha(bounded) == expected_hash
        for mode, ref, query in [('free', reference, free), ('bothcap', bounded, capped)]:
            np.save(folder/f'{case}-{mode}-queries.npy', query)
            for panel in PANELS:
                points = query if panel == 'regional1m' else query[ctx['local']]; truth = ctx['source'][panel][population]
                score, _ = map_recall(ref, points, *truth, 15, [15, 250, 2000]); direct = exhaustive(ref, points, *truth)
                np.testing.assert_allclose(score, direct, atol=1e-14, rtol=0)
                if panel == 'global': assert np.all(score <= ctx['coverage'][population][:, None]+1e-14)
                if case not in NEW:
                    prior = ONCE/ctx['key']/f'{case}-{mode}-{panel}-recall.f64.npy'
                    np.testing.assert_array_equal(score, np.load(prior))
                values[mode][panel][case] = score; np.save(folder/f'{case}-{mode}-{panel}-recall.f64.npy', score)
        measures[case] = {'population': population, 'reference_rows': len(reference), 'free_reference_array_sha256': array_sha(reference),
                          'capped_reference_array_sha256': array_sha(bounded), 'references_clipped': int(clipped.sum()),
                          'queries_clipped': int(query_clipped.sum()), 'all_queries_exhaustive_tree_checked': True,
                          'old_control_scores_and_queries_exact': case not in NEW}
        write(folder/'progress.json', {'status': 'two_sweep_fixed_queries', 'utc': now(), 'completed_case': case})
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-tick,
          'rows': n, 'fit_seconds': fitseconds, 'cases': fits, 'alignment': a, 'measurements': measures,
          'partition_receipt_sha256': sha(PART/ctx['key']/'complete.json'), 'graph_receipt_sha256': sha(graphroot/'complete.json'),
          'fit_receipt_sha256': sha(fitroot/'complete.json'), 'single_sweep_receipt_sha256': sha(ONCE/ctx['key']/'complete.json'),
          'reference_cap_receipt_sha256': sha(caproot/'complete.json'),
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_opened': False})
    return d, w, values


def analyze(values, specs):
    regional = []; full = []
    for s in specs:
        pieces = [sum(c*values[s['dimension']][w][s['mode']][s['panel']][name] for name, c in s['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([a.mean(0) for a in pieces])); full.append(np.concatenate(pieces))
    delta = np.concatenate(regional, axis=1); assert delta.shape == (4, 120)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); boot = delta[draws].mean(1)
    ci = np.quantile(boot, [.025/120, 1-.025/120], axis=0).T
    for name, a in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', boot)]: np.save(OUT/name, a)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; comparisons = []
    for i, s in enumerate(specs):
        labels = []
        for w in WINDOWS:
            key = f"{s['dimension']}d-w{w:02d}"; ids = np.load(H/'monet-regional-roles-v1'/key/'development-fullpos.u32.npy')
            if s['panel'] == 'global': ids = ids[np.load(H/'monet-scale-scores1m-v1'/key/'global-development-local.u32.npy')]
            labels.extend(source[ids])
        labels = np.array(labels); minimum = 8 if s['panel'] == 'global' else 20
        cohorts = {names[int(k)]: {'n': int((labels == k).sum()), 'difference': full[i][labels == k].mean(0).tolist()} for k in np.unique(labels) if (labels == k).sum() >= minimum}
        macro = np.mean([r['difference'] for r in cohorts.values()], axis=0) if cohorts else None
        mean = regional[i].mean(0); interval = ci[3*i:3*i+3]; count = int((regional[i][:, 0] >= 0).sum())
        item = {**s, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(), 'source_cohorts': cohorts,
                'source_macro_difference': None if macro is None else macro.tolist(), 'nonnegative_regions': count}
        if s['effect'] != 'schedule_by_block_interaction':
            gain = mean[0] >= .01 and interval[0, 0] > 0; keep = macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3
            item.update(tight_gain_passed=bool(gain), retention_passed=bool(keep), diagnostic_screen_passed=bool(gain and keep))
        comparisons.append(item)
    means = {str(d): {mode: {panel: {case: np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0).tolist() for case in CASES} for panel in PANELS} for mode in MODES} for d in [2, 3]}
    return {'family_size': 120, 'means': means, 'comparisons': comparisons}


def run():
    start = time.monotonic(); plan = read(H/'monet-feedback-sweeps-intent-v1.json'); write(OUT/'contract.json', plan)
    for p, d in plan['input_sha256'].items(): check(); checked(p, d)
    for name, d in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, d)
    part = wait(PART); audited = wait(H/'monet-graph-partition-audit-v2'); assert part['fit_admitted'] and audited['all_training_admission_gates_reproduced']
    values = {2: {}, 3: {}}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, d, w) for d in [2, 3] for w in WINDOWS]
        for future in as_completed(futures):
            d, w, result = future.result(); values[d][w] = result
            write(OUT/'progress.json', {'status': 'two_sweep_fit_and_score', 'utc': now(), 'completed_regions': sum(len(x) for x in values.values()), 'total_regions': 8})
    oldaudit = wait(H/'monet-graph-core-map-audit-v1'); assert oldaudit['all_gates_reproduced']
    specification = read(H/'monet-feedback-sweeps-prespec-v1.json'); results = analyze(values, specification['family']['specifications'])
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, **results,
          'single_sweep_audit_sha256': sha(H/'monet-graph-core-map-audit-v1/summary.json'), 'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Eightfixed1Mregions; graphownershipfixedbeforequality. Two50-epochsynchronouscoresweeps andmatchedwhole-maprestarts versusoriginal100epochcontrols, all200Nrow-epochs includingparent100.50epochpruning/annealingresets sharedbynewarms.120metric exposed-developmentfamily, all256regionalresamples. Interactiondiagnostic, notisolatedcoordinationcausality orfull103Mmap.'})


if __name__ == '__main__': run()
