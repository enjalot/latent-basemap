"""Conditional source-graph core continuation with fixed unseen comparisons."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import itertools
import multiprocessing as mp
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
from monet_followup_common import check, data, case_reference, WINDOWS, PANELS
from monet_graph_partition import inputs, validate_package
from monet_scale_graphs import array_sha
from monet_full_context_core import continue_core
from monet_pinned_core import align
from monet_zoom_scores import map_recall, exhaustive, totalcap, scalar_cap, bound_record
from monet_reference_cap import cap
from umap_frozen_transform import insert, wrapper_single, digest, VENDOR

OUT = H/'monet-graph-core-maps-v1'
PART = H/'monet-graph-partition-v2'
PART_AUDIT = H/'monet-graph-partition-audit-v2'
CASES = ['graph_block', 'block_full_unit', 'full_unit', 'whole200k']
MODES = ['free', 'bothcap']


def wait(folder):
    while not (folder/'terminal.json').exists(): check(); time.sleep(5)
    term = read(folder/'terminal.json'); assert term['status'] == 'complete'
    checked(folder/'summary.json', term['summary_sha256']); return read(folder/'summary.json')


def region(d, w):
    numba.set_num_threads(4)
    with threadpool_limits(limits=4): return region_impl(d, w)


def region_impl(d, w):
    started = time.monotonic(); ctx = data(d, w); folder = OUT/ctx['key']; folder.mkdir()
    pr = bound_record(PART/ctx['key']); owner = np.load(PART/ctx['key']/'source-owner.i8.npy')
    key, graphroot, fitroot, gr, fr, _, graph, _ = inputs(d, w)
    assert key == ctx['key'] and pr['graph_receipt_sha256'] == sha(graphroot/'complete.json')
    for name, a in [('indptr', graph.indptr), ('indices', graph.indices), ('data', graph.data)]: assert array_sha(a) == pr['float_graph_array_sha256'][name]
    parent = np.load(ctx['fit']/'parent100-local.f32.npy'); parent_sha = digest(parent); n = len(parent)
    assert owner.shape == (n,) and n == 1000000
    raw = np.empty_like(parent); counts = np.zeros(n, np.uint8); cores = []; fitstart = time.monotonic()
    for j in range(4):
        core = np.flatnonzero(owner == j).astype(np.int32); seed = fr['fit_seed']+50000+10000*j
        points, record = continue_core(parent, graph, core, 100, seed, check,
            negative_range=n, negative_scale=1., adaptation_samples=0)
        raw[core] = points; counts[core] += 1; record.update(child=j, seed=seed)
        assert record['context_outside_core_fixed_exactly'] and record['kernel_restored']
        np.save(folder/f'graph_block-core{j}.f32.npy', points); cores.append(record)
        write(folder/'progress.json', {'status': 'source_graph_core_fit', 'utc': now(), 'completed_cores': j+1, 'total_cores': 4})
    assert np.all(counts == 1) and digest(parent) == parent_sha
    assert sum(r['core_row_epochs'] for r in cores) == 100*n
    assert sum(r['directed_core_edges'] for r in cores) == graph.nnz == cores[0]['parent_directed_edges']
    np.save(folder/'graph_block-local.f32.npy', raw); fitseconds = time.monotonic()-fitstart
    a = fr['cases']['parent100']['alignment']; nn = np.load(ctx['graph']/'development-nearest.i32.npy'); cos = np.load(ctx['graph']/'development-cosine.f64.npy')
    numba.set_num_threads(1); tick = time.monotonic(); placed, placement = insert(raw, nn, cos, check=check)
    placement_seconds = time.monotonic()-tick
    replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], check=check); np.testing.assert_array_equal(replay, placed[[0, 127]])
    public = wrapper_single(raw, nn[:1], cos[:1]); np.testing.assert_array_equal(public, placed[:1])
    assert placement['fixed_reference_unchanged']
    np.save(folder/'graph_block-query-raw.f32.npy', placed)
    graph_reference = (align(raw, a)-ctx['center'])*ctx['scale']; graph_query = (align(placed, a)-ctx['center'])*ctx['scale']
    del graph, parent; gc.collect()
    scores = {mode: {panel: {} for panel in PANELS} for mode in MODES}; measurements = {}
    caproot = H/'monet-reference-cap-v1'/key; caprecord = bound_record(caproot)
    for case in CASES:
        check()
        if case == 'graph_block':
            reference = graph_reference; native = (ctx['native']['1m']-ctx['center'])*ctx['scale']; population = '1m'
            free = graph_query
        else:
            reference, native, population = case_reference(ctx, case); free = np.load(ctx['old']/f'{case}-free-queries.npy')
        bounded, active = cap(reference, native)
        capped, query_active = totalcap(ctx['base'], free.astype(np.float32))
        np.testing.assert_allclose(scalar_cap(ctx['base'], free.astype(np.float32)), capped, atol=2e-6, rtol=1e-7)
        assert np.linalg.norm(capped.astype(np.float64)-ctx['base'], axis=1).max() <= 5
        if case != 'graph_block':
            np.testing.assert_array_equal(capped, np.load(ctx['old']/f'{case}-capped-queries.npy'))
            assert array_sha(bounded) == caprecord['measurements'][case]['capped_reference_array_sha256']
        errors = {}
        for mode, ref, query in [('free', reference, free), ('bothcap', bounded, capped)]:
            np.save(folder/f'{case}-{mode}-queries.npy', query)
            for panel in PANELS:
                points = query if panel == 'regional1m' else query[ctx['local']]; truth = ctx['source'][panel][population]
                values, _ = map_recall(ref, points, *truth, 15, [15, 250, 2000])
                direct = exhaustive(ref, points, *truth); np.testing.assert_allclose(values, direct, atol=1e-14, rtol=0)
                if panel == 'global': assert np.all(values <= ctx['coverage'][population][:, None]+1e-14)
                if case != 'graph_block':
                    oldpath = ctx['old']/f'{case}-free-{panel}-recall.f64.npy' if mode == 'free' else caproot/f'{case}-{panel}-recall.f64.npy'
                    np.testing.assert_array_equal(values, np.load(oldpath))
                scores[mode][panel][case] = values; np.save(folder/f'{case}-{mode}-{panel}-recall.f64.npy', values)
                errors[mode+'_'+panel] = float(abs(values-direct).max())
        measurements[case] = {'population': population, 'reference_rows': len(reference), 'free_reference_array_sha256': array_sha(reference),
                             'capped_reference_array_sha256': array_sha(bounded), 'references_clipped': int(active.sum()),
                             'queries_clipped': int(query_active.sum()), 'all_scores_full_distance_tree_checked': True,
                             'maximum_score_errors': errors, 'old_control_scores_and_capped_queries_bitexact': case != 'graph_block'}
        write(folder/'progress.json', {'status': 'fixed_query_graph_core_comparison', 'utc': now(), 'completed_case': case})
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-started,
          'fit_seconds': fitseconds, 'placement_seconds': placement_seconds, 'rows': n, 'total_row_epochs': 200*n,
          'parent_raw_array_sha256': parent_sha, 'alignment': a, 'cores': cores, 'all_rows_owned_once': True,
          'all_source_and_negative_context_retained': True, 'original_float_affinities_used': True,
          'batch_partition_bitexact': True, 'first_query_public_transform_bitexact': True,
          'insertion': {**{k: placement[k] for k in ['fixed_reference_sha256', 'fixed_reference_unchanged', 'a', 'b']},
                        'mode': 'standard', 'epochs': 100, 'negative_sample_rate': 60, 'seed': 42},
          'partition_receipt_sha256': sha(PART/key/'complete.json'), 'fit_receipt_sha256': sha(fitroot/'complete.json'),
          'graph_receipt_sha256': sha(graphroot/'complete.json'), 'old_score_receipt_sha256': sha(ctx['old']/'complete.json'),
          'reference_cap_receipt_sha256': sha(caproot/'complete.json'), 'measurements': measurements,
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_opened': False})
    return d, w, scores


def analyze(values, specs):
    regional = []; full = []; family = 72
    for s in specs:
        parts = [sum(c*values[s['dimension']][w][s['mode']][s['panel']][case] for case, c in s['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([p.mean(0) for p in parts])); full.append(np.concatenate(parts))
    delta = np.concatenate(regional, axis=1); assert delta.shape == (4, family)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); boot = delta[draws].mean(1)
    intervals = np.quantile(boot, [.025/family, 1-.025/family], axis=0).T
    for name, a in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', boot)]: np.save(OUT/name, a)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, spec in enumerate(specs):
        labels = []
        for w in WINDOWS:
            key = f"{spec['dimension']}d-w{w:02d}"; ids = np.load(H/'monet-regional-roles-v1'/key/'development-fullpos.u32.npy')
            if spec['panel'] == 'global': ids = ids[np.load(H/'monet-scale-scores1m-v1'/key/'global-development-local.u32.npy')]
            labels.extend(source[ids])
        labels = np.array(labels); minimum = 8 if spec['panel'] == 'global' else 20
        cohorts = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': full[i][labels == s].mean(0).tolist()}
                   for s in np.unique(labels) if (labels == s).sum() >= minimum}
        macro = np.mean([r['difference'] for r in cohorts.values()], axis=0) if cohorts else None
        mean = regional[i].mean(0); ci = intervals[3*i:3*i+3]; count = int((regional[i][:, 0] >= 0).sum())
        gain = mean[0] >= .01 and ci[0, 0] > 0; keep = macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3
        results.append({**spec, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(), 'source_cohorts': cohorts,
                        'source_macro_difference': None if macro is None else macro.tolist(), 'nonnegative_regions': count,
                        'tight_gain_passed': bool(gain), 'retention_passed': bool(keep), 'followup_screen_passed': bool(gain and keep)})
    means = {str(d): {mode: {panel: {case: np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0).tolist()
                                   for case in CASES} for panel in PANELS} for mode in MODES} for d in [2, 3]}
    return dict(family_size=family, comparisons=results, means=means)


def run():
    queued = time.monotonic(); plan = read(H/'monet-graph-core-map-intent-v1.json'); write(OUT/'contract.json', plan)
    for p, digest in plan['input_sha256'].items(): check(); checked(p, digest)
    validate_package()
    for n, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/n, digest)
    part = wait(PART); audit = wait(PART_AUDIT)
    assert audit['all_training_admission_gates_reproduced'] and part['fit_admitted'] == audit['fit_admitted']
    admitted = part['fit_admitted']; write(OUT/'admission.json', {'utc': now(), 'admitted': admitted,
        'partition_summary_sha256': sha(PART/'summary.json'), 'partition_audit_sha256': sha(PART_AUDIT/'summary.json')})
    if not admitted:
        write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'experiment_executed': False,
              'reason': 'Source-partition training admission did not pass; no new maps or quality.', 'confirmation_opened': False,
              'admission_sha256': sha(OUT/'admission.json'), 'production_promotion': False})
        return
    active = time.monotonic(); values = {2: {}, 3: {}}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, d, w) for d in [2, 3] for w in WINDOWS]
        for future in as_completed(futures):
            d, w, score = future.result(); values[d][w] = score
            write(OUT/'progress.json', {'status': 'graph_core_fit_and_comparison', 'utc': now(), 'completed_regions': sum(len(v) for v in values.values()), 'total_regions': 8})
    specification = read(H/'monet-graph-partition-intent-v1.json')['conditional_fit_and_score_prespecification']
    result = analyze(values, specification['specifications'])
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'experiment_executed': True, **result,
          'seconds_including_queue': time.monotonic()-queued, 'active_seconds': time.monotonic()-active,
          'admission_sha256': sha(OUT/'admission.json'), 'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Onefixedsourcegraphpartition perregion, size-matched to geometriccores; sameparent/full-floatgraph/200Nrowepochs/fullcontext andSGD100insertion. Eightfixed1Mregions,1024oldfamily-unseendevelopmentqueries/128globalprobes.72metricfamily/all256regionalresamples. Freeandconsistentlycappedregionalviews, notfull103Mmap orHSNE/HUMAP. No bestseedselectionorprotectedconfirmation.'})


if __name__ == '__main__': run()
