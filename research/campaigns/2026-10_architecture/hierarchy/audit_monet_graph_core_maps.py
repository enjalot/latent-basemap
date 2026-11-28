"""Audit source-graph core geometry, public insertion and every comparison gate."""
import hashlib
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from monet_followup_common import data, case_reference, WINDOWS, PANELS
from monet_graph_partition import inputs
from audit_monet_followups import direct_truth, distances, reference_cap
from umap_frozen_transform import wrapper_single

OUT = H/'monet-graph-core-map-audit-v1'
STUDY = H/'monet-graph-core-maps-v1'
CASES = ['graph_block', 'block_full_unit', 'full_unit', 'whole200k']
MODES = ['free', 'bothcap']
WITNESSES = {'regional1m': [2, 19, 36, 53, 70, 87, 104, 121],
             'global': [1, 3, 4, 6, 9, 11, 12, 14]}


def digest(a): return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def wait(folder):
    while not (folder/'terminal.json').exists(): audit.check(); time.sleep(5)
    return audit.terminal(folder)


def run():
    start = time.monotonic(); plan = read(H/'monet-graph-core-map-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for p, d in plan['input_sha256'].items(): audit.bind(p, d)
    summary = wait(STUDY)
    partition = wait(H/'monet-graph-partition-v2'); partition_audit = wait(H/'monet-graph-partition-audit-v2')
    admission = read(STUDY/'admission.json'); audit.bind(STUDY/'admission.json', summary['admission_sha256'])
    audit.bind(H/'monet-graph-partition-v2/summary.json', admission['partition_summary_sha256'])
    audit.bind(H/'monet-graph-partition-audit-v2/summary.json', admission['partition_audit_sha256'])
    assert partition_audit['all_training_admission_gates_reproduced']
    assert partition['fit_admitted'] == partition_audit['fit_admitted'] == admission['admitted'] == summary['experiment_executed']
    assert not summary['confirmation_opened'] and not summary['production_promotion']
    if not admission['admitted']:
        assert not list(STUDY.glob('*d-w*')) and not list(STUDY.glob('*.npy'))
        write(OUT/'bindings.json', audit.BINDINGS)
        write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'conditional_skip_reproduced': True,
              'no_new_fit_or_map_quality': True, 'confirmation_opened': False, 'production_promotion': False,
              'bindings_sha256': sha(OUT/'bindings.json'), 'bound_artifacts': len(audit.BINDINGS)})
        return
    values = {2: {}, 3: {}}; labels = {d: {p: [] for p in PANELS} for d in [2, 3]}
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    audit.bind(H/'monet-identity-metadata-v1/source.u8.npy')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    distance_checks = public_checks = 0; max_cap_error = max_cap_bound_ratio = 0.
    for d in [2, 3]:
        for w in WINDOWS:
            ctx = data(d, w); folder = STUDY/ctx['key']; record = audit.receipt(folder)
            part = H/'monet-graph-partition-v2'/ctx['key']; pr = audit.receipt(part)
            for root, field in [(part, 'partition_receipt_sha256'), (ctx['graph'], 'graph_receipt_sha256'),
                                (ctx['fit'], 'fit_receipt_sha256'), (ctx['old'], 'old_score_receipt_sha256'),
                                (H/'monet-reference-cap-v1'/ctx['key'], 'reference_cap_receipt_sha256')]:
                audit.receipt(root); audit.bind(root/'complete.json', record[field])
            _, _, _, _, fr, _, graph, _ = inputs(d, w)
            for name, a in [('indptr', graph.indptr), ('indices', graph.indices), ('data', graph.data)]:
                assert digest(a) == pr['float_graph_array_sha256'][name]
            owner = np.load(part/'source-owner.i8.npy'); parent = np.load(ctx['fit']/'parent100-local.f32.npy'); n = len(parent)
            assert digest(parent) == record['parent_raw_array_sha256'] and n == record['rows'] == 1000000
            assert record['total_row_epochs'] == 200*n and record['alignment'] == fr['cases']['parent100']['alignment']
            np.testing.assert_array_equal(np.bincount(owner, minlength=4), pr['source_graph_counts'])
            rebuilt = np.empty_like(parent); owned = np.zeros(n, np.uint8); assert len(record['cores']) == 4
            for j, c in enumerate(record['cores']):
                take = owner == j; core = np.load(folder/f'graph_block-core{j}.f32.npy')
                assert core.shape == (int(take.sum()), d) and np.isfinite(core).all(); rebuilt[take] = core; owned[take] += 1
                assert c['child'] == j and c['seed'] == fr['fit_seed']+50000+10000*j
                assert c['epochs'] == c['fixed_context_entry_checks'] == 100
                assert c['core_rows'] == int(take.sum()) and c['core_row_epochs'] == int(take.sum())*100
                assert c['context_rows'] == c['negative_selection_range'] == n
                assert c['negative_sample_scale'] == 1 and c['negative_sample_scale_adaptation_samples'] == 0
                assert c['context_outside_core_fixed_exactly'] and c['kernel_restored']
                assert c['all_parent_attractive_edges_for_core_retained_after_same_pruning']
                assert c['directed_core_edges'] == int(np.diff(graph.indptr)[take].sum()) and c['parent_directed_edges'] == graph.nnz
            assert np.all(owned == 1) and sum(c['directed_core_edges'] for c in record['cores']) == graph.nnz
            np.testing.assert_array_equal(rebuilt, np.load(folder/'graph_block-local.f32.npy'))
            del graph, parent, owned
            a = record['alignment']; aligned = (a['scale']*rebuilt.astype(np.float64)) @ np.asarray(a['rotation'])+a['offset']
            candidate_reference = (aligned-ctx['center'])*ctx['scale']
            rawquery = np.load(folder/'graph_block-query-raw.f32.npy')
            freequery = (((a['scale']*rawquery.astype(np.float64)) @ np.asarray(a['rotation']))+a['offset']-ctx['center'])*ctx['scale']
            np.testing.assert_array_equal(freequery, np.load(folder/'graph_block-free-queries.npy'))
            assert record['insertion']['fixed_reference_unchanged']
            assert record['insertion']['fixed_reference_sha256'] == digest(rebuilt)
            for key, expected in [('mode', 'standard'), ('epochs', 100), ('negative_sample_rate', 60), ('seed', 42)]:
                assert record['insertion'][key] == expected
            nn = np.load(ctx['graph']/'development-nearest.i32.npy'); cosine = np.load(ctx['graph']/'development-cosine.f64.npy')
            for row in [13, 61, 119]:
                replay = wrapper_single(rebuilt, nn[row:row+1], cosine[row:row+1]); np.testing.assert_array_equal(replay[0], rawquery[row]); public_checks += 1
            values[d][w] = {mode: {panel: {} for panel in PANELS} for mode in MODES}
            for panel in PANELS: labels[d][panel].append(source[ctx['qids'] if panel == 'regional1m' else ctx['qids'][ctx['local']]])
            for case in CASES:
                if case == 'graph_block':
                    reference = candidate_reference; native = (ctx['native']['1m']-ctx['center'])*ctx['scale']; pop = '1m'
                else: reference, native, pop = case_reference(ctx, case)
                measured = record['measurements'][case]; assert measured['population'] == pop and measured['reference_rows'] == len(reference)
                assert digest(reference) == measured['free_reference_array_sha256']
                oracle, chosen = reference_cap(reference, native)
                exact = reference.copy(); delta = reference-native; lengths = np.linalg.norm(delta, axis=1); clipped = lengths > 5
                exact[clipped] = native[clipped]+delta[clipped]*(np.nextafter(5., 0.)/lengths[clipped])[:, None]
                assert digest(exact) == measured['capped_reference_array_sha256'] and int(clipped.sum()) == measured['references_clipped']
                error = abs(oracle-exact); bound = 16*np.finfo(np.float64).eps*(abs(native)+abs(delta)+1)
                assert np.all(error <= bound); max_cap_error = max(max_cap_error, float(error.max()))
                max_cap_bound_ratio = max(max_cap_bound_ratio, float((error/bound).max()))
                query = np.load(folder/f'{case}-free-queries.npy'); bounded = np.load(folder/f'{case}-bothcap-queries.npy')
                if case != 'graph_block':
                    np.testing.assert_array_equal(query, np.load(ctx['old']/f'{case}-free-queries.npy'))
                    np.testing.assert_array_equal(bounded, np.load(ctx['old']/f'{case}-capped-queries.npy'))
                # Independent scalar definition, followed by the stored FP32
                # implementation's strict <=5 displacement and finiteness checks.
                input32 = query.astype(np.float32); difference = input32.astype(np.float64)-ctx['base'].astype(np.float64)
                norm = np.sqrt(np.sum(difference*difference, axis=1)); factors = np.minimum(1., 5./np.maximum(norm, 1e-300))
                ideal = ctx['base'].astype(np.float64)+difference*factors[:, None]
                assert np.isfinite(bounded).all() and bounded.dtype == np.float32
                np.testing.assert_allclose(bounded, ideal, rtol=1e-7, atol=2e-6)
                assert np.linalg.norm(bounded.astype(np.float64)-ctx['base'], axis=1).max() <= 5
                assert int((norm > 5).sum()) == measured['queries_clipped']
                for mode, ref, querypoints in [('free', reference, query), ('bothcap', exact, bounded)]:
                    for panel in PANELS:
                        array = np.load(folder/f'{case}-{mode}-{panel}-recall.f64.npy'); values[d][w][mode][panel][case] = array
                        assert array.shape == (128 if panel == 'regional1m' else 16, 3)
                        points = querypoints if panel == 'regional1m' else querypoints[ctx['local']]
                        if panel == 'global': assert np.all(array <= ctx['coverage'][pop][:, None]+1e-14)
                        if case != 'graph_block':
                            old = ctx['old']/f'{case}-free-{panel}-recall.f64.npy' if mode == 'free' else H/'monet-reference-cap-v1'/ctx['key']/f'{case}-{panel}-recall.f64.npy'
                            audit.bind(old); np.testing.assert_array_equal(array, np.load(old))
                        for row in WITNESSES[panel]:
                            ids, mass = direct_truth(ctx, panel, pop, row); audit.close(distances(ref, points[row], ids, mass), array[row]); distance_checks += 1
            write(OUT/'progress.json', {'status': 'graph_core_geometry_and_new_distance_audit', 'utc': now(), 'region': ctx['key'],
                  'full_distance_witnesses': distance_checks, 'new_public_insertion_witnesses': public_checks})
        for panel in PANELS: labels[d][panel] = np.concatenate(labels[d][panel])
    design = read(H/'monet-graph-partition-intent-v1.json')['conditional_fit_and_score_prespecification']
    assert design == read(H/'monet-graph-partition-intent-v2.json')['conditional_fit_and_score_prespecification']
    specs = design['specifications']; assert len(specs)*3 == summary['family_size'] == design['family_size'] == 72
    assert len(specs) == len(summary['comparisons']); regional = []; full = []
    for expected, actual in zip(specs, summary['comparisons']):
        for k, v in expected.items(): assert actual[k] == v
        pieces = [sum(c*values[expected['dimension']][w][expected['mode']][expected['panel']][case] for case, c in expected['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([p.mean(0) for p in pieces])); full.append(np.concatenate(pieces))
    delta = np.concatenate(regional, axis=1); draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    np.testing.assert_array_equal(delta, np.load(STUDY/'regional-differences.f64.npy')); np.testing.assert_array_equal(draws, np.load(STUDY/'bootstrap-draws.u8.npy'))
    bootstrap = np.load(STUDY/'bootstrap-exact-regional.f64.npy')
    for i, sample in enumerate(draws): audit.close(sum(delta[j] for j in sample)/4, bootstrap[i])
    intervals = np.quantile(bootstrap, [.025/72, 1-.025/72], axis=0).T; passing = []
    for i, item in enumerate(summary['comparisons']):
        mean = regional[i].mean(0); ci = intervals[3*i:3*i+3]; audit.close(mean, item['difference']); audit.close(ci, item['family95_intervals'])
        lab = labels[item['dimension']][item['panel']]; minimum = 8 if item['panel'] == 'global' else 20; cohort = []; keys = []
        for s in np.unique(lab):
            take = lab == s
            if take.sum() < minimum: continue
            name = names[int(s)]; keys.append(name); saved = item['source_cohorts'][name]
            assert int(take.sum()) == saved['n']; actual = full[i][take].mean(0); audit.close(actual, saved['difference']); cohort.append(actual)
        assert set(keys) == set(item['source_cohorts'])
        macro = sum(cohort)/len(cohort) if cohort else None
        if macro is None: assert item['source_macro_difference'] is None
        else: audit.close(macro, item['source_macro_difference'])
        count = int((regional[i][:, 0] >= 0).sum()); assert count == item['nonnegative_regions']
        gain = bool(mean[0] >= .01 and ci[0, 0] > 0)
        keep = bool(macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3)
        assert item['tight_gain_passed'] == gain and item['retention_passed'] == keep and item['followup_screen_passed'] == (gain and keep)
        if gain and keep: passing.append(specs[i])
    for d in [2, 3]:
        for mode in MODES:
            for panel in PANELS:
                for case in CASES: audit.close(np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0), summary['means'][str(d)][mode][panel][case])
    for p in STUDY.glob('*.npy'): audit.bind(p)
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-start,
          'all8region_core_ownership_stitching_full_context_and_row_epoch_checks_passed': True,
          'all72metrics_and256regional_draws_reproduced': True, 'all_gates_reproduced': True,
          'new_public_insertion_witnesses': public_checks, 'independent_full_distance_witnesses': distance_checks,
          'maximum_cap_coordinate_error': max_cap_error, 'maximum_fraction_of_cap_forward_rounding_bound': max_cap_bound_ratio,
          'maximum_metric_arithmetic_difference': audit.MAX_ERROR, 'passed_followup_screens': passing,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Fixed four1Mregions per dimension; 72metric development family and consistently capped/free regional geometries. All old controls reproduced. No full103M map, HSNE/HUMAP reproduction, seed selection or protected confirmation.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
