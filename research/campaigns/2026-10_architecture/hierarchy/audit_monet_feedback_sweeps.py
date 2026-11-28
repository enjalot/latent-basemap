"""Independent stage, context, geometry and 120-family checks for feedback sweeps."""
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

OUT = H/'monet-feedback-sweeps-audit-v1'
STUDY = H/'monet-feedback-sweeps-v1'
ONCE = H/'monet-graph-core-maps-v1'
CASES = ['graph_two_sweeps', 'whole_two_sweeps', 'graph_block', 'full_unit', 'whole200k']
NEW = CASES[:2]
MODES = ['free', 'bothcap']
WITNESSES = {'regional1m': [5, 21, 38, 54, 73, 91, 108, 123], 'global': [0, 2, 4, 6, 8, 10, 12, 15]}


def digest(a): return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def wait(folder):
    while not (folder/'terminal.json').exists(): audit.check(); time.sleep(5)
    return audit.terminal(folder)


def run():
    start = time.monotonic(); plan = read(H/'monet-feedback-sweeps-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for p, d in plan['input_sha256'].items(): audit.bind(p, d)
    summary = wait(STUDY); oldaudit = wait(H/'monet-graph-core-map-audit-v1')
    audit.bind(H/'monet-graph-core-map-audit-v1/summary.json', summary['single_sweep_audit_sha256']); assert oldaudit['all_gates_reproduced']
    partition = wait(H/'monet-graph-partition-v2'); pa = wait(H/'monet-graph-partition-audit-v2'); assert partition['fit_admitted'] and pa['fit_admitted']
    values = {2: {}, 3: {}}; labels = {d: {p: [] for p in PANELS} for d in [2, 3]}
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); audit.bind(H/'monet-identity-metadata-v1/source.u8.npy')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; distance_count = public_count = 0
    max_cap_error = max_bound_ratio = 0.
    for d in [2, 3]:
        for w in WINDOWS:
            ctx = data(d, w); folder = STUDY/ctx['key']; record = audit.receipt(folder)
            part = H/'monet-graph-partition-v2'/ctx['key']; pr = audit.receipt(part)
            for root, field in [(part, 'partition_receipt_sha256'), (ctx['graph'], 'graph_receipt_sha256'),
                                (ctx['fit'], 'fit_receipt_sha256'), (ONCE/ctx['key'], 'single_sweep_receipt_sha256'),
                                (H/'monet-reference-cap-v1'/ctx['key'], 'reference_cap_receipt_sha256')]:
                audit.receipt(root); audit.bind(root/'complete.json', record[field])
            _, _, _, _, fr, _, graph, _ = inputs(d, w)
            for name, a in [('indptr', graph.indptr), ('indices', graph.indices), ('data', graph.data)]: assert digest(a) == pr['float_graph_array_sha256'][name]
            # Both new arms share their public 50-epoch pruning rule; this is
            # deliberately different from the existing 100-epoch schedule.
            graph.data[graph.data < graph.data.max()/50.] = 0; graph.eliminate_zeros(); degree = np.diff(graph.indptr)
            owner = np.load(part/'source-owner.i8.npy'); parent = np.load(ctx['fit']/'parent100-local.f32.npy'); n = len(parent)
            assert n == record['rows'] == 1000000 and record['alignment'] == fr['cases']['parent100']['alignment']
            a = record['alignment']; raw = {}
            for case in NEW:
                info = record['cases'][case]; initial = parent; assert info['parent_sha256'] == digest(parent) and info['parent_unchanged']
                assert info['continuation_row_epochs'] == 100*n and info['total_row_epochs_including_parent100'] == 200*n
                assert len(info['stages']) == 2
                for sweep, stage in enumerate(info['stages']):
                    assert stage['sweep'] == sweep and stage['initial_sha256'] == digest(initial) and stage['row_epochs'] == 50*n
                    final = np.load(folder/f'{case}-sweep{sweep}-local.f32.npy'); assert final.shape == parent.shape and np.isfinite(final).all()
                    if case == 'graph_two_sweeps':
                        rebuilt = np.empty_like(parent); owned = np.zeros(n, np.uint8); assert len(stage['cores']) == 4
                        for j, c in enumerate(stage['cores']):
                            take = owner == j; core = np.load(folder/f'{case}-sweep{sweep}-core{j}.f32.npy'); assert core.shape == (int(take.sum()), d)
                            rebuilt[take] = core; owned[take] += 1
                            assert c['child'] == j and c['seed'] == fr['fit_seed']+50000+10000*j+100000*sweep
                            assert c['initial_sha256'] == stage['initial_sha256']
                            assert c['epochs'] == c['fixed_context_entry_checks'] == 50 and c['core_rows'] == int(take.sum())
                            assert c['core_row_epochs'] == 50*int(take.sum()) and c['context_rows'] == c['negative_selection_range'] == n
                            assert c['negative_sample_scale'] == 1 and c['negative_sample_scale_adaptation_samples'] == 0
                            assert c['context_outside_core_fixed_exactly'] and c['kernel_restored'] and c['all_parent_attractive_edges_for_core_retained_after_same_pruning']
                            assert c['directed_core_edges'] == int(degree[take].sum()) and c['parent_directed_edges'] == graph.nnz
                        assert np.all(owned == 1) and stage['all_rows_owned_once'] and stage['within_sweep_initial_fixed_exactly']
                        assert sum(c['directed_core_edges'] for c in stage['cores']) == graph.nnz
                        np.testing.assert_array_equal(rebuilt, final)
                    else:
                        c = stage['continuation']; assert stage['seed'] == fr['cases']['full_unit']['seed']+100000*sweep
                        assert c['epochs'] == 50 and c['rows'] == c['negative_selection_range'] == n and c['pinned_rows'] == 0
                        assert c['negative_sample_scale'] == 1 and c['negative_sample_scale_adaptation_samples'] == 0
                        assert c['direct_raw_parent_initialization'] and c['kernel_restored'] and c['pruned_directed_graph_edges'] == graph.nnz
                    assert digest(final) == stage['final_sha256']; initial = final
                raw[case] = initial
                insertion = info['insertion']; assert insertion['fixed_reference_unchanged'] and insertion['fixed_reference_sha256'] == digest(initial)
                for key, expected in [('mode', 'standard'), ('epochs', 100), ('negative_sample_rate', 60), ('seed', 42)]: assert insertion[key] == expected
                assert insertion['first_public_query_and_split_batch_exact']
            del graph, parent, degree
            nn = np.load(ctx['graph']/'development-nearest.i32.npy'); cosine = np.load(ctx['graph']/'development-cosine.f64.npy')
            values[d][w] = {mode: {panel: {} for panel in PANELS} for mode in MODES}
            for panel in PANELS: labels[d][panel].append(source[ctx['qids'] if panel == 'regional1m' else ctx['qids'][ctx['local']]])
            for case in CASES:
                if case in NEW or case == 'graph_block':
                    points = raw[case] if case in NEW else np.load(ONCE/ctx['key']/'graph_block-local.f32.npy')
                    reference = (((a['scale']*points.astype(np.float64)) @ np.asarray(a['rotation']))+a['offset']-ctx['center'])*ctx['scale']
                    native = (ctx['native']['1m']-ctx['center'])*ctx['scale']; pop = '1m'
                else: reference, native, pop = case_reference(ctx, case)
                measured = record['measurements'][case]; assert measured['population'] == pop and measured['reference_rows'] == len(reference)
                assert digest(reference) == measured['free_reference_array_sha256']
                query = np.load(folder/f'{case}-free-queries.npy'); bounded_query = np.load(folder/f'{case}-bothcap-queries.npy')
                if case in NEW:
                    rawquery = np.load(folder/f'{case}-query-raw.f32.npy')
                    reconstructed = (((a['scale']*rawquery.astype(np.float64)) @ np.asarray(a['rotation']))+a['offset']-ctx['center'])*ctx['scale']
                    np.testing.assert_array_equal(query, reconstructed)
                    for row in [23, 67, 113]:
                        repeat = wrapper_single(raw[case], nn[row:row+1], cosine[row:row+1]); np.testing.assert_array_equal(repeat[0], rawquery[row]); public_count += 1
                else:
                    np.testing.assert_array_equal(query, np.load(ONCE/ctx['key']/f'{case}-free-queries.npy'))
                    np.testing.assert_array_equal(bounded_query, np.load(ONCE/ctx['key']/f'{case}-bothcap-queries.npy'))
                oracle, selected = reference_cap(reference, native); exact = reference.copy()
                diff = reference-native; lengths = np.linalg.norm(diff, axis=1); clipped = lengths > 5
                exact[clipped] = native[clipped]+diff[clipped]*(np.nextafter(5., 0.)/lengths[clipped])[:, None]
                assert digest(exact) == measured['capped_reference_array_sha256'] and int(clipped.sum()) == measured['references_clipped']
                error = abs(oracle-exact); bound = 16*np.finfo(np.float64).eps*(abs(native)+abs(diff)+1)
                assert np.all(error <= bound); max_cap_error = max(max_cap_error, float(error.max())); max_bound_ratio = max(max_bound_ratio, float((error/bound).max()))
                querydiff = query.astype(np.float32).astype(np.float64)-ctx['base']; norm = np.sqrt(np.sum(querydiff*querydiff, axis=1))
                ideal = ctx['base'].astype(np.float64)+querydiff*np.minimum(1., 5/np.maximum(norm, 1e-300))[:, None]
                np.testing.assert_allclose(bounded_query, ideal, atol=2e-6, rtol=1e-7)
                assert bounded_query.dtype == np.float32 and np.linalg.norm(bounded_query.astype(np.float64)-ctx['base'], axis=1).max() <= 5
                assert int((norm > 5).sum()) == measured['queries_clipped']
                for mode, ref, q in [('free', reference, query), ('bothcap', exact, bounded_query)]:
                    for panel in PANELS:
                        scores = np.load(folder/f'{case}-{mode}-{panel}-recall.f64.npy'); values[d][w][mode][panel][case] = scores
                        assert scores.shape == (128 if panel == 'regional1m' else 16, 3)
                        if case not in NEW: np.testing.assert_array_equal(scores, np.load(ONCE/ctx['key']/f'{case}-{mode}-{panel}-recall.f64.npy'))
                        actualquery = q if panel == 'regional1m' else q[ctx['local']]
                        if panel == 'global': assert np.all(scores <= ctx['coverage'][pop][:, None]+1e-14)
                        for row in WITNESSES[panel]:
                            ids, mass = direct_truth(ctx, panel, pop, row); audit.close(distances(ref, actualquery[row], ids, mass), scores[row]); distance_count += 1
            write(OUT/'progress.json', {'status': 'independent_two_sweep_audit', 'utc': now(), 'region': ctx['key'],
                  'full_distance_witnesses': distance_count, 'new_public_insertion_witnesses': public_count})
        for panel in PANELS: labels[d][panel] = np.concatenate(labels[d][panel])
    prespec = read(H/'monet-feedback-sweeps-prespec-v1.json'); specifications = prespec['family']['specifications']
    assert len(specifications)*3 == summary['family_size'] == 120 and len(specifications) == len(summary['comparisons'])
    regional = []; full = []
    for expected, item in zip(specifications, summary['comparisons']):
        for key, value in expected.items(): assert item[key] == value
        parts = [sum(c*values[expected['dimension']][w][expected['mode']][expected['panel']][case] for case, c in expected['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([p.mean(0) for p in parts])); full.append(np.concatenate(parts))
    delta = np.concatenate(regional, axis=1); draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    np.testing.assert_array_equal(delta, np.load(STUDY/'regional-differences.f64.npy')); np.testing.assert_array_equal(draws, np.load(STUDY/'bootstrap-draws.u8.npy'))
    boot = np.load(STUDY/'bootstrap-exact-regional.f64.npy')
    for i, take in enumerate(draws): audit.close(sum(delta[j] for j in take)/4, boot[i])
    ci = np.quantile(boot, [.025/120, 1-.025/120], axis=0).T; passing = []
    for i, item in enumerate(summary['comparisons']):
        mean = regional[i].mean(0); interval = ci[3*i:3*i+3]; audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        lab = labels[item['dimension']][item['panel']]; minimum = 8 if item['panel'] == 'global' else 20; cohort = []; keys = []
        for s in np.unique(lab):
            take = lab == s
            if take.sum() < minimum: continue
            name = names[int(s)]; keys.append(name); saved = item['source_cohorts'][name]
            assert saved['n'] == int(take.sum()); actual = full[i][take].mean(0); audit.close(actual, saved['difference']); cohort.append(actual)
        assert set(keys) == set(item['source_cohorts']); macro = sum(cohort)/len(cohort) if cohort else None
        if macro is None: assert item['source_macro_difference'] is None
        else: audit.close(macro, item['source_macro_difference'])
        count = int((regional[i][:, 0] >= 0).sum()); assert count == item['nonnegative_regions']
        if item['effect'] == 'schedule_by_block_interaction':
            assert not any(k in item for k in ['tight_gain_passed', 'retention_passed', 'diagnostic_screen_passed'])
        else:
            gain = bool(mean[0] >= .01 and interval[0, 0] > 0); keep = bool(macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3)
            assert item['tight_gain_passed'] == gain and item['retention_passed'] == keep and item['diagnostic_screen_passed'] == (gain and keep)
            if gain and keep: passing.append(specifications[i])
    for d in [2, 3]:
        for mode in MODES:
            for panel in PANELS:
                for case in CASES: audit.close(np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0), summary['means'][str(d)][mode][panel][case])
    for p in STUDY.glob('*.npy'): audit.bind(p)
    assert not summary['confirmation_opened'] and not summary['production_promotion']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-start,
          'all16new_fits_two_stage_initialization_context_rowbudget_checks_passed': True,
          'all120metrics_and256regional_draws_reproduced': True, 'all_gates_reproduced': True,
          'new_public_insertion_witnesses': public_count, 'independent_full_distance_witnesses': distance_count,
          'maximum_reference_cap_coordinate_error': max_cap_error, 'maximum_fraction_of_cap_forward_rounding_bound': max_bound_ratio,
          'maximum_metric_arithmetic_difference': audit.MAX_ERROR, 'passed_diagnostic_screens': passing,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Independent audit of fixed1Mscale schedule/block factorial:shared-stageparent checks,oldcontrolparity,geometry/publicinsertion/newdistance/cohort/120family decisions. Exposed development only;50-epoch annealing andpruning resets are matched,notremoved.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
