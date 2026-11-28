"""Independent 1M scale/factorial artifacts, geometry and statistical audit."""
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from audit_openalex_blends import scalar_clip

OUT = H/'monet-scale-score1m-audit-v1'
STUDY = H/'monet-scale-scores1m-v1'
WINDOWS = [0, 4, 8, 12]
FINAL = ['full200', 'default200', 'full_unit', 'full_corrected', 'local_unit', 'local_corrected', 'block_full_unit']
S = Path('/data/latent-basemap/sandbox')


def expected_contrasts():
    out = []
    for d in [2, 3]:
        for mode in ['capped', 'free']:
            for case in FINAL:
                for control in ['flat200k', 'whole200k', 'oldwhole100']:
                    out.append((d, mode, 'global', 'candidate', {case: 1, control: -1}))
            for panel in ['regional1m', 'global']:
                for control in ['full200', 'full_unit']:
                    out.append((d, mode, panel, 'candidate', {'block_full_unit': 1, control: -1}))
                out.append((d, mode, panel, 'candidate', {'full200': 1, 'default200': -1}))
                out.extend([(d, mode, panel, 'factorial_effect', coefficients) for coefficients in [
                    {'local_unit': .5, 'local_corrected': .5, 'full_unit': -.5, 'full_corrected': -.5},
                    {'full_corrected': .5, 'local_corrected': .5, 'full_unit': -.5, 'local_unit': -.5},
                    {'local_corrected': 1, 'local_unit': -1, 'full_corrected': -1, 'full_unit': 1}]])
    assert len(out) == 132
    return out


def arithmetic(values, summary, labels, names):
    differences = []; arrays = []
    assert summary['family_size'] == 396 and len(summary['comparisons']) == 132
    for item, expected in zip(summary['comparisons'], expected_contrasts()):
        d, mode, panel, kind, coefficients = expected
        assert (item['dimension'], item['mode'], item['panel'], item['kind'], item['coefficients']) == expected
        chunks = [sum(coefficient*values[d][w][mode][panel][case] for case, coefficient in coefficients.items()) for w in WINDOWS]
        arrays.append(np.concatenate(chunks)); differences.append(np.stack([a.mean(0) for a in chunks]))
    delta = np.concatenate(differences, axis=1); assert delta.shape == (4, 396)
    for name in ['regional-differences.f64.npy', 'bootstrap-draws.u8.npy', 'bootstrap-exact-regional.f64.npy']: audit.bind(STUDY/name)
    np.testing.assert_array_equal(delta, np.load(STUDY/'regional-differences.f64.npy'))
    draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    np.testing.assert_array_equal(draws, np.load(STUDY/'bootstrap-draws.u8.npy'))
    boot = np.load(STUDY/'bootstrap-exact-regional.f64.npy'); assert boot.shape == (256, 396)
    for i, rows in enumerate(draws): audit.close(sum(delta[j] for j in rows)/4, boot[i])
    ci = np.quantile(boot, [.025/396, 1-.025/396], axis=0).T; admitted = []
    for i, item in enumerate(summary['comparisons']):
        mean = differences[i].mean(0); interval = ci[i*3:i*3+3]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        lab = labels[item['dimension']][item['panel']]; minimum = 8 if item['panel'] == 'global' else 20
        assert item['cohort_minimum_rows'] == minimum
        cohorts = []
        for group in np.unique(lab):
            take = lab == group
            if take.sum() < minimum: continue
            measured = arrays[i][take].mean(0); record = item['source_cohorts'][names[int(group)]]
            assert record['n'] == int(take.sum()); audit.close(measured, record['difference']); cohorts.append(measured)
        macro = np.mean(cohorts, axis=0); audit.close(macro, item['source_macro_difference'])
        n = int((differences[i][:, 0] >= 0).sum()); assert n == item['nonnegative_regions']
        if item['kind'] == 'candidate':
            gain = mean[0] >= .01 and interval[0, 0] > 0
            keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 3
            assert bool(gain) == item['pilot_tight_gain_passed'] and bool(keep) == item['pilot_retention_passed']
            assert bool(gain and keep) == item['pilot_followup_admitted']
            if gain and keep: admitted.append({k: item[k] for k in ['dimension', 'mode', 'panel', 'candidate', 'control']})
    return admitted


def run():
    start = time.monotonic(); plan = read(H/'monet-scale-score1m-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary = audit.terminal(STUDY)
    for p, digest in plan['input_sha256'].items(): audit.bind(p, digest)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    globalroot = H/'monet-global-coverage-v1'; gs = audit.terminal(globalroot)
    for name, digest in gs['files'].items(): audit.bind(globalroot/name, digest)
    specs = read(globalroot/'query-roles.json'); go = np.load(globalroot/'truth-indptr.u32.npy')
    gi = np.load(globalroot/'truth-indices.u32.npy'); gm = np.load(globalroot/'truth-weights.f64.npy')
    values = {}; labels = {}; coverage_checks = 0; cap_checks = 0
    for d in [2, 3]:
        values[d] = {}; labels[d] = {'regional1m': [], 'global': []}
        for w in WINDOWS:
            audit.check(); key = f'{d}d-w{w:02d}'; folder = STUDY/key; record = audit.receipt(folder)
            graph = H/'monet-scale-graphs1m-v1'/key; gr = audit.receipt(graph)
            audit.bind(graph/'complete.json', record['graph_receipt_sha256']); assert gr['training_admitted'] and gr['graph_gate_passed']
            roles = H/'monet-regional-roles-v1'/key; rr = read(roles/'roles.json'); audit.bind(roles/'roles.json')
            for name, digest in rr['files'].items(): audit.bind(roles/name, digest)
            qids = np.load(roles/'development-fullpos.u32.npy'); qconfirm = np.load(roles/'confirmation-fullpos.u32.npy')
            np.testing.assert_array_equal(qids, np.load(graph/'development-fullpos.u32.npy'))
            ids = {'48k': np.load(roles/'reference-fullpos.u32.npy'), '200k': np.load(H/'monet-scale-graphs200k-v1'/key/'reference-fullpos.u32.npy'), '1m': np.load(graph/'reference-fullpos.u32.npy')}
            assert np.isin(ids['48k'], ids['200k']).all() and np.isin(ids['200k'], ids['1m']).all()
            assert not np.isin(np.concatenate([qids, qconfirm]), ids['1m']).any()
            chosen = np.array([i for i, r in enumerate(specs) if r['dimension'] == d and r['window'] == w])
            local = np.array([specs[i]['development_local_row'] for i in chosen]); assert len(local) == 16
            np.testing.assert_array_equal(local, np.load(folder/'global-development-local.u32.npy'))
            np.testing.assert_array_equal(qids[local], np.load(globalroot/'query-fullpos.u32.npy')[chosen])
            labels[d]['regional1m'].append(source[qids]); labels[d]['global'].append(source[qids[local]])
            coverage = {}
            for population, reference in ids.items():
                members = set(reference.tolist()); coverage[population] = []
                for qi in chosen:
                    begin, end = go[qi:qi+2]
                    coverage[population].append(sum(float(weight) for pos, weight in zip(gi[begin:end], gm[begin:end]) if int(pos) in members)/15)
                coverage[population] = np.asarray(coverage[population]); audit.close(coverage[population], np.load(folder/f'{population}-global-source-coverage.f64.npy'))
                audit.close(coverage[population].mean(), record['global_source_coverage'][population]); coverage_checks += len(chosen)
            fit = H/'monet-scale-fits1m-v1'/key; fr = audit.receipt(fit); audit.bind(fit/'complete.json', record['fit_receipt_sha256'])
            n = len(ids['1m']); assert fr['fit_seed'] == 2026101952+d*100+w and fr['actual_prefix_loops'] == [100, 200]
            if w == 0: assert fr['actual1M_allcore_whole_3epoch_bitexact']
            for case in FINAL: assert fr['cases'][case]['total_row_epochs'] == 200*n
            assert fr['cases']['full200']['optimizer_controls'] == {'negative_selection_range': n, 'negative_sample_scale': 1., 'negative_sample_scale_adaptation_samples': 0}
            assert fr['cases']['default200']['optimizer_controls'] == {'negative_selection_range': 200000, 'negative_sample_scale': None, 'negative_sample_scale_adaptation_samples': 128}
            for case, size, strength in [('full_unit', n, 1.), ('full_corrected', n, (.2*1000000/n)**.75), ('local_unit', 200000, 1.), ('local_corrected', 200000, (.2*1000000/n)**.75)]:
                cr = fr['cases'][case]; rec = cr['continuation']
                assert rec['negative_selection_range'] == size and rec['negative_sample_scale'] == strength
                assert rec['negative_sample_scale_adaptation_samples'] == 0 and cr['seed'] == fr['fit_seed']+50000
                assert cr['alignment'] == fr['cases']['parent100']['alignment'] and rec['kernel_restored']
            raw = np.load(fit/'block_full_unit-local.f32.npy'); owner = np.load(fit/'complete-owner.i8.npy'); reconstructed = np.empty_like(raw)
            br = fr['cases']['block_full_unit']; assert br['alignment'] == fr['cases']['parent100']['alignment']
            for j, core in enumerate(br['cores']):
                selected = owner == j; reconstructed[selected] = np.load(fit/f'block_full_unit-core{j}.f32.npy')
                assert core['core_rows'] == int(selected.sum()) and core['core_row_epochs'] == 100*int(selected.sum())
                assert core['negative_selection_range'] == n and core['negative_sample_scale'] == 1 and core['negative_sample_scale_adaptation_samples'] == 0
                assert core['context_outside_core_fixed_exactly'] and core['kernel_restored']
            np.testing.assert_array_equal(reconstructed, raw)
            assert sum(x['directed_core_edges'] for x in br['cores']) == br['cores'][0]['parent_directed_edges']
            base = np.load(folder/'native1m-capped-queries.npy'); values[d][w] = {}
            for mode, panels in record['means'].items():
                values[d][w][mode] = {}
                for panel, cases in panels.items():
                    values[d][w][mode][panel] = {}
                    for case, mean in cases.items():
                        data = np.load(folder/f'{case}-{mode}-{panel}-recall.f64.npy'); assert data.shape == (128 if panel == 'regional1m' else 16, 3)
                        assert record['measurements'][case]['witness_max_error'][f'{mode}-{panel}'] <= 1e-14
                        audit.close(data.mean(0), mean); values[d][w][mode][panel][case] = data
                        population = '200k' if case in ['native200k', 'flat200k', 'whole200k'] else '48k' if case in ['native48k', 'oldflat200', 'oldwhole100'] else '1m'
                        if panel == 'global': assert np.all(data <= coverage[population][:, None]+1e-14)
            for case in record['means']['capped']['global']:
                free = np.load(folder/f'{case}-free-queries.npy'); capped = np.load(folder/f'{case}-capped-queries.npy')
                scalar_clip(base, free.astype(np.float32), capped); cap_checks += len(base)
            for pathkey, target in [('oldscale_receipt_sha256', H/'monet-scale-scores200k-v2'/key), ('oldparent_receipt_sha256', H/'monet-parent-fits-v1'/key), ('oldwhole_receipt_sha256', H/'monet-full-context-fits-v1'/key/'whole100'), ('fit200k_receipt_sha256', H/'monet-scale-fits200k-v1'/key)]:
                audit.bind(target/'complete.json', record[pathkey]); audit.receipt(target)
            write(OUT/'progress.json', {'status': 'independent1M_region_audit', 'utc': now(), 'completed_region': key})
        for panel in labels[d]: labels[d][panel] = np.concatenate(labels[d][panel])
        for mode, panels in summary['means'][str(d)].items():
            for panel, cases in panels.items():
                for case, mean in cases.items(): audit.close(np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0), mean)
    admitted = arithmetic(values, summary, labels, names)
    assert not summary['confirmation_quality_opened'] and not summary['production_promotion']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'independent_global_coverage_queries': coverage_checks, 'independent_free_to_capped_query_checks': cap_checks,
          'eight_block_maps_reconstructed': True, 'optimizer_range_strength_and_equal_update_controls_checked': True,
          'family_size': 396, 'comparisons': 132, 'exact_regional_bootstrap_draws': 256,
          'all_gates_reproduced': True, 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'pilot_followup_admitted': admitted, 'confirmation_quality_opened': False, 'production_promotion': False,
          'scope': 'Independent artifacts, query roles, nesting, full-source coverage, allblock assemblies, range/strength/rowbudget controls, free/capped geometry, cohorts and exact396-family arithmetic. Full-distance numerical witnesses remain bound from scoring; only four regions/dimension, not a population confirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
