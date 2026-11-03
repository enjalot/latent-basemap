"""Independent geometry, equal-update and descriptive graph-halo comparison audit."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from audit_openalex_blends import scalar_clip

OUT = H/'monet-halo-score-audit-v2'
STUDY = H/'monet-halo-scores-v2'


def run():
    start = time.monotonic(); plan = read(H/'monet-halo-score-audit-intent-v2.json'); write(OUT/'contract.json', plan)
    for old in ['monet-halo-score-audit-v1', 'report-figures-monet-v1']:
        while not (H/old/'terminal.json').exists(): audit.check(); time.sleep(5)
    for dependency in [H/'monet-scale-score1m-audit-v1', STUDY]:
        while not (dependency/'terminal.json').exists(): audit.check(); time.sleep(5)
        audit.terminal(dependency)
    for p, digest in plan['input_sha256'].items(): audit.bind(p, digest)
    summary = audit.terminal(STUDY); assert summary['comparison_metrics'] == 96
    assert not summary['confirmation_quality_opened'] and not summary['production_promotion']
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; reports = []
    for d in [2, 3]:
        key = f'{d}d-w00'; folder = STUDY/key; record = audit.receipt(folder)
        old_partial = H/'monet-halo-scores-v1'/key
        assert set(record['replayed_failed_attempt_files_bitexact']) == {p.name for p in old_partial.glob('*.npy')}
        for filename, digest in record['replayed_failed_attempt_files_bitexact'].items():
            audit.bind(old_partial/filename, digest); audit.bind(folder/filename, digest)
        old = H/'monet-scale-scores1m-v1'/key; previous = audit.receipt(old)
        audit.bind(old/'complete.json', record['oldscale_receipt_sha256'])
        graph = H/'monet-scale-graphs1m-v1'/key; audit.bind(graph/'complete.json', record['graph_receipt_sha256']); audit.receipt(graph)
        ids = np.load(graph/'reference-fullpos.u32.npy'); qids = np.load(graph/'development-fullpos.u32.npy')
        labels = source[qids]; local = np.load(old/'global-development-local.u32.npy')
        halo = H/'monet-graph-halos-v1'/key; hr = audit.receipt(halo); owner = np.load(halo/'core-owner.i8.npy')
        assert set(np.unique(owner)) == set(range(16)) and len(owner) == len(ids)
        parent = H/'monet-scale-fits1m-v1'/key; pr = audit.receipt(parent); transform = pr['cases']['parent100']['alignment']
        base = np.load(old/'native1m-capped-queries.npy'); values = {mode: {p: {} for p in ['regional1m', 'global']} for mode in ['capped', 'free']}
        for case in ['geometry', 'sourcegraph', 'fullcontext16']:
            fit = H/'monet-halo-fits-v1'/key/case; fr = audit.receipt(fit)
            audit.bind(fit/'complete.json', record['measurements'][case]['fit_receipt_sha256'])
            audit.bind(parent/'complete.json', fr['fullparent_receipt_sha256']); audit.bind(halo/'complete.json', fr['halo_receipt_sha256'])
            assert fr['alignment'] == transform and fr['total_row_epochs_with_parent'] == 200*len(ids)
            assert fr['single_parent_similarity_no_child_realignments'] and fr['all_context_fixed_outside_core']
            raw = np.load(fit/'local.f32.npy'); rebuilt = np.empty_like(raw)
            for j, core in enumerate(fr['cores']):
                take = np.flatnonzero(owner == j); rebuilt[take] = np.load(fit/f'core{j:02d}.f32.npy')
                assert core['core_rows'] == len(take) and core['core_row_epochs'] == 100*len(take)
                assert core['seed'] == 2026101956+d*100000+j*1000
                assert core['negative_sample_scale'] == 1 and core['negative_sample_scale_adaptation_samples'] == 0
                assert core['context_outside_core_fixed_exactly'] and core['parent_affinities_unrenormalized'] and core['kernel_restored']
                if case == 'fullcontext16': ncontext = len(ids)
                else:
                    p = halo/f'{case}-child{j:02d}.u32.npy'; audit.bind(p, core['context_indices_sha256']); context = np.load(p)
                    assert len(context) == 200000 and np.all(np.diff(context) > 0) and np.isin(take, context).all()
                    ncontext = len(context)
                assert core['context_rows'] == ncontext and core['negative_selection_range'] == ncontext
            np.testing.assert_array_equal(raw, rebuilt)
            expected = transform['scale']*raw.astype(np.float64) @ np.asarray(transform['rotation'])+transform['offset']
            np.testing.assert_array_equal(expected, np.load(fit/'aligned.f64.npy'))
            retention = 1. if case == 'fullcontext16' else hr['training_fuzzy_affinity_retention'][case]
            np.testing.assert_allclose(fr['training_affinity_retained'], retention, atol=1e-12, rtol=0)
            free = np.load(folder/f'{case}-free-queries.npy'); capped = np.load(folder/f'{case}-capped-queries.npy')
            scalar_clip(base, free.astype(np.float32), capped)
        for mode, panels in record['means'].items():
            for panel, cases in panels.items():
                for case, mean in cases.items():
                    root = folder if case in ['geometry', 'sourcegraph', 'fullcontext16'] else old
                    p = root/f'{case}-{mode}-{panel}-recall.f64.npy'; data = np.load(p)
                    assert data.shape == (128 if panel == 'regional1m' else 16, 3)
                    audit.close(data.mean(0), mean); values[mode][panel][case] = data
                    if root == folder: assert record['measurements'][case]['witness_max_error'][f'{mode}-{panel}'] <= 1e-14
                    if panel == 'global': assert np.all(data <= np.load(old/'1m-global-source-coverage.f64.npy')[:, None]+1e-14)
        assert len(record['comparisons']) == 16
        outcomes = []
        for item in record['comparisons']:
            assert item['dimension'] == d and item['candidate'] == 'sourcegraph'
            assert item['confidence_interval'] is None
            mode, panel, control = item['mode'], item['panel'], item['control']
            diff = values[mode][panel]['sourcegraph']-values[mode][panel][control]; mean = diff.mean(0)
            audit.close(mean, item['difference']); lab = labels if panel == 'regional1m' else labels[local]
            minimum = 20 if panel == 'regional1m' else 8; cohorts = []
            assert item['all_source_cohort_counts'] == {names[int(s)]: int((lab == s).sum()) for s in np.unique(lab)}
            for group in np.unique(lab):
                take = lab == group
                if take.sum() < minimum: continue
                measured = diff[take].mean(0); saved = item['source_cohorts'][names[int(group)]]
                assert int(take.sum()) == saved['n']; audit.close(measured, saved['difference']); cohorts.append(measured)
            assert item['cohort_minimum_rows'] == minimum
            assert item['cohort_retention_evaluable'] == bool(cohorts)
            if cohorts:
                macro = np.mean(cohorts, axis=0); audit.close(macro, item['source_macro_difference'])
                cohort_pass = bool(min(macro) >= -.02)
            else:
                assert not item['source_cohorts'] and item['source_macro_difference'] is None
                cohort_pass = None
            assert item['cohort_retention_passed'] == cohort_pass
            assert item['tight_gain_passed'] == bool(mean[0] >= .01)
            assert item['broad_retention_passed'] == bool(min(mean[1:]) >= -.01)
            passed = bool(mean[0] >= .01 and min(mean[1:]) >= -.01 and cohort_pass is True)
            assert passed == item['descriptive_gain_retention']; outcomes.append((mode, panel, control, passed))
        admitted = []
        for mode in ['capped', 'free']:
            target = [x for x in outcomes if x[0] == mode and x[2] in ['geometry', 'full_unit']]
            assert len(target) == 4
            if all(x[3] for x in target): admitted.append(mode)
        assert admitted == record['development_only_followup_modes']
        assert record == next(r for r in summary['regions'] if r['dimension'] == d)
        reports.append({'dimension': d, 'reassembled_maps': 3, 'descriptive_contrasts': 16, 'followup_modes': admitted})
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'), 'regions': reports,
          'all_six_map_assemblies_and96_core_budgets_checked': True, 'all_descriptive_gates_reproduced': True,
          'maximum_arithmetic_difference': audit.MAX_ERROR, 'confirmation_quality_opened': False, 'production_promotion': False,
          'scope': 'Independent six-map core assembly/similarity/context/200Nbudget/range-strength checks, free-to-capped geometry and all96 descriptive metric comparisons/cohorts. Bound exhaustive-distance witnesses from scorer; one parent per dimension, no regional confidence inference.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
