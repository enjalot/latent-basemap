"""Independent placement witnesses, source remapping and 204-metric arithmetic."""
import hashlib
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from monet_followup_common import data, WINDOWS, PANELS
from audit_monet_followups import direct_truth, distances
from umap_frozen_transform import wrapper_single, VENDOR

OUT = H/'monet-insertion-dose-audit-v1'
STUDY = H/'monet-insertion-dose-v1'
CASES = ['whole200k', 'full_unit', 'block_full_unit']
DOSES = [100, 400, 1600]


def wait(folder):
    while not (folder/'terminal.json').exists(): audit.check(); time.sleep(5)
    return audit.terminal(folder)


def run():
    queued = time.monotonic(); plan = read(H/'monet-insertion-dose-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    summary = wait(STUDY); active = time.monotonic(); intent = read(H/'monet-insertion-dose-intent-v1.json')
    audit.bind(H/'monet-insertion-dose-intent-v1.json')
    for path, digest in intent['input_sha256'].items(): audit.bind(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): audit.bind(VENDOR/name, digest)
    mechanism = audit.terminal(H/'monet-fit-insertion-diagnostic-v1')
    independent = audit.terminal(H/'monet-fit-insertion-audit-v1')
    assert independent['all108metrics_and256regional_draws_reproduced']
    lead = [r for r in mechanism['comparisons'] if r['effect'] == 'fitted_minus_reinserted'
            and r.get('case') == 'full_unit' and r['panel'] == 'inner_outer_core_training'
            and r['difference'][0] >= .02 and r['family95_intervals'][0][0] > 0]
    admission = read(STUDY/'admission.json'); audit.bind(STUDY/'admission.json', summary['admission_sha256'])
    assert admission['triggered'] == bool(lead) == summary['experiment_executed']
    assert admission['qualifying_leads'] == lead
    assert not summary['confirmation_opened'] and not summary['production_promotion']
    if not lead:
        write(OUT/'bindings.json', audit.BINDINGS)
        write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'experiment_executed': False,
              'conditional_skip_reproduced': True, 'bound_artifacts': len(audit.BINDINGS),
              'bindings_sha256': sha(OUT/'bindings.json'), 'confirmation_opened': False})
        return
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    audit.bind(H/'monet-identity-metadata-v1/source.u8.npy')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    values = {}; labels = {}; public_checks = distance_checks = coordinate_replays = 0
    for d in [2, 3]:
        values[d] = {}; labels[d] = {p: [] for p in PANELS}
        for w in WINDOWS:
            audit.check(); ctx = data(d, w); folder = STUDY/ctx['key']; record = audit.receipt(folder)
            audit.bind(ctx['old']/'complete.json', record['oldscore_receipt_sha256'])
            for p in [ctx['old'], ctx['fit'], ctx['graph']]: audit.receipt(p)
            values[d][w] = {p: {} for p in PANELS}
            for panel in PANELS:
                labels[d][panel].append(source[ctx['qids'] if panel == 'regional1m' else ctx['qids'][ctx['local']]])
            for case in CASES:
                population = '200k' if case == 'whole200k' else '1m'
                fit = H/'monet-scale-fits200k-v1'/ctx['key'] if case == 'whole200k' else ctx['fit']
                graph = H/'monet-scale-graphs200k-v1'/ctx['key'] if case == 'whole200k' else ctx['graph']
                fit_record = audit.receipt(fit); graph_record = audit.receipt(graph)
                assert graph_record['graph_gate_passed'] and graph_record['training_admitted']
                fitcase = 'whole100' if case == 'whole200k' else case
                raw = np.load(fit/f'{fitcase}-local.f32.npy'); a = fit_record['cases'][fitcase]['alignment']
                # Match the definition's FP64 operation order, independently of align().
                aligned = (float(a['scale'])*raw.astype(np.float64)) @ np.asarray(a['rotation'])+a['offset']
                np.testing.assert_array_equal(aligned, np.load(fit/f'{fitcase}-aligned.f64.npy'))
                reference = (aligned-ctx['center'])*ctx['scale']
                nn = np.load(graph/'development-nearest.i32.npy'); cos = np.load(graph/'development-cosine.f64.npy')
                np.testing.assert_array_equal(np.load(graph/'development-fullpos.u32.npy'), ctx['qids'])
                for dose in DOSES:
                    key = f'{case}_e{dose}'; rec = record['cases'][key]
                    assert rec['epochs'] == dose and rec['seed'] == 42 and rec['negative_sample_rate'] == 60
                    assert rec['fixed_reference_unchanged'] and rec['batch_partition_bitexact'] and rec['first_query_public_wrapper_bitexact']
                    assert rec['source_population'] == population and rec['source_rows'] == len(raw)
                    assert rec['fixed_reference_sha256'] == hashlib.sha256(memoryview(raw).cast('B')).hexdigest()
                    audit.bind(fit/'complete.json', rec['fit_receipt_sha256']); audit.bind(graph/'complete.json', rec['graph_receipt_sha256'])
                    qraw = np.load(folder/f'{key}-raw.f32.npy'); query = np.load(folder/f'{key}-query.f64.npy')
                    transformed = (((float(a['scale'])*qraw.astype(np.float64)) @ np.asarray(a['rotation'])+a['offset'])-ctx['center'])*ctx['scale']
                    np.testing.assert_array_equal(transformed, query); coordinate_replays += 1
                    for q in [13, 61, 119]:
                        audit.check(); actual = wrapper_single(raw, nn[q:q+1], cos[q:q+1], epochs=dose)
                        np.testing.assert_array_equal(actual, qraw[q:q+1]); public_checks += 1
                    if dose == 100:
                        assert rec['original100_coordinate_and_scores_bitexact']
                        np.testing.assert_array_equal(query, np.load(ctx['old']/f'{case}-free-queries.npy'))
                    for panel in PANELS:
                        array = np.load(folder/f'{panel}-{key}-recall.f64.npy'); n = 128 if panel == 'regional1m' else 16
                        assert array.shape == (n, 3) and np.isfinite(array).all(); values[d][w][panel][key] = array
                        if dose == 100: np.testing.assert_array_equal(array, np.load(ctx['old']/f'{case}-free-{panel}-recall.f64.npy'))
                        points = query if panel == 'regional1m' else query[ctx['local']]
                        for q in ([5, 17, 39, 57, 79, 93, 115, 123] if panel == 'regional1m' else [1, 3, 4, 6, 9, 11, 12, 14]):
                            ids, weights = direct_truth(ctx, panel, population, q)
                            audit.close(distances(reference, points[q], ids, weights), array[q]); distance_checks += 1
            write(OUT/'progress.json', {'status': 'independent_dose_insertion_and_distance_witnesses', 'utc': now(),
                  'region': ctx['key'], 'public_insertion_witnesses': public_checks, 'full_distance_witnesses': distance_checks})
        for p in PANELS: labels[d][p] = np.concatenate(labels[d][p])
    specs = intent['family']['specifications']; family = intent['family']['family_size']
    assert len(specs) == len(summary['comparisons'])
    assert len(specs)*3 == family == summary['family_size'] == 204
    differences = []; full = []
    for spec, reported in zip(specs, summary['comparisons']):
        for key, value in spec.items(): assert reported[key] == value
        parts = [sum(c*values[spec['dimension']][w][spec['panel']][case] for case, c in spec['coefficients'].items()) for w in WINDOWS]
        differences.append(np.stack([a.mean(0) for a in parts])); full.append(np.concatenate(parts))
    delta = np.concatenate(differences, axis=1); np.testing.assert_array_equal(delta, np.load(STUDY/'regional-differences.f64.npy'))
    draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T; np.testing.assert_array_equal(draws, np.load(STUDY/'bootstrap-draws.u8.npy'))
    boot = np.load(STUDY/'bootstrap-exact-regional.f64.npy'); assert boot.shape == (256, family)
    for i, rows in enumerate(draws): audit.close(sum(delta[j] for j in rows)/4, boot[i])
    intervals = np.quantile(boot, [.025/family, 1-.025/family], axis=0).T; passing = []
    for i, (spec, result) in enumerate(zip(specs, summary['comparisons'])):
        mean = differences[i].mean(0); ci = intervals[3*i:3*i+3]
        audit.close(mean, result['difference']); audit.close(ci, result['family95_intervals'])
        label = labels[spec['dimension']][spec['panel']]; minimum = 8 if spec['panel'] == 'global' else 20
        cohorts = []; keys = []
        for s in np.unique(label):
            take = label == s
            if take.sum() < minimum: continue
            name = names[int(s)]; keys.append(name); saved = result['source_cohorts'][name]
            assert saved['n'] == int(take.sum()); value = full[i][take].mean(0); audit.close(value, saved['difference']); cohorts.append(value)
        assert set(keys) == set(result['source_cohorts'])
        macro = sum(cohorts)/len(cohorts) if cohorts else None
        if macro is None: assert result['source_macro_difference'] is None
        else: audit.close(macro, result['source_macro_difference'])
        positive = int((differences[i][:, 0] >= 0).sum()); assert result['nonnegative_regions'] == positive
        gain = bool(mean[0] >= .01 and ci[0, 0] > 0)
        keep = bool(macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and positive >= 3)
        passed = gain and keep and spec['effect'] != 'dose_by_block_interaction'
        assert result['tight_gain_passed'] == gain and result['retention_passed'] == keep and result['followup_screen_passed'] == passed
        if passed: passing.append(spec)
    for d in [2, 3]:
        for p in PANELS:
            for case, expected in summary['means'][str(d)][p].items():
                audit.close(np.concatenate([values[d][w][p][case] for w in WINDOWS]).mean(0), expected)
    for path in STUDY.glob('*.npy'): audit.bind(path)
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'experiment_executed': True,
          'seconds_including_queue': time.monotonic()-queued, 'active_seconds': time.monotonic()-active,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'coordinate_reconstructions': coordinate_replays, 'new_public_insertion_witnesses': public_checks,
          'full_distance_independent_source_remapping_witnesses': distance_checks,
          'all204metrics_and256draws_and_gates_reproduced': True, 'passing_followup_contrasts': passing,
          'maximum_metric_arithmetic_difference': audit.MAX_ERROR,
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Independent fixed-geometry, public transform, exact100-update replay, source identity/ranking and204-family audit. Same exposed development; fixed regional views, not full-corpus validation or selection.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
