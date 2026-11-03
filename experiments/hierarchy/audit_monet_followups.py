"""Independent geometry, source-distance and arithmetic checks for both followups."""
import hashlib
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from monet_followup_common import data, case_reference, WINDOWS, PANELS

OUT = H/'monet-followup-audit-v3'
MAX_CAP_COORDINATE_ERROR = 0.
MAX_CAP_ROUNDING_BOUND_RATIO = 0.
CASES = ['native1m', 'parent100', 'full200', 'default200', 'full_unit', 'full_corrected', 'local_unit', 'local_corrected', 'block_full_unit', 'native200k', 'flat200k', 'whole200k', 'native48k', 'oldflat200', 'oldwhole100']
WITNESSES = {'regional1m': [3, 11, 29, 47, 71, 89, 107, 125], 'global': [0, 2, 5, 7, 8, 10, 13, 15]}


def wait(folder):
    while not (folder/'terminal.json').exists(): audit.check(); time.sleep(5)
    return audit.terminal(folder)


def reference_cap(reference, native):
    # Evaluate the geometric definition at extended precision. Coordinate error
    # must scale with coordinate magnitude, unlike dimensionless recall error.
    difference = reference.astype(np.longdouble)-native.astype(np.longdouble)
    length = np.sqrt(np.einsum('ij,ij->i', difference, difference))
    selected = length > 5
    result = reference.astype(np.longdouble)
    # Independent coordinate-wise construction, preserving unclipped entries.
    for axis in range(reference.shape[1]):
        result[selected, axis] = native[selected, axis].astype(np.longdouble)+difference[selected, axis]*(np.longdouble(np.nextafter(5., 0.))/length[selected])
    result = result.astype(np.float64)
    np.testing.assert_array_equal(result[~selected], reference[~selected])
    assert np.linalg.norm(result-native, axis=1).max() <= 5+1e-12
    return result, selected


def direct_truth(ctx, panel, population, row):
    g = H/'monet-global-coverage-v1' if panel == 'global' else ctx['graph']
    offset = np.load(g/'truth-indptr.u32.npy'); allids = np.load(g/'truth-indices.u32.npy'); weights = np.load(g/'truth-weights.f64.npy')
    if panel == 'global':
        d = int(ctx['key'][0]); w = int(ctx['key'].split('w')[1]); roles = read(g/'query-roles.json')
        chosen = [i for i, r in enumerate(roles) if r['dimension'] == d and r['window'] == w]
        q = chosen[row]
    else: q = row
    lo, hi = offset[q:q+2]; fullids = allids[lo:hi]
    if panel == 'regional1m': fullids = ctx['ids']['1m'][fullids]
    cached = ctx.setdefault('_independent_source_order', {})
    if population not in cached:
        ordered = np.argsort(ctx['ids'][population]); cached[population] = (ordered, ctx['ids'][population][ordered])
    ordered, sortedids = cached[population]
    index = np.searchsorted(sortedids, fullids); safe = np.minimum(index, len(sortedids)-1)
    take = (index < len(sortedids)) & (sortedids[safe] == fullids)
    return ordered[safe[take]], weights[lo:hi][take]


def distances(reference, query, ids, weights):
    delta = reference-query.astype(np.float64)
    distance = np.sqrt(np.sum(delta*delta, axis=1)); ordered = np.sort(distance); result = []
    for budget in [15, 250, 2000]:
        threshold = ordered[budget-1]; tolerance = 8*np.finfo(np.float64).eps*max(1., threshold)
        low = int(np.searchsorted(ordered, threshold-tolerance, side='right')) if threshold-tolerance >= 0 else 0
        high = int(np.searchsorted(ordered, threshold+tolerance, side='right'))
        credits = [1. if distance[i] <= threshold-tolerance else (budget-low)/(high-low) if distance[i] <= threshold+tolerance else 0. for i in ids]
        result.append(sum(float(weight)*float(credit) for weight, credit in zip(weights, credits))/15)
    return result


def arithmetic(study, intent, summary, values, labels, names, isseed):
    design = intent['family']['specifications']; family = intent['family']['family_size']
    assert len(design)*3 == family == summary['family_size'] and len(summary['comparisons']) == len(design)
    differences = []; full = []
    for expected, actual in zip(design, summary['comparisons']):
        for k, value in expected.items(): assert actual[k] == value
        d = expected.get('dimension', 2); panel = expected['panel']
        chunks = [sum(c*values[d][w][panel][case] for case, c in expected['coefficients'].items()) for w in WINDOWS]
        differences.append(np.stack([a.mean(0) for a in chunks])); full.append(np.concatenate(chunks))
    delta = np.concatenate(differences, axis=1); np.testing.assert_array_equal(delta, np.load(study/'regional-differences.f64.npy'))
    draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T; np.testing.assert_array_equal(draws, np.load(study/'bootstrap-draws.u8.npy'))
    boot = np.load(study/'bootstrap-exact-regional.f64.npy'); assert boot.shape == (256, family)
    for i, rows in enumerate(draws): audit.close(sum(delta[j] for j in rows)/4, boot[i])
    interval = np.quantile(boot, [.025/family, 1-.025/family], axis=0).T; passed = []
    for i, actual in enumerate(summary['comparisons']):
        d = actual.get('dimension', 2); panel = actual['panel']; mean = differences[i].mean(0); ci = interval[3*i:3*i+3]
        audit.close(mean, actual['difference']); audit.close(ci, actual['family95_intervals'])
        lab = labels[d][panel]; minimum = 8 if panel == 'global' else 20; cohort = []; keys = []
        for s in np.unique(lab):
            take = lab == s
            if take.sum() < minimum: continue
            key = names[int(s)]; keys.append(key); saved = actual['source_cohorts'][key]
            assert saved['n'] == int(take.sum()); value = full[i][take].mean(0); audit.close(value, saved['difference']); cohort.append(value)
        assert set(keys) == set(actual['source_cohorts']) and cohort
        macro = sum(cohort)/len(cohort); audit.close(macro, actual['source_macro_difference'])
        count = int((differences[i][:, 0] >= 0).sum()); assert count == actual['nonnegative_regions']
        field = 'replication_screen_passed' if isseed else 'diagnostic_screen_passed'
        if field in actual:
            gain = mean[0] >= .01 and ci[0, 0] > 0; keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3
            assert actual['tight_gain_passed'] == bool(gain) and actual['retention_passed'] == bool(keep) and actual[field] == bool(gain and keep)
            if gain and keep: passed.append(design[i])
    for d in values:
        means = summary['means'] if isseed else summary['means'][str(d)]
        for panel in PANELS:
            for case, expected in means[panel].items(): audit.close(np.concatenate([values[d][w][panel][case] for w in WINDOWS]).mean(0), expected)
    for p in study.glob('*.npy'): audit.bind(p)
    return passed


def inspect(study, intent_name, isseed):
    global MAX_CAP_COORDINATE_ERROR, MAX_CAP_ROUNDING_BOUND_RATIO
    summary = wait(study); intent = read(H/intent_name); audit.bind(H/intent_name)
    for p, digest in intent['input_sha256'].items(): audit.bind(p, digest)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); audit.bind(H/'monet-identity-metadata-v1/source.u8.npy')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    values = {}; labels = {}; witness_count = 0; cases = ['full_unit', 'block_full_unit'] if isseed else CASES
    for d in ([2] if isseed else [2, 3]):
        values[d] = {}; labels[d] = {panel: [] for panel in PANELS}
        for w in WINDOWS:
            audit.check(); ctx = data(d, w); folder = study/ctx['key']; record = audit.receipt(folder)
            for root in [ctx['fit'], ctx['graph'], ctx['old']]: audit.receipt(root)
            for panel in PANELS: labels[d][panel].append(source[ctx['qids'] if panel == 'regional1m' else ctx['qids'][ctx['local']]])
            values[d][w] = {panel: {} for panel in PANELS}
            if isseed:
                if w == 0:
                    prior = H/'monet-continuation-seed-v1'/ctx['key']
                    assert len(record['failed_first_region_arrays_reproduced_exactly']) == 16
                    for name, digest in record['failed_first_region_arrays_reproduced_exactly'].items():
                        audit.bind(prior/name, digest); audit.bind(folder/name, digest)
                parent = np.load(folder/'parent100-local.f32.npy'); owner = np.load(folder/'complete-owner.i8.npy'); n = len(parent)
                np.testing.assert_array_equal(parent, np.load(ctx['fit']/'parent100-local.f32.npy')); np.testing.assert_array_equal(owner, np.load(ctx['fit']/'complete-owner.i8.npy'))
                assert record['alignment'] == ctx['fr']['cases']['parent100']['alignment']
                rec = record['cases']['full_unit']; assert rec['seed'] == 2026101980+1000*w and rec['total_row_epochs'] == 200*n
                c = rec['continuation']; assert c['epochs'] == 100 and c['rows'] == n and c['negative_selection_range'] == n and c['negative_sample_scale'] == 1 and c['negative_sample_scale_adaptation_samples'] == 0 and c['kernel_restored']
                rebuilt = np.empty_like(parent); cores = record['cases']['block_full_unit']['cores']; assert len(cores) == 4
                assert record['cases']['block_full_unit']['total_row_epochs'] == 200*n
                for j, c in enumerate(cores):
                    selected = owner == j; rebuilt[selected] = np.load(folder/f'block_full_unit-core{j}.f32.npy')
                    assert c['seed'] == 2026101980+1000*w+10000*j and c['core_rows'] == selected.sum() and c['core_row_epochs'] == selected.sum()*100
                    assert c['epochs'] == 100 and c['negative_selection_range'] == n and c['negative_sample_scale'] == 1 and c['negative_sample_scale_adaptation_samples'] == 0
                    assert c['context_outside_core_fixed_exactly'] and c['kernel_restored']
                np.testing.assert_array_equal(rebuilt, np.load(folder/'block_full_unit-local.f32.npy'))
                assert sum(c['directed_core_edges'] for c in cores) == cores[0]['parent_directed_edges']
            for case in cases:
                if isseed:
                    raw = np.load(folder/f'{case}-local.f32.npy'); a = record['alignment']
                    aligned = (a['scale']*raw.astype(np.float64)) @ np.array(a['rotation'])+np.array(a['offset'])
                    np.testing.assert_array_equal(aligned, np.load(folder/f'{case}-aligned.f64.npy'))
                    reference = (aligned-ctx['center'])*ctx['scale']; pop = '1m'; query = np.load(folder/f'{case}-free-queries.f64.npy')
                    assert record['cases'][case]['insertion']['fixed_reference_unchanged']
                else:
                    original, native, pop = case_reference(ctx, case); reference, selected = reference_cap(original, native)
                    measured = record['measurements'][case]; assert measured['clipped_reference_rows'] == selected.sum()
                    exact = original.copy(); delta = original-native; length = np.linalg.norm(delta, axis=1); clipped = length > 5
                    exact[clipped] = native[clipped]+delta[clipped]*(np.nextafter(5., 0.)/length[clipped])[:, None]
                    assert hashlib.sha256(memoryview(exact).cast('B')).hexdigest() == measured['capped_reference_array_sha256']
                    error = abs(reference-exact)
                    rounding_bound = 16*np.finfo(np.float64).eps*(abs(native)+abs(delta)+1)
                    assert np.all(error <= rounding_bound), 'Extended-precision cap oracle exceeds forward-rounding bound'
                    MAX_CAP_COORDINATE_ERROR = max(MAX_CAP_COORDINATE_ERROR, float(error.max()))
                    MAX_CAP_ROUNDING_BOUND_RATIO = max(MAX_CAP_ROUNDING_BOUND_RATIO, float((error/rounding_bound).max()))
                    # Distance witnesses must evaluate the actual byte-replayed
                    # map, not a nearby higher-precision alternative geometry.
                    reference = exact; del delta, error, rounding_bound
                    audit.close(measured['fraction_references_clipped'], selected.mean()); audit.close(measured['maximum_reference_movement'], np.linalg.norm(reference-native, axis=1).max())
                    # Cross-platform summation can differ in the last bit; scalar witnesses and scores are the independent geometry checks.
                    witnesses = np.load(folder/f'{case}-reference-witness-rows.u32.npy'); audit.close(reference[witnesses], np.load(folder/f'{case}-reference-witness.f64.npy'))
                    query = np.load(ctx['old']/f'{case}-capped-queries.npy'); assert sha(ctx['old']/f'{case}-capped-queries.npy') == measured['existing_capped_query_sha256']
                for panel in PANELS:
                    path = folder/(f'{case}-free-{panel}-recall.f64.npy' if isseed else f'{case}-{panel}-recall.f64.npy')
                    scores = np.load(path); assert scores.shape == (128 if panel == 'regional1m' else 16, 3)
                    oldmode = 'free' if isseed else 'capped'; values[d][w][panel]['new_'+case] = scores
                    values[d][w][panel]['old_'+case] = np.load(ctx['old']/f'{case}-{oldmode}-{panel}-recall.f64.npy')
                    q = query if panel == 'regional1m' else query[ctx['local']]
                    if panel == 'global': assert np.all(scores <= ctx['coverage'][pop][:, None]+1e-14)
                    for row in WITNESSES[panel]:
                        ids, weights = direct_truth(ctx, panel, pop, row)
                        audit.close(distances(reference, q[row], ids, weights), scores[row]); witness_count += 1
            write(OUT/'progress.json', {'status': 'independent_followup_geometry_and_distance', 'utc': now(), 'study': study.name, 'region': ctx['key'], 'distance_witnesses': witness_count})
        for panel in PANELS: labels[d][panel] = np.concatenate(labels[d][panel])
    passed = arithmetic(study, intent, summary, values, labels, names, isseed)
    assert not summary['confirmation_opened'] and not summary['production_promotion']
    return {'study': study.name, 'summary_sha256': sha(study/'summary.json'), 'family_size': summary['family_size'], 'all256draws_and_all_gates_reproduced': True,
            'full_distance_witnesses': witness_count, 'passed_diagnostic_screens': passed, 'scope': summary['scope']}


def run():
    start = time.monotonic(); plan = read(H/'monet-followup-audit-intent-v3.json'); write(OUT/'contract.json', plan)
    # Reuse the released two-CPU cap slot while the four-CPU continuation runs.
    while not (H/'monet-followup-audit-v2/terminal.json').exists(): audit.check(); time.sleep(5)
    wait(H/'monet-reference-cap-v1')
    for p, digest in plan['input_sha256'].items(): audit.bind(p, digest)
    from monet_fit_canary import VENDOR
    for name, digest in read(VENDOR/'manifest.json').items(): audit.bind(VENDOR/name, digest)
    for version in [95, 96, 99, 100]:
        release = H/f'code-v{version}'; audit.bind(release/'manifest.json')
        for name, digest in read(release/'manifest.json').items(): audit.bind(release/name, digest)
    cap_record = inspect(H/'monet-reference-cap-v1', 'monet-reference-cap-intent-v1.json', False)
    write(OUT/'cap-bindings.json', audit.BINDINGS)
    write(OUT/'cap-audit.json', {'status': 'passed', 'utc': now(), **cap_record, 'bindings_sha256': sha(OUT/'cap-bindings.json'),
          'maximum_extended_precision_cap_coordinate_error': MAX_CAP_COORDINATE_ERROR,
          'maximum_fraction_of_forward_rounding_bound': MAX_CAP_ROUNDING_BOUND_RATIO,
          'geometry_oracle': 'longdouble cap; error<=16*FP64eps*(abs(native)+abs(reference-native)+1). ActualreferencearraySHAexact; metric tolerances unchanged.'})
    seed_record = inspect(H/'monet-continuation-seed-v2', 'monet-continuation-seed-intent-v2.json', True)
    records = [seed_record, cap_record]
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-start,
          'studies': records, 'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'all_gates_reproduced': True, 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'maximum_extended_precision_cap_coordinate_error': MAX_CAP_COORDINATE_ERROR,
          'maximum_fraction_of_forward_rounding_bound': MAX_CAP_ROUNDING_BOUND_RATIO,
          'confirmation_opened': False, 'production_promotion': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
