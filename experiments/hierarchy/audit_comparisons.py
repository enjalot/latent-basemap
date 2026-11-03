"""Independent artifact/statistical audit of completed campaign comparisons.

This does not import a production scoring or bootstrap routine. Numerical
distance/force witnesses are retained from those studies; this stage checks
their artifact bindings, roles, summaries, families and decision arithmetic.
"""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, guard

OUT = H/'comparison-audit-v1'
BINDINGS = {}
MAX_ERROR = 0.


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bind(path, expected=None):
    path = Path(path); check()
    if str(path) not in BINDINGS: BINDINGS[str(path)] = sha(path)
    if expected is not None: assert BINDINGS[str(path)] == expected, str(path)
    return BINDINGS[str(path)]


def close(a, b):
    global MAX_ERROR
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_allclose(a, b, atol=5e-14, rtol=0)
    MAX_ERROR = max(MAX_ERROR, float(np.max(np.abs(a-b))))


def receipt(folder):
    p = folder/'complete.json'; bind(p); record = read(p)
    assert record['status'] == 'complete'
    for name, digest in record.get('files', {}).items(): bind(folder/name, digest)
    return record


def terminal(folder):
    t = read(folder/'terminal.json'); bind(folder/'terminal.json')
    assert t['status'] == 'complete' and t['worker_exited'] and t['returncode'] == 0
    bind(folder/'summary.json', t['summary_sha256'])
    return read(folder/'summary.json')


def bootstrap_audit(delta, folder, prefix, seed, m):
    dp = folder/f'{prefix}differences.f64.npy'; bp = folder/f'{prefix}bootstrap.f64.npy'
    if prefix == 'regional-': bp = folder/'bootstrap-regional-differences.f64.npy'
    bind(dp); bind(bp); np.testing.assert_array_equal(np.load(dp), delta)
    boot = np.load(bp); assert boot.shape == (100000, m)
    rng = np.random.default_rng(seed)
    # Deliberately explicit sampled rows, separate from multinomial BLAS kernel.
    for draw in range(256):
        ids = rng.integers(0, len(delta), size=len(delta))
        close(np.mean(delta[ids], axis=0), boot[draw])
    return np.quantile(boot, [.025/m, 1-.025/m], axis=0).T


def controls(d):
    selected = C/('partial-dose-extension-v1' if d == 2 else 'affine-partial-tsne-v1')
    key = f'{d}d-i{100 if d == 2 else 10:05d}'
    return {'selected': (selected/f'maps/{key}/coordinates.f32.npy', selected/f'scores/{key}'),
            'affine4M': (C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy', C/f'support4m-refinement-v2/scores/{d}d/affine'),
            'native': (C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy', C/f'native-local-cap-v1/control-{d}d')}


def openalex_values(folder, coordinate, metadata, *, require_aggregate_receipt=True, truth_roots=None):
    values = []; macros = []
    for panel in ['original250k', 'density2m']:
        path = folder/panel; record = read(path/'score.json'); bind(path/'score.json')
        assert record['status'] == 'complete' and record['queries'] == 5000 and not record['final_test_queries_used']
        assert record['source_k'] == 15 and record['references'] == (250000 if panel == 'original250k' else 2000000)
        bind(coordinate, record['binding']['coordinate_sha256'])
        if 'map_receipt_sha256' in record['binding']:
            bind(coordinate.parent/'complete.json', record['binding']['map_receipt_sha256'])
        truth = ROOT/'validation/source-truth' if panel == 'original250k' else C/'density-2m-v1/source-truth'
        if truth_roots is not None: truth = truth_roots[panel]
        bind(truth/'complete.json', record['truth_sha256'])
        bind(path/'recall.f64.npy', record['recall_sha256']); bind(path/'continuity.f64.npy', record['continuity_sha256'])
        recall = np.load(path/'recall.f64.npy'); cont = np.load(path/'continuity.f64.npy')
        assert recall.shape == (5000, len(record['budgets'])) and cont.shape == (5000,)
        assert np.isfinite(recall).all() and np.isfinite(cont).all()
        close(recall.mean(0), record['recall']); close(cont.mean(), record['continuity'])
        for field in ['field', 'decade', 'type']:
            labels = np.array([r[field] or 'unknown' for r in metadata]); groups = []
            for label in sorted(set(labels)):
                selected = np.flatnonzero(labels == label)
                if len(selected) >= 20: groups.append(selected)
            macro = np.mean([recall[g].mean(0) for g in groups], axis=0)
            cmacro = np.mean([cont[g].mean() for g in groups])
            close(macro, record['cohort_macro'][field]); close(cmacro, record['continuity_cohort_macro'][field])
            macros.extend(macro.tolist()); macros.append(cmacro)
        assert record['exhaustive_witnesses']['status'] == record['continuity_witnesses']['status'] == 'passed'
        budgets = [15, 250, 2000] if panel == 'original250k' else [15, 250, 2000, 16000]
        values.extend([recall[:, record['budgets'].index(k)] for k in budgets]); values.append(cont)
    result = np.stack(values, axis=1)
    if (folder/'values.f64.npy').exists():
        if (folder/'complete.json').exists():
            rec = read(folder/'complete.json'); bind(folder/'values.f64.npy', rec['values_sha256'])
        else:
            assert not require_aggregate_receipt
            bind(folder/'values.f64.npy')
        np.testing.assert_array_equal(result, np.load(folder/'values.f64.npy'))
    return result, np.asarray(macros)


def audit_openalex(name, strong):
    folder = H/name; summary = terminal(folder); metadata = read(ROOT/'validation/query-metadata.json')
    bind(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    data = {}; macro = {}; masks = {}; dimensions = [2] if strong else [2, 3]
    cases = ['hard/affine', 'hard/conditional', 'taper/affine', 'taper/conditional'] if strong else ['translation', 'affine', 'conditional']
    for d in dimensions:
        data[d] = {}; macro[d] = {}
        pairs = controls(d)
        for case in cases:
            key = case if strong else f'{d}d/{case}'
            pairs[case] = (folder/f'maps/{key}/coordinates.f32.npy', folder/f'scores/{key}')
        for case, (coordinate, scores) in pairs.items():
            data[d][case], macro[d][case] = openalex_values(scores, coordinate, metadata)
            reported = summary['means'][case] if strong else summary['means'][str(d)][case]
            close(data[d][case].mean(0), reported)
        native = np.load(controls(d)['native'][0])[-5000:].astype(np.float64)
        centers = np.load(C/f'hierarchical-preflight-v1/centers-{d}d.f64.npy')
        distances = np.sort(np.linalg.norm(native[:, None]-centers, axis=2), axis=1)
        seam = distances[:, 0] > .8*distances[:, 1]
        masks[d] = {'seam': seam, 'interior': ~seam}
    checked_contrasts = 0
    for method in ['affine', 'conditional']:
        family = summary['families'][method]; differences = []; specs = []
        for item in family['comparisons']:
            d = 2 if strong else item['dimension']; case = f"{item['case']}/{method}" if strong else method
            differences.append(data[d][case]-data[d][item['control']]); specs.append((d, case, item))
        delta = np.concatenate(differences, axis=1); assert delta.shape[1] == family['family_size']
        intervals = bootstrap_audit(delta, folder, method+'-', family['seed'], family['family_size'])
        for i, (d, case, item) in enumerate(specs):
            change = differences[i]; mean = change.mean(0); ci = intervals[i*9:i*9+9]
            close(mean, item['difference']); close(ci, item['family95_intervals'])
            worst = float(np.min(macro[d][case]-macro[d][item['control']]))
            close(worst, item['minimum_cohort_macro_difference'])
            boundary = []
            for label, mask in masks[d].items():
                result = change[mask].mean(0); close(result, item['boundary_differences'][label]); boundary.extend(result)
            gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
            keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01
            assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
            assert bool(gain and keep) == item['screen_passed']; checked_contrasts += 1
    return {'study': name, 'status': 'passed', 'checked_comparisons': checked_contrasts,
            'summary_sha256': bind(folder/'summary.json')}


def audit_monet(name, zoom):
    folder = H/name; summary = terminal(folder)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    values = {}; labels = {}
    for d in [2, 3]:
        labels[d] = []; values[d] = {}
        for w in range(16):
            key = f'{d}d-w{w:02d}'; role = read(H/f'monet-regional-roles-v1/{key}/roles.json')
            for f, digest in role['files'].items(): bind(H/f'monet-regional-roles-v1/{key}'/f, digest)
            qids = np.load(H/f'monet-regional-roles-v1/{key}/development-fullpos.u32.npy')
            labels[d].append(source[qids]); values[d][w] = {}
            modes = ['standard', 'symmetric30'] if zoom else ['affine', 'conditional']
            for mode in modes:
                values[d][w][mode] = {}
                cases = list(summary['means'][str(d)][mode]) if zoom else list(summary['means'][str(d)])
                for case in cases:
                    root = folder/key/mode if zoom else folder/key/case
                    record = receipt(root)
                    path = root/f'{case}-recall.f64.npy' if zoom else root/f'{mode}-recall.f64.npy'
                    array = np.load(path); assert array.shape == (128, 3) and np.isfinite(array).all()
                    close(array.mean(0), record['means'][case] if zoom else record['recall_means'][mode])
                    values[d][w][mode][case] = array
        labels[d] = np.concatenate(labels[d])
        for mode in modes:
            for case in cases:
                mean = np.concatenate([values[d][w][mode][case] for w in range(16)]).mean(0)
                close(mean, summary['means'][str(d)][mode][case] if zoom else summary['means'][str(d)][case][mode])
    differences = []; querychanges = []
    for item in summary['comparisons']:
        d = item['dimension']; mode = item['mode'] if zoom else 'conditional'; case = item['candidate'] if zoom else 'hierarchy'
        arrays = [values[d][w][mode][case]-values[d][w][mode][item['control']] for w in range(16)]
        differences.append(np.stack([a.mean(0) for a in arrays])); querychanges.append(np.concatenate(arrays))
    delta = np.concatenate(differences, axis=1); m = summary['family_size'] if zoom else summary['primary_family_size']
    assert delta.shape == (16, m)
    ci = bootstrap_audit(delta, folder, 'regional-', summary['bootstrap_seed'], m)
    for i, item in enumerate(summary['comparisons']):
        mean = differences[i].mean(0); interval = ci[i*3:i*3+3]
        close(mean, item['difference']); close(interval, item['family95_intervals'])
        cohort = []
        for s in np.unique(labels[item['dimension']]):
            mask = labels[item['dimension']] == s
            if mask.sum() < 20: continue
            measured = querychanges[i][mask].mean(0); reported = item['source_cohorts'][names[int(s)]]
            assert int(mask.sum()) == reported['n' if zoom else 'queries']
            close(measured, reported['difference']); cohort.append(measured)
        macro = np.mean(cohort, axis=0)
        close(macro, item['source_macro_difference' if zoom else 'source_cohort_macro_difference'])
        positive = int((differences[i][:, 0] >= 0).sum()); assert positive == item['nonnegative_regions']
        gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and positive >= 12
        assert bool(gain) == item['tight_gain_passed']
        assert bool(keep) == item['retention_passed' if zoom else 'retention_and_region_consistency_passed']
        assert bool(gain and keep) == item['screen_passed']
    assert not summary['confirmation_quality_opened']
    return {'study': name, 'status': 'passed', 'checked_comparisons': len(summary['comparisons']),
            'summary_sha256': bind(folder/'summary.json')}


def run():
    start = time.monotonic(); plan = read(H/'comparison-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): bind(path, digest)
    records = []
    for name, func, arg in [('openalex-nsr60-placement-v1', audit_openalex, False),
                            ('openalex-strong-parent-scores-v1', audit_openalex, True),
                            ('monet-hierarchy-scores-v1', audit_monet, False),
                            ('monet-zoom-scores-v1', audit_monet, True)]:
        records.append(func(name, arg))
        write(OUT/'progress.json', {'status': 'auditing_saved_comparisons', 'utc': now(), 'completed': len(records), 'total': 4})
    write(OUT/'bindings.json', BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'studies': records, 'maximum_arithmetic_difference': MAX_ERROR, 'bound_artifacts': len(BINDINGS),
          'bindings_sha256': sha(OUT/'bindings.json'), 'no_new_quality_or_confirmation': True,
          'scope': 'Independent saved-array/hash/means/cohort/family-CI/decision audit.256explicitbootstrapdraws per family. Numerical force/distance witnesses retained; not rerunning every map score or full100K bootstrap.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
