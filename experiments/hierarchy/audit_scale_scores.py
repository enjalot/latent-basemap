"""Independent artifact, coverage and exact-bootstrap audit of the200K pilot."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit

OUT = H/'monet-scale-score-audit-v1'
ROOT = H/'monet-scale-scores200k-v2'
WINDOWS = [0, 4, 8, 12]


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-score-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    summary = audit.terminal(ROOT); values = {}; labels = {}; global_labels = {}; coverage_checks = 0
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    global_root = H/'monet-global-coverage-v1'; gs = audit.terminal(global_root)
    for name, digest in gs['files'].items(): audit.bind(global_root/name, digest)
    specs = read(global_root/'query-roles.json'); go = np.load(global_root/'truth-indptr.u32.npy')
    gi = np.load(global_root/'truth-indices.u32.npy'); gm = np.load(global_root/'truth-weights.f64.npy')
    for d in [2, 3]:
        values[d] = {}; labels[d] = []; global_labels[d] = []
        for w in WINDOWS:
            key = f'{d}d-w{w:02d}'; folder = ROOT/key; record = audit.receipt(folder)
            old = H/'monet-scale-scores200k-v1'/key
            audit.bind(old/'complete.json', record['reused_region_receipt_sha256']); oldr = audit.receipt(old)
            for name, digest in record['files'].items(): assert digest == oldr['files'][name]
            roles = H/'monet-regional-roles-v1'/key; rr = read(roles/'roles.json')
            for name, digest in rr['files'].items(): audit.bind(roles/name, digest)
            qids = np.load(roles/'development-fullpos.u32.npy'); oldids = np.load(roles/'reference-fullpos.u32.npy')
            graph = H/'monet-scale-graphs200k-v1'/key
            audit.bind(graph/'complete.json', record['graph_receipt_sha256']); audit.receipt(graph)
            ids = np.load(graph/'reference-fullpos.u32.npy'); assert np.isin(oldids, ids).all()
            np.testing.assert_array_equal(qids, np.load(graph/'development-fullpos.u32.npy'))
            selected = np.array([i for i, r in enumerate(specs) if r['dimension'] == d and r['window'] == w])
            local = np.array([specs[i]['development_local_row'] for i in selected])
            np.testing.assert_array_equal(local, np.load(folder/'global-development-local.u32.npy'))
            np.testing.assert_array_equal(qids[local], np.load(global_root/'query-fullpos.u32.npy')[selected])
            labels[d].append(source[qids]); global_labels[d].append(source[qids[local]])
            for size, reference in [('48k', oldids), ('200k', ids)]:
                population = set(reference.tolist()); coverage = []
                for index in selected:
                    begin, end = go[index:index+2]
                    coverage.append(sum(float(weight) for pos, weight in zip(gi[begin:end], gm[begin:end]) if int(pos) in population)/15)
                audit.close(coverage, np.load(folder/f'{size}-global-source-coverage.f64.npy'))
                audit.close(np.mean(coverage), record['global_source_coverage'][size]); coverage_checks += len(selected)
            values[d][w] = {}
            for panel, cases in record['means'].items():
                values[d][w][panel] = {}
                for case, mean in cases.items():
                    array = np.load(folder/f'{case}-{panel}-recall.f64.npy')
                    assert array.shape == (128 if panel == 'regional200k' else 16, 3)
                    assert record['measurements'][case]['witness_max_error'][panel] <= 1e-14
                    audit.close(array.mean(0), mean); values[d][w][panel][case] = array
            fit = H/'monet-scale-fits200k-v1'/key
            audit.bind(fit/'complete.json', record['fit_receipt_sha256']); fr = audit.receipt(fit)
            raw = np.load(fit/'block100-local.f32.npy'); owner = np.load(fit/'complete-owner.i8.npy'); rebuilt = np.empty_like(raw)
            for j in range(4): rebuilt[owner == j] = np.load(fit/f'block100-core{j}.f32.npy')
            np.testing.assert_array_equal(raw, rebuilt)
            for case in ['flat200', 'whole100', 'block100']: assert fr['cases'][case]['total_row_epochs'] == 200*len(ids)
        labels[d] = np.concatenate(labels[d]); global_labels[d] = np.concatenate(global_labels[d])
        for panel, cases in summary['means'][str(d)].items():
            for case, mean in cases.items(): audit.close(np.concatenate([values[d][w][panel][case] for w in WINDOWS]).mean(0), mean)
    differences = []
    for item in summary['comparisons']:
        d, panel, case, control = [item[k] for k in ['dimension', 'panel', 'candidate', 'control']]
        differences.append(np.stack([(values[d][w][panel][case]-values[d][w][panel][control]).mean(0) for w in WINDOWS]))
    delta = np.concatenate(differences, axis=1); assert delta.shape == (4, 48)
    np.testing.assert_array_equal(delta, np.load(ROOT/'regional-differences.f64.npy')); audit.bind(ROOT/'regional-differences.f64.npy')
    draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    np.testing.assert_array_equal(draws, np.load(ROOT/'bootstrap-draws.u8.npy'))
    boot = np.load(ROOT/'bootstrap-exact-regional.f64.npy'); audit.bind(ROOT/'bootstrap-exact-regional.f64.npy')
    for i, draw in enumerate(draws): audit.close(sum(delta[j] for j in draw)/4, boot[i])
    ci = np.quantile(boot, [.025/48, 1-.025/48], axis=0).T
    for i, item in enumerate(summary['comparisons']):
        d, panel, case, control = [item[k] for k in ['dimension', 'panel', 'candidate', 'control']]
        change = np.concatenate([values[d][w][panel][case]-values[d][w][panel][control] for w in WINDOWS])
        label = labels[d] if panel == 'regional200k' else global_labels[d]
        mean = differences[i].mean(0); interval = ci[i*3:i*3+3]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        cohort = []
        for group in np.unique(label):
            take = label == group
            if take.sum() < item['cohort_minimum_rows']: continue
            actual = change[take].mean(0); saved = item['source_cohorts'][names[int(group)]]
            assert int(take.sum()) == saved['n']; audit.close(actual, saved['difference']); cohort.append(actual)
        macro = np.mean(cohort, axis=0); audit.close(macro, item['source_macro_difference'])
        n = int((differences[i][:, 0] >= 0).sum()); assert n == item['nonnegative_regions']
        gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 3
        assert bool(gain) == item['pilot_tight_gain_passed'] and bool(keep) == item['pilot_retention_passed']
        assert bool(gain and keep) == item['pilot_followup_admitted']
    assert not summary['confirmation_quality_opened'] and not summary['production_promotion']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'bound_artifacts': len(audit.BINDINGS), 'independent_global_coverage_queries': coverage_checks,
          'exact_bootstrap_draws_checked': 256, 'family_contrasts': 48, 'comparisons': 16,
          'reassembled_block_layouts': 8, 'all_gates_reproduced': True,
          'maximum_arithmetic_difference': audit.MAX_ERROR, 'bindings_sha256': sha(OUT/'bindings.json'),
          'scope': 'Independent array/repair/control/role/coverage/assembly/statistics audit. No scoring routine or production bootstrap imported. No new confirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
