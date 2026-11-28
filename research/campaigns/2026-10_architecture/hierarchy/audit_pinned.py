"""Independent statistical/artifact audit of the84-contrast pinning study."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit

OUT = H/'pinned-comparison-audit-v1'


def run():
    started = time.monotonic(); plan = read(H/'pinned-comparison-audit-intent-v1.json')
    write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    root = H/'monet-pinned-scores-v1'; summary = audit.terminal(root)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    values = {}; labels = {}; pinned_rows = 0
    for d in [2, 3]:
        values[d] = {}; labels[d] = []
        for w in range(16):
            audit.check(); key = f'{d}d-w{w:02d}'; folder = root/key; record = audit.receipt(folder)
            role_root = H/'monet-regional-roles-v1'/key
            audit.bind(role_root/'roles.json', record['roles_receipt_sha256'])
            roles = read(role_root/'roles.json')
            for name, digest in roles['files'].items(): audit.bind(role_root/name, digest)
            qids = np.load(role_root/'development-fullpos.u32.npy'); labels[d].append(source[qids])
            fit = H/'monet-pinned-fits-v1'/key; audit.bind(fit/'complete.json', record['fit_receipt_sha256'])
            fr = audit.receipt(fit)
            parent = H/'monet-parent-fits-v1'/key; audit.bind(parent/'complete.json', fr['parent_fit_receipt_sha256'])
            pr = audit.receipt(parent); raw = np.load(parent/'parent100-local.f32.npy')
            graph = H/'monet-child-graphs-v2'/key; audit.bind(graph/'complete.json', fr['child_graph_receipt_sha256'])
            audit.receipt(graph); owner = np.load(graph/'owner.i8.npy')
            for j in range(4):
                child = graph/f'child{j}'; audit.receipt(child); indices = np.load(child/'parent-indices.u32.npy')
                pinned = owner[indices] != j
                for mode in ['free', 'pinned']:
                    path = fit/mode/f'child{j}'; cr = audit.receipt(path)
                    points = np.load(path/'local.f32.npy'); a = pr['alignment']['parent100']
                    assert cr['alignment'] == a
                    aligned = a['scale']*points.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']
                    np.testing.assert_array_equal(aligned, np.load(path/'aligned.f64.npy'))
                    if mode == 'pinned':
                        np.testing.assert_array_equal(points[pinned], raw[indices[pinned]])
                        assert cr['pin_entry_checks'] == 71; pinned_rows += int(pinned.sum())
            values[d][w] = {}
            for case in summary['means'][str(d)]:
                array = np.load(folder/f'{case}-recall.f64.npy')
                assert array.shape == (128, 3) and np.isfinite(array).all()
                audit.close(array.mean(0), record['means'][case]); values[d][w][case] = array
                if case in ['flat200', 'restart100']:
                    old = H/f'monet-zoom-scores-v1/{key}/standard'; audit.receipt(old)
                    np.testing.assert_array_equal(array, np.load(old/f'{case}-recall.f64.npy'))
            route = H/f'monet-hierarchy-diagnostics-v1/{key}'; audit.bind(route/'complete.json', record['routing_receipt_sha256'])
            rr = audit.receipt(route); routes = np.load(route/'parent-query-routes.i8.npy')
            for mode in ['free', 'pinned']:
                children = np.stack([np.load(folder/f'{mode}-child{j}-queries.f32.npy') for j in range(4)])
                np.testing.assert_array_equal(children[routes[:, 0], np.arange(128)], np.load(folder/f'{mode}_static-queries.f32.npy'))
        labels[d] = np.concatenate(labels[d])
        for case, mean in summary['means'][str(d)].items():
            audit.close(np.concatenate([values[d][w][case] for w in range(16)]).mean(0), mean)
    changes = []; full = []
    for item in summary['comparisons']:
        d = item['dimension']; case = item['candidate']; control = item['control']
        rows = [values[d][w][case]-values[d][w][control] for w in range(16)]
        changes.append(np.stack([a.mean(0) for a in rows])); full.append(np.concatenate(rows))
    delta = np.concatenate(changes, axis=1); assert delta.shape == (16, 84)
    ci = audit.bootstrap_audit(delta, root, 'regional-', summary['bootstrap_seed'], 84)
    for i, item in enumerate(summary['comparisons']):
        mean = changes[i].mean(0); interval = ci[i*3:i*3+3]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        cohort = []
        for label in np.unique(labels[item['dimension']]):
            mask = labels[item['dimension']] == label
            if mask.sum() < 20: continue
            actual = full[i][mask].mean(0); saved = item['source_cohorts'][names[int(label)]]
            assert int(mask.sum()) == saved['n']; audit.close(actual, saved['difference']); cohort.append(actual)
        macro = np.mean(cohort, axis=0); audit.close(macro, item['source_macro_difference'])
        n = int((changes[i][:, 0] >= 0).sum()); assert n == item['nonnegative_regions']
        gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 12
        assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
        assert bool(gain and keep) == item['screen_passed']
    assert not summary['confirmation_quality_opened']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'checked_family_contrasts': 84, 'checked_comparisons': len(summary['comparisons']),
          'bound_artifacts': len(audit.BINDINGS), 'pinned_row_occurrences_rechecked': pinned_rows,
          'maximum_arithmetic_difference': audit.MAX_ERROR, 'bindings_sha256': sha(OUT/'bindings.json'),
          'score_summary_sha256': sha(root/'summary.json'), 'all_gates_reproduced': True,
          'scope': 'Independent array,ownership-route,pin,alignment,controlreplay,mean/cohort/CI/gate audit;256explicitbootstrapdraws. No newquality or confirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
