"""Independent audit of coherent4M OpenAlex and complete-context MONET results."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit

OUT = H/'context-comparison-audit-v1'


def openalex():
    root = H/'openalex-4m-full-scores-v1'; summary = audit.terminal(root)
    metadata = read(ROOT/'validation/query-metadata.json'); audit.bind(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    pairs = audit.controls(2)
    for case in ['affine', 'conditional']:
        pairs[case] = (root/f'maps/hard/{case}/coordinates.f32.npy', root/f'scores/{case}')
    values = {}; macros = {}
    for case, (coords, folder) in pairs.items():
        values[case], macros[case] = audit.openalex_values(folder, coords, metadata)
        audit.close(values[case].mean(0), summary['means'][case])
    native = np.load(audit.controls(2)['native'][0])[-5000:].astype(np.float64)
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    distance = np.sort(np.linalg.norm(native[:, None]-centers, axis=2), axis=1)
    seam = distance[:, 0] > .8*distance[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    for method, family in summary['families'].items():
        delta = np.concatenate([values[method]-values[item['control']] for item in family['comparisons']], axis=1)
        assert delta.shape == (5000, 27)
        intervals = audit.bootstrap_audit(delta, root, method+'-', family['seed'], 27)
        for i, item in enumerate(family['comparisons']):
            change = delta[:, i*9:i*9+9]; mean = change.mean(0); ci = intervals[i*9:i*9+9]
            audit.close(mean, item['difference']); audit.close(ci, item['family95_intervals'])
            worst = float(np.min(macros[method]-macros[item['control']]))
            audit.close(worst, item['minimum_cohort_macro_difference'])
            boundary = []
            for name, mask in masks.items():
                result = change[mask].mean(0); audit.close(result, item['boundary_differences'][name]); boundary.extend(result)
            gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
            keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01
            assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
            assert bool(gain and keep) == item['screen_passed']
    audit.bind(root/'geometry-audit.json'); assert read(root/'geometry-audit.json')['status'] == 'passed'
    assert not summary['final_test_queries_used'] and not summary['new_confirmation_used']
    return {'study': root.name, 'families': [27, 27], 'comparisons': 6, 'summary_sha256': audit.bind(root/'summary.json')}


def monet():
    root = H/'monet-full-context-scores-v1'; summary = audit.terminal(root)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    values = {}; labels = {}; assembled = 0
    for d in [2, 3]:
        values[d] = {}; labels[d] = []
        for w in range(16):
            key = f'{d}d-w{w:02d}'; folder = root/key; record = audit.receipt(folder)
            roles = H/'monet-regional-roles-v1'/key
            audit.bind(roles/'roles.json', record['roles_receipt_sha256'])
            for name, digest in read(roles/'roles.json')['files'].items(): audit.bind(roles/name, digest)
            qids = np.load(roles/'development-fullpos.u32.npy'); ids = np.load(roles/'reference-fullpos.u32.npy')
            labels[d].append(source[qids]); values[d][w] = {}
            fit = H/'monet-full-context-fits-v1'/key
            audit.bind(fit/'complete.json', record['fit_receipt_sha256']); fr = audit.receipt(fit)
            parent = H/'monet-parent-fits-v1'/key
            audit.bind(parent/'complete.json', fr['parent_receipt_sha256']); pr = audit.receipt(parent)
            graph = H/'monet-local-graphs-v1'/key
            audit.bind(graph/'complete.json', record['source_graph_receipt_sha256']); audit.receipt(graph)
            owner = np.load(fit/'complete-owner.i8.npy'); assert len(owner) == len(ids)
            assert np.all((owner >= 0) & (owner < 4))
            for case in summary['means'][str(d)]:
                array = np.load(folder/f'{case}-recall.f64.npy'); assert array.shape == (128, 3)
                audit.close(array.mean(0), record['means'][case]); values[d][w][case] = array
                if case == 'flat200':
                    old = H/f'monet-zoom-scores-v1/{key}/standard'; audit.receipt(old)
                    np.testing.assert_array_equal(array, np.load(old/'flat200-recall.f64.npy')); continue
                path = fit/case; cr = audit.receipt(path); raw = np.load(path/'local.f32.npy')
                transform = pr['alignment']['parent100']; assert cr['alignment'] == transform
                aligned = transform['scale']*raw.astype(np.float64) @ np.asarray(transform['rotation'])+transform['offset']
                np.testing.assert_array_equal(aligned, np.load(path/'aligned.f64.npy'))
                assert cr['total_row_epochs_with_parent'] == 200*len(ids)
                if cr['blocked']:
                    for stage in range(len(cr['schedule'])):
                        rebuilt = np.empty_like(raw)
                        for j in range(4): rebuilt[owner == j] = np.load(path/f'stage{stage}-core{j}.f32.npy')
                        np.testing.assert_array_equal(rebuilt, np.load(path/f'stage{stage}-local.f32.npy')); assembled += 1
                    np.testing.assert_array_equal(rebuilt, raw)
                assert record['measurements'][case]['fixed_reference_unchanged']
                assert record['measurements'][case]['all128_exhaustive_map_witness_max_error'] <= 1e-14
        labels[d] = np.concatenate(labels[d])
        for case, mean in summary['means'][str(d)].items():
            audit.close(np.concatenate([values[d][w][case] for w in range(16)]).mean(0), mean)
    changes = []; full = []
    for item in summary['comparisons']:
        d = item['dimension']; rows = [values[d][w][item['candidate']]-values[d][w][item['control']] for w in range(16)]
        changes.append(np.stack([a.mean(0) for a in rows])); full.append(np.concatenate(rows))
    delta = np.concatenate(changes, axis=1); assert delta.shape == (16, 36)
    ci = audit.bootstrap_audit(delta, root, 'regional-', summary['bootstrap_seed'], 36)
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
    return {'study': root.name, 'family': 36, 'comparisons': 12, 'reassembled_block_stages': assembled,
            'summary_sha256': audit.bind(root/'summary.json')}


def run():
    started = time.monotonic(); plan = read(H/'context-comparison-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    studies = [openalex(), monet()]
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'studies': studies, 'bound_artifacts': len(audit.BINDINGS), 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'bindings_sha256': sha(OUT/'bindings.json'), 'all_gates_reproduced': True,
          'scope': 'Independent savedarray,cohort,boundary,control,alignment,assembly,bootstrapCIanddecision audit;256explicitdraws per family. No new quality or confirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
