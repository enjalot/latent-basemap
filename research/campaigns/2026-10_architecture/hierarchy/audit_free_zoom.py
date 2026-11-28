"""Independent routing, artifact and statistics audit of unrestricted zooms."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit

OUT = H/'monet-free-zoom-audit-v1'
ROOT = H/'monet-free-zoom-scores-v1'


def run():
    started = time.monotonic(); plan = read(H/'monet-free-zoom-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    summary = audit.terminal(ROOT); values = {}; labels = {}; glabels = {}; route_rows = 0
    metadata = H/'monet-identity-metadata-v1'; source = np.load(metadata/'source.u8.npy', mmap_mode='r')
    names = read(metadata/'summary.json')['source_names']
    global_root = H/'monet-global-coverage-v1'; specs = read(global_root/'query-roles.json'); audit.bind(global_root/'query-roles.json')
    global_queries = np.load(global_root/'query-fullpos.u32.npy'); audit.bind(global_root/'query-fullpos.u32.npy')
    for d in [2, 3]:
        values[d] = {}; labels[d] = []; glabels[d] = []
        for w in range(16):
            key = f'{d}d-w{w:02d}'; path = ROOT/key; record = audit.receipt(path)
            for name, digest in record['input_bindings'].items(): audit.bind(name, digest)
            roles = H/'monet-regional-roles-v1'/key; rr = read(roles/'roles.json')
            for name, digest in rr['files'].items(): audit.bind(roles/name, digest)
            ids = np.load(roles/'reference-fullpos.u32.npy'); qids = np.load(roles/'development-fullpos.u32.npy')
            selected = np.array([i for i, r in enumerate(specs) if r['dimension'] == d and r['window'] == w])
            local = np.array([specs[i]['development_local_row'] for i in selected])
            np.testing.assert_array_equal(local, np.load(path/'global-development-local.u32.npy'))
            np.testing.assert_array_equal(qids[local], global_queries[selected])
            labels[d].append(source[qids]); glabels[d].append(source[qids[local]])
            region_graph = H/'monet-local-graphs-v1'/key; audit.receipt(region_graph)
            nn = np.load(region_graph/'development-nearest.i32.npy'); cosine = np.load(region_graph/'development-cosine.f64.npy')
            oldroute = H/'monet-hierarchy-diagnostics-v1'/key; audit.receipt(oldroute)
            audit.bind(oldroute/'parent-query-routes.i8.npy', record['old_parent_route_sha256'])
            parent = np.load(oldroute/'parent-query-routes.i8.npy'); rank = np.argsort(parent, axis=1)
            members = []
            for j in range(4):
                graph = H/f'monet-child-graphs-v2/{key}/child{j}'; audit.receipt(graph)
                members.append(set(np.load(graph/'parent-indices.u32.npy').tolist()))
            weights = np.exp((cosine-cosine.max(1, keepdims=True))/.05); weights /= weights.sum(1, keepdims=True)
            votes = np.array([[sum(float(v) for index, v in zip(nn[q], weights[q]) if int(index) in members[j])
                               for j in range(4)] for q in range(128)])
            audit.close(votes, np.load(path/'source-query-votes.f64.npy'))
            routes = np.array([sorted(range(4), key=lambda j: (-votes[q, j], rank[q, j])) for q in range(128)])
            np.testing.assert_array_equal(routes, np.load(path/'source-query-routes.i8.npy'))
            audit.close((routes[:, 0] == parent[:, 0]).mean(), record['source_route_first_agreement']); route_rows += 128
            for case in ['flat200', 'whole100']:
                assert record['measurements'][case]['old_capped_query_replay_bitexact']
                assert record['measurements'][case]['fixed_reference_unchanged']
            values[d][w] = {}
            for panel, cases in record['means'].items():
                values[d][w][panel] = {}
                for case, mean in cases.items():
                    array = np.load(path/f'{case}-{panel}-recall.f64.npy')
                    assert array.shape == (128 if panel == 'regional' else 16, 3)
                    audit.close(array.mean(0), mean); values[d][w][panel][case] = array
                    if case in ['parent_zoom1', 'source_zoom1', 'source_zoom2']:
                        coverage = np.load(path/f'{case}-{panel}-source-coverage.f64.npy')
                        assert np.all(array <= coverage[:, None]+1e-14)
                        assert record['measurements'][case][panel]['independent_retrieval_witness_max_error'] <= 1e-14
        labels[d] = np.concatenate(labels[d]); glabels[d] = np.concatenate(glabels[d])
        for panel, cases in summary['means'][str(d)].items():
            for case, mean in cases.items(): audit.close(np.concatenate([values[d][w][panel][case] for w in range(16)]).mean(0), mean)
    changes = []
    for item in summary['comparisons']:
        d, panel, case, control = [item[k] for k in ['dimension', 'panel', 'candidate', 'control']]
        changes.append(np.stack([(values[d][w][panel][case]-values[d][w][panel][control]).mean(0) for w in range(16)]))
    delta = np.concatenate(changes, axis=1); assert delta.shape == (16, 72)
    ci = audit.bootstrap_audit(delta, ROOT, 'regional-', summary['bootstrap_seed'], 72)
    for i, item in enumerate(summary['comparisons']):
        d, panel, case, control = [item[k] for k in ['dimension', 'panel', 'candidate', 'control']]
        mean = changes[i].mean(0); interval = ci[i*3:i*3+3]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        rows = np.concatenate([values[d][w][panel][case]-values[d][w][panel][control] for w in range(16)])
        label = labels[d] if panel == 'regional' else glabels[d]; cohort = []
        for group in np.unique(label):
            mask = label == group
            if mask.sum() < item['cohort_minimum_rows']: continue
            actual = rows[mask].mean(0); saved = item['source_cohorts'][names[int(group)]]
            assert int(mask.sum()) == saved['n']; audit.close(actual, saved['difference']); cohort.append(actual)
        macro = np.mean(cohort, axis=0); audit.close(macro, item['source_macro_difference'])
        n = int((changes[i][:, 0] >= 0).sum()); assert n == item['nonnegative_regions']
        gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and n >= 12
        assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
        assert bool(gain and keep) == item['zoom_followup_admitted']
    assert not summary['confirmation_quality_opened'] and not summary['bounded_static_production_promotion']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'bound_artifacts': len(audit.BINDINGS), 'source_vote_routes_independently_replayed': route_rows,
          'family_size': 72, 'comparisons': 24, 'bootstrap_explicit_draws': 256,
          'all_gates_reproduced': True, 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'bindings_sha256': sha(OUT/'bindings.json'),
          'scope': 'Independent source-route/role/array/coverage-ceiling/cohort/CI/decision audit;no newqualityorconfirmation. Oldcapped-queryandmapdistancewitnessesretained.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
