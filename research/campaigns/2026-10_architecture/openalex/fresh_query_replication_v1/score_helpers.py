"""Qualified score and audit functions; only source-truth receipt locations change."""
import sys
from replication_common import C,S
for name in ['priority-code-v1','native-local-cap-code-v1','native-init-tsne-code-v2','native-init-tsne-audit-code-v1']:
    sys.path.insert(0,str(C/name))
from campaign_native_local_cap import *
from audit_native_init_result import verify_metrics as prior_verify_metrics, explicit_bootstrap, checked, read, exhaustive_witnesses, continuity_witnesses
from local_cap_geometry import paired_bootstrap

def score(points, folder, binding, metadata, truths, check):
    results, selected = {}, []
    for panel, budgets in BUDGETS.items():
        check()
        n = 250000 if panel == 'original250k' else 2000000
        reference, queries = points[:n], points[2000000:]
        recall, ties = map_recall(reference, queries, *truths[panel], 15, budgets)
        witness = exhaustive_witnesses(reference, queries, *truths[panel], recall, budgets)
        check()
        cvalues, cmeta = continuity(reference, queries, *truths[panel])
        cwitness = continuity_witnesses(reference, queries, *truths[panel], cvalues)
        destination = folder / panel
        destination.mkdir()
        np.save(destination / 'recall.f64.npy', recall)
        np.save(destination / 'continuity.f64.npy', cvalues)
        source = S / 'truth' / panel
        record = {'status': 'complete', 'binding': binding, 'panel': panel, 'references': n,
            'queries': 5000, 'source_k': 15, 'budgets': budgets, 'recall': recall.mean(axis=0).tolist(),
            'cohort_macro': macros(recall, metadata), 'boundary_ties': ties,
            'exhaustive_witnesses': witness, 'continuity': float(cvalues.mean()),
            'continuity_diagnostic': cmeta, 'continuity_witnesses': cwitness,
            'continuity_cohort_macro': macros(cvalues, metadata),
            'recall_sha256': sha256(destination / 'recall.f64.npy'),
            'continuity_sha256': sha256(destination / 'continuity.f64.npy'),
            'truth_sha256': sha256(source / 'complete.json'), 'final_test_queries_used': False}
        write_json(destination / 'score.json', record)
        chosen = [15, 250, 2000] if panel == 'original250k' else budgets
        selected.extend([recall[:, budgets.index(k)] for k in chosen]); selected.append(cvalues)
        results[panel] = record
    return np.stack(selected, axis=1), results

def verify_metrics(folder, points, metadata, truths, check):
    selected, records, witness_records = [], {}, {}
    for panel, budgets in BUDGETS.items():
        check()
        target = folder/panel
        record = read(target/'score.json')
        n = 250000 if panel == 'original250k' else 2000000
        if (record['status'] != 'complete' or record['final_test_queries_used'] or
            record['references'] != n or record['queries'] != 5000 or record['budgets'] != budgets):
            raise ValueError('Changed scoring scope')
        source = S/'truth'/panel
        checked(source/'complete.json', record['truth_sha256'])
        checked(target/'recall.f64.npy', record['recall_sha256'])
        checked(target/'continuity.f64.npy', record['continuity_sha256'])
        values, cont = np.load(target/'recall.f64.npy'), np.load(target/'continuity.f64.npy')
        assert values.shape == (5000, len(budgets)) and cont.shape == (5000,)
        assert np.isfinite(values).all() and np.isfinite(cont).all()
        np.testing.assert_allclose(values.mean(axis=0), record['recall'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(cont.mean(), record['continuity'], atol=1e-14, rtol=0)
        for field in ['field', 'decade', 'type']:
            labels = np.array([r[field] or 'unknown' for r in metadata])
            groups = [np.flatnonzero(labels == value) for value in sorted(set(labels))
                      if sum(labels == value) >= 20]
            np.testing.assert_allclose(np.mean([values[g].mean(axis=0) for g in groups], axis=0),
                                       record['cohort_macro'][field], atol=1e-14, rtol=0)
            np.testing.assert_allclose(np.mean([cont[g].mean() for g in groups]),
                                       record['continuity_cohort_macro'][field], atol=1e-14, rtol=0)
        witness_records[panel] = {
            'recall': exhaustive_witnesses(points[:n], points[2000000:], *truths[panel], values, budgets),
            'continuity': continuity_witnesses(points[:n], points[2000000:], *truths[panel], cont)}
        chosen = [15, 250, 2000] if panel == 'original250k' else budgets
        selected.extend(values[:, budgets.index(k)] for k in chosen)
        selected.append(cont)
        records[panel] = record
    return np.stack(selected, axis=1), records, witness_records
