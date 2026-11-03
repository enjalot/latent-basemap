"""Existing qualified map mathematics with the new frozen source-truth receipts."""
import numpy as np
from hierarchy_common import H, read, write, now, sha
from openalex_evaluation import BUDGETS
from campaign_native_local_cap import map_recall, continuity, macros, exhaustive_witnesses, continuity_witnesses

TRUTH = H/'openalex-confirmation3d-truth-v3'


def score(points, folder, binding, metadata, truths, check):
    results, selected = {}, []
    for panel, budgets in BUDGETS.items():
        check(); n = 250000 if panel == 'original250k' else 2000000
        reference, queries = points[:n], points[2000000:]
        recall, ties = map_recall(reference, queries, *truths[panel], 15, budgets)
        witness = exhaustive_witnesses(reference, queries, *truths[panel], recall, budgets)
        check(); cvalues, cmeta = continuity(reference, queries, *truths[panel])
        cwitness = continuity_witnesses(reference, queries, *truths[panel], cvalues)
        destination = folder/panel; destination.mkdir()
        np.save(destination/'recall.f64.npy', recall); np.save(destination/'continuity.f64.npy', cvalues)
        record = {'status': 'complete', 'binding': binding, 'panel': panel, 'references': n, 'queries': 5000,
                  'source_k': 15, 'budgets': budgets, 'recall': recall.mean(0).tolist(), 'cohort_macro': macros(recall, metadata),
                  'boundary_ties': ties, 'exhaustive_witnesses': witness, 'continuity': float(cvalues.mean()),
                  'continuity_diagnostic': cmeta, 'continuity_witnesses': cwitness,
                  'continuity_cohort_macro': macros(cvalues, metadata), 'recall_sha256': sha(destination/'recall.f64.npy'),
                  'continuity_sha256': sha(destination/'continuity.f64.npy'), 'truth_sha256': sha(TRUTH/panel/'complete.json'),
                  'final_test_queries_used': False}
        write(destination/'score.json', record)
        chosen = [15, 250, 2000] if panel == 'original250k' else budgets
        selected.extend([recall[:, budgets.index(k)] for k in chosen]); selected.append(cvalues); results[panel] = record
    return np.stack(selected, axis=1), results
