"""Development-only diagnosis from hash-bound accepted per-query arrays."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import spearmanr
from .bootstrap import ROOT, OLD, sha, write
from experiments.benchmark_20261019.metrics import _canonical_reference_panel


def main():
    started = time.monotonic()
    inventory_path = OLD / 'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    inventory = json.loads(inventory_path.read_text())
    rows, cache = [], {}
    for p in inventory['panels']:
        if (p['panel_kind'] != 'public' or p['training_rows'] not in (524288, 2000000)
                or p['method'] not in ('N2', 'U2-d', 'U2-n60')):
            continue
        sp = Path(p['summary']['path'])
        assert sha(sp) == p['summary']['sha256']
        summary = json.loads(sp.read_text())
        ci = summary['comparison_identity']
        role = ci['query_role']
        assert role in ('dev_queries', 'fitted_train_prefix4096')
        bindings = {x['kind'].removeprefix('score_array:'): x for x in
                    p['coordinate_arithmetic_and_array_bindings'] if x['kind'].startswith('score_array:')}
        if not bindings:
            # Some accepted exports omitted nested array digests even though
            # their bound arithmetic bundle retained those exact witnesses.
            def visit(value):
                if isinstance(value, dict):
                    files = value.get('score_array_files', {})
                    if files and Path(files['recall']['path']).parent == sp.parent:
                        bindings.update(files)
                    for child in value.values():
                        visit(child)
                elif isinstance(value, list):
                    for child in value:
                        visit(child)
            for record in p['coordinate_arithmetic_and_array_bindings']:
                if record['kind'] == 'arithmetic_review':
                    assert sha(record['path']) == record['sha256']
                    visit(json.loads(Path(record['path']).read_text()))
        assert bindings, f'no accepted array witnesses: {sp}'
        def array(name):
            record = bindings[name]
            assert sha(record['path']) == record['sha256']
            return np.load(record['path'], allow_pickle=False)
        labels, recall = array('budget_labels').tolist(), array('recall')
        ranks, ties, offsets, weights = (array(x) for x in
                ('rank_strictly_closer', 'rank_tie_count', 'truth_offsets', 'truth_weights'))
        assert recall.shape == (4096, len(labels))
        for i, label in enumerate(labels):
            assert abs(float(recall[:, i].mean()) - summary['score']['budgets'][label]['mean_recall']) < 1e-12
        truth = Path(summary['truth_dir'])
        cutoff_path = truth / 'source-cutoff.f32.npy'
        assert sha(cutoff_path) == summary['identity']['truth_artifact_sha256'][str(cutoff_path)]
        cutoff = np.load(cutoff_path, allow_pickle=False)
        assert cutoff.shape == (4096,) and np.isfinite(cutoff).all()
        # Equal-size source-radius quintiles; ties ordered by fixed query order.
        order = np.argsort(cutoff, kind='stable')
        density = np.empty(4096, dtype=np.int8)
        for i, ids in enumerate(np.array_split(order, 5)):
            density[ids] = i
        collision_mass = np.add.reduceat(weights * (ties > 1), offsets[:-1]) / 15.
        item = dict(dataset=p['dataset'], training_rows=p['training_rows'], method=p['method'],
                    query_role=role, reference_panel=_canonical_reference_panel(ci['reference_panel']),
                    reference_count=ci['reference_count'], query_ids_sha256=ci['query_ids_sha256'],
                    summary=p['summary'], legacy_openalex_native=p['dataset'] == 'openalex-denseon' and p['method'] == 'N2',
                    metrics={label: dict(mean=float(recall[:, i].mean()), median=float(np.median(recall[:, i])),
                                        p10=float(np.quantile(recall[:, i], .1)), zero_fraction=float((recall[:, i] == 0).mean()))
                             for i, label in enumerate(labels)},
                    geometry=summary['score']['rank_interval_summary'],
                    false_neighbor_distance_excess=summary['score'].get('distance_excess_top15'),
                    truth_mass_in_map_ties=float(collision_mass.mean()),
                    source_radius_quintiles=[dict(quintile=i, n=int((density == i).sum()),
                                                 radius_min=float(cutoff[density == i].min()),
                                                 radius_max=float(cutoff[density == i].max()),
                                                 means={label: float(recall[density == i, j].mean()) for j, label in enumerate(labels)})
                                             for i in range(5)],
                    source_radius_recall_spearman={label: float(spearmanr(cutoff, recall[:, j]).statistic)
                                                  for j, label in enumerate(labels)})
        rows.append(item)
        cache[(p['dataset'], p['training_rows'], p['method'], role, item['reference_panel'])] = (item, recall, cutoff)
    fitted_gaps, support_diagnosis = [], []
    for key, (item, recall, cutoff) in cache.items():
        dataset, size, method, role, panel = key
        if role != 'dev_queries':
            continue
        fitted = cache[(dataset, size, method, 'fitted_train_prefix4096', panel)][0]
        fitted_gaps.append(dict(dataset=dataset, training_rows=size, method=method, reference_panel=panel,
                               fitted_minus_unseen={b: fitted['metrics'][b]['mean']-item['metrics'][b]['mean']
                                                   for b in item['metrics']}, paired=False))
        if panel == 'ref_heldout_1000000':
            train_panel = 'ref_train_2m' if size == 2000000 else 'ref-train-512k'
            candidates = [v for k, v in cache.items() if k[:4] == key[:4] and 'train' in k[4] and 'union' not in k[4]]
            assert len(candidates) == 1
            train_radius = candidates[0][2]
            labels = list(item['metrics'])
            support_diagnosis.append(dict(dataset=dataset, training_rows=size, method=method,
                train_support_radius_vs_unseen_reference_recall_spearman={b: float(spearmanr(train_radius, recall[:, j]).statistic)
                                                                        for j, b in enumerate(labels)}))
    report = dict(schema='saved-public-diagnosis-v1', inventory_sha256=sha(inventory_path),
                  sealed_test_opened=False, panel_count=len(rows), panels=rows,
                  fitted_unseen_gaps=fitted_gaps, training_support_diagnosis=support_diagnosis,
                  density_note='Source k15 radius quintiles, increasing radius means sparser. Fitted and unseen queries are different populations.',
                  common_recipe_note='Historical OpenAlex N2 remains separately labeled until corrected fits pass and are scored.',
                  elapsed_seconds=time.monotonic()-started)
    write(ROOT / 'reports/saved-public-diagnosis-v1.json', report)
    print(json.dumps({'panels': len(rows), 'seconds': report['elapsed_seconds']}))


if __name__ == '__main__':
    main()
