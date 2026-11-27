"""Describe accepted 2M public cohorts and source-distinct coordinate collapse."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from .bootstrap import ROOT, OLD, sha, write
from .compare_correction import old_arrays
from .compare_ranking import bound_array
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.metrics import _canonical_reference_panel


def bound_json(record):
    assert sha(record['path']) == record['sha256']
    return json.loads(Path(record['path']).read_text())


def run():
    started = time.monotonic()
    accepted_path = OLD/'reports/accepted-results/2m-2d-final-v1/accepted-reviews.json'
    inventory_path = OLD/'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    accepted = json.loads(accepted_path.read_text())
    inventory = json.loads(inventory_path.read_text())
    selected = [c for c in accepted['cells'] if c['size'] == 2000000
                and c['method'] in ('N2', 'U2-d', 'U2-n60')]
    assert len(selected) == 24
    datasets, diagnostics, cache = {}, [], {}
    for cell in selected:
        ds, method = cell['dataset'], cell['method']
        if ds not in datasets:
            review_path = Path(cell['development_report_review'])
            review = json.loads(review_path.read_text())
            assert review['status'] == 'passed' and not review.get('failures')
            report = bound_json(review['report'])
            bundle = bound_json(report['input_bundle'])
            cohort = next(c for c in bundle['cells'] if c['method'] == 'N2')
            ids = bound_array(cohort['query_roles']['dev_queries']['ids'])
            groups = bound_array(cohort['query_roles']['dev_queries']['groups'])
            labels = {axis: bound_array(info['labels']) for axis, info in cohort['cohorts'].items()}
            assert len(ids) == len(groups) == 4096 and all(len(x) == len(ids) for x in labels.values())
            for info in cohort['cohorts'].values():
                bound_json(info['receipt'])
            datasets[ds] = dict(development_review=dict(path=str(review_path), sha256=sha(review_path)),
                                input_bundle=report['input_bundle'], query_roles=cohort['query_roles'],
                                cohorts=cohort['cohorts'])
            cache[ds] = ids, groups, labels
        review_path = Path(cell['diagnostics_review'])
        review = json.loads(review_path.read_text())
        assert review['status'] == 'passed' and not review.get('failures')
        matches = [r for r in review['reviews'] if r['dataset_id'] == ds
                   and r['method'] == method and r['training_rows'] == 2000000]
        assert len(matches) == 1
        entry = matches[0]
        value = bound_json(entry['input'])
        assert value['test_role_accessed'] is False and value['query_role'] == 'dev_queries'
        diagnostics.append(dict(dataset=ds, method=method,
            historical_native_recipe=ds == 'openalex-denseon' and method == 'N2',
            accepted_review=dict(path=str(review_path), sha256=sha(review_path)),
            diagnostic=entry['input'], geometry=value['geometry']['metrics'],
            collapse=[dict(panel=c['panel'], **{k: v for k, v in c['result'].items()
                           if k not in ('groups', 'registration_binding')}) for c in value['collapse']]))
        del value
    panels = []
    for p in inventory['panels']:
        if (p['panel_kind'] != 'public' or p['training_rows'] != 2000000
                or p['method'] not in ('N2', 'U2-d', 'U2-n60')):
            continue
        summary = bound_json(p['summary'])
        ci = summary['comparison_identity']
        if ci['query_role'] != 'dev_queries':
            continue
        ids, groups, axes = cache[p['dataset']]
        assert array_sha256(np.asarray(ids, dtype=np.int64)) == ci['query_ids_sha256']
        arrays = old_arrays(p, Path(p['summary']['path']))
        labels, recall = arrays['budget_labels'].tolist(), arrays['recall']
        assert recall.shape[0] == len(ids)
        for j, budget in enumerate(labels):
            assert abs(float(recall[:, j].mean()) - summary['score']['budgets'][budget]['mean_recall']) < 1e-12
        cohorts = []
        for axis, values in axes.items():
            for value in np.unique(values):
                mask = values == value
                count = int(mask.sum())
                unknown = str(value).strip().lower() in ('', 'unknown', '__unknown__', 'none', 'null', 'n/a', 'na')
                item = dict(axis=axis, value=str(value), queries=count,
                            families=len(np.unique(groups[mask])),
                            status='unsupported' if unknown or count < 30 else 'descriptive')
                if item['status'] == 'descriptive':
                    item['budgets'] = {b: dict(mean=float(recall[mask, j].mean()),
                                              zero_fraction=float((recall[mask, j] == 0).mean()))
                                       for j, b in enumerate(labels)}
                cohorts.append(item)
        panels.append(dict(dataset=p['dataset'], method=p['method'], summary=p['summary'],
                           reference_panel=_canonical_reference_panel(ci['reference_panel']),
                           overall={b: float(recall[:, j].mean()) for j, b in enumerate(labels)}, cohorts=cohorts))
    assert len(panels) == 72
    output = ROOT/'reports/saved-population-diagnosis-v1.json'
    assert not output.exists()
    write(output, dict(schema='saved-public-population-diagnosis-v1', status='complete',
        accepted_reviews_sha256=sha(accepted_path), inventory_sha256=sha(inventory_path),
        datasets=datasets, panels=panels, diagnostics=diagnostics,
        interpretation='Descriptive development diagnosis with fixed accepted cohorts; no new hypothesis tests or sealed confirmation. Historical OpenAlex N2 is not a common-recipe baseline.',
        collapse_definition='Exactly equal map coordinates spanning at least two distinct source-vector digests; identical source-vector duplicates do not count.',
        sealed_test_opened=False, elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(status='complete', panels=len(panels), diagnostics=len(diagnostics), output=str(output))))


if __name__ == '__main__':
    run()
