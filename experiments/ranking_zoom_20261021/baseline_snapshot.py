"""Freeze the complete public 2M baseline after OpenAlex's common-recipe repair."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np
from .bootstrap import ROOT, sha, write
from .compare_ranking import reviewed_panels, bound_array


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def corrected_rows(key, cohort):
    panels, review = reviewed_panels(key)
    labels = {axis: bound_array(info['labels']) for axis, info in cohort['cohorts'].items()}
    rows, populations = [], []
    for (role, panel), (summary, arrays, record) in panels.items():
        ci = summary['comparison_identity']
        budgets, recall = arrays['budget_labels'].tolist(), arrays['recall']
        assert recall.shape == (4096, len(budgets))
        metrics = {b: dict(mean=float(recall[:, j].mean()), median=float(np.median(recall[:, j])),
                           p10=float(np.quantile(recall[:, j], .1)),
                           zero_fraction=float((recall[:, j] == 0).mean())) for j, b in enumerate(budgets)}
        for b, v in metrics.items():
            assert abs(v['mean']-summary['score']['budgets'][b]['mean_recall']) < 1e-12
        ties = bound_array(record['score_array_files']['rank_tie_count'])
        weights = bound_array(record['score_array_files']['truth_weights'])
        rows.append(dict(dataset='openalex-denseon', method='N2', query_role=role,
            training_rows=ci['training_rows'], reference_panel=panel,
            reference_count=ci['reference_count'], query_ids_sha256=ci['query_ids_sha256'],
            summary=record['summary'], metrics=metrics,
            truth_mass_in_map_ties=float(weights[ties > 1].sum()/weights.sum())))
        if role != 'dev_queries':
            continue
        cohorts = []
        groups = bound_array(cohort['query_roles'][role]['groups'])
        for axis, values in labels.items():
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
                                       for j, b in enumerate(budgets)}
                cohorts.append(item)
        populations.append(dict(dataset='openalex-denseon', method='N2',
                                reference_panel=panel, summary=record['summary'],
                                overall={b: v['mean'] for b, v in metrics.items()}, cohorts=cohorts))
    return rows, populations, review


def run(key):
    fit_path = ROOT/'correction'/key/'fit_receipt.json'
    fit = json.loads(fit_path.read_text())
    assert fit['status'] == 'complete'
    assert fit['binding']['train_rows'] == 2000000 and fit['binding']['dimension'] == 2
    assert fit['binding']['recipe']['recipe_id'] == 'parametric-umap-image-map-champion-bs16k-v1'
    assert fit['binding']['recipe']['seed'] == 42
    paths = {name: ROOT/'reports'/filename for name, filename in (
        ('saved_public_diagnosis', 'saved-public-diagnosis-v1.json'),
        ('saved_population_diagnosis', 'saved-population-diagnosis-v1.json'),
        ('common_implementation_audit', 'common-implementation-audit-v1.json'))}
    old = json.loads(paths['saved_public_diagnosis'].read_text())
    population = json.loads(paths['saved_population_diagnosis'].read_text())
    assert population['status'] == 'complete'
    assert json.loads(paths['common_implementation_audit'].read_text())['status'] == 'passed'
    def old_oa(p):
        return p['dataset'] == 'openalex-denseon' and p['method'] == 'N2'
    fields = ('dataset', 'method', 'query_role', 'training_rows', 'reference_panel',
              'reference_count', 'query_ids_sha256', 'summary', 'metrics', 'truth_mass_in_map_ties')
    rows = [{k: p[k] for k in fields} for p in old['panels']
            if p['training_rows'] == 2000000 and not old_oa(p)]
    new_rows, new_populations, review = corrected_rows(key, population['datasets']['openalex-denseon'])
    rows += new_rows
    assert len(rows) == 144
    cells = {(p['dataset'], p['method']) for p in rows}
    assert len(cells) == 24 and len({p['dataset'] for p in rows}) == 8
    assert all(sum((p['dataset'], p['method']) == cell for p in rows) == 6 for cell in cells)
    for p in rows:
        assert sha(p['summary']['path']) == p['summary']['sha256']
    diagnostic_dir = ROOT/'diagnostics'/key
    closure = json.loads((diagnostic_dir/'complete.json').read_text())
    assert closure['status'] == 'complete'
    for name in ('diagnostics', 'independent_review', 'coordinate_review'):
        assert sha(closure[name]['path']) == closure[name]['sha256']
    assert json.loads(Path(closure['independent_review']['path']).read_text())['status'] == 'passed'
    diagnostic = json.loads(Path(closure['diagnostics']['path']).read_text())
    diagnostics = [p for p in population['diagnostics'] if not old_oa(p)]
    diagnostics.append(dict(dataset='openalex-denseon', method='N2', historical_native_recipe=False,
        accepted_review=closure['independent_review'], diagnostic=closure['diagnostics'],
        geometry=diagnostic['geometry']['metrics'],
        collapse=[dict(panel=c['panel'], **{k: v for k, v in c['result'].items()
                                           if k not in ('groups', 'registration_binding')}) for c in diagnostic['collapse']]))
    output = ROOT/'reports/common-2m-development-baseline-v1.json'
    assert not output.exists()
    write(output, dict(schema='common-recipe-2m-development-baseline-v1', status='passed',
        frozen_utc=datetime.now(timezone.utc).isoformat(), conditions=8, cells=24, public_panels=144,
        inputs={name: bind(path) for name, path in paths.items()},
        corrected_fit=bind(fit_path), corrected_scores=review, corrected_diagnostics=bind(diagnostic_dir/'complete.json'),
        panels=rows, diagnostics=diagnostics,
        population_panels=[p for p in population['panels'] if not old_oa(p)]+new_populations,
        interpretation='All eight 2M conditions; shared neural recipe plus unchanged UMAP controls. Historical native OpenAlex is excluded. Development evidence only.',
        sealed_test_opened=False))
    print(json.dumps(dict(status='passed', conditions=8, cells=24, panels=144, output=str(output))))


if __name__ == '__main__':
    run(sys.argv[1])
