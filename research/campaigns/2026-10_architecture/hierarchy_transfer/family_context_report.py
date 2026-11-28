"""All context contrasts, additive family contributions, and frozen-recipe costs."""
import os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, now, read, sha, write
from report_policy_comparisons import run as comparisons
from report_metric import export
from family_context_math import BUDGETS, MAPS, POPULATIONS, bound, bytes_guard


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('family_context', 'family-context-report-intent-v1.json')
    summary = read(out/'summary.json')
    contributions, strata, base, costs, shared = [], [], [], [], {}
    component_names = ['total', 'within_family', 'outside_family']
    for name in read(H/'family-context-intent-v1.json')['panels']:
        source = H/'family-context-source-v1'/name
        sr = read(source/'complete.json')
        shared[name] = {'source_stage_seconds': sr['seconds'], 'receipt': str(source/'complete.json'),
            'sha256': sha(source/'complete.json'), 'added_rows_each_population': sr['added_rows_each'],
            'scope': 'Shared source searches, two exact source truths, route inputs and qualification. Observed duration, not isolated or additive deployment preprocessing.'}
        summary['bindings'][str(source/'complete.json')] = sha(source/'complete.json')
        for d in [2, 3]:
            key = f'{name}-{d}d'
            root = H/'family-context-evaluation-v1'/key
            r = read(root/'complete.json')
            initial = H/'policy-costs-v1'/key
            cr = read(initial/'complete.json')
            summary['bindings'][str(initial/'complete.json')] = sha(initial/'complete.json')
            for p, digest in cr['input_receipts'].items():
                assert sha(p) == digest
                summary['bindings'][p] = digest
            for pop in POPULATIONS:
                for label in MAPS:
                    arrays = [bound(root, f'{pop}-{label}-{suffix}.f64.npy') for suffix in
                        ['recall', 'within-family-recall', 'outside-family-recall']]
                    np.testing.assert_allclose(arrays[0], arrays[1]+arrays[2], atol=1e-13, rtol=0)
                    means = np.column_stack([v.mean(0) for v in arrays])
                    np.testing.assert_allclose(means, r['component_means'][pop][label], atol=2e-13, rtol=0)
                    for j, b in enumerate(BUDGETS):
                        for k, component in enumerate(component_names):
                            contributions.append({'representation': name, 'dimension': d, 'population': pop,
                                'map': label, 'references': r['references'], 'budget': b, 'component': component,
                                'recall_percent_global_denominator15': 100*float(means[j, k])})
                for group, record in r['descriptive_strata'][pop].items():
                    for label in MAPS:
                        values = record['component_means'][label]
                        for j, b in enumerate(BUDGETS):
                            for k, component in enumerate(component_names):
                                strata.append({'representation': name, 'dimension': d, 'population': pop, 'stratum': group,
                                    'queries': record['queries'], 'eligible': record['eligible'], 'map': label,
                                    'budget': b, 'component': component,
                                    'descriptive_recall_percent': None if values is None else 100*values[j][k]})
            for label, original in zip(MAPS, ['whole250', 'flat263-long', 'fine15']):
                v = bound(root, 'base-'+label+'-recall.f64.npy')
                np.testing.assert_allclose(v.mean(0), r['base_means'][label], atol=2e-13, rtol=0)
                base.extend({'representation': name, 'dimension': d, 'map': label, 'references': 262144,
                    'budget': b, 'descriptive_original_recall_percent': 100*float(value)} for b, value in zip(BUDGETS, v.mean(0)))
                c = cr['policies'][original]
                placements = [label] if label != 'small_fine15_policy' else ['parent100', 'fine']
                newtime = sum(r['placements'][p]['incremental_projection_seconds'] for p in placements)
                costs.append({'representation': name, 'dimension': d, 'map': label,
                    'training_row_epochs': c['training_row_epochs'],
                    'sum_recorded_fit_call_seconds': c['sum_recorded_fit_call_seconds'],
                    'new_fits': 0, 'incremental_fit_seconds': 0.,
                    'reused_original_projection_seconds_264192_points': c['sum_observed_projection_seconds_264192_points'],
                    'incremental_projection_seconds_both_populations': newtime,
                    'incremental_placement_count_both_populations': 2*r['added_rows_each']*len(placements),
                    'original_query_and_reference_replacements': 0,
                    'coordinate_levels': len(placements), 'query_placements_to_materialize_recipe': len(placements),
                    'support_coordinate_bytes': c['training_coordinate_bytes_for_future_placement'],
                    'reference_coordinate_and_route_bytes_each_population': r['references']*(c['coordinate_bytes_per_corpus_point']+c['view_assignment_bytes_per_corpus_point']),
                    'isolated_preprocessing_seconds': None, 'shared_source_component': name,
                    'scope': 'Frozen fits and original coordinates reused. Fit-call sums are not walltime. Payload excludes embeddings, IDs, search indexes and metadata.'})
    assert len(costs) == 48 and len(contributions) == 1152
    for filename, rows in [('within-outside-family-contributions.csv', contributions), ('descriptive-context-strata.csv', strata),
                           ('original-population-means.csv', base), ('frozen-recipe-costs.csv', costs)]:
        export(out/filename, rows)
        summary['files'][filename] = sha(out/filename)
    write(out/'shared-source-components.json', {'utc': now(), 'components': shared})
    summary['files']['shared-source-components.json'] = sha(out/'shared-source-components.json')
    summary.update(cost_rows=len(costs), component_rows=len(contributions), descriptive_stratum_rows=len(strata), artifact_bytes=bytes_guard())
    assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < .25*2**30
    write(out/'summary.json', summary)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
