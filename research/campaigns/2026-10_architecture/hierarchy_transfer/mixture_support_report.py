"""Every fixed contrast, cohort, coverage diagnostic and complete recipe cost."""
import csv
import os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from report_policy_comparisons import run as comparisons
from report_metric import export
from mixture_support_math import bytes_guard


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('mixture', 'mixture-support-report-intent-v1.json')
    summary = read(out/'summary.json')
    costs, cover, descriptors, shared = [], [], [], {}
    def bind(root):
        p = root/'complete.json'
        summary['bindings'][str(p)] = sha(p)
        return read(p)
    for name in read(H/'mixture-support-intent-v1.json')['panels']:
        source = H/'mixture-support-source-v1'/name
        sr = bind(source)
        for arm, populations in sr['coverage'].items():
            for population, record in populations.items():
                cover.append({'representation': name, 'arm': arm, 'population': population,
                    'rows': record['rows'], 'mean_distance': record['mean'],
                    **{f'quantile_{q}': v for q, v in zip(['0', '10', '25', '50', '75', '90', '100'], record['quantiles'])},
                    'scope': 'All arms on exactly the same common-unselected mask; Euclidean chord distance on unit-normalized original vectors.'})
        descriptors.append({'representation': name,
            'query_mean_distance': sr['query_mean_nearest_support_distance'],
            'query_mean_distance_delta_vs_uniform': sr['query_mean_nearest_support_distance_delta'],
            'contrast_median_random_over_k15': sr['training_geometry']['contrast_median_random_over_k15'],
            'density_radius15_p90_over_p10': sr['training_geometry']['density_radius15_p90_over_p10'],
            'participation_rank': sr['training_geometry']['spectrum']['participation_rank']})
        full_source = H/'representative-source-v1'/name/'farthest_first'
        fs = bind(full_source)
        selection = bind(H/'representative-selection-v1'/name)
        profile = bind(H/'profiles-v1'/name)
        search = bind(H/'source-search-v1'/name)
        shared[name] = {
            'mixed25': {'selection_replay_seconds_including_CPU_oracle': sr['greedy_prefix_qualification']['seconds'],
                'logical_greedy_row_distance_updates': sr['logical_greedy_row_distance_updates'],
                'graph_search_seconds': sr['graph_seconds'], 'placement_search_seconds': sr['placement_search_seconds'],
                'full_observed_stage_case_seconds': sr['seconds']},
            'farthest_first': {'selection_seconds_including_CPU_oracle': selection['greedy_qualification']['seconds'],
                'logical_greedy_row_distance_updates': 262144*65536,
                'graph_search_seconds': fs['graph_seconds'], 'placement_search_seconds': fs['placement_search_seconds'],
                'observed_selection_coverage_seconds': selection['selection_and_coverage_seconds']},
            'uniform_whole250': {'isolated_selection_seconds': None, 'isolated_graph_seconds': None,
                'profile_stage_seconds': profile['seconds'], 'source_stage_seconds': search['seconds']},
            'scope': 'Shared across2D/3D; do not add twice. Observed shared-host durations include qualifications where noted. Row-distance work is distinct from optimizer rowepochs.'}
        for d in [2, 3]:
            key = f'{name}-{d}d'
            eval_record = bind(H/'mixture-support-evaluation-v1'/key)
            for arm in ['uniform_whole250', 'farthest_first', 'mixed25']:
                if arm == 'uniform_whole250':
                    fit_record = bind(H/'parent-maps-v2'/key)
                    nodes = [fit_record['parent'], fit_record['whole_continuation']]
                    projection = bind(H/'static-evaluation-v2'/key)['cases']['whole250']['projection_seconds']
                elif arm == 'farthest_first':
                    fit_record = bind(H/'representative-maps-v1'/key/arm)
                    nodes = list(fit_record['fits'].values())
                    projection = bind(H/'representative-evaluation-v1'/key/arm)['projection_seconds']
                else:
                    fit_record = bind(H/'mixture-support-maps-v1'/key)
                    nodes = list(fit_record['fits'].values())
                    projection = eval_record['projection_seconds']
                rowepochs = sum(v['row_epochs'] for v in nodes)
                assert rowepochs == 250*65536 and len(nodes) == 2
                costs.append({'representation': name, 'dimension': d, 'arm': arm,
                    'training_rows': 65536, 'training_row_epochs': rowepochs,
                    'CSR_schedule_checks': sum(v['directed_edges_after_pruning']*v['epochs'] for v in nodes),
                    'sum_recorded_fit_call_seconds': sum(v['seconds'] for v in nodes),
                    'intrinsic_projection_seconds': projection,
                    'incremental_fit_seconds': sum(v['seconds'] for v in nodes) if arm == 'mixed25' else 0.,
                    'incremental_projection_seconds': projection if arm == 'mixed25' else 0.,
                    'coordinate_levels': 1, 'query_placement_passes': 1,
                    'support_coordinate_bytes': 65536*d*4, 'reference_coordinate_bytes': 262144*d*4,
                    'shared_selection_search_key': name+':'+arm, 'isolated_preprocessing_seconds': None,
                    'scope': 'Same fit rowepochs; unequal selection/graph work. Observed fit-call sums are not end-to-end walltime.'})
    assert len(costs) == 48 and len(cover) == 48 and len(descriptors) == 8
    screen = []
    with (out/'all-fixed-contrasts.csv').open() as f:
        for r in csv.DictReader(f):
            if r['control'] == 'uniform_whole250':
                screen.append({k: r[k] for k in ['representation', 'dimension', 'budget', 'delta_pp', 'CI_low_pp', 'CI_high_pp', 'interval_sign']}
                              | {'lower_above_minus_half_pp': float(r['CI_low_pp']) > -.5,
                                 'scope': 'Investigator-chosen exploratory retention screen only; not user acceptance or subgroup noninferiority.'})
    assert len(screen) == 64
    for f, rows in [('recipe-costs.csv', costs), ('coverage-comparisons.csv', cover),
                    ('mixed-support-descriptors.csv', descriptors), ('exploratory-retention-screen.csv', screen)]:
        export(out/f, rows)
        summary['files'][f] = sha(out/f)
    write(out/'shared-source-components.json', shared)
    summary['files']['shared-source-components.json'] = sha(out/'shared-source-components.json')
    summary.update(cost_rows=len(costs), coverage_rows=len(cover), retention_screen_rows=len(screen),
                   artifact_bytes=bytes_guard(), utc=now())
    write(out/'summary.json', summary)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
