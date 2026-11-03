"""Transfer comparisons, original-family cross-panel evidence and recipe costs."""
import csv
import os
from pathlib import Path
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from report_policy_comparisons import run as comparisons
from report_metric import export
from mature_transfer_math import ALLOCATION, bytes_guard


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('mature_transfer', 'mature-transfer-report-intent-v1.json')
    summary = read(out/'summary.json')
    rows, shared, coverage = [], {}, []
    def bind(root):
        p = root/'complete.json'
        summary['bindings'][str(p)] = sha(p)
        return read(p)
    for name in read(H/'mature-transfer-intent-v1.json')['panels']:
        for d in [2, 3]:
            key = f'{name}-{d}d'
            ev = bind(H/'mature-transfer-evaluation-v1'/key)
            source = H/'mature-transfer-source-v1'/key/ALLOCATION
            sr = bind(source)
            shared[key] = {'new_local_graph_and_placement_search_seconds': sum(v['seconds'] for v in sr['windows']),
                'new_source_receipt': str(source/'complete.json'), 'new_source_receipt_sha256': sha(source/'complete.json'),
                'reused_large_source_stage_seconds': bind(H/'large-source-search-v1'/name)['seconds'],
                'scope': 'Local search includes qualification. Global source is shared across dimensions; count once per representation. Isolated search/preprocessing costs are not inferred from walltime.'}
            largefit = bind(H/'large-maps-v1'/key)
            largeeval = bind(H/'large-evaluation-v1'/key)
            parent = bind(H/'parent-maps-v2'/key)
            static = bind(H/'static-evaluation-v2'/key)
            smalllocal = bind(H/'local-maps-v2'/key)
            smallfine = bind(H/'zoom-evaluation-v1'/key)
            local = bind(H/'mature-transfer-maps-v1'/key/ALLOCATION)
            for arm in ['mature_fine15', 'flat263_long', 'small_fine15', 'small_whole250']:
                if arm == 'mature_fine15':
                    fits = [largefit['fits']['coarse200']]+[v['fit'] for v in local['fits']]
                    projection = largeeval['maps']['coarse200']['projection_seconds']+ev['projection_seconds']
                    support, coordinate_rows, levels = 262144, 262144+16*24576, 2
                    expected_work = 249.5*262144
                    incremental_fit = sum(v['fit']['seconds'] for v in local['fits'])
                    incremental_projection = ev['projection_seconds']
                elif arm == 'flat263_long':
                    fits = [largefit['fits']['flat263long']]
                    projection = largeeval['maps']['flat263-long']['projection_seconds']
                    support, coordinate_rows, levels = 262144, 262144, 1
                    expected_work = 263*262144
                    incremental_fit = incremental_projection = 0.
                elif arm == 'small_fine15':
                    fits = [parent['parent']]+[v['fit'] for v in smalllocal['fits']]
                    projection = static['cases']['parent100']['projection_seconds']+smallfine['projection_seconds']
                    support, coordinate_rows, levels = 65536, 65536+16*6144, 2
                    expected_work = 250*65536
                    incremental_fit = incremental_projection = 0.
                else:
                    fits = [parent['parent'], parent['whole_continuation']]
                    projection = static['cases']['whole250']['projection_seconds']
                    support, coordinate_rows, levels = 65536, 65536, 1
                    expected_work = 250*65536
                    incremental_fit = incremental_projection = 0.
                rowepochs = sum(v['row_epochs'] for v in fits)
                assert rowepochs == expected_work
                rows.append({'representation': name, 'dimension': d, 'arm': arm,
                    'support_rows': support, 'fit_nodes_counted_once': len(fits), 'training_row_epochs': rowepochs,
                    'CSR_schedule_checks': sum(v['directed_edges_after_pruning']*v['epochs'] for v in fits),
                    'sum_recorded_fit_call_seconds': sum(v['seconds'] for v in fits),
                    'intrinsic_projection_seconds': projection, 'incremental_fit_seconds': incremental_fit,
                    'incremental_projection_seconds': incremental_projection, 'coordinate_levels': levels,
                    'query_placement_passes': levels, 'support_coordinate_bytes': coordinate_rows*d*4,
                    'reference_coordinate_and_route_bytes': 262144*(levels*d*4+(levels == 2)),
                    'isolated_preprocessing_seconds': None,
                    'scope': 'Unequal support/work. Parent counted once. Observed fit sums are not end-to-end runtime; coordinate payload excludes source embeddings/indexes/IDs/metadata.'})
            coverage.append({'representation': name, 'dimension': d,
                'new_route_source15_coverage_percent': 100*ev['mean_source_route_coverage'],
                'old_small_route_source15_coverage_percent': 100*smallfine['mean_source_route_coverage'],
                'new_policy_nonmonotone_query_percent': 100*ev['policy_nonmonotone_query_fraction'],
                'old_small_policy_nonmonotone_query_percent': 100*smallfine['policy_nonmonotone_query_fraction']['fine15'],
                'scope': 'A larger budget may change coordinate views and lose truth for a query; this is not a nested ranking.'})
    assert len(rows) == 32 and len(coverage) == 8
    # Keep each old interval in its original20-contrast family; do not improve
    # the old result by recomputing a smaller family after seeing it.
    old = H/'scaled-evaluation-v1'
    terminal = read(old/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(old/'summary.json')
    summary['bindings'][str(old/'summary.json')] = sha(old/'summary.json')
    common = []
    for case in read(old/'summary.json')['cases']:
        root = old/f"{case['name']}-{case['dimension']}d"
        assert sha(root/'complete.json') == case['receipt_sha256']
        record = bind(root)
        assert record['inference']['bootstrap']['family_size'] == 20
        for c in record['inference']['contrasts']:
            if c['candidate'] == ALLOCATION and c['control'] == 'flat263_long':
                lo, hi = c['conditional_family_adjusted95_interval']
                common.append({'representation': case['name'], 'dimension': case['dimension'], 'budget': c['budget'],
                    'delta_pp': 100*c['delta'], 'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi,
                    'original_family_size': 20, 'evidence_role': 'earlier_core_development',
                    'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
    with (out/'all-fixed-contrasts.csv').open() as f:
        for c in csv.DictReader(f):
            if c['control'] == 'flat263_long':
                common.append({'representation': c['representation'], 'dimension': int(c['dimension']), 'budget': int(c['budget']),
                    **{k: float(c[k]) for k in ['delta_pp', 'CI_low_pp', 'CI_high_pp']},
                    'original_family_size': 12, 'evidence_role': 'prospective_recipe_transfer_on_development_queries',
                    'interval_sign': c['interval_sign']})
    assert len(common) == 64 and len({(r['representation'], r['dimension'], r['budget']) for r in common}) == 64
    for filename, values in [('recipe-costs.csv', rows), ('route-and-policy-diagnostics.csv', coverage),
                             ('all-eight-spaces-versus-flat263-original-families.csv', common)]:
        export(out/filename, values)
        summary['files'][filename] = sha(out/filename)
    write(out/'shared-source-components.json', shared)
    summary['files']['shared-source-components.json'] = sha(out/'shared-source-components.json')
    summary.update(cost_rows=32, original_family_common_comparison_rows=64,
                   common_comparison_scope='Eight representations, five corpus families. Original20/12 contrast families differ. No pooled inference, no fresh validation.',
                   artifact_bytes=bytes_guard(), utc=now())
    write(out/'summary.json', summary)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
