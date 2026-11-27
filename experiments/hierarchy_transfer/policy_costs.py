"""Dependency-aware costs for the initial frozen policies, without quality selection."""
import csv
import os
from pathlib import Path
import time
from common import H, C, guard, read, write, sha, now


def closure(nodes, targets):
    ordered, seen, visiting = [], set(), set()
    def visit(name):
        assert name in nodes and name not in visiting, 'missing node or dependency cycle'
        if name in seen:
            return
        visiting.add(name)
        for parent in nodes[name]['after']:
            visit(parent)
        visiting.remove(name)
        seen.add(name)
        ordered.append(name)
    for target in targets:
        visit(target)
    return ordered


def total(nodes, targets):
    used = closure(nodes, targets)
    return {'fit_nodes': used,
            'training_row_epochs': sum(nodes[n]['row_epochs'] for n in used),
            'CSR_edge_schedule_checks': sum(nodes[n]['CSR_edge_schedule_checks'] for n in used),
            'sum_recorded_fit_call_seconds': sum(nodes[n]['fit_seconds'] for n in used)}


def fixture():
    nodes = {'parent': {'after': [], 'row_epochs': 100, 'CSR_edge_schedule_checks': 2200, 'fit_seconds': 1.},
             'local': {'after': ['parent'], 'row_epochs': 150, 'CSR_edge_schedule_checks': 3300, 'fit_seconds': 2.},
             'coarse': {'after': [], 'row_epochs': 800, 'CSR_edge_schedule_checks': 18000, 'fit_seconds': 3.},
             'restart': {'after': ['coarse'], 'row_epochs': 252, 'CSR_edge_schedule_checks': 5500, 'fit_seconds': 4.},
             'long': {'after': [], 'row_epochs': 1052, 'CSR_edge_schedule_checks': 23700, 'fit_seconds': 5.}}
    assert total(nodes, ['local', 'parent', 'coarse'])['training_row_epochs'] == 1050
    assert total(nodes, ['parent', 'coarse'])['training_row_epochs'] == 900
    assert total(nodes, ['restart'])['training_row_epochs'] == 1052
    assert total(nodes, ['long'])['fit_nodes'] == ['long']
    try:
        closure({'cycle': {'after': ['cycle']}}, ['cycle'])
    except AssertionError:
        pass
    else:
        raise AssertionError('cycle not rejected')
    return {'status': 'passed', 'shared_parent_counted_once': True,
            'unused_local_and_coarse_fits_excluded': True, 'cycles_rejected': True}


def node(records, after, receipt_path):
    for r in records:
        assert r['rows']*r['epochs'] == r['row_epochs']
        assert r['negative_sample_rate'] == 60 and r['negative_range'] == r['rows']
        assert r['optimizer'] == 'frozenUMAPAdam' and r['seconds'] > 0
    return {'after': after, 'row_epochs': sum(r['row_epochs'] for r in records),
            'CSR_edge_schedule_checks': sum(r['epochs']*r['directed_edges_after_pruning'] for r in records),
            'fit_seconds': sum(r['seconds'] for r in records), 'individual_fit_calls': records,
            'receipt_path': str(receipt_path), 'receipt_sha256': sha(receipt_path)}


def case(name, d, out):
    key = f'{name}-{d}d'
    roots = {k: H/s/key for k, s in [('parent', 'parent-maps-v2'), ('local', 'local-maps-v2'),
             ('large', 'large-maps-v1'), ('static_score', 'static-evaluation-v2'),
             ('zoom_score', 'zoom-evaluation-v1'), ('large_score', 'large-evaluation-v1')]}
    receipts = {k: read(p/'complete.json') for k, p in roots.items()}
    p, l, b = (receipts[k] for k in ['parent', 'local', 'large'])
    assert p['training_rows'] == 65536 and b['training_rows'] == 262144
    assert len(l['fits']) == 16 and all(x['fit']['rows'] == 6144 for x in l['fits'])
    assert p['profile_receipt_sha256'] == sha(H/'profiles-v1'/name/'complete.json')
    assert b['profile_receipt_sha256'] == sha(H/'scale-profiles-v1'/name/'complete.json')
    assert read(H/'profiles-v1'/name/'complete.json')['training_receipt_sha256'] == read(H/'scale-profiles-v1'/name/'complete.json')['training_receipt_sha256']
    nodes = {'parent100': node([p['parent']], [], roots['parent']/'complete.json'),
             'continue150': node([p['whole_continuation']], ['parent100'], roots['parent']/'complete.json'),
             'local100': node([x['fit'] for x in l['fits']], ['parent100'], roots['local']/'complete.json'),
             'coarse200': node([b['fits']['coarse200']], [], roots['large']/'complete.json'),
             'restart63': node([b['fits']['restart63']], ['coarse200'], roots['large']/'complete.json'),
             'flat263long': node([b['fits']['flat263long']], [], roots['large']/'complete.json')}
    # targets, coordinate levels, required source-search contexts, total placements,
    # view assignment bytes/point, retained fitting coordinates for future placement.
    specs = {
        'parent100': (['parent100'], ['parent100'], ['small'], 1, 0, 65536),
        'whole250': (['continue150'], ['whole250'], ['small'], 1, 0, 65536),
        'stitched': (['local100'], ['stitched'], ['small'], 1, 0, 65536),
        'seam-1': (['local100'], ['seam-1'], ['small'], 1, 0, 65536),
        'fine15': (['local100'], ['fine', 'parent100'], ['small', 'local'], 2, 1, 16*6144+65536),
        'fine15_250': (['local100'], ['fine', 'parent100'], ['small', 'local'], 2, 1, 16*6144+65536),
        'coarse200': (['coarse200'], ['coarse200'], ['large'], 1, 0, 262144),
        'flat263-restart': (['restart63'], ['flat263-restart'], ['large'], 1, 0, 262144),
        'flat263-long': (['flat263long'], ['flat263-long'], ['large'], 1, 0, 262144),
        'fine_coarse': (['local100', 'coarse200'], ['fine', 'coarse200'], ['small', 'local', 'large'], 2, 1, 16*6144+262144),
        'three_levels': (['local100', 'coarse200'], ['fine', 'parent100', 'coarse200'], ['small', 'local', 'large'], 3, 1, 16*6144+65536+262144),
        'medium_coarse': (['parent100', 'coarse200'], ['parent100', 'coarse200'], ['small', 'large'], 2, 0, 65536+262144)}
    projection = {label: value['projection_seconds'] for label, value in receipts['static_score']['cases'].items()}
    projection.update({label: value['projection_seconds'] for label, value in receipts['large_score']['maps'].items()})
    projection['fine'] = receipts['zoom_score']['projection_seconds']
    reports = {}
    for label, (targets, levels, searches, placements, route_bytes, fitting_rows) in specs.items():
        value = total(nodes, targets)
        value.update(coordinate_levels=levels, required_source_search_contexts=searches,
                     maximum_query_placements_to_materialize_all_levels=placements,
                     sum_observed_projection_seconds_264192_points=sum(projection[x] for x in levels),
                     coordinate_bytes_per_corpus_point=len(levels)*d*4,
                     view_assignment_bytes_per_corpus_point=route_bytes,
                     coordinate_and_assignment_bytes_per_million=(len(levels)*d*4+route_bytes)*1000000,
                     training_coordinate_bytes_for_future_placement=fitting_rows*d*4,
                     preprocessing_cost_not_in_fit_sum=['support graph/search and PCA', 'partition/halo construction and local graphs'] if 'local100' in value['fit_nodes'] else ['support graph/search and PCA'])
        if label == 'seam-1':
            value['preprocessing_cost_not_in_fit_sum'].append('quadratic seam solve; its separate time was not recorded')
            value['seam_solver'] = l['repairs']['seam-1']
        reports[label] = value
    assert reports['whole250']['training_row_epochs'] == p['total_flat_row_epochs'] == 250*65536
    assert reports['stitched']['training_row_epochs'] == l['total_parent_plus_local_row_epochs'] == 250*65536
    assert reports['three_levels']['training_row_epochs'] == b['three_level_total_row_epochs'] == 200*262144+250*65536
    assert reports['fine_coarse']['training_row_epochs'] == reports['three_levels']['training_row_epochs']
    assert reports['medium_coarse']['training_row_epochs'] == 200*262144+100*65536
    assert reports['flat263-long']['training_row_epochs'] == reports['flat263-restart']['training_row_epochs'] == b['control_total_row_epochs']
    diagnostic_stage_times = {}
    for study in ['profiles-v1', 'scale-profiles-v1', 'source-search-v1', 'large-source-search-v1']:
        path = H/study/name/'complete.json'
        diagnostic_stage_times[study] = {'seconds': read(path)['seconds'], 'receipt_sha256': sha(path)}
    folder = out/key
    folder.mkdir()
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
              'fit_nodes': nodes, 'policies': reports, 'diagnostic_stage_times': diagnostic_stage_times,
              'input_receipts': {str(p/'complete.json'): sha(p/'complete.json') for p in roots.values()},
              'scope': 'Initial policies only. Fit-call time sums are observations under shared-host contention, not deployment wall-time estimates. CSR counts are edge schedule checks, not activated attraction, negative-distance or Adam-update counts. Search/profile stages include diagnostics and qualification, so their durations are not pure deployment search cost. Payload arithmetic excludes embeddings, IDs, indexes, metadata, transport and rendering overhead. No experiment artifacts are deleted.'}
    write(folder/'complete.json', result)
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    write(out/'math-qualification.json', fixture())
    vendor = C/'window-umap-source-v1'
    vm = read(vendor/'manifest.json')
    assert sha(vendor/'umap/layouts.py') == vm['umap/layouts.py']
    records = []
    for name in read(H/'parent-maps-intent-v1.json')['panels']:
        for d in [2, 3]:
            guard()
            records.append(case(name, d, out))
    with (out/'policy-costs.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['representation', 'dimension', 'policy', 'row_epochs', 'CSR_edge_schedule_checks',
                         'fit_seconds_sum', 'projection_seconds_sum', 'bytes_per_million_points', 'maximum_all_levels_query_placements'])
        for r in records:
            for label, x in r['policies'].items():
                writer.writerow([r['name'], r['dimension'], label, x['training_row_epochs'], x['CSR_edge_schedule_checks'],
                                 x['sum_recorded_fit_call_seconds'], x['sum_observed_projection_seconds_264192_points'],
                                 x['coordinate_and_assignment_bytes_per_million'], x['maximum_query_placements_to_materialize_all_levels']])
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'cases': [{'name': r['name'], 'dimension': r['dimension'], 'receipt_sha256': sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')} for r in records],
          'policy_count_per_case': 12, 'optimizer_source_sha256': sha(vendor/'umap/layouts.py'),
          'csv_sha256': sha(out/'policy-costs.csv'),
          'not_yet_covered': ['frame/context/assembly follow-ups', 'dose/metric/representative interventions', '1M candidate stages', 'retained strong OpenAlex incumbent'],
          'scope': 'Dependency-aware initial cost ledger; later candidate recipes require their own added cost accounting.'})


if __name__ == '__main__':
    run()
