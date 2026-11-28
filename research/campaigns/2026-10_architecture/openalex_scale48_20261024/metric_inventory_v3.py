"""Exact-bound region agreement and broad geometry alongside existing metrics."""
from .common import *
from . import metric_inventory_v2 as previous
from contextlib import redirect_stdout
import io
import csv
import copy
import sys


def validate_join(record, diagnostic, registration):
    assert diagnostic['status'] == 'complete'
    assert diagnostic['score'] == registration['score'] == record['summary']
    for key in ['dataset', 'reference_count']:
        assert diagnostic[key] == registration[key] == record[key]
    assert diagnostic['reference_coordinates'] == registration['reference_coordinates'] == record['reference_coordinates']
    assert registration['full_query_ids_sha256'] == record['query_ids_sha256']
    assert registration['reference_ids_set_sha256'] == record['reference_ids_set_sha256']
    assert diagnostic['fit'] == registration['fit'] == record['fit']


def qualify():
    record = dict(summary=dict(path='/score', sha256='score'), dataset='fixture', reference_count=1000000,
        reference_coordinates=[dict(path='/coordinates', sha256='coordinates')], query_ids_sha256='queries',
        reference_ids_set_sha256='references', fit=dict(path='/fit', sha256='fit'))
    registration = dict(score=record['summary'], dataset='fixture', reference_count=1000000,
        reference_coordinates=record['reference_coordinates'], full_query_ids_sha256='queries',
        reference_ids_set_sha256='references', fit=record['fit'])
    diagnostic = dict(status='complete', score=record['summary'], dataset='fixture', reference_count=1000000,
        reference_coordinates=record['reference_coordinates'], fit=record['fit'])
    validate_join(record, diagnostic, registration)
    cases = [('dataset', 'wrong'), ('reference_count', 2000000),
        ('reference_coordinates', [dict(path='/other', sha256='coordinates')]),
        ('full_query_ids_sha256', 'wrong'), ('reference_ids_set_sha256', 'wrong'),
        ('score', dict(path='/score', sha256='changed')), ('fit', dict(path='/fit', sha256='changed'))]
    for key, value in cases:
        altered = copy.deepcopy(registration); altered[key] = value
        try:
            validate_join(record, diagnostic, altered)
        except AssertionError:
            pass
        else:
            raise AssertionError(('Mismatched metric join accepted', key))
    write(ROOT/'reports/metric-inventory-qualification-v3.json', dict(status='passed',
        matching_bound_diagnostic_accepted=True, wrong_dataset_count_coordinate_query_reference_score_fit_rejected=True,
        previous_core=bind(Path(previous.__file__)), source=bind(Path(__file__)), completed_utc=now()))


def run():
    qp = ROOT/'reports/metric-inventory-qualification-v3.json'; q = read(qp)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__)) and q['previous_core'] == bind(Path(previous.__file__))
    with redirect_stdout(io.StringIO()):
        previous.run()
    old = read(ROOT/'reports/metric-inventory-v2-latest.json'); result = read(old['inventory']['path'])
    with Path(old['comparison_csv']['path']).open() as handle:
        rows = list(csv.DictReader(handle))
    records = {r['summary']['path']: r for r in result['scores']}
    indices = {}
    for kind in ['global-structure', 'region-purity']:
        index = {}
        for p in (ROOT/'reports'/(kind+'-maps')).glob('*.json'):
            d = read(p)
            assert d['status'] == 'complete' and bind(d['registration']['path']) == d['registration']
            reg = read(d['registration']['path'])
            key = d['score']['path']
            assert key not in index
            assert bind(d['score']['path']) == d['score']
            if key in records:
                validate_join(records[key], d, reg)
                index[key] = (p, d)
        indices[kind] = index
    for row in rows:
        key = row['score_path']; record = records[key]
        record['global_structure'] = None; record['region_purity'] = None
        row['global_structure_status'] = 'pending_or_unmeasured'; row['region_purity_status'] = 'pending_or_unmeasured'
        if key in indices['global-structure']:
            p, d = indices['global-structure'][key]
            record['global_structure'] = bind(p); row['global_structure_path'] = str(p); row['global_structure_status'] = 'available'
            for view in d['views']:
                prefix = 'global_'+view['view']+'_'; summary = view['family_summary']
                for j, label in enumerate(d['columns']):
                    row[prefix+label] = summary['mean'][j]
                    row[prefix+label+'_ci_low'] = summary['ci95'][0][j]
                    row[prefix+label+'_ci_high'] = summary['ci95'][1][j]
                    row[prefix+label+'_queries'] = summary['eligible_queries'][j]
                row[prefix+'pooled_pair_distance_spearman'] = view['pooled_pair_distance_spearman']
                row[prefix+'source_exact_tie_count'] = view['source_exact_tie_count']
                row[prefix+'map_ties_on_source_strict'] = view['map_tie_on_source_strict_count']
                row[prefix+'query_families'] = summary['query_family_count']
        if key in indices['region-purity']:
            p, d = indices['region-purity'][key]
            record['region_purity'] = bind(p); row['region_purity_path'] = str(p); row['region_purity_status'] = 'available'
            for k, vocabulary in enumerate(d['vocabularies']):
                for j, budget in enumerate(d['budget_labels']):
                    prefix = f'purity_{vocabulary}_{budget}_'
                    row[prefix+'map_agreement'] = d['map_mean_agreement'][k][j]
                    row[prefix+'source_agreement'] = d['source_mean_agreement'][k][j]
                    row[prefix+'map_over_source'] = d['map_over_source'][k][j]
                    row[prefix+'map_minus_source'] = d['map_minus_source'][k][j]
    result['coverage'].update(global_structure_maps=len(indices['global-structure']), region_purity_maps=len(indices['region-purity']))
    result.update(previous_inventory=old['inventory'], qualification=bind(qp), source=bind(Path(__file__)),
        interpretation='Exact score, dataset, query/reference identity, coordinate and fit joins. Each metric remains separate. Broad geometry uses256 public queries; region purity uses128. No metric uses protected outcomes, and unmeasured views remain empty.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'); p = ROOT/'reports/metric-inventories-v3'/(stamp+'.json')
    immutable(p, result)
    cp = ROOT/'delivery/metric-comparison-v3-latest.csv'
    with cp.open('w', newline='') as handle:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    write(ROOT/'reports/metric-inventory-v3-latest.json', dict(inventory=bind(p), comparison_csv=bind(cp), observed_utc=now()))
    print(json.dumps(dict(path=str(p), csv=str(cp), coverage=result['coverage'])), flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
