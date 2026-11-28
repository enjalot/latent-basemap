"""Preserve exact metric joins and honor the region producer's budget-first axes."""
from .common import *
from . import metric_inventory_v2 as previous
from . import metric_inventory_v3 as identity
from contextlib import redirect_stdout
import numpy as np
import io
import csv
import sys

QUAL = ROOT/'reports/metric-inventory-qualification-v4.json'
FIELDS = ['map_mean_agreement', 'source_mean_agreement', 'map_over_source', 'map_minus_source']
LABELS = ['map_agreement', 'source_agreement', 'map_over_source', 'map_minus_source']


def purity_columns(d):
    shape = (len(d['budget_labels']), len(d['vocabularies']))
    for key in FIELDS:
        assert np.asarray(d[key], dtype=object).shape == shape, (key, shape)
    result = {}
    for j, budget in enumerate(d['budget_labels']):
        for k, vocabulary in enumerate(d['vocabularies']):
            prefix = f'purity_{vocabulary}_{budget}_'
            for field, label in zip(FIELDS, LABELS):
                result[prefix+label] = d[field][j][k]
    return result


def qualify():
    fixture = dict(vocabularies=[256,1024], budget_labels=['B15','B250','B2000','FFR0.1%'])
    for i, field in enumerate(FIELDS):
        fixture[field] = (np.arange(8).reshape(4,2)+i*10).tolist()
    result = purity_columns(fixture)
    assert len(result) == 32
    assert result['purity_256_B15_map_agreement'] == 0
    assert result['purity_1024_B250_map_agreement'] == 3
    assert result['purity_256_B2000_source_agreement'] == 14
    assert result['purity_1024_FFR0.1%_map_over_source'] == 27
    assert result['purity_256_FFR0.1%_map_minus_source'] == 36
    bad = dict(fixture, map_mean_agreement=np.arange(8).reshape(2,4).tolist())
    try:
        purity_columns(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError('Transposed producer schema accepted')
    examples = []
    for p in sorted((ROOT/'reports/region-purity-maps').glob('*.json')):
        d = read(p); purity_columns(d)
        b = d['per_query_map_agreement']; assert bind(b['path']) == b
        a = np.load(b['path'])
        assert a.shape == (d['query_count'], len(d['budget_labels']), len(d['vocabularies']))
        np.testing.assert_allclose(a.mean(0), d['map_mean_agreement'], atol=2e-15, rtol=0)
        examples.append(bind(p))
    assert examples
    old = ROOT/'reports/metric-inventory-qualification-v3.json'
    assert read(old)['source'] == bind(identity.__file__)
    immutable(QUAL, dict(status='passed', original_identity_qualification=bind(old),
        original_identity_core=bind(identity.__file__), previous_core=bind(previous.__file__),
        nonsymmetric_axis_fixture_passed=True, transposed_shape_rejected=True,
        actual_producer_means_replayed=examples, source=bind(Path(__file__)), completed_utc=now()))


def run():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    assert q['previous_core'] == bind(previous.__file__) and q['original_identity_core'] == bind(identity.__file__)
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
            reg = read(d['registration']['path']); key = d['score']['path']
            assert key not in index and bind(d['score']['path']) == d['score']
            if key in records:
                identity.validate_join(records[key], d, reg)
                index[key] = (p, d)
        indices[kind] = index
    for row in rows:
        key = row['score_path']; record = records[key]
        record['global_structure'] = record['region_purity'] = None
        row['global_structure_status'] = row['region_purity_status'] = 'pending_or_unmeasured'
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
            row.update(purity_columns(d))
    result['coverage'].update(global_structure_maps=len(indices['global-structure']), region_purity_maps=len(indices['region-purity']))
    result.update(previous_inventory=old['inventory'], qualification=bind(QUAL), source=bind(Path(__file__)),
        interpretation='Exact score, dataset, query/reference identity, coordinate and fit joins inherited unchanged. Region arrays are budget×vocabulary, matching their qualified producer. Broad geometry uses256 public queries; region purity uses128. No cross-metric composite. Unmeasured views remain empty; protected outcomes remain closed.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'); p = ROOT/'reports/metric-inventories-v4'/(stamp+'.json')
    immutable(p, result)
    cp = ROOT/'delivery/metric-comparison-v4-latest.csv'
    with cp.open('w', newline='') as handle:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    write(ROOT/'reports/metric-inventory-v4-latest.json', dict(inventory=bind(p), comparison_csv=bind(cp), observed_utc=now()))
    print(json.dumps(dict(path=str(p), csv=str(cp), coverage=result['coverage'])), flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
