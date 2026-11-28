"""Join public metric receipts without mixing fitted and searched populations."""
from .common import *
from collections import Counter, defaultdict
import csv
import numpy as np
import sys


LABELS = ['B15', 'B250', 'B2000', 'FFR_0.01pct', 'FFR_0.1pct', 'FFR_1pct']


def coordinate_key(dataset, binding):
    return dataset, binding['path'], binding['sha256']


def density_matches(dataset, coordinates, count, index):
    components = []
    for b in coordinates:
        components.extend(index.get(coordinate_key(dataset, b), []))
    whole = [d for d in components if len(coordinates) == 1 and d['reference_count'] == count]
    return whole, components


def linked(path, parent_key, parent):
    p = Path(path)
    if not p.exists():
        return None
    d = read(p)
    assert d['status'] == 'complete' and d[parent_key] == parent, p
    return d


def density_records():
    records = []
    index = defaultdict(list)
    audits = {}
    for p in (ROOT/'reports/density-source-audits').glob('**/*.json'):
        d = read(p)
        audits[(d['source_universe']['path'], d['source_universe']['sha256'])] = dict(
            report=bind(p), numerical_tolerance_passed=d['numerical_tolerance_passed'],
            epsilon_masks_identical=d['all_audited_epsilon_masks_identical'])
    for folder in ['density', 'scale-density', 'benchmark-density']:
        for p in sorted((ROOT/'reports'/folder).glob('**/*.json')):
            d = read(p)
            assert d['status'] == 'complete'
            binding = bind(p)
            sb = d['source_radii']
            assert bind(sb['path']) == sb
            source = read(sb['path'])
            assert source['reference_count'] == d['reference_count']
            rel = p.relative_to(ROOT/'reports')
            shape = linked(ROOT/'reports/density-shape'/rel, 'density', binding)
            tissue = linked(ROOT/'reports/map-tissue'/rel, 'density', binding)
            corrected = linked(ROOT/'reports/map-tissue-mass-v2'/rel, 'density', binding)
            if corrected:
                assert tissue and corrected['previous_report'] == bind(ROOT/'reports/map-tissue'/rel)
                assert corrected['all_input_mass_preserved']
                assert all(g['total_points_binned'] == d['reference_count'] for g in corrected['fog'])
            primary = d['density'][str(d['primary_eps'])]
            rec = dict(report=binding, dataset=source['dataset'], role=source['role'],
                reference_count=d['reference_count'], dimension=d['dimension'],
                coordinates=d['coordinates'], source_universe=sb,
                primary=primary, epsilon_sensitivity=d['density'],
                zero_map_radius_count=d['zero_map_radius_count'],
                zero_map_with_positive_source=d['zero_map_radius_with_positive_source_count'],
                source_boundary_audit=audits.get((sb['path'], sb['sha256'])),
                shape=shape, tissue=tissue, mass_corrected_tissue=corrected)
            records.append(rec)
            index[coordinate_key(source['dataset'], d['coordinates'])].append(rec)
    return records, index


def describe(array):
    return dict(means=array.mean(axis=0).tolist(), zero_fraction=(array == 0).mean(axis=0).tolist(),
                quantiles=np.quantile(array, [.05, .5, .95], axis=0).tolist())


def score_records():
    records = []
    seen = set()
    for p in sorted((ROOT/'reports/baseline-validated').glob('*.json')):
        d = read(p)
        assert d['status'] == 'passed' and not d['failures']
        assert d['all_six_budget_arithmetic_replayed'] and not d['protected_roles_opened']
        sp = d['score']['path']
        assert bind(sp) == d['score']
        seen.add(sp)
        records.append(dict(summary=d['score'], validation=bind(p), family='canonical_benchmark',
            dataset=d['dataset'], model=d['method'], placement=None, query_role='dev_queries',
            query_count=d['retrieval']['queries'], reference_panel='ref-heldout', reference_count=1000000,
            training_support_rows=d['training_rows'], reference_fitted_rows=None,
            fit=d['fit'], reference_coordinates=[d['coordinates']['ref_heldout']],
            query_ids_sha256=d['query_identity'], reference_ids_set_sha256=d['reference_identity'],
            retrieval=d['retrieval'], source_distance_excess=d['source_excess'],
            cohort_report=bind(p), exact_rank_witnesses_passed=True))
    excess = {}
    for folder in ['source-excess', 'scale-source-excess']:
        for p in (ROOT/'reports'/folder).glob('**/*.json'):
            d = read(p)
            if d['status'] == 'complete':
                excess[(d['score']['path'], d['score']['sha256'])] = dict(report=bind(p), summary=d['summary'])
    for folder in ['scores', 'scale-scores', 'benchmark-scores', 'inherited-benchmark-scores']:
        for p in sorted((ROOT/folder).glob('**/summary.json')):
            if str(p) in seen:
                continue
            d = read(p)
            assert d['status'] == 'complete' and not d['sealed_test_opened']
            i = d['identity']; b = bind(p)
            ar = d['arrays']['recall']; assert bind(ar['path']) == ar
            retrieval = describe(np.load(ar['path']))
            np.testing.assert_allclose(retrieval['means'], d['global_recall'], rtol=0, atol=1e-14)
            reference_fitted = i.get('condition') == 'reference_fitted_query_independent'
            canonical = folder in ['benchmark-scores', 'inherited-benchmark-scores']
            family = 'reference_refitted' if reference_fitted else 'canonical_benchmark' if canonical else 'frozen_training_support'
            rec = dict(summary=b, family=family, dataset=i['dataset'], model=i.get('model', i.get('method')),
                placement=i.get('placement'), query_role=i['query_role'], query_count=d['query_count'],
                reference_panel=i['reference_panel'], reference_count=d['reference_count'], fit=i['fit'],
                # In the reference-refitted scorer this legacy identity field is
                # the number of refitted references, not coarse training support.
                training_support_rows=None if reference_fitted else i['training_rows'],
                reference_fitted_rows=i['training_rows'] if reference_fitted else None,
                reference_coordinates=d['reference_coordinates'],
                query_ids_sha256=i['query_ids_sha256'], reference_ids_set_sha256=i['reference_ids_set_sha256'],
                retrieval=retrieval, exact_rank_witnesses_passed=d['scalar_ranks_and_top15_passed'],
                source_distance_excess=d.get('source_distance_excess', excess.get((str(p), b['sha256']))))
            tile = ROOT/'tile-scores'/Path(*p.relative_to(ROOT).parts[1:])
            rec['tile'] = linked(tile, 'global_score', b)
            profile = ROOT/'reports/metric-profiles'/p.relative_to(ROOT).parent/'profile.json'
            rec['profile'] = linked(profile, 'summary', b)
            records.append(rec)
    return records


def flatten(rec, density):
    row = {k: rec.get(k) for k in ['family', 'dataset', 'model', 'placement', 'query_role', 'query_count',
        'training_support_rows', 'reference_fitted_rows', 'reference_count', 'reference_panel',
        'query_ids_sha256', 'reference_ids_set_sha256', 'exact_rank_witnesses_passed']}
    row['score_path'] = rec['summary']['path']
    for j, label in enumerate(LABELS):
        row[label] = rec['retrieval']['means'][j]
        row[label+'_zero_fraction'] = rec['retrieval']['zero_fraction'][j]
        row[label+'_p05'] = rec['retrieval']['quantiles'][0][j]
    ex = rec.get('source_distance_excess')
    if ex:
        ex = ex.get('summary', ex)
        for k in ['mean', 'p50', 'p95', 'p99', 'positive_fraction']:
            row['source_excess_'+k] = ex.get(k)
    tile = rec.get('tile')
    if tile:
        row['tile_coverage'] = tile['source_neighbor_coverage']['mean']
        row['tile_loading_mean'] = tile['loaded_references']['mean']
        for j, label in enumerate(LABELS):
            row['tile_'+label] = tile['means'][j]
    row['whole_reference_density_status'] = 'available' if density else 'pending_or_unmeasured'
    if density:
        primary = density['primary']
        row.update(density_path=density['report']['path'], dimension=density['dimension'],
            density_spearman=primary.get('spearman'), density_log_pearson=primary.get('pearson_log'),
            density_eligible_anchors=primary.get('n_anchors'), zero_map_radius_count=density['zero_map_radius_count'])
        audit = density['source_boundary_audit']
        row['source_radius_audit_status'] = 'pending' if audit is None else 'passed' if (
            audit['numerical_tolerance_passed'] and audit['epsilon_masks_identical']) else 'discrepancy'
        if density['shape']:
            sh = density['shape']
            row['duplicate_coordinate_excess_rows'] = sh['geometry']['exact_coordinate_duplicates']['excess_rows']
            row['density_percentile_displacement_median'] = sh['radius_shape']['median_absolute_percentile_displacement']
            row['coordinate_variance_ratio'] = sh['geometry']['smallest_to_largest_variance_ratio']
        tissue = density['mass_corrected_tissue']
        row['fog_mass_correction_status'] = 'available' if tissue else 'pending'
        if tissue:
            row['collapse_dimension_adjusted_ratio'] = tissue['collapse']['dimension_adjusted_ratio']
            for grid in tissue['fog']:
                prefix = 'fog_grid'+str(grid['bins'])
                row[prefix] = grid['fog']
                row[prefix+'_no_occupied_count_can_qualify'] = grid['threshold_cannot_label_any_occupied_bin']
    return row


def qualify():
    b = dict(path='/fixture/a.npy', sha256='same-digest')
    d = dict(reference_count=1000, report={'path': '/fixture/density.json'})
    index = {coordinate_key('corpus-a', b): [d]}
    assert density_matches('corpus-a', [b], 1000, index)[0] == [d]
    assert not density_matches('corpus-b', [b], 1000, index)[0]
    assert not density_matches('corpus-a', [dict(b, path='/fixture/b.npy')], 1000, index)[0]
    assert not density_matches('corpus-a', [b], 500, index)[0]
    whole, components = density_matches('corpus-a', [b, b], 2000, index)
    assert not whole and components == [d, d]
    write(ROOT/'reports/metric-inventory-qualification-v1.json', dict(status='passed',
        dataset_coordinate_path_hash_and_count_required=True, union_component_not_whole_population=True,
        source=bind(Path(__file__)), completed_utc=now()))


def run():
    q = read(ROOT/'reports/metric-inventory-qualification-v1.json')
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    densities, index = density_records()
    scores = score_records(); rows = []
    for rec in scores:
        whole, components = density_matches(rec['dataset'], rec['reference_coordinates'], rec['reference_count'], index)
        assert len(whole) <= 1, rec['summary']['path']
        rec['whole_reference_density'] = whole[0]['report'] if whole else None
        rec['component_density_reports'] = [d['report'] for d in components]
        rows.append(flatten(rec, whole[0] if whole else None))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT/'reports/metric-inventories'/(stamp+'.json')
    result = dict(status='complete', observed_utc=now(), scores=scores, densities=densities,
        score_population_counts=dict(Counter(r['family'] for r in rows)),
        coverage=dict(scores=len(scores), density_maps=len(densities),
            whole_reference_density=sum(r['whole_reference_density'] is not None for r in scores),
            corrected_tissue_maps=sum(d['mass_corrected_tissue'] is not None for d in densities)),
        interpretation='Receipt aggregation, not a replacement for numerical reviews. Every row declares fitted and searched populations. Coordinate path,hash,dataset and count govern whole-reference density joins. Component density is never substituted for union density. Empty fields remain pending or unmeasured. Values are descriptive public-development outcomes; no cross-metric composite or new selection gate.',
        qualification=bind(ROOT/'reports/metric-inventory-qualification-v1.json'), source=bind(Path(__file__)))
    immutable(out, result)
    cp = ROOT/'delivery/metric-comparison-latest.csv'
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with cp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    write(ROOT/'reports/metric-inventory-latest.json', dict(inventory=bind(out), comparison_csv=bind(cp), observed_utc=now()))
    print(json.dumps(dict(path=str(out), csv=str(cp), coverage=result['coverage'], populations=result['score_population_counts'])), flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
