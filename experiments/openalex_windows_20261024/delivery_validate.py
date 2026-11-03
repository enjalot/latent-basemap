"""Validate the final artifact bundle without rerunning or selecting experiments."""
from .common import *
from datetime import datetime
import re
import numpy as np


def checked(binding):
    assert bind(binding['path']) == binding, binding['path']
    return Path(binding['path'])


def run():
    out = ROOT/'reports/final-delivery-validation-v1.json'
    assert not out.exists()
    inventory = read(ROOT/'reports/final-campaign-inventory.json')
    audit = read(ROOT/'reports/final-source-snapshot-audit.json')
    catalog = read(ROOT/'delivery/final-rounds.json')
    assert inventory['status'] == 'complete' and not inventory['completed_expected_outputs_missing']
    assert audit['status'] == 'passed' and not audit['unresolved']
    assert [r['round'] for r in catalog['rounds']] == list(range(1, 63))
    assert all(r['unusual_idea']['name'] for r in catalog['rounds'])
    caps = inventory['caps']
    assert inventory['conservatively_charged_cpu_core_hours'] < caps['cpu_core_hours_cap']
    assert inventory['gpu_stage_hours'] < caps['gpu_stage_hours_cap']
    assert inventory['campaign_allocated_bytes'] < caps['new_disk_bytes_cap']

    bundles = []
    for name, count, size in [('joint-8m-tiles-v1', 8000000, 56),
                              ('reference-8m-tiles-v1', 8000000, 24),
                              ('hierarchy-source10-10m-v1', 10000000, 40)]:
        folder = ROOT/'delivery'/name
        manifest_path = folder/'manifest.json'
        m = read(manifest_path)
        assert m['status'] == 'complete' and m['byte_order'] == 'little'
        assert len(m['tiles']) == 512
        points = payload = 0
        ancestors = set()
        for tile in m['tiles']:
            n = tile.get('points', tile.get('rows'))
            if isinstance(tile['file'], dict):
                path = checked(tile['file'])
            else:
                path = folder/tile['file']
                assert sha(path) == tile['sha256'], str(path)
            assert path.stat().st_size == tile['bytes'] == n*size
            points += n
            payload += tile['bytes']
            ancestors.add(tile['ancestor'])
        assert points == count and payload == count*size
        assert ancestors == set(range(256))
        if 'geometry' in m:
            nodes = m['geometry']['nodes']
            assert nodes[0]['population'] == count
            leaves = {node['leaf_owner']: node['population'] for node in nodes if node['leaf_owner'] is not None}
            assert leaves == {tile['tile']: tile['points'] for tile in m['tiles']}
            for node in nodes:
                if node['leaf_owner'] is None:
                    assert node['population'] == sum(nodes[i]['population'] for i in node['children'])
            assert m['all_256_ancestors_preserved'] and m['all_exported_coordinates_replayed_bitwise']
            assert m['no_float32_rounding']
        else:
            assert m['all_child_and_parent_owners_replayed'] and m['area_partition_replayed']
            assert m['exact_binary_roundtrip_all_10000000'] and m['source_offsets_preserved_float64']
        bundles.append(dict(manifest=bind(manifest_path), tiles=512, rows=count,
                            reference_payload_bytes=payload, every_tile_hash_replayed=True))

    folder = ROOT/'delivery/reference-8m-tiles-v1'
    m = read(folder/'manifest.json')
    qfile = folder/m['query_file']['file']
    assert sha(qfile) == m['query_file']['sha256']
    assert qfile.stat().st_size == m['query_file']['bytes'] == 4096*64
    dtype = np.dtype([('stable_id','<i8'),('tile','<i4'),('reserved','<u4'),
                      ('source_xy','<f8',(2,)),('loss_xy','<f8',(2,)),('geometry_xy','<f8',(2,))])
    q = np.fromfile(qfile, dtype=dtype)
    p = read(checked(m['partition']))
    expected_ids = np.load(checked(p['source_roles']['dev_queries']['ids']))
    np.testing.assert_array_equal(q['stable_id'], expected_ids)
    np.testing.assert_array_equal(q['tile'], np.load(checked(p['owner']))[8000000:])
    assert not q['reserved'].any()
    for field, binding in m['placements'].items():
        placement = read(checked(binding))
        assert placement['fit'] == m['fit'] and placement['bitwise_independent_requests']
        np.testing.assert_array_equal(q[field], np.load(checked(placement['coordinates'])))
    reference_fit = read(checked(m['fit']))
    assert not reference_fit['all_evaluated_queries_fitted'] and not reference_fit['query_interactions']
    reference_score = read(checked(m['scores']['geometry_xy']))
    assert reference_score['identity']['condition'] == 'reference_fitted_query_independent'
    assert reference_score['identity']['fit'] == m['fit']
    assert not reference_score['all_evaluated_queries_fitted'] and not reference_score['sealed_test_opened']

    joint_manifest = read(ROOT/'delivery/joint-8m-tiles-v1/manifest.json')
    joint_fit = read(checked(joint_manifest['selected_fit']))
    joint_score = read(checked(joint_manifest['selected_score']))
    assert joint_score['identity']['fit'] == joint_manifest['selected_fit']
    assert joint_fit['all_evaluated_queries_fitted'] and joint_score['all_evaluated_queries_fitted']
    assert joint_manifest['query_rows_participating_in_joint_fits'] == 4096
    assert joint_manifest['query_rows_exported'] == 0 and not joint_score['sealed_test_opened']
    assert joint_score['global_recall'][0] > .27
    assert .2644 < reference_score['global_recall'][0] < .2645

    documents = [ROOT/'delivery/final-report.md',
                 REPO/'experiments/openalex_windows_20261024/README.md']
    documents += [ROOT/'delivery'/name/'README.md' for name in
                  ['joint-8m-tiles-v1','reference-8m-tiles-v1','hierarchy-source10-10m-v1']]
    links = []
    for document in documents:
        assert document.exists()
        for target in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)', document.read_text()):
            target = target.strip('<>')
            if target.startswith(('http:', 'https:', '#', 'mailto:')):
                continue
            path = Path(target.split('#')[0])
            if not path.is_absolute():
                path = document.parent/path
            assert path.exists(), (str(document), target)
            links.append(dict(document=str(document), target=str(path)))
    figures = []
    for stem in ['frontier-v6','hierarchy-frontier-v2','joint-hierarchy-frontier-v1']:
        for suffix in ['png','svg','pdf','csv']:
            path = ROOT/'delivery'/f'{stem}.{suffix}'
            assert path.exists() and path.stat().st_size > 0
            figures.append(bind(path))

    cutoff = datetime.fromisoformat(read(ROOT/'campaign.json')['new_fit_cutoff_utc'])
    fit_receipts = []
    metadata_jobs = {'final-round-catalog','final-source-audit','final-campaign-inventory',
                     'final-report','final-delivery-validation'}
    for item_path in (ROOT/'queue').glob('*.json'):
        item = read(item_path)
        spec = read(checked(item['job']))
        receipt_path = ROOT/'jobs'/item['id']/'receipt.json'
        if not receipt_path.exists():
            assert item['id'] in metadata_jobs or (ROOT/'queue-cancelled'/item_path.name).exists(), item['id']
            continue
        receipt = read(receipt_path)
        if spec['is_fit']:
            assert datetime.fromisoformat(receipt['started_utc']) < cutoff
            assert datetime.fromisoformat(receipt['ended_utc']) <= cutoff
            fit_receipts.append(bind(receipt_path))
    write(out, dict(status='passed', completed_utc=now(), source=bind(Path(__file__)),
        inventory=bind(ROOT/'reports/final-campaign-inventory.json'),
        source_audit=bind(ROOT/'reports/final-source-snapshot-audit.json'),
        round_catalog=bind(ROOT/'delivery/final-rounds.json'), registered_rounds=62,
        bundles=bundles, query_layer=dict(binding=bind(qfile), source_role_ids_replayed=True,
            all_coordinate_fields_replayed=True, queries_excluded_from_reference_fitting=True),
        primary_joint_score=joint_manifest['selected_score'], independent_query_score=m['scores']['geometry_xy'],
        conditions_checked_separately=True, protected_test_roles_opened=False,
        documents=[bind(p) for p in documents], checked_local_links=links, figures=figures,
        all_executed_global_fits_ended_before_cutoff=True, global_fit_receipts=fit_receipts,
        no_unfinished_scientific_queue_items=True, resource_snapshot_within_all_caps=True))
    print('FINAL DELIVERY VALIDATION PASSED', len(links), 'local links', len(fit_receipts), 'fit receipts', flush=True)


if __name__ == '__main__':
    run()
