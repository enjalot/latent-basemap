"""Independently replay saved development geometry and coordinate collapse.

Uses the frozen source-distance primitive only to retain the registered FP32
arithmetic. Ranking, metric aggregation and collapse grouping are independent
of report.py and registered_diagnostics.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .source_store import open_verified_store
from .truth import source_distances


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bound(record):
    path = Path(record['path'])
    assert sha(path) == record['sha256'], path
    return path


def array(record):
    return np.load(bound(record), mmap_mode='r', allow_pickle=False)


def binding(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def close(actual, expected):
    assert np.isclose(actual, expected, rtol=0, atol=3e-13), (actual, expected)


def review_execution(value, output_path, job_path):
    """Recover the exact producer source from immutable execution snapshots."""
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    assert job['status'] == 'complete' and job['returncode'] == 0
    job_spec_path = job_path.parent / 'spec.json'
    job_spec = json.loads(job_spec_path.read_text())
    assert hashlib.sha256(json.dumps(job_spec, sort_keys=True).encode()).hexdigest() == job['spec_sha256']
    assert str(Path(value['spec']['path']).resolve()) in job_spec['argv']
    assert str(Path(output_path).resolve()) in job_spec['expected_outputs']
    implementation = value['inputs']['implementation']
    repo = Path(__file__).resolve().parents[2]
    relative = str(Path(implementation['path']).relative_to(repo))
    expected_module = relative.removesuffix('.py').replace('/', '.')
    assert expected_module in job_spec['argv']
    snapshots = []
    names = [relative] + [f'experiments/benchmark_20261019/{name}.py'
                          for name in ('report', 'source_store', 'truth', 'schema')]
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot_path = Path(job[key]['path'])
        snapshot = json.loads(snapshot_path.read_text())
        identity = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
        assert identity == snapshot['identity_sha256'] == job[key]['identity_sha256']
        files = snapshot['files']
        assert files[relative] == implementation['sha256']
        retained = {}
        for name in names:
            digest = files[name]
            object_path = Path(snapshot['object_directory']) / digest
            assert sha(object_path) == digest
            retained[name] = binding(object_path)
        snapshots.append({'manifest': binding(snapshot_path), 'retained_sources': retained})
    assert snapshots[0]['retained_sources'] == snapshots[1]['retained_sources']
    return {'job': binding(job_path), 'job_spec': binding(job_spec_path),
            'producer_dependencies_unchanged': True, 'snapshots': snapshots,
            'other_source_changes': job['source_files_changed_during_job']}


def review_bindings(value, execution=None):
    """Normalize the two receipt formats and independently bind their populations."""
    assert value['schema'] in {'benchmark-registered-geometry-collapse-v1',
                               'benchmark-registered-geometry-collapse-v2'}
    spec = json.loads(bound(value['spec']).read_text())
    normalized = dict(spec)
    inputs = value['inputs']
    for name, record in inputs.items():
        if name == 'implementation' and execution is not None:
            continue  # Exact bytes were checked in both producer snapshots.
        bound(record)
    for name in ('role_manifest', 'role_audit', 'diagnostics_registration',
                 'fit_receipt', 'fit_review'):
        if value['schema'].endswith('-v1'):
            record = {'path': spec[name + '_path'], 'sha256': spec[name + '_sha256']}
            assert inputs[name + '_path'] == record
        else:
            record = spec[name]
            assert inputs[name] == record
        normalized[name + '_path'] = str(bound(record))
    assert sha(normalized['diagnostics_registration_path']) == (
        '1ff4c0b78de98c951959402eda7c0c8356b307d6b3e91280e62901eb20bd1f23')
    manifest = json.loads(Path(normalized['role_manifest_path']).read_text())
    audit = json.loads(Path(normalized['role_audit_path']).read_text())
    fit = json.loads(Path(normalized['fit_receipt_path']).read_text())
    fit_review = json.loads(Path(normalized['fit_review_path']).read_text())
    assert fit['status'] == 'complete' and fit_review['status'] == 'passed'
    assert not fit_review['failures']
    assert fit_review['fit_receipt'] == binding(normalized['fit_receipt_path'])
    assert fit_review['role_audit'] == binding(normalized['role_audit_path'])
    assert audit['status'] == 'passed' and not audit['failures']
    assert audit['manifest_sha256'] == sha(normalized['role_manifest_path'])
    assert manifest['manifest_id'] == audit['manifest_id'] == spec['role_manifest_id']
    assert value['dataset_id'] == spec['dataset_id'] == manifest['dataset_id']
    assert value['method'] == spec['method']
    assert value['training_rows'] == spec['training_rows']
    assert value['source_metric'] == spec['source_metric']
    assert str(manifest['source']['metric']).lower().startswith(spec['source_metric'])
    sizes = {524288: '512k', 2000000: '2m', 4000000: '4m'}
    n = int(spec['training_rows'])
    assert n in sizes and spec['method'] in {'N2', 'N3', 'U2-d', 'U2-n60', 'U3-d'}
    assert spec['map_dimensions'] == (3 if spec['method'] in {'N3', 'U3-d'} else 2)
    assert spec['map_dimensions'] != 3 or n == 2000000
    train_role = 'train_' + sizes[n]
    assert manifest['role_sizes'][train_role] == n
    projection_roles = [r for r, count in manifest['role_sizes'].items()
                        if r.startswith('proj_') and count == 2 * n]
    assert len(projection_roles) == 1
    projection_role = projection_roles[0]
    expected_panels = [(f'ref-train-{sizes[n]}', [train_role]),
                       ('ref_heldout_1000000', ['ref_heldout']),
                       ('train_union_proj_3x', [train_role, projection_role])]
    assert [(p['panel'], p['roles']) for p in value['collapse']] == expected_panels
    assert manifest['role_sizes']['ref_heldout'] == 1000000
    expected_roles = {'dev_queries', train_role, 'ref_heldout', projection_role}
    projection = None
    if spec['method'].startswith('U'):
        assert value['schema'].endswith('-v2')
        assert inputs['projection_receipt'] == spec['projection_receipt']
        projection = json.loads(bound(spec['projection_receipt']).read_text())
        assert projection['fit_receipt_path'] == normalized['fit_receipt_path']
        assert projection['fit_receipt_sha256'] == sha(normalized['fit_receipt_path'])
        assert projection['role_manifest_id'] == manifest['manifest_id']
        assert projection['role_manifest_sha256'] == sha(normalized['role_manifest_path'])
        assert projection['saved_train_coordinates']['unchanged_after_insertion']
        assert projection['insertion_batch_permutation_qualification']['passed']
    def model_coordinates(role):
        key = ('train' if role == train_role else 'projection' if role == projection_role else role)
        if projection is not None and role != train_role:
            record = projection['projection_roles'][key]
        else:
            record = (fit.get('inference_roles', {}).get(key, {}).get('coordinates')
                      or fit.get('coordinates', {}).get(key))
        assert record is not None
        return {'path': str(Path(record['path']).resolve()), 'sha256': record['sha256']}
    assert value['role_bindings']['dev_coordinates'] == model_coordinates('dev_queries')
    for panel in value['collapse']:
        rb = panel['result']['registration_binding']
        assert rb['registration_sha256'] == sha(normalized['diagnostics_registration_path'])
        assert rb['panel'] == panel['panel']
        for item in rb['role_inputs']:
            assert item['role'] in expected_roles - {'dev_queries'}
            assert item['coordinates'] == model_coordinates(item['role'])
    if value['schema'].endswith('-v2'):
        assert set(value['role_bindings']['roles']) == set(spec['coordinates']) == expected_roles
        assert inputs['coordinate_review'] == spec['coordinate_review']
        coordinates_review = json.loads(bound(inputs['coordinate_review']).read_text())
        assert coordinates_review['status'] == 'passed' and not coordinates_review.get('failures')
        assert coordinates_review['source_vectors_read'] is False
        for role, item in value['role_bindings']['roles'].items():
            assert item['coordinates'] == model_coordinates(role)
            assert item['coordinates'] == {k: spec['coordinates'][role][k] for k in ('path', 'sha256')}
    return normalized, manifest, audit


def review(path, job_path=None):
    value = json.loads(Path(path).read_text())
    assert value['status'] == 'complete' and not value['test_role_accessed']
    execution = review_execution(value, path, job_path) if job_path is not None else None
    spec, manifest, audit = review_bindings(value, execution)
    assert manifest['manifest_id'] == value['role_bindings']['manifest_id']
    registration = json.loads(Path(spec['diagnostics_registration_path']).read_text())
    manifest_dir = Path(spec['role_manifest_path']).parent
    def manifest_binding(section, hashes, name):
        p = Path(manifest[section][name])
        p = p if p.is_absolute() else manifest_dir / p
        return {'path': str(p.resolve()), 'sha256': manifest[hashes][name]}
    role = value['role_bindings']
    assert role['query_selector'] == manifest_binding('role_arrays', 'role_array_sha256', 'dev_queries')
    assert role['query_ids'] == manifest_binding('role_id_arrays', 'role_id_sha256', 'dev_queries')
    source = array(role['source_vectors'])
    coords = array(role['dev_coordinates'])
    ids = array(role['query_ids'])
    selectors = array(role['query_selector'])
    n = len(ids)
    assert n == 4096 and source.shape[0] == n and coords.shape == (n, spec['map_dimensions'])
    assert coords.dtype == np.float32 and len(np.unique(ids)) == n
    store = open_verified_store(manifest['source'])
    try:
        actual_source = store.read_rows(np.asarray(selectors, dtype=np.int64), dtype=store.dtype)
        assert np.array_equal(actual_source, source)
        assert actual_source.dtype == source.dtype == np.dtype(value['source_dtype'])
        assert store.identity == value['source_store_identity']
    finally:
        store.release()
    del actual_source

    geometry = value['geometry']
    gb = geometry['registration_binding']
    assert gb['registration_sha256'] == sha(spec['diagnostics_registration_path'])
    assert gb['panel'] == registration['bounded_geometry']['panel']
    assert gb['artifact_sha256'] == {
        'query_source': role['source_vectors']['sha256'], 'reference_source': role['source_vectors']['sha256'],
        'query_map': role['dev_coordinates']['sha256'], 'reference_map': role['dev_coordinates']['sha256'],
        'query_ids': role['query_ids']['sha256'], 'reference_ids': role['query_ids']['sha256']}
    assert geometry['query_count'] == geometry['reference_count'] == n
    assert geometry['query_reference_ids_same_set']
    assert geometry['rank_tie_policy'] == 'distance-then-canonical-stable-ID'
    assert geometry['query_ids_sha256'] == hashlib.sha256(ids.tobytes()).hexdigest()
    assert geometry['reference_ids_set_sha256'] == hashlib.sha256(np.sort(ids).tobytes()).hexdigest()
    ks = registration['bounded_geometry']['k_values']
    assert geometry['k_values'] == ks
    total_overlap = np.zeros(len(ks), dtype=np.int64)
    trust_penalty = np.zeros(len(ks), dtype=np.int64)
    continuity_penalty = np.zeros(len(ks), dtype=np.int64)
    source_ties = np.zeros((n, len(ks)), dtype=np.int64)
    map_ties = np.zeros_like(source_ties)
    coords64 = np.asarray(coords, dtype=np.float64)
    for q in range(n):
        selected = np.arange(n)[ids != ids[q]]
        source_d = source_distances(source[q], source[selected], spec['source_metric'])
        delta = coords64[selected] - coords64[q]
        map_d = delta[:, 0] * delta[:, 0]
        for d in range(1, delta.shape[1]):
            map_d = map_d + delta[:, d] * delta[:, d]
        source_order = np.lexsort((ids[selected], source_d))
        map_order = np.lexsort((ids[selected], map_d))
        source_rank = np.argsort(source_order) + 1
        map_rank = np.argsort(map_order) + 1
        for j, k in enumerate(ks):
            s, m = source_order[:k], map_order[:k]
            total_overlap[j] += np.intersect1d(s, m, assume_unique=True).size
            intruders = np.setdiff1d(m, s, assume_unique=True)
            missing = np.setdiff1d(s, m, assume_unique=True)
            trust_penalty[j] += np.sum(source_rank[intruders] - k)
            continuity_penalty[j] += np.sum(map_rank[missing] - k)
            source_ties[q, j] = np.count_nonzero(source_d == source_d[source_order[k - 1]])
            map_ties[q, j] = np.count_nonzero(map_d == map_d[map_order[k - 1]])
    assert np.array_equal(source_ties, geometry['source_boundary_tie_counts'])
    assert np.array_equal(map_ties, geometry['map_boundary_tie_counts'])
    for j, k in enumerate(ks):
        qnx = total_overlap[j] / (n * k)
        denominator = n * k * (2 * n - 3 * k - 1)
        expected = {
            'trustworthiness': 1 - 2 * trust_penalty[j] / denominator,
            'continuity': 1 - 2 * continuity_penalty[j] / denominator,
            'Q_NX': qnx,
            'R_NX': ((n - 1) * qnx - k) / (n - 1 - k),
            'query_mean_neighbor_overlap': qnx,
            'source_boundary_tie_query_fraction': np.mean(source_ties[:, j] > 1),
            'map_boundary_tie_query_fraction': np.mean(map_ties[:, j] > 1),
            'source_mean_boundary_tie_count': np.mean(source_ties[:, j]),
            'map_mean_boundary_tie_count': np.mean(map_ties[:, j]),
        }
        for name, scalar in expected.items():
            close(geometry['metrics'][str(k)][name], scalar)

    digests = array(role['vector_digests'])
    collapse_checks = []
    for panel in value['collapse']:
        result = panel['result']
        pieces = result['registration_binding']['role_inputs']
        assert [piece['role'] for piece in pieces] == panel['roles']
        for piece in pieces:
            assert piece['selector'] == manifest_binding('role_arrays', 'role_array_sha256', piece['role'])
            assert piece['ids'] == manifest_binding('role_id_arrays', 'role_id_sha256', piece['role'])
        xy = np.concatenate([array(x['coordinates']) for x in pieces])
        stable_ids = np.concatenate([array(x['ids']) for x in pieces])
        original = np.concatenate([digests[array(x['selector'])] for x in pieces])
        assert xy.dtype == np.float32 and np.isfinite(xy).all()
        assert len(np.unique(stable_ids)) == len(stable_ids)
        unique, inverse, counts = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
        grouped_order = np.argsort(inverse, kind='stable')
        offsets = np.r_[0, np.cumsum(counts)]
        expected_groups = {}
        for group in np.flatnonzero(counts > 1):
            members = grouped_order[offsets[group]:offsets[group + 1]]
            distinct = len(np.unique(original[members]))
            if distinct > 1:
                key = tuple(sorted(map(int, stable_ids[members])))
                expected_groups[key] = (unique[group], distinct)
        assert result['coordinate_rows'] == len(xy)
        assert result['collapsed_groups'] == len(expected_groups)
        assert result['affected_rows'] == sum(map(len, expected_groups))
        assert result['largest_group'] == max(map(len, expected_groups), default=0)
        assert len(result['groups']) == len(expected_groups)
        for group in result['groups']:
            key = tuple(sorted(group['stable_ids']))
            coordinate, count = expected_groups.pop(key)
            assert np.array_equal(coordinate, group['coordinate'])
            assert group['rows'] == len(key) and group['distinct_source_vector_digests'] == count
        assert not expected_groups
        collapse_checks.append({'panel': panel['panel'], 'rows': len(xy),
                                'collapsed_groups': result['collapsed_groups']})
    return {'input': binding(path), 'dataset_id': value['dataset_id'],
            'method': value['method'], 'training_rows': value['training_rows'],
            'execution_review': execution,
            'geometry_queries_replayed': n, 'geometry_K_values': ks,
            'source_query_vectors_bit_exact': True,
            'collapse_panels': collapse_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', required=True)
    parser.add_argument('--execution-job', action='append')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    jobs = args.execution_job or [None] * len(args.input)
    assert len(jobs) == len(args.input)
    output = Path(args.output)
    assert not output.exists()
    result = {'schema': 'benchmark-diagnostics-manager-review-v1',
              'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'passed', 'failures': [], 'test_queries_opened': False,
              'implementation': binding(__file__),
              'numerical_policy': 'Frozen FP32 source distance primitive; independent rank inverses, set-difference penalties, aggregated formulas and np.unique collapse grouping.',
              'reviews': [review(path, job) for path, job in zip(args.input, jobs)]}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(output), 'sha256': sha(output), 'status': result['status']}))


if __name__ == '__main__':
    main()
