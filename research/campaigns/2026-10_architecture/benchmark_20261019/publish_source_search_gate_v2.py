"""Manager publication of test insertion-neighbor searches from qualified searches.

Only manifests, receipts, ordered identities and opaque training-file hashes
are reviewed here. Query source values are opened later by the gated consumer.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .projection_search import audit_manifest, derive_source_search_gate_artifacts
from .test_gate import require_test_gate


def publish(root, request_path, output):
    if output.exists():
        raise FileExistsError(output)
    repo = Path(__file__).resolve().parents[2]
    request = read(request_path)
    checked = {}

    def verify(item):
        path = Path(item['path']).resolve()
        checked[str(path)] = sha(path)
        assert checked[str(path)] == item['sha256'], str(path)
        return path

    for name in ('role_manifest', 'role_audit', 'base_search_spec',
                 'base_search_receipt', 'base_search_job'):
        verify(request[name])
    manifest_path = Path(request['role_manifest']['path']).resolve()
    manifest = read(manifest_path)
    audit = read(request['role_audit']['path'])
    assert audit['status'] == 'passed' and not audit['failures']
    assert audit['manifest_sha256'] == request['role_manifest']['sha256']
    assert audit['manifest_id'] == manifest['manifest_id']
    dataset, n = request['dataset'], request['training_size']
    assert dataset == manifest['dataset_id']
    size = {524288: '512k', 2000000: '2m', 4000000: '4m'}[n]
    freeze_path = root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    freeze = read(freeze_path)
    assert {'dataset': dataset, 'method': 'U2-d', 'training_size': n} in freeze['cells']
    base = read(request['base_search_spec']['path'])
    receipt = read(request['base_search_receipt']['path'])
    job = read(request['base_search_job']['path'])
    assert receipt['status'] == 'complete' and job['returncode'] == 0
    reconciliation = None
    if job['status'] != 'complete':
        # One retained execution succeeded but its scheduler expected the
        # wrong receipt basename. Only the independently reviewed, immutable
        # reconciliation is eligible; a failed executable is never eligible.
        item = request['base_search_reconciliation']
        assert item['sha256'] == '4d05658bd9f9901239f12b3f1a30b08ac7547c6e05f7bd9914621c4607225fd7'
        rp = verify(item)
        reconciliation = read(rp)
        assert reconciliation['schema'] == 'benchmark-scheduler-output-reconciliation-v1'
        assert reconciliation['status'] == 'passed'
        assert reconciliation['scheduler_receipt'] == request['base_search_job']
        assert reconciliation['accepted_artifact'] == request['base_search_receipt']
        assert reconciliation['role_audit'] == request['role_audit']
        assert job['status'] == 'failed'
        wrong = str(Path(base['output_dir']).resolve()/'source_search_receipt.json')
        assert job['expected_outputs'] == [wrong]
        assert job['reason'] == f"exit_code=0, missing_outputs={[wrong]!r}"
        assert not Path(wrong).exists()
        for key in ('all_neighbor_rows_shape_unique_in_range_finite_sorted',
                    'all_three_retained_exact_sample_recall_gates_pass',
                    'ordered_ids_and_physical_read_orders_match_audited_roles',
                    'scheduler_failure_retained', 'no_alias_or_rerun_created'):
            assert reconciliation[key] is True
        assert reconciliation['test_vectors_read'] is False
        assert reconciliation['unchanged_execution_code_sha256'] == receipt['code_sha256']
        for artifact in reconciliation['verified_output_artifacts']:
            assert Path(artifact['path']).stat().st_size == artifact['bytes']
            verify(artifact)
        verify(reconciliation['reference_gather_payload_verified'])
    job_spec = read(root/'jobs'/job['id']/'spec.json')
    assert job['spec_sha256'] == hashlib.sha256(json.dumps(job_spec, sort_keys=True).encode()).hexdigest()
    if request.get('base_search_job_spec'):
        assert read(verify(request['base_search_job_spec'])) == job_spec
    target_spec = str(Path(request['base_search_spec']['path']).resolve())
    assert job_spec['argv'] in ([
        '/data/latent-basemap/cuml-env/bin/python', '-m',
        'experiments.benchmark_20261019.projection_search', target_spec], [
        '/data/latent-basemap/cuml-env/bin/python',
        str(repo/'experiments/benchmark_20261019/projection_search.py'), target_spec])
    if reconciliation is None:
        assert str(Path(request['base_search_receipt']['path']).resolve()) in job['expected_outputs']
    assert Path(base['output_dir']).resolve()/'search_receipt.json' == Path(request['base_search_receipt']['path']).resolve()
    assert receipt['dataset'] == base['dataset']
    for key, expected in (('role_manifest_id', manifest['manifest_id']),
                          ('role_manifest_sha256', request['role_manifest']['sha256'])):
        assert receipt[key] == base[key] == expected
    assert Path(base['role_manifest_path']).resolve() == manifest_path
    assert base['roles']['train']['rows'] == receipt['reference_rows'] == n
    assert base['roles']['train']['manifest_role'] == 'train_'+size
    assert set(base['query_roles']) == set(receipt['role_names']) == {'dev_queries', 'ref_heldout', 'projection'}
    assert 'test_queries' not in base['roles'] and receipt.get('test_gate') is None
    recipe = {'audit_queries': 128, 'audit_seed': 20261019,
              'build_algo': 'nn_descent', 'candidate_count': 128,
              'gate_mean_recall': .95, 'gate_p10_recall': .9,
              'graph_degree': 64, 'intermediate_graph_degree': 128,
              'itopk_size': 256, 'nn_descent_niter': 20,
              'query_batch_rows': 128, 'search_width': 8}
    for key, value in recipe.items():
        assert base[key] == value, key
    for role, value in receipt['query_results'].items():
        qualification = value['exact_sample_audit']
        assert qualification == receipt['exact_sample_audit'][role]
        assert qualification['queries'] == 128 and qualification['gate']['passed'] is True
        assert qualification['mean_recall_at_15'] >= .95 and qualification['p10_recall_at_15'] >= .9
        assert qualification['fractional_boundary_ties'] is True
        assert value['query_rows'] == base['roles'][role]['rows']
    # Only dependencies actually used by the public-role search must be
    # unchanged throughout that execution and match the current implementation.
    core = [repo/'experiments/benchmark_20261019'/(name+'.py') for name in
            ('projection_search', 'native_fit', 'source_store', 'schema')]
    core.append(repo/'basemap/run_controller.py')
    before = read(job['source_snapshot_before']['path'])['files']
    after = read(job['source_snapshot_after']['path'])['files']
    reviewed_changes = {
        'experiments/benchmark_20261019/projection_search.py': (
            'b25151f696ec7dc3c9bcf198dba6a32a725b452f7d3c9e0efbb04e6748b734c0',
            'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa',
            'Root reviewed retained source diff: adds actual-input gate binding only; public-role search numerics unchanged.'),
        'experiments/benchmark_20261019/schema.py': (
            'efb641b7ac7bda702d547aef42407e1b8d5e178495fb606f0dbbdd3f038c273c',
            'a89326fe58dee2bd66d8012c8f5e844107fe0ff6d61bedd9812755587266893c',
            'Root reviewed retained source diff: adds the exact audited Wiki partial-role contract; no numeric search change.'),
    }
    applied_changes = {}
    for path in core:
        name = str(path.relative_to(repo))
        assert before[name] == after[name], name
        if before[name] != sha(path):
            old, new, reason = reviewed_changes[name]
            assert (before[name], sha(path)) == (old, new), name
            assert sha(root/'code/objects'/old) == old
            applied_changes[name] = {'before': old, 'current': new, 'review': reason}
    assert receipt['code_sha256'] == before[str(core[0].relative_to(repo))]
    spec = deepcopy(base)
    context = {'scope': 'shared_train_support_for_registered_'+size+'_methods', 'training_size': n}
    spec.update(dataset=dataset, query_roles=['test_queries'],
                output_dir=str(root/'test-source-search-v2'/(dataset+'-'+size)),
                test_gate_context=context)
    assert not Path(spec['output_dir']).exists()
    artifacts = derive_source_search_gate_artifacts(spec)
    contract = audit_manifest(spec)
    assert contract['role_manifest_id'] == manifest['manifest_id']
    assert receipt['reference_identity']['ids_sha256'] == manifest['role_id_sha256']['train_'+size]
    assert receipt['reference_identity']['store_rows_sha256'] == manifest['role_array_sha256']['train_'+size]
    code = [binding(path) for path in core]
    code += [binding(repo/'experiments/benchmark_20261019'/(name+'.py'))
             for name in ('gated_test_inference', 'test_gate')]
    def role_binding(section):
        path = Path(manifest[section]['test_queries'])
        return binding(path if path.is_absolute() else manifest_path.parent/path)
    grant = {'id': request['operation_id'], 'purpose': 'source_search',
             'dataset': dataset, 'context': context,
             'role_manifest': request['role_manifest'], 'role_audit': request['role_audit'],
             'query_selector': role_binding('role_arrays'), 'query_ids': role_binding('role_id_arrays'),
             'artifacts': {key: binding(path) for key, path in artifacts.items()}, 'code': code}
    output.mkdir(parents=True)
    review = {'status': 'passed', 'failures': [], 'request': binding(request_path),
              'checked_files': checked, 'reference_count': n, 'search_recipe': recipe,
              'public_role_search_qualifications': receipt['exact_sample_audit'],
              'execution': request['base_search_job'],
              'execution_reconciliation': request.get('base_search_reconciliation') if reconciliation else None,
              'reviewed_code_transitions': applied_changes,
              'unrelated_source_changes': job['source_files_changed_during_job'],
              'test_query_vectors_read': False, 'quality_outcomes_used_for_selection': False,
              'reviewer': binding(__file__)}
    write(output/'input-review.json', review)
    gate = {'schema': 'benchmark-sealed-test-gate-v1', 'status': 'authorized', 'issued_by': '/root',
            'issued_utc': datetime.now(timezone.utc).isoformat(), 'stage': 'frozen_evaluation',
            'policy': {'prior_sealed_roles_remain_excluded': True,
                       'no_recipe_selection_from_test': True, 'report_all_registered_completed': True},
            'freeze': binding(freeze_path), 'request': binding(request_path),
            'manager_input_review': binding(output/'input-review.json'),
            'scope': 'Approximate insertion neighbors; exact source truth is a separate operation.',
            'grants': [grant], 'publisher': binding(__file__)}
    gate_path = output/'gate.json'; write(gate_path, gate)
    spec.update(test_gate_path=str(gate_path), test_gate_sha256=sha(gate_path), test_gate_grant=grant['id'])
    preflight = require_test_gate(spec, purpose='source_search', dataset=dataset,
        role_manifest_path=manifest_path, context=context, artifacts=artifacts)
    spec_path = output/'search.spec.json'; write(spec_path, spec)
    job = {'id': grant['id'], 'argv': ['/data/latent-basemap/cuml-env/bin/python', '-m',
           'experiments.benchmark_20261019.projection_search', str(spec_path)],
           'threads': 4, 'memory_gib': 12, 'disk_gib': .2, 'seconds': 300,
           'gpu': True, 'is_fit': False,
           'expected_outputs': [str(Path(spec['output_dir'])/'search_receipt.json')]}
    write(output/'search.job.json', job)
    publication = {'status': 'published', 'gate': binding(gate_path),
                   'job': binding(output/'search.job.json'),
                   'input_review': binding(output/'input-review.json'),
                   'consumer_metadata_preflight': preflight, 'test_query_vectors_read': False}
    write(output/'publication.json', publication)
    return publication


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'request', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.root.resolve(), args.request.resolve(), args.output.resolve())))
