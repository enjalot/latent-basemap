"""Review the registered original Wikipedia4M/1M public panels;12M unavailable."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import _validate_truth
from .publish_first_test_gate import binding, read, sha, write


def review(root, request_path, output):
    assert not output.exists()
    request = read(request_path)
    repo = Path(__file__).resolve().parents[2]
    checked = []
    for entry in request['jobs']:
        for key in ('admission', 'job_spec', 'job_receipt', 'truth_receipt'):
            assert binding(entry[key]['path']) == entry[key]
        admission = read(entry['admission']['path'])
        spec = read(entry['job_spec']['path'])
        execution = read(entry['job_receipt']['path'])
        receipt = read(entry['truth_receipt']['path'])
        assert admission['status'] == 'admitted' and not admission['failures']
        admitted = [j for j in admission['jobs'] if j['job'] == entry['job_spec']]
        assert len(admitted) == 1
        admitted = admitted[0]
        n = int(admitted['reference_populations'][0])
        assert n == 4000000
        assert admitted['dataset'] == 'minilm-wikipedia-en'
        assert binding(admission['registration']['path']) == admission['registration']
        scope = read(admission['registration']['path'])
        assert scope['status'] == 'registered' and scope['dataset'] == admitted['dataset']
        assert scope['training_rows'] == n and scope['role_manifest'] == admitted['manifest']
        assert scope['role_audit'] == admitted['role_audit']
        assert scope['original_12m_union_panel'] == 'Structurally unavailable: projection8M family-disjoint allocation short364962 rows. No original role replacement.'
        assert admitted['reference_populations'] == [n, 1000000]
        actual_panels = [spec['argv'][i+1] for i, value in enumerate(spec['argv'])
                         if value == '--reference-panel']
        expected_scale = {2000000: '2m', 4000000: '4m'}[n]
        assert actual_panels == ['ref-train-' + expected_scale, 'ref-heldout']
        scale = {2000000: '2m', 4000000: '4m'}[n]
        projection_role = {2000000: 'proj_4m', 4000000: 'proj_8m'}[n]
        assert execution['status'] == 'complete' and execution['returncode'] == 0
        assert execution['id'] == spec['id']
        assert execution['spec_sha256'] == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        assert read(Path(entry['job_receipt']['path']).parent / 'spec.json') == spec
        assert str(entry['truth_receipt']['path']) in execution['expected_outputs'] == spec['expected_outputs']
        assert spec['gpu'] is True and spec['threads'] == 4 and not spec['is_fit']
        assert execution['wall_seconds'] <= spec['seconds']
        assert execution['peak_sampled_rss_bytes'] <= spec['memory_gib'] * 1024**3
        assert receipt['schema'] == 'benchmark-density-truth-build-v2'
        assert receipt['dataset_id'] == admitted['dataset']
        assert receipt['metric'] == 'cosine' and receipt['k'] == 15
        assert receipt['test_vectors_opened'] is False and receipt['test_gate_receipts'] == {}
        assert receipt['query_role'] == admitted['query_role']
        assert binding(admitted['manifest']['path']) == admitted['manifest']
        manifest_path = Path(admitted['manifest']['path'])
        manifest = read(manifest_path)
        assert receipt['manifest_file_sha256'] == admitted['manifest']['sha256']
        assert receipt['manifest_id'] == manifest['manifest_id']
        assert binding(admitted['role_audit']['path']) == admitted['role_audit']
        audit = read(admitted['role_audit']['path'])
        assert audit['status'] == 'passed' and not audit['failures']
        assert audit['missing_roles'] == ['proj_8m'] and 'proj_8m' not in manifest['role_id_arrays']
        assert audit['manifest_sha256'] == admitted['manifest']['sha256']
        config = receipt['config']
        assert config['query_batch'] == 128 and config['reference_chunk_rows'] == 262144
        assert config['audit_query_count'] == config['global_audit_query_count'] == 4
        assert config['query_role'] == receipt['query_role']
        assert config['query_prefix_rows'] == (4096 if receipt['query_role'] == 'train_512k' else None)
        assert set(config['only_panels']) == {'ref-train-'+scale, 'ref-heldout'}
        codes = receipt['code_sha256']
        assert set(Path(p).stem for p in codes) == {'truth_roles', 'truth', 'truth_gpu', 'source_store'}
        for snapshot_key in ('source_snapshot_before', 'source_snapshot_after'):
            snapshot = read(execution[snapshot_key]['path'])
            identity = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
            assert identity == snapshot['identity_sha256'] == execution[snapshot_key]['identity_sha256']
            for p, digest in codes.items():
                assert sha(p) == digest == snapshot['files'][str(Path(p).relative_to(repo))]
                assert sha(root / 'code/objects' / digest) == digest
        def role_ids(role):
            p = (manifest_path.parent / manifest['role_id_arrays'][role]).resolve()
            assert sha(p) == manifest['role_id_sha256'][role]
            return np.asarray(np.load(p, mmap_mode='r', allow_pickle=False), dtype=np.int64)
        qi = role_ids(receipt['query_role'])[:4096]
        panels = []
        assert len(receipt['pairs']) == 2
        assert [p['reference_role'] for p in receipt['pairs']] == actual_panels
        for pair in receipt['pairs']:
            td = Path(pair['truth_dir'])
            tp = td / 'truth.json'
            assert sha(tp) == pair['truth_metadata_sha256']
            truth = read(tp)
            assert truth['manifest_file_sha256'] == admitted['manifest']['sha256']
            assert truth['manifest_id'] == manifest['manifest_id']
            assert truth['dataset_id'] == admitted['dataset']
            assert truth['query_role'] == receipt['query_role']
            assert truth['query_selection']['rows'] == pair['query_count'] == 4096
            assert truth['reference_component_roles'] == pair['reference_component_roles']
            expected_roles = {'ref-train-'+scale: ['train_'+scale], 'ref-heldout': ['ref_heldout'],
                              '3x-train-'+scale: ['train_'+scale, projection_role]}[pair['reference_role']]
            assert truth['reference_component_roles'] == expected_roles
            # Frozen public producer encodes populations in component roles.
            # Explicit training_size is reserved for sealed-test gate contexts.
            assert truth['training_size'] is None and config['training_size'] is None
            ri = np.concatenate([role_ids(role) for role in expected_roles])
            assert len(ri) == pair['reference_count'] == truth['reference_count']
            assert truth['metric'] == 'cosine' and truth['k'] == 15
            assert truth['test_query_vectors_opened'] is False
            cuda = truth['cuda_receipt']
            assert cuda == pair['cuda_receipt']
            assert cuda['lease_controller_id'] == 'benchmark-' + spec['id']
            assert cuda['tf32'] is False and cuda['deterministic_algorithms'] is True
            witness = cuda['global_scalar_witnesses']
            assert witness['passed'] is True and witness['exact_id_witnesses'] == 4
            assert witness['max_fractional_weight_l1'] == 0
            assert [v['query_row'] for v in witness['queries']] == [0, 1365, 2730, 4095]
            assert all(v['production_scalar_ids_exact'] and v['fractional_weight_l1'] == 0 for v in witness['queries'])
            files = {}
            for filename, digest in truth['files_sha256'].items():
                assert sha(td / filename) == digest
                files[filename] = binding(td / filename)
            for name, filename in [('offsets', 'offsets.i64.npy'), ('ids', 'ids.i64.npy'), ('weights', 'weights.f64.npy')]:
                truth[name] = np.load(td / filename, allow_pickle=False)
            _validate_truth(truth, qi, ri)
            cross_size = None
            if pair['reference_role'] == 'ref-heldout' and entry.get('prior_heldout_truth'):
                prior_path = Path(entry['prior_heldout_truth']['path'])
                assert binding(prior_path) == entry['prior_heldout_truth']
                prior = read(prior_path)
                for key in ('manifest_id', 'query_role', 'query_role_rows_sha256', 'query_role_ids_sha256',
                            'query_selection', 'reference_component_roles', 'reference_count'):
                    assert prior[key] == truth[key]
                assert prior['files_sha256'] == truth['files_sha256']
                for filename, digest in prior['files_sha256'].items():
                    assert sha(prior_path.parent / filename) == digest
                cross_size = {'prior': entry['prior_heldout_truth'], 'all_truth_arrays_bitwise_identical': True}
            panels.append({'truth': binding(tp), 'arrays': files, 'reference_rows': len(ri),
                           'full_reference_scalar_witnesses': 4, 'cross_size_heldout_replay': cross_size})
        checked.append({'execution': entry['job_receipt'], 'admission': entry['admission'],
                        'spec': entry['job_spec'], 'receipt': entry['truth_receipt'], 'panels': panels,
                        'unchanged_executed_dependencies': codes,
                        'other_source_changes': execution['source_files_changed_during_job']})
    result = {'schema': 'benchmark-manager-wikipedia-two-panel-truth-review-v1', 'status': 'passed',
              'failures': [], 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'request': binding(request_path), 'reviewer': binding(__file__), 'jobs': checked,
              'source_vector_or_test_values_read': False,
              'scope': 'Exact registered original Wikipedia4M training and1M heldout panels only; unavailable12M union remains excluded. Admitted execution, source snapshots, saved truth, role arrays and scalar-witness checks retained; no new source-space search.'}
    write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'request', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    result = review(a.root, a.request, a.output)
    print(json.dumps({'status': result['status'], 'jobs': len(result['jobs'])}))
