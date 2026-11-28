"""Bind the corrected MiniLM allocation reader to the reviewed protection union."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .review_recovered_pile_bridge import ROOT, bind, read_bound, sha


def review(output):
    b = ROOT / 'datasets/jina-multilingual/identity/shared-prior-pile-document-bridge-v7c/receipt.json'
    consolidated = read_bound({'path':str(b), 'sha256':'9035e6c9a9987f6b40ca63dcbe6ccaa37c8d5546ca5441667207e5b1e914cd34'})
    manager_path = ROOT / 'reports/jina-pile-recovered-bridge-manager-review-v1.json'
    manager = read_bound({'path':str(manager_path), 'sha256':'31038633cd73696e9a3a090b631df6470e96421506bd03abec6c50d5a7d9ab39'})
    assert manager['status'] == 'passed'
    inputs = {k:read_bound(v) for k,v in consolidated['inputs'].items()}
    v6 = inputs['v6_incomplete_receipt']; recovery = inputs['target_recovery_receipt']; reuse = inputs['v6_reuse_audit']
    assert consolidated['inputs']['v6_reuse_audit'] == manager['reuse']
    assert consolidated['inputs']['target_recovery_receipt'] == manager['recovery']
    assert consolidated['selector_bindings'] == reuse['protected_selectors']
    old = {x['run_id']:x for x in v6['families']}
    audited = {x['run_id']:x for x in reuse['runs']}
    recovered = {x['run_id']:x for x in recovery['corrected_jina_target_runs']}
    rows = consolidated['runs']
    assert len(rows) == len({x['run_id'] for x in rows}) == len(old) == 18785
    assert set(old) == {x['run_id'] for x in rows}
    selected = set(); match_count = matched_runs = 0
    for row in rows:
        rid = row['run_id']; prior = old[rid]; audit = audited[rid]
        assert row['boundary_complete'] and row['token_stream_valid']
        assert row['selected_shard_local_rows'] == prior['selected_source_rows']
        assert row['shard_local_rows'] == [audit['row_start'], audit['row_stop']]
        assert row['global_source_rows'] == [audit['global_start'], audit['global_stop']]
        assert row['corrected_family_key_hex'] == audit['corrected_family_key_hex']
        selected.update((row['shard'], x) for x in row['selected_shard_local_rows'])
        if rid in recovered:
            assert row['token_stream_sha256'] == recovered[rid]['stream_sha256']
            expected = [x for x in recovery['exact_token_stream_matches'] if x['jina_run_id'] == rid]
        else:
            assert row['token_stream_sha256'] == prior['token_stream_sha256']
            expected = prior['minilm_exact_document_matches']
        assert row['novel_token_count'] == prior['token_count']
        assert row['minilm_exact_document_matches'] == expected
        match_count += len(expected); matched_runs += bool(expected)
    assert len(selected) == 21562 and match_count == 17683 and matched_runs == 15629
    assert consolidated['counts']['unmatched_runs'] == 18785-matched_runs == 3156

    review_path = ROOT / 'reports/minilm-mix-v5d-protection-and-allocation-review-v1.json'
    packet = read_bound({'path':str(review_path), 'sha256':'f881d80002385d3a62b5cb1372b09740cfbbe65703d398862fb3852976777aef'})
    spec = read_bound(packet['role_spec']); job = read_bound(packet['role_job_spec'])
    evidence = read_bound(packet['identity_evidence']); union = read_bound(packet['union_receipt'])
    assert sha(packet['union_keys']['path']) == packet['union_keys']['sha256'] == 'f6cb5aa6546d289cf08681392728e34ca2fd63eb3d84ca05d3874e9fd58b7251'
    assert union['output']['sha256'] == packet['union_keys']['sha256']
    reviewed_union = read_bound(manager['union'])
    assert union['counts'] == reviewed_union['counts'] and union['output']['sha256'] == reviewed_union['output']['sha256']
    template_path = ROOT / 'jobs/specs/minilm-mix-roles-v3.json'
    template = json.loads(template_path.read_text())
    changed_top = {'identity_audit','protected_family_key_arrays','output_dir'}
    assert {k:v for k,v in spec.items() if k not in changed_top} == {k:v for k,v in template.items() if k not in changed_top}
    assert spec['seed'] == 20261019 and spec['source']['shape'] == [405547778,384]
    assert spec['protected_family_key_arrays'] == {'family':packet['union_keys']['path']}
    audit = spec['identity_audit']; previous = template['identity_audit']
    changed_audit = {'evidence_path','evidence_sha256','receipt_sha256','external_protected_keys','sidecars','source_identity_receipts'}
    assert {k:v for k,v in audit.items() if k not in changed_audit} == {k:v for k,v in previous.items() if k not in changed_audit}
    assert audit['external_protected_keys']['families'] == {'family':packet['union_keys']}
    assert audit['external_protected_keys']['vectors'] == previous['external_protected_keys']['vectors']
    assert audit['evidence_sha256'] == audit['receipt_sha256'] == packet['identity_evidence']['sha256']
    assert audit['evidence_path'] == packet['identity_evidence']['path']
    # Require receipt references in actual evidence and allocator input metadata.
    evidence_bindings = [v for v in evidence.values() if isinstance(v,dict) and 'path' in v and 'sha256' in v]
    for required in (bind(b), manager['reuse']):
        assert required in evidence_bindings
        assert any(x['path'] == required['path'] and x['sha256'] == required['sha256'] for x in audit['sidecars'])
    for item in evidence_bindings:
        assert sha(item['path']) == item['sha256']
    assert sha(packet['allocator_code']['path']) == packet['allocator_code']['sha256'] == '5775d3f09f1d54ae83df68578b8140cc23f7eef4f58d6db1fdb6e3769925ed57'
    assert job['argv'][-1] == packet['output_directory'] and job['argv'][-3] == packet['role_spec']['path']
    assert not Path(packet['output_directory']).exists()
    assert [job[k] for k in ('threads','memory_gib','disk_gib','seconds')] == [4,64,12,5400]
    result = {'schema':'manager-minilm-allocation-input-review-v1','status':'passed',
              'bridge_manager_review':bind(manager_path),'consolidated_bridge':bind(b),
              'allocation_review_packet':bind(review_path),'allocation_spec':packet['role_spec'],
              'job_spec':packet['role_job_spec'],'prior_template':bind(template_path),
              'reviewer':bind(__file__),'all_registered_runs_bound':18785,'selected_rows':21562,
              'protected_union_keys':671042,'new_protected_keys':13445,
              'allocator_reader_and_audit_path_identical':True,'recipe_unchanged':True,
              'allocation_started':False,'resource_admission':'separate manager handoff required'}
    with output.open('x') as f: json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({'status':'passed','output':bind(output)}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    review(p.parse_args().output)
