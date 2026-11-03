"""Bind an audited paired assignment to one blind fixed PCA cache operation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .materialize_dino_pca_selected_cache import derive_gate_bindings
from .test_gate import require_test_gate


def publish(request_path, audit_path, freeze_path, output):
    if output.exists():
        raise FileExistsError(output)
    request, audit, freeze = map(read, (request_path,audit_path,freeze_path))
    assignment_path = Path(request['assignment']['path'])
    assignment = read(assignment_path)
    assert binding(assignment_path)['sha256'] == request['assignment']['sha256'] == audit['manifest_sha256']
    assert assignment['manifest_id'] == request['assignment']['manifest_id'] == audit['manifest_id']
    assert audit['status'] == 'passed' and not audit['failures']
    assert assignment['role_array_sha256'] == request['assignment']['role_array_sha256']
    assert request['dataset_id'] == 'monet-dino-pca768'
    assert request['purpose'] == 'pca_materialization' and request['stage'] == 'blind_fixed_preprocessing'
    assert freeze['status'] == 'frozen'
    assert sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    pca_receipt_path = Path(request['artifacts']['pca_digest_receipt']['path'])
    pca_receipt = read(pca_receipt_path)
    assert pca_receipt['status'] == 'complete'
    context, artifacts = derive_gate_bindings(assignment,assignment_path,pca_receipt_path,pca_receipt)
    assert context == request['context']
    bound_artifacts = {k:binding(v) for k,v in artifacts.items()}
    for name, item in request['artifacts'].items():
        assert binding(item['path']) == item
        if name in artifacts:
            assert item == bound_artifacts[name]
        else:
            # The actual writer binds this sidecar transitively through the
            # qualified PCA receipt, then rehashes it before opening values.
            assert name == 'pca_digest_array'
            assert item['path'] == pca_receipt['digests']['path']
            assert item['sha256'] == pca_receipt['digests']['sha256']
    plan = request['materialization_plan']
    cache_dir = Path(plan['output_directory'])
    assert not cache_dir.exists()
    assert plan['selected_rows_including_test'] == 13008192
    assert plan['threads'] == 4 and plan['max_rss_gib'] == 8
    assert plan['verify_each_selected_row_against_frozen_full_source_pca_digest'] is True
    assert plan['inference_scoring_or_outcomes'] is False
    repo = Path(__file__).resolve().parents[2]
    code = [repo/'experiments/benchmark_20261019'/name for name in
            ('materialize_dino_pca_selected_cache.py','source_store.py','test_gate.py')]
    grant = {'id':'monet-dino-pca768-paired-v3-blind-cache-v1','purpose':'pca_materialization',
             'dataset':'monet-dino-pca768','context':context,'role_manifest':binding(assignment_path),
             'role_audit':binding(audit_path),'artifacts':bound_artifacts,
             'code':[binding(p) for p in code]}
    for field,key in [('query_selector','role_arrays'),('query_ids','role_id_arrays')]:
        grant[field] = binding(assignment_path.parent/assignment[key]['test_queries'])
    gate = {'schema':'benchmark-sealed-test-gate-v1','status':'authorized','issued_by':'/root',
            'issued_utc':datetime.now(timezone.utc).isoformat(),'stage':'blind_fixed_preprocessing',
            'policy':{'prior_sealed_roles_remain_excluded':True,'model_inference_or_scoring_permitted':False,
                      'fixed_transform_only':True},'freeze':binding(freeze_path),'grants':[grant],
            'request':binding(request_path),'publisher':binding(__file__),
            'scope':'Fixed pre-existing PCA transform and byte-digest verification only. No model inference, truth, scoring or outcome access.'}
    output.mkdir(parents=True)
    gate_path = output/'gate.json';write(gate_path,gate)
    gate_fields = {'test_gate_path':str(gate_path),'test_gate_sha256':sha(gate_path),'test_gate_grant':grant['id']}
    preflight = require_test_gate(gate_fields,purpose='pca_materialization',dataset='monet-dino-pca768',
                                role_manifest_path=assignment_path,context=context,artifacts=artifacts)
    spec = {'assignment_manifest_path':str(assignment_path),'pca_digest_receipt':str(pca_receipt_path),
            'output_dir':str(cache_dir),'test_gate':gate_fields}
    spec_path=output/'cache.spec.json';write(spec_path,spec)
    job = {'id':grant['id'],'argv':[str(repo/'.venv/bin/python'),'-m',
           'experiments.benchmark_20261019.materialize_dino_pca_selected_cache','--spec',str(spec_path)],
           'threads':4,'memory_gib':8,'disk_gib':21,'seconds':3600,'gpu':False,'is_fit':False,
           'expected_outputs':[str(cache_dir/'cache-manifest.json'),str(cache_dir/'cache-receipt.json')]}
    write(output/'cache.job.json',job)
    receipt={'status':'published','gate':binding(gate_path),'job':binding(output/'cache.job.json'),
             'consumer_metadata_preflight':preflight,'test_vectors_materialized':False,
             'test_outcomes_computed':False}
    write(output/'publication.json',receipt)
    return receipt


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('request','audit','freeze','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(publish(a.request,a.audit,a.freeze,a.output)))
