"""Publish the reviewed OpenAlex test-neighbor search; never open query values."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .projection_search import audit_manifest, derive_source_search_gate_artifacts
from .test_gate import require_test_gate


def publish(root,output):
    if output.exists():
        raise FileExistsError(output)
    repo=Path(__file__).resolve().parents[2]
    request_path=root/'test-gates/requests/openalex-rowwise512k-shared-search-and-U2d-insertion-v2.json'
    request=read(request_path); operation=request['requests'][0]
    assert operation['purpose']=='source_search' and request['dataset']=='openalex-denseon'
    freeze=request['frozen_evaluation_policy']
    assert binding(freeze['path'])==freeze
    assert freeze['sha256']=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    manifest_path=Path(request['role_manifest']['path']);manifest=read(manifest_path)
    assert sha(manifest_path)==request['role_manifest']['sha256']
    audit_binding=request['independent_role_audit'];audit_path=Path(audit_binding['path'])
    assert binding(audit_path)['sha256']==audit_binding['sha256']
    role_audit=read(audit_path)
    assert role_audit['status']=='passed' and role_audit['manifest_sha256']==sha(manifest_path)
    for item in [*operation['artifact_bindings'].values(),*operation['registered_fit_links_for_manager_review'].values(),*operation['code']]:
        assert binding(item['path'])==item
    fit_review_path=root/'reports/openalex-rowwise512k-U2-d-manager-fit-review-v1.json'
    fit_review=read(fit_review_path)
    assert fit_review['status']=='passed' and not fit_review['failures']
    links=operation['registered_fit_links_for_manager_review']
    assert fit_review['fit_receipt']==links['U2-d_fit_receipt']
    projection=read(links['U2-d_completed_non_test_projection_receipt']['path'])
    assert projection['status']=='complete' and projection['projection_only'] is True
    assert projection['saved_train_coordinates']['unchanged_after_insertion'] is True
    assert projection['insertion_batch_permutation_qualification']['passed'] is True
    base_path=root/'matrix-templates-v2/openalex-denseon-matrix-09c1a61ab168/512k/specs/source_search.ready.json'
    base=read(base_path);spec=deepcopy(base)
    spec.update(dataset='openalex-denseon',query_roles=['test_queries'],
                output_dir=str(root/'test-source-search/openalex-rowwise512k-v1'),
                test_gate_context=operation['context'])
    assert not Path(spec['output_dir']).exists()
    assert 'test_queries' not in spec['roles']
    actual_artifacts=derive_source_search_gate_artifacts(spec)
    assert {k:binding(v) for k,v in actual_artifacts.items()}==operation['artifact_bindings']
    audit_manifest(spec)  # Checks only the existing non-test role contract.
    code=list(operation['code'])
    for path in [repo/'experiments/benchmark_20261019/schema.py',repo/'basemap/run_controller.py']:
        if str(path) not in {x['path'] for x in code}:code.append(binding(path))
    grant={'id':'openalex-rowwise512k-shared-test-source-search-v1','purpose':'source_search',
           'dataset':'openalex-denseon','context':operation['context'],
           'role_manifest':binding(manifest_path),'role_audit':binding(audit_path),
           'query_selector':binding(manifest_path.parent/manifest['role_arrays']['test_queries']),
           'query_ids':binding(manifest_path.parent/manifest['role_id_arrays']['test_queries']),
           'artifacts':operation['artifact_bindings'],'code':code}
    gate={'schema':'benchmark-sealed-test-gate-v1','status':'authorized','issued_by':'/root',
          'issued_utc':datetime.now(timezone.utc).isoformat(),'stage':'frozen_evaluation',
          'policy':{'prior_sealed_roles_remain_excluded':True,'no_recipe_selection_from_test':True,
                    'report_all_registered_completed':True},'freeze':freeze,'grants':[grant],
          'request':binding(request_path),'manager_fit_review':binding(fit_review_path),
          'scope':'CAGRA candidate search with FP32 reranking and exact sample qualification. These are insertion neighbors; exact exhaustive source truth is computed separately.',
          'base_non_test_search_spec':binding(base_path),'publisher':binding(__file__)}
    output.mkdir(parents=True);gate_path=output/'gate.json';write(gate_path,gate)
    spec.update(test_gate_path=str(gate_path),test_gate_sha256=sha(gate_path),test_gate_grant=grant['id'])
    preflight=require_test_gate(spec,purpose='source_search',dataset='openalex-denseon',
                               role_manifest_path=manifest_path,context=operation['context'],artifacts=actual_artifacts)
    spec_path=output/'search.spec.json';write(spec_path,spec)
    job={'id':grant['id'],'argv':['/data/latent-basemap/cuml-env/bin/python','-m',
         'experiments.benchmark_20261019.projection_search',str(spec_path)],'threads':4,'memory_gib':8,
         'disk_gib':.2,'seconds':180,'gpu':True,'is_fit':False,
         'expected_outputs':[str(Path(spec['output_dir'])/'search_receipt.json')]}
    write(output/'search.job.json',job)
    receipt={'status':'published','gate':binding(gate_path),'job':binding(output/'search.job.json'),
             'consumer_metadata_preflight':preflight,'test_query_vectors_read':False}
    write(output/'publication.json',receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(publish(a.root,a.output)))
