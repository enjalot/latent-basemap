"""Manager command: bind the first corrected OpenAlex test operations.

This performs metadata/model validation and writes immutable grants/specs. It
does not read test vector values, run inference, or compute test outcomes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def binding(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        f.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def publish(root, output):
    if output.exists():
        raise FileExistsError(output)
    repo = Path(__file__).resolve().parents[2]
    infer_path = root/'test-operations/drafts/openalex-rowwise-512k-N2.json'
    truth_path = root/'jobs/drafts/openalex-rowwise512k-test-truth-gate-request-draft-v1.json'
    review_path = root/'reports/openalex-rowwise512k-N2-manager-fit-review-v2.json'
    infer, truth, review = map(read, (infer_path, truth_path, review_path))
    manifest_path = Path(infer['role_manifest_path'])
    manifest = read(manifest_path)
    audit_path = root/'reports/openalex-rowwise-role-independent-audit-v1.json'
    role_audit = read(audit_path)
    freeze_path = root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    assert review['status'] == role_audit['status'] == 'passed'
    assert not review['failures'] and not role_audit['failures']
    assert manifest['dataset_id'] == infer['dataset'] == truth['dataset'] == 'openalex-denseon'
    assert sha(manifest_path) == role_audit['manifest_sha256'] == infer['role_manifest_sha256']
    assert binding(infer['fit_receipt_path']) == review['fit_receipt']
    assert binding(infer['fit_spec_path']) == review['fit_spec']
    assert infer['method'] == 'N2' and infer['test_gate_context'] == {'method':'N2','training_size':524288}
    fit, fit_spec, graph = map(read, (infer['fit_receipt_path'], infer['fit_spec_path'], infer['graph_receipt_path']))
    assert fit['rows'] == 524288 and fit['successful_updates'] == fit['target_updates'] == 3932
    assert infer['inference_batch_size'] == fit_spec['inference_batch_size'] == 8192
    assert not Path(infer['output_dir']).exists()
    infer_artifacts = {name: binding(infer[name+'_path'])
                       for name in ('fit_receipt','fit_spec','model','graph_receipt')}
    assert infer_artifacts == infer['artifact_map']
    for name, item in infer_artifacts.items():
        assert item['sha256'] == infer[name+'_sha256']
    # Run the actual consumer's completed-model link validator on CPU before
    # a grant exists. This reads only trained model and non-test fit metadata.
    import torch
    torch.set_num_threads(2)
    from .native_fit import audit_spec_contract
    from .gated_test_inference import _validate_native_fit_links
    from .test_gate import require_test_gate
    from .schema import validate_manifest
    validate_manifest(manifest, require_verified=True)
    model = torch.load(infer['model_path'], map_location='cpu', weights_only=False)
    _validate_native_fit_links(spec=infer, fit_receipt=fit, fit_spec=fit_spec,
        fit_spec_path=Path(infer['fit_spec_path']), fit_binding=model['binding'],
        model_payload=model, graph_receipt=graph,
        graph_receipt_path=Path(infer['graph_receipt_path']), role_contract=audit_spec_contract(fit_spec))
    del model
    def role_file(role, ids=False):
        key = 'role_id_arrays' if ids else 'role_arrays'
        p = Path(manifest[key][role])
        return p if p.is_absolute() else manifest_path.parent/p
    truth_artifacts = {'source_verification_receipt': binding(manifest['source_store_identity']['verification_receipt_path'])}
    for label, role in [('train','train_512k'),('heldout','ref_heldout'),('projection','proj_1m')]:
        truth_artifacts[label+'_selector'] = binding(role_file(role))
        truth_artifacts[label+'_ids'] = binding(role_file(role, True))
    assert truth_artifacts == truth['artifacts']
    assert binding(role_file('test_queries')) == truth['test_query_selector']
    assert binding(role_file('test_queries', True)) == truth['test_query_ids']
    for item in truth['code']:
        assert binding(item['path']) == item
    expected_contexts = [('ref-train-512k',524288),('ref_heldout_1000000',0),('train_union_proj_3x',524288)]
    assert [(x['context']['reference_panel'],x['context']['training_size']) for x in truth['contexts']] == expected_contexts
    common = {'dataset':'openalex-denseon','role_manifest':binding(manifest_path),
              'role_audit':binding(audit_path),'query_selector':binding(role_file('test_queries')),
              'query_ids':binding(role_file('test_queries',True))}
    infer_code = ['experiments/benchmark_20261019/'+name+'.py' for name in
                  ('gated_test_inference','test_gate','native_fit','source_store','schema')]
    infer_code += ['experiments/openalex/native.py','basemap/pumap/parametric_umap/models/mlp.py','basemap/run_controller.py']
    truth_code = [x['path'] for x in truth['code']]
    truth_code += [str(repo/'experiments/benchmark_20261019'/name) for name in ('test_gate.py','schema.py')]
    grants = [{**common,'id':'openalex-rowwise512k-N2-test-inference-v1','purpose':'inference',
               'context':infer['test_gate_context'],'artifacts':infer_artifacts,
               'code':[binding(repo/p) for p in infer_code]}]
    for request in truth['contexts']:
        grants.append({**common,'id':request['grant_id'],'purpose':'truth',
                       'context':request['context'],'artifacts':truth_artifacts,
                       'code':[binding(p) for p in truth_code]})
    gate = {'schema':'benchmark-sealed-test-gate-v1','status':'authorized','issued_by':'/root',
            'issued_utc':datetime.now(timezone.utc).isoformat(),'stage':'frozen_evaluation',
            'policy':{'prior_sealed_roles_remain_excluded':True,'no_recipe_selection_from_test':True,
                      'report_all_registered_completed':True},'freeze':binding(freeze_path),
            'manager_fit_review':binding(review_path),'grants':grants,
            'scope':'First corrected OpenAlex 512K N2 inference and three shared source-truth panels. No score operation is authorized by this file.',
            'selection_policy':'Registered pilot instrumentation qualification; no test outcome was accessed to choose this operation.',
            'publisher':binding(__file__),'requests':[binding(infer_path),binding(truth_path)]}
    output.mkdir(parents=True)
    gate_path = output/'gate.json'; write(gate_path,gate)
    gate_sha = sha(gate_path)
    def gate_fields(grant):
        return {'test_gate_path':str(gate_path),'test_gate_sha256':gate_sha,'test_gate_grant':grant['id']}
    infer.update(gate_fields(grants[0])); infer['status']='authorized'; infer['schema']='benchmark-native-test-inference-operation-v1'
    infer_spec = output/'inference.spec.json'; write(infer_spec,infer)
    require_test_gate(infer,purpose='inference',dataset='openalex-denseon',role_manifest_path=manifest_path,
                      context=grants[0]['context'],artifacts={k:v['path'] for k,v in infer_artifacts.items()})
    python = str(repo/'.venv/bin/python')
    infer_job = {'id':'openalex-rowwise512k-N2-test-inference-v1','argv':[python,'-m','experiments.benchmark_20261019.gated_test_inference',str(infer_spec)],
                 'threads':4,'memory_gib':4,'disk_gib':.1,'seconds':180,'gpu':True,'is_fit':False,
                 'env':{'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'expected_outputs':[str(Path(infer['output_dir'])/'complete.json')]}
    write(output/'inference.job.json',infer_job)
    truth_out = root/'truth-test-v1/openalex-rowwise512k-core'
    argv = [python,'-m','experiments.benchmark_20261019.truth_roles','--manifest',str(manifest_path),'--out',str(truth_out),
            '--query-role','test_queries','--training-size','524288','--query-batch','128','--reference-tile','262144',
            '--resident-reference-bytes',str(4*1024**3),'--stage-reference-bytes',str(6*1024**3),
            '--staging-chunk-rows','8192','--audit-queries','4','--global-audit-queries','4']
    for panel,grant in zip(('ref-train-512k','ref-heldout','3x-train-512k'),grants[1:]):
        spec = gate_fields(grant); path = output/(panel+'.gate-spec.json'); write(path,spec)
        require_test_gate(spec,purpose='truth',dataset='openalex-denseon',role_manifest_path=manifest_path,
                          context=grant['context'],artifacts={k:v['path'] for k,v in truth_artifacts.items()})
        argv += ['--reference-panel',panel,'--test-gate-spec',panel+'='+str(path)]
    for name,artifact in truth_artifacts.items():
        argv += ['--test-artifact',name+'='+artifact['path']]
    truth_job = {'id':'openalex-rowwise512k-test-core-truth-v1','argv':argv,'threads':4,'memory_gib':12,
                 'disk_gib':1,'seconds':900,'gpu':True,'is_fit':False,'env':{},
                 'expected_outputs':[str(truth_out/'openalex-denseon/density_truth_receipt.json')]}
    write(output/'truth.job.json',truth_job)
    receipt={'status':'published','gate':binding(gate_path),'grants':len(grants),
             'inference_job':binding(output/'inference.job.json'),'truth_job':binding(output/'truth.job.json'),
             'consumer_metadata_preflight':'passed','test_vector_values_opened':False,'test_outcomes_computed':False}
    write(output/'publication.json',receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(publish(a.root.resolve(),a.output.resolve())))
