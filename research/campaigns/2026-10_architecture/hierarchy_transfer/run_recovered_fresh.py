"""Explicit stage-path adapter for the recorded retained-source amendment.

Loads the original frozen numerical engines. Only artifact locations and the
audit of the explicitly amended source stage are redirected. Every output is
marked with the execution contract and its scientific deviation.
"""
import argparse
import hashlib
import importlib
import os
from pathlib import Path
import sys

FROZEN = Path('/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v116')
sys.path.insert(0, str(FROZEN))
from common import H, read, write, sha, now

CONTRACT = 'final-fresh-recovery-execution-contract-v1.json'
AMENDMENT = 'final-fresh-execution-amendment-v1.json'


def alias_root(mapping):
    assert mapping and len(set(mapping.values())) == len(mapping)
    for old, new in mapping.items():
        assert Path(old).name == old and Path(new).name == new
        assert old.startswith('final-fresh-') and new.startswith('final-fresh-')
        assert old.endswith('-v1') and new.endswith('-recovered-v1')

    class Root(type(H)):
        def __truediv__(self, name):
            if self == H and str(name) in mapping:
                return H/mapping[str(name)]
            return super().__truediv__(name)
    return Root(H)


def qualify():
    amendment = read(H/AMENDMENT); mapping = amendment['stage_aliases']; root = alias_root(mapping)
    assert root == H and H == root and Path(root) == H
    for old, new in mapping.items():
        assert root/old == H/new
        assert root/old/'summary.json' == H/new/'summary.json'
    for name in ['final-fresh-main-intent-v1.json', 'final-fresh-assessment-v1.json',
                 'final-fresh-main-source-v1', 'final-fresh-main-report-v1',
                 'final-fresh-wide-source-v1', 'final-fresh-wide-report-v1',
                 'final-fresh-retained-native-v1', 'contract.json', 'incumbent-roles-v2/openalex']:
        assert root/name == H/name
    rejected = 0
    for bad in [{'../x':'final-fresh-x-recovered-v1'},
                {'final-fresh-x-v1':'/tmp/final-fresh-x-recovered-v1'},
                {'contract.json':'final-fresh-x-recovered-v1'}]:
        try: alias_root(bad)
        except AssertionError: rejected += 1
        else: raise AssertionError('unsafe alias accepted')
    return dict(status='passed', exact_stage_aliases=len(mapping), unchanged_other_paths=9,
                unsafe_alias_rejections=rejected, fresh_vectors_or_scores_read=False)


def install(contract):
    amendment = read(H/AMENDMENT); mapping = amendment['stage_aliases']; root = alias_root(mapping)
    modules = ['fresh_incumbent_math', 'fresh_incumbent_placement', 'fresh_incumbent_evaluation',
               'fresh_incumbent_report', 'fresh_final_assessment']
    original_functions = {}
    for name in modules:
        module = importlib.import_module(name)
        assert Path(module.__file__).parent == FROZEN
        expected = contract['frozen_engines'][name+'.py']
        assert sha(module.__file__) == expected
        original_functions[name] = {key: value.__code__.co_code for key, value in vars(module).items()
                                    if callable(value) and getattr(value, '__module__', None) == name
                                    and hasattr(value, '__code__')}
        module.H = root
    assessment = importlib.import_module('fresh_final_assessment')
    original_source_gate = assessment.source_gate

    def source_gate(w, folder, summary, descriptor):
        folder = Path(folder)
        if folder != H/mapping['final-fresh-retained-source-v1']:
            return original_source_gate(w, folder, summary, descriptor)
        assert summary['exact_local_source'] and summary['source_rebuild_qualified']
        assert summary['execution_amendment'] == contract['amendment']
        assert summary['amended_source_engine'] == contract['source_engine']
        assert summary['original_frozen_source_search_policy'] == w.contract['incumbent_comparison']['source_search_policy']
        assert summary['source_search_policy'] == 'qualified_original_global_ANN_with_exhaustive_FP64_local_search'
        w.bind(contract['amendment']['path'], contract['amendment']['sha256'])
        w.bind(contract['source_engine']['path'], contract['source_engine']['sha256'])
        path = folder/'final-assessment-design-check.json'
        w.bind(path, summary['final_assessment_check_sha256']); check = read(path)
        assert check['status'] == 'passed' and check['assessment'] == descriptor
        assert check['reserved_vectors_read_by_this_check'] is False
        assert check['engine_intent_sha256'] == summary['intent_sha256']
        assert check['execution_amendment'] == contract['amendment']
        w.bind(folder/'opening-gate.json'); opening = read(folder/'opening-gate.json')
        assert check['utc'] <= opening['utc'] and opening['fresh_vectors_read_before_gate'] is False
        assert len(summary['regions']) == 128 and sum(r['queries'] for r in summary['regions']) == 2048
        for region in summary['regions']:
            assert region['gate_passed'] and region['exact_source_quality']['gate_passed']
            if region['queries']:
                for k in ['15','30']:
                    quality = region['exact_source_quality']['quality'][k]
                    assert quality['mean'] >= .995 and quality['p10'] >= .99
    assessment.source_gate = source_gate
    # Bytecode of all numerical and report functions stays identical. The
    # one intentional source-audit replacement is listed separately.
    for name, functions in original_functions.items():
        module = importlib.import_module(name)
        for key, code in functions.items():
            if name == 'fresh_final_assessment' and key == 'source_gate': continue
            assert getattr(module, key).__code__.co_code == code
    return dict(original_frozen_engine_files=len(modules), logical_aliases=mapping,
                source_audit_override='Explicit exact-local-source amendment verifier',
                numerical_function_bytecode_unchanged=True)


def run(kind):
    contract = read(H/CONTRACT)
    assert contract['adapter']['sha256'] == sha(__file__)
    for item in [contract['amendment'], contract['source_engine'], contract['original_release_manifest']]:
        assert sha(item['path']) == item['sha256']
    out = Path(os.environ['TRANSFER_OUT']); qualification = qualify()
    binding = install(contract)
    receipt = dict(status='passed', utc=now(), kind=kind, contract_sha256=sha(H/CONTRACT),
                   amendment=contract['amendment'], adapter=contract['adapter'],
                   qualification=qualification, binding=binding, fresh_scores_read_before_dispatch=False)
    write(out/'execution-adapter.json', receipt)
    if kind in ['conditional','local']:
        module = importlib.import_module('fresh_incumbent_placement')
        s = module.Strong('final-fresh-retained-intent-v1.json')
        getattr(module, kind)(s, out)
    elif kind in ['evaluation','report']:
        module = importlib.import_module('fresh_incumbent_'+kind)
        module.run('final-fresh-retained-intent-v1.json')
    else:
        assert kind == 'assessment'
        importlib.import_module('fresh_final_assessment').run('final-fresh-assessment-v1.json')
    summary = read(out/'summary.json'); bindings = read(out/'bindings.json')
    for item in [contract['amendment'], contract['source_engine'], contract['adapter'],
                 dict(path=str(H/CONTRACT), sha256=sha(H/CONTRACT))]:
        if item['path'] in bindings: assert bindings[item['path']] == item['sha256']
        bindings[item['path']] = item['sha256']
    write(out/'bindings.json', bindings)
    summary.update(bindings_sha256=sha(out/'bindings.json'), execution_amendment=contract['amendment'],
                   execution_contract_sha256=sha(H/CONTRACT), source_precision_amended=True)
    if 'verified_bindings' in summary: summary['verified_bindings'] = len(bindings)
    summary.setdefault('files', {})['execution-adapter.json'] = sha(out/'execution-adapter.json')
    summary['source_amendment_scope'] = read(H/AMENDMENT)['scientific_deviation']
    write(out/'summary.json', summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--kind', choices=['conditional','local','evaluation','report','assessment'])
    p.add_argument('--qualify', action='store_true'); args = p.parse_args()
    if args.qualify:
        import json
        print(json.dumps(qualify()))
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2): run(args.kind)
