"""Canonical signed-ID identity certificates for the common-horizon scores."""
from .common import *
from .jobs import enqueue,spec
from . import common_horizon_score_v3 as parent
import numpy as np
import sys

REG=ROOT/'registrations/neural-score-identity-audit-v1.json'
BASE=ROOT/'audits/neural-identities-v1'
REPORT=ROOT/'reports/neural-score-identity-audit-v1.json'


def register():
    p=read(parent.REG)
    immutable(REG,dict(status='registered',source=bind(__file__),scoring_registration=bind(parent.REG),
        cells=p['cells'],groups=p['groups'],truth=p['truth'],
        reason='The common-horizonv3 score header hashes raw unsigned32 source-ID arrays, while canonical metric truth hashes signed64 IDs. Numerical ranks already pass the canonical truth validator. Preserve original headers and add an independently verified canonical identity certificate for every control/prefix.',
        checks='Hash-verify saved inference-role ID files, exactly replay ordered source IDs, cast losslessly to signed64, and require canonical hashes to equal the frozen truth identities. Verify header hashes match their actual raw encoding; do not silently accept an arbitrary mismatch. No score values or method choices are changed.',registered_utc=now()))
    for c in p['cells']:
        name=c['name'];score=ROOT/'scores/common-horizon-v3'/name/'summary.json'
        enqueue(spec('neural-score-identity-'+name+'-v1',MODULE+'.neural_identity_audit',['audit',name],
            threads=1,memory=2,seconds=300,disk=.01,outputs=[BASE/(name+'.json')]),
            dependencies=[dict(path=str(score),status='complete'),{**bind(REG),'status':'registered'}])
    enqueue(spec('neural-score-identity-report-v1',MODULE+'.neural_identity_audit',['report'],threads=1,
        memory=2,seconds=120,disk=.01,outputs=[REPORT]),dependencies=[dict(path=str(BASE/(c['name']+'.json')),status='passed') for c in p['cells']])


def audit(name):
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.truth import array_sha256
    reg=read(REG);assert reg['source']==bind(__file__);checked(reg['scoring_registration'])
    c=next(v for v in reg['cells'] if v['name']==name)
    path=ROOT/'scores/common-horizon-v3'/name/'summary.json';d=read(path)
    assert d['status']=='complete' and d['registration']==reg['scoring_registration']
    fit=read(checked(d['identity']['fit']));truth=read(checked(reg['truth']));source=Source('openalex-denseon')
    identities={};certificate={}
    for role,field,sort in [('dev_queries','query_ids_sha256',False),('ref_heldout','reference_ids_set_sha256',True)]:
        value=fit['inference_roles'][role]
        assert sha(value['ids_path'])==value['ids_sha256']
        raw=source.arrays(role)[1];saved=np.load(value['ids_path'],mmap_mode='r')
        np.testing.assert_array_equal(saved,raw)
        canonical=np.asarray(raw,np.int64)
        np.testing.assert_array_equal(canonical.astype(raw.dtype),raw)
        raw_hash=array_sha256(np.sort(raw) if sort else raw)
        canonical_hash=array_sha256(np.sort(canonical) if sort else canonical)
        assert d['identity'][field]==raw_hash
        assert truth[field]==canonical_hash
        certificate[field]=canonical_hash
        identities[role]=dict(rows=len(raw),source_dtype=str(raw.dtype),canonical_dtype=str(canonical.dtype),
            raw_encoded_hash=raw_hash,canonical_encoded_hash=canonical_hash,
            saved_inference_ids=dict(path=value['ids_path'],sha256=value['ids_sha256']),
            exact_ordered_identity_replay=True,lossless_conversion=True,canonical_truth_identity_match=True)
    source.close();groups=np.load(checked(reg['groups']))
    assert len(groups)==4096 and len(np.unique(groups))==4096
    # Every development family is one query; the factorial's paired-row
    # bootstrap is therefore also a paired-family bootstrap on this panel.
    immutable(BASE/(name+'.json'),dict(status='passed',registration=bind(REG),score=bind(path),fit=d['identity']['fit'],
        original_identity=d['identity'],canonical_comparison_identity=dict(d['identity'],**certificate),roles=identities,
        development_queries=4096,development_identity_families=4096,paired_row_and_family_sampling_equivalent=True,
        score_arrays_unchanged=True,completed_utc=now()))


def report():
    reg=read(REG);assert reg['source']==bind(__file__);records=[]
    for c in reg['cells']:
        p=BASE/(c['name']+'.json');d=read(p);assert d['status']=='passed' and d['registration']==bind(REG)
        records.append(bind(p))
    immutable(REPORT,dict(status='passed',registration=bind(REG),certificates=records,
        canonical_identities_match_frozen_truth=True,all_numerical_arrays_unchanged=True,
        interpretation='This repairs the interpretation of dtype-dependent metadata hashes without rewriting historical results or changing which work/article IDs were evaluated.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
