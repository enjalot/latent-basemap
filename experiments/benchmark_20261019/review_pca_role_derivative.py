"""Independently review the paired DINO PCA cache and inherited role closure.

Reads identity selectors and opaque file bytes for hashing. No vector values
are interpreted, transformed, inferred, or scored by this reviewer.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write
from .schema import validate_manifest
from .source_store import open_verified_store


def audit(request_path, job_path, output):
    if output.exists():
        raise FileExistsError(output)
    request = read(request_path)
    checked = {}
    def verify(item):
        path = Path(item['path']).resolve()
        if str(path) not in checked:
            checked[str(path)] = sha(path)
        assert checked[str(path)] == item['sha256'], str(path)
        return path
    for key in ('manifest','parent_manifest','parent_full_source_audit','cache_manifest',
                'cache_receipt','pca_identity_receipt','pca_fit_identity_audit','deriver_code'):
        verify(request[key])
    old_path, new_path = [Path(request[k]['path']) for k in ('parent_manifest','manifest')]
    old, new, parent, cm, cr, pr = [read(request[k]['path']) for k in
        ('parent_manifest','manifest','parent_full_source_audit','cache_manifest','cache_receipt','pca_identity_receipt')]
    assert old['dataset_id']=='monet-dino-full' and new['dataset_id']=='monet-dino-pca768'
    assert parent['status']=='passed' and not parent['failures']
    assert parent['manifest_sha256']==request['parent_manifest']['sha256']
    validate_manifest(new,require_verified=True)
    assert new['manifest_id']==request['manifest_id']
    assert set(new)-set(old)=={'derivation'}
    varying={'dataset_id','manifest_id','derivation','source','source_vector_identity',
             'identity_audit','role_arrays','role_id_arrays','role_identity_component_arrays'}
    for key in set(old)-varying:
        assert old[key]==new[key], key
    role_checks=[]
    for section,hashes in [('role_arrays','role_array_sha256'),('role_id_arrays','role_id_sha256'),
                           ('role_identity_component_arrays','role_identity_component_sha256')]:
        assert set(old[section])==set(new[section])
        for name,filename in old[section].items():
            previous=(old_path.parent/filename).resolve()
            current=(new_path.parent/new[section][name]).resolve()
            assert current==previous and old[hashes][name]==new[hashes][name]
            verify({'path':str(current),'sha256':new[hashes][name]})
            role_checks.append({'role':name,'section':section,**binding(current)})
    assert len(role_checks)==20
    oi,ni=old['identity_audit'],new['identity_audit']
    def edges(identity):
        return sorted((v['path'],v['sha256']) for v in
                      [identity['exact_vector_digests'],*identity['family_ids'].values()])
    assert edges(oi)==edges(ni)
    changed_identity={'exact_vector_digests','family_ids','sidecars','source_identity_receipts','limitations'}
    assert set(oi)==set(ni)
    for key in set(oi)-changed_identity:
        assert oi[key]==ni[key],key
    additions=[{'name':'pca-selected-cache-manifest.json',**request['cache_manifest']},
               {'name':'pca-selected-cache-receipt.json',**request['cache_receipt']}]
    for key in ('sidecars','source_identity_receipts'):
        assert ni[key]==oi[key]+additions
    assert ni['limitations'][:len(oi['limitations'])]==oi['limitations']
    assert ni['exact_vector_digests']['path']==pr['digests']['path']
    assert ni['exact_vector_digests']['sha256']==pr['digests']['sha256']
    assert pr['checks']['all_rows_valid'] is True and pr['rows']==103816750
    parent_sidecars={x['path']:x['sha256'] for x in parent['checked_sidecars']}
    for path,digest in edges(ni):
        assert parent_sidecars[path]==digest
    source=new['source'];old_source=old['source']
    assert set(source)==set(old_source)
    for key in set(source)-{'shape','metric','preprocessing','vector_manifest_path','vector_manifest_sha256',
                             'vector_receipt_path','vector_receipt_sha256'}:
        assert source[key]==old_source[key],key
    assert source['shape']==[103816750,768] and source['dtype']=='<f2'
    assert new['source_vector_identity']=={k:source[k] for k in
        ('vector_manifest_path','vector_manifest_sha256','vector_receipt_path','vector_receipt_sha256')}
    assert binding(source['vector_manifest_path'])==request['cache_manifest']
    assert binding(source['vector_receipt_path'])==request['cache_receipt']
    assert cm['assignment']==cr['assignment']=={**request['parent_manifest'],'manifest_id':old['manifest_id']}
    assert cr['status']=='complete' and cr['source_manifest']==request['cache_manifest']
    assert cm['pca_identity_receipt']==cr['pca_identity_receipt']==request['pca_identity_receipt']
    assert cm['source_identity']==cr['source_identity']==old['source_vector_identity']
    assert cr['match_count']==cr['cached_rows']==cm['cached_rows']==13008192
    assert cr['mismatch_count']==0 and cm['checks']==cr['checks']
    assert cr['checks']['selected_digest_match_count']==13008192
    assert cr['checks']['selected_digest_mismatch_count']==0
    assert cr['checks']['inference_or_scoring_performed'] is False
    assert cr['checks']['test_outcomes_read'] is False
    assert cr['checks']['physical_block_rows']==20000 and cr['checks']['blas_threads']==4
    for key in ('vectors','ordered_source_rows'):
        assert cm[key]==cr[key]
        path=verify(cm[key]);stat=path.stat()
        assert stat.st_size==cm[key]['bytes'] and stat.st_mtime_ns==cm[key]['mtime_ns']
    order=np.load(cm['ordered_source_rows']['path'],allow_pickle=False)
    primary=[np.load(new['role_arrays'][name],allow_pickle=False) for name in
             ('train_4m','proj_8m','ref_heldout','dev_queries','test_queries')]
    expected=np.sort(np.concatenate(primary).astype(np.uint64))
    assert len(expected)==13008192 and np.array_equal(order,expected)
    assert np.all(order[1:]>order[:-1])
    transform=request['pca_transform']
    for key in ('model','manifest'):
        assert transform[key+'_path']==pr['pca_transform'][key+'_path']
        assert transform[key+'_sha256']==pr['pca_transform'][key+'_sha256']
        verify({'path':transform[key+'_path'],'sha256':transform[key+'_sha256']})
    with np.load(transform['model_path'],allow_pickle=False) as model:
        for key in ('mean','components'):
            digest=hashlib.sha256(np.asarray(model[key],dtype=np.float32).tobytes()).hexdigest()
            assert digest==transform[key+'_sha256']==pr['pca_transform'][key+'_sha256']
    job=read(job_path)
    assert job['status']=='complete' and job['returncode']==0
    gate_meta=cr['test_gate_receipt'];gate_path=verify(gate_meta);gate=read(gate_path)
    assert gate_meta['purpose']=='pca_materialization' and gate_meta['stage']=='blind_fixed_preprocessing'
    assert gate_meta['role_manifest_sha256']==request['parent_manifest']['sha256']
    grant=next(x for x in gate['grants'] if x['id']==gate_meta['grant_id'])
    assert grant['role_manifest']==request['parent_manifest']
    assert gate_meta['context']==grant['context']
    assert gate['freeze']['sha256']=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    verify(gate['freeze'])
    before,after=[read(job[k]['path']) for k in ('source_snapshot_before','source_snapshot_after')]
    for item in grant['code']:
        relative=str(Path(item['path']).relative_to(before['repo']))
        assert before['files'][relative]==after['files'][relative]==item['sha256']
        verify(item)
    for item in grant['artifacts'].values():
        verify(item)
    assert datetime.fromisoformat(gate['issued_utc'])<datetime.fromisoformat(job['started_utc'])
    with open_verified_store(source) as store:
        assert tuple(store.shape)==(103816750,768) and store.cached_rows==13008192
        assert store.dtype==np.dtype('<f2')
        assert np.array_equal(store.available_source_rows,order)
    result=deepcopy(parent)
    result.update(schema='benchmark-manager-paired-pca-role-derivative-audit-v1',
                  manifest_path=str(new_path),manifest_sha256=request['manifest']['sha256'],
                  manifest_id=new['manifest_id'],parent_manifest=request['parent_manifest'],
                  parent_full_source_audit=request['parent_full_source_audit'],
                  cache_receipt=request['cache_receipt'],cache_job=binding(job_path),
                  derivative_role_file_checks=role_checks,paired_identity_edges_unchanged=True,
                  all_primary_roles_exactly_cover_cache=True,cache_digest_match_count=13008192,
                  cache_payload_sha256_rechecked=True,source_vector_values_interpreted=False,
                  full_source_closure_replayed=False,reviewer=binding(__file__),
                  reviewed_utc=datetime.now(timezone.utc).isoformat(),checked_derivative_files=checked,
                  scope='Full-source closure and seeded role replay inherited from passing parent audit. Identity edge set, every paired role file, cache global-row mapping, frozen transform, all-row digest-match receipt, payload hash and execution snapshots independently verified.')
    result['parent_full_audit_seconds']=result.pop('seconds',None)
    result['checked_sidecars']+=additions
    write(output,result)
    return {'status':'passed','manifest':request['manifest'],'output':binding(output)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('request','job','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.request,a.job,a.output)))
