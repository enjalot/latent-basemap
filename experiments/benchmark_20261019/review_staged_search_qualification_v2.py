"""Independently replay saved cache-qualification arrays and execution bindings."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


def checked(item):
    assert binding(item['path'])==item
    return read(item['path'])


def mismatch_rows(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    aa=np.ascontiguousarray(a).view(np.uint8).reshape(len(a),-1)
    bb=np.ascontiguousarray(b).view(np.uint8).reshape(len(b),-1)
    return np.flatnonzero(np.any(aa!=bb,axis=1)).tolist()


def review(root,admission_path,allow_failed_diagnostic=False):
    admission=read(admission_path);assert admission['status']=='admitted' and not admission['failures']
    job=checked(admission['job']);spec=checked(admission['spec'])
    receipt_path=root/'jobs'/job['id']/'receipt.json';execution=read(receipt_path)
    if allow_failed_diagnostic:
        assert execution['status']=='failed' and execution['returncode']==1
    else:
        assert execution['status']=='complete' and execution['returncode']==0
    retained_job=read(receipt_path.parent/'spec.json');assert retained_job==job
    assert execution['spec_sha256']==hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()
    qpath=Path(spec['output_dir'])/'qualification.json';assert str(qpath) in execution['expected_outputs']
    result=read(qpath)
    assert result['schema']=='benchmark-dino-staged-source-search-same-index-qualification-v2'
    if allow_failed_diagnostic:
        assert result['status']=='failed' and result['accepted'] is False and result['failures']
    else:
        assert result['status']=='passed' and result['accepted'] is True and not result['failures']
    assert result['same_index'] is True and result['test_role_values_read'] is False
    assert result['qualifier_spec_path']==admission['spec']['path'] and result['qualifier_spec_sha256']==admission['spec']['sha256']
    repo=Path(__file__).resolve().parents[2];snapshots=[]
    for label in ('source_snapshot_before','source_snapshot_after'):
        snapshot=read(execution[label]['path'])
        identity=hashlib.sha256(json.dumps(snapshot['files'],sort_keys=True).encode()).hexdigest()
        assert identity==snapshot['identity_sha256']==execution[label]['identity_sha256']
        snapshots.append(snapshot['files'])
    codes={}
    for name in ('qualify_staged_projection_search_v2','staged_projection_search_v2','projection_search',
                 'source_store','native_fit','schema'):
        cp=repo/'experiments/benchmark_20261019'/(name+'.py');digest=sha(cp);rel=str(cp.relative_to(repo))
        assert snapshots[0][rel]==snapshots[1][rel]==digest
        assert sha(root/'code/objects'/digest)==digest;codes[str(cp)]=digest
    for key,field in (('qualifier','qualifier'),('consumer','stage_adapter'),('frozen_projection_search','projection_search')):
        assert result[field+'_path']==admission[key]['path']
        assert result[field+'_sha256']==admission[key]['sha256']==sha(admission[key]['path'])
    for key in ('stage_receipt','cache_manager_review','abba_diagnostic','role_audit'):
        assert result[key+'_path']==spec[key+'_path'] and result[key+'_sha256']==spec[key+'_sha256']
        assert sha(spec[key+'_path'])==spec[key+'_sha256']
    cache_review=read(spec['cache_manager_review_path']);assert cache_review['status']=='passed'
    assert cache_review['stage_receipt']==binding(spec['stage_receipt_path'])
    search=read(spec['search_spec_path']);assert sha(spec['search_spec_path'])==spec['search_spec_sha256']
    assert result['base_search_spec_sha256']==spec['search_spec_sha256']
    assert result['role_manifest_id']==search['role_manifest_id']
    assert result['role_manifest_sha256']==search['role_manifest_sha256']==sha(search['role_manifest_path'])
    for k,v in result['frozen_search'].items():assert search[k]==v
    stage=read(spec['stage_receipt_path']);roles={}
    assert set(result['role_results'])=={'dev_queries','ref_heldout','projection'}
    expected_array_keys={'sample_query_rows','source_neighbors','staged_neighbors','source_similarities',
                         'staged_similarities','source_candidates','staged_candidates',
                         'source_normalized_queries','staged_normalized_queries'}
    for role,count in [('dev_queries',4096),('ref_heldout',128),('projection',128)]:
        record=result['role_results'][role];assert record['queries_compared']==count
        files=record['comparison_arrays'];assert set(files)==expected_array_keys
        arrays={}
        for name,item in files.items():
            assert binding(item['path'])==item and Path(item['path']).parent==qpath.parent
            arrays[name]=np.load(item['path'],allow_pickle=False)
        sr=search['roles'][role];selector=np.load(sr['store_rows'],mmap_mode='r',allow_pickle=False)
        if role=='dev_queries':chosen=np.arange(4096,dtype=np.int64)
        else:
            seed=search['audit_seed']+(1 if role=='ref_heldout' else 2)
            chosen=np.sort(np.random.default_rng(seed).choice(sr['rows'],128,replace=False))
        order=chosen[np.argsort(selector[chosen],kind='stable')]
        assert arrays['sample_query_rows'].dtype==np.int64
        assert np.array_equal(arrays['sample_query_rows'],order)
        cache_role='proj_1m' if role=='projection' else role
        cached=stage['roles'][cache_role];assert sha(cached['vectors_path'])==cached['vectors_sha256']
        assert result['stage_cache_roles'][cache_role]['vectors_sha256']==cached['vectors_sha256']
        raw=np.load(cached['vectors_path'],mmap_mode='r',allow_pickle=False)
        expected=np.asarray(raw[order],dtype=np.float32);expected/=np.linalg.norm(expected,axis=1,keepdims=True)
        assert expected.shape==(count,1536)
        assert not mismatch_rows(expected,arrays['source_normalized_queries'])
        assert not mismatch_rows(expected,arrays['staged_normalized_queries'])
        pairs=[('normalized_queries','normalizer_mismatch_rows','normalizer_byte_exact'),
               ('neighbors','final_neighbor_mismatch_rows','final_neighbors_byte_equal'),
               ('similarities','final_similarity_mismatch_rows','final_similarities_byte_equal')]
        acceptance_mismatches={}
        for suffix,rows_key,equal_key in pairs:
            left,right=arrays['source_'+suffix],arrays['staged_'+suffix]
            assert left.shape==(count,1536 if suffix=='normalized_queries' else 15)
            assert left.dtype==np.dtype('int32' if suffix=='neighbors' else 'float32')
            assert np.isfinite(left).all() and np.isfinite(right).all()
            bad=mismatch_rows(left,right)
            assert record[rows_key]==bad and record[equal_key]==(not bad)
            acceptance_mismatches[suffix]=bad
        for key in ('source_neighbors','staged_neighbors'):
            assert np.all(arrays[key]>=0) and np.all(arrays[key]<524288)
            assert np.all(np.diff(np.sort(arrays[key],axis=1),axis=1)>0)
        src,dst=arrays['source_candidates'],arrays['staged_candidates']
        assert src.shape==dst.shape==(count,128) and src.dtype.kind==dst.dtype.kind=='u'
        assert np.all(src<524288) and np.all(dst<524288)
        order_bad=mismatch_rows(src,dst)
        set_bad=np.flatnonzero(np.any(np.sort(src,axis=1)!=np.sort(dst,axis=1),axis=1)).tolist()
        assert record['raw_candidate_order_byte_equal']==(not order_bad)
        assert record['candidate_set_equal']==(not set_bad)
        for label,indices in [('raw_candidate_order',order_bad),('candidate_set',set_bad)]:
            assert record[label+'_mismatch_rows']==len(indices)
            assert record[label+'_first_mismatch_rows']==indices[:32]
            assert record[label+'_mismatch_query_rows']==indices
        accepted=not any(acceptance_mismatches.values())
        assert record['accepted']==accepted
        roles[role]={'queries':count,'independent_normalization_replay':'byte-exact',
                     'acceptance_mismatches':acceptance_mismatches,'accepted':accepted,
                     'raw_candidate_order_mismatches':len(order_bad),'candidate_set_mismatches':len(set_bad),
                     'checked_arrays':files}
        del arrays,raw,expected,selector
    failures=[name for name,record in roles.items() if not record['accepted']]
    assert set(failures)==set(result['failures'])
    assert result['accepted']==(not failures)
    return {'schema':'manager-staged-search-qualification-array-execution-review-v2',
            'status':'diagnostic_replayed' if allow_failed_diagnostic else 'passed',
            'failures':[],'qualification_failures':failures,'production_qualified':not failures,
            'reviewed_utc':datetime.now(timezone.utc).isoformat(),
            'reviewer':binding(__file__),'admission':binding(admission_path),'qualification':binding(qpath),
            'execution':binding(receipt_path),'executed_sources':codes,'roles':roles,
            'unrelated_source_changes':execution['source_files_changed_during_job'],
            'scope':'All 4096 dev rows and 128 fixed witnesses per other public role; exact saved-array comparisons and cache normalization replay. Original-source byte identity is established by the linked all-row cache review. No claim of ANN determinism outside these samples.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','admission','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--allow-failed-diagnostic',action='store_true')
    a=p.parse_args();assert not a.output.exists()
    write(a.output,review(a.root,a.admission,a.allow_failed_diagnostic))
