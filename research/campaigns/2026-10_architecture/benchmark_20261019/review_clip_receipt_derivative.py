"""Carry a passing CLIP role audit across a source-receipt-only correction.

No role is redrawn. Full-source closure/replay is inherited from the bound
parent audit; every role selector, stable ID, and component file is rehashed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, write
from .schema import validate_manifest
from .source_store import open_verified_store


def audit(old_path,new_path,parent_path,output):
    if output.exists():
        raise FileExistsError(output)
    old,new,parent = map(read,(old_path,new_path,parent_path))
    assert old['dataset_id'] == new['dataset_id'] == 'monet-clip'
    assert parent['status'] == 'passed' and not parent['failures']
    assert parent['manifest_sha256'] == binding(old_path)['sha256']
    # Equality of every other field preserves policy, source universe,
    # identities, candidate pool, exclusions, role order and query groups.
    normalized = deepcopy(new)
    normalized['manifest_id'] = old['manifest_id']
    for key in ('source','source_vector_identity'):
        for field in ('vector_receipt_path','vector_receipt_sha256'):
            normalized[key][field] = old[key][field]
    assert normalized == old
    validate_manifest(new,require_verified=True)
    source = new['source']
    receipt_path = Path(source['vector_receipt_path'])
    assert binding(receipt_path)['sha256'] == source['vector_receipt_sha256']
    receipt = read(receipt_path)
    assert receipt['status'] == 'complete' and len(receipt['sources']) == 1
    assert receipt['source_manifest'] == binding(source['vector_manifest_path'])
    proof_binding = receipt['upstream_verification']
    assert binding(proof_binding['path'])['sha256'] == proof_binding['sha256']
    proof = read(proof_binding['path'])
    assert proof['status'] == 'verified'
    parent_sidecars = {x['path']:x['sha256'] for x in parent['checked_sidecars']}
    assert parent_sidecars[proof_binding['path']] == proof_binding['sha256']
    digest = receipt['digest_scan']
    assert digest['path'] == proof['digest_receipt_path'] == old['source']['vector_receipt_path']
    assert digest['sha256'] == proof['digest_receipt_sha256'] == old['source']['vector_receipt_sha256']
    assert binding(digest['path'])['sha256'] == digest['sha256']
    assert parent_sidecars[digest['digest_path']] == digest['digest_sha256'] == proof['vector_digest_sha256']
    assert receipt['source_manifest']['path'] == proof['source_manifest_path']
    assert receipt['source_manifest']['sha256'] == proof['source_manifest_sha256']
    record = receipt['sources'][0]
    for field,source_field in [('sha256','source_sha256'),('bytes','source_bytes'),
                                ('mtime_ns','source_mtime_ns'),('shape','source_shape'),('dtype','source_dtype')]:
        assert record[field] == proof[source_field]
    checked=[]
    for arrays,hashes in [('role_arrays','role_array_sha256'),('role_id_arrays','role_id_sha256'),
                          ('role_identity_component_arrays','role_identity_component_sha256')]:
        for name,path in new.get(arrays,{}).items():
            original=(old_path.parent/old[arrays][name]).resolve()
            current=(new_path.parent/path).resolve()
            assert original == current
            item=binding(current);assert item['sha256']==new[hashes][name]==old[hashes][name]
            checked.append(item)
    with open_verified_store(source) as store:
        assert tuple(store.shape) == tuple(source['shape'])
        assert str(store.dtype) == 'float32'
    result=deepcopy(parent)
    result.update(schema='benchmark-manager-role-source-receipt-derivative-audit-v1',
                  manifest_path=str(new_path),manifest_sha256=binding(new_path)['sha256'],
                  manifest_id=new['manifest_id'],reviewed_utc=datetime.now(timezone.utc).isoformat(),
                  parent_manifest=binding(old_path),parent_full_source_audit=binding(parent_path),
                  source_receipt=binding(receipt_path),source_upstream_verification=binding(proof_binding['path']),
                  derivative_role_file_checks=checked,
                  scope='Source receipt metadata correction only. Full-source identity closure and seeded replay inherited from the bound parent audit; every other manifest field unchanged and all role files rehashed.',
                  full_source_replay_rerun=False,source_vector_values_read=False,reviewer_code=binding(__file__))
    result['parent_full_audit_seconds']=result.pop('seconds',None)
    result['checked_sidecars'].append(binding(receipt_path))
    write(output,result)
    return {k:result[k] for k in ('status','manifest_sha256','manifest_id','failures')}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('old','new','parent-audit','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.old,a.new,a.parent_audit,a.output)))
