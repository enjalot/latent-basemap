"""Regenerate the retired Fineweb cache in this campaign, requiring exact bytes."""
from .common import *
from .jobs import enqueue,spec
import copy
import sys

FOLDER=ROOT/'data/restored-fineweb4m'
RESULT=ROOT/'reports/restored-fineweb4m-v1.json'
REG=ROOT/'registrations/restored-fineweb4m-v1.json'


def register():
    from experiments.benchmark_20261019 import gather_role
    original_spec=PRIOR/'benchmarks/jina-fineweb-en/4m/specs/U2-d.admission-v2.json'
    original_gather=PRIOR/'benchmarks/jina-fineweb-en/4m/materialized/gather_receipt.json'
    parent=read(original_gather);value=copy.deepcopy(read(original_spec))
    value.update(output_path=str(FOLDER/'train_vectors.npy'),receipt_path=str(FOLDER/'gather_receipt.json'),
        role_name='train_4m',batch_rows=1024,output_dtype='<f2')
    value['roles']={'train':value['roles']['train']}
    path=ROOT/'specs/restored-fineweb4m-v1.gather.json';immutable(path,value)
    immutable(REG,dict(status='registered',source=bind(__file__),gather_core=bind(gather_role.__file__),
        original_spec=bind(original_spec),original_gather=bind(original_gather),gather_spec=bind(path),
        expected_output_sha256=parent['output']['sha256'],expected_bytes=parent['output']['bytes'],
        scope='Restore a reproducible materialized cache only; original source shards remain present. Write exclusively in the new campaign. No change to role identities, vector dtype or graph.'))
    enqueue(spec('restore-fineweb4m-v1',MODULE+'.restore_fineweb4m',['run'],threads=1,memory=10,
        seconds=900,disk=6,outputs=[RESULT]),dependencies=[{**bind(REG),'status':'registered'}])


def run():
    from experiments.benchmark_20261019 import gather_role
    reg=read(REG);assert reg['source']==bind(__file__) and reg['gather_core']==bind(gather_role.__file__)
    result=gather_role.run(str(checked(reg['gather_spec'])))
    assert result['status']=='complete',result
    assert result['output']['sha256']==reg['expected_output_sha256'] and result['output']['bytes']==reg['expected_bytes']
    prior=read(checked(reg['original_gather']))
    assert result['role_identity']==prior['role_identity'] and result['role_manifest_id']==prior['role_manifest_id']
    immutable(RESULT,dict(status='complete',registration=bind(REG),restored_gather=bind(FOLDER/'gather_receipt.json'),
        output=result['output'],exact_original_npy_bytes_reproduced=True,source=bind(__file__),completed_utc=now()))
    print('Fineweb4M cache restored with exact original SHA256.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
