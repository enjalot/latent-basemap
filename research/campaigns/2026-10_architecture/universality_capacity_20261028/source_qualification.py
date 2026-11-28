"""Check the new role reader before graph or fit outcomes."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import sys,time
import numpy as np

REG=ROOT/'registrations/U0-selector-reader-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U0-selector-reader-v1',campaign=bind(ROOT/'campaign.json'),created_utc=now(),
        source=bind(__file__),reader=bind(sources.__file__),
        question='Can new roles reproduce frozen source bytes and PCA preprocessing without full embedding copies or numerical access to sealed roles?',
        controls='20,003training rows spanning full/final blocks; reversed and arbitrary batch splits must match exact stored PCA digests and ordered role identity. ForOpenAlex rawstoredFP16exactparity. Denyconfirmation/unknownrolesbeforevectorreads. No learned models or quality outcomes.',
        arithmetic='CPUFP32PCA,20,000-rowpaddedGEMM,4BLASthreads,FP16cast. Every requestedMONETrow must match fullsource recordedBLAKE2b128. Failure blocks this reader; a physical20Kblock reconstruction would require a separately bound repair, not an unrecorded numerical substitution.',
        forecast=dict(cpu_core_hours_bound=2.5,ram_gib=4,disk_gib=.01)))
    for ds in ['openalex','monet']:
        enqueue(spec('03-reader-'+ds,MODULE+'.source_qualification',['run',ds],threads=4,memory=4,seconds=900,disk=.01,
            outputs=[ROOT/'reports'/f'reader-{ds}-v1.json'],card='U0',experiment='UC-U0-selector-reader-v1',registration=REG,sources=[__file__,sources.__file__],category='preparation'),
            [dict(path=str(ROOT/'data'/ds/'roles.json'),status='complete')])

def run(ds):
    started=time.monotonic();r=read(REG);checked(r['reader']);s=sources.Source(ds)
    for name in ['confirmation_sealed','not_a_role']:
        try:s.role(name)
        except ValueError:pass
        else:raise AssertionError('closedrolewasallowed')
    v=s.role('train_A_1000000');pos=np.arange(20003);a=v[pos]
    b=v[pos[::-1]][::-1];np.testing.assert_array_equal(a,b)
    c=np.concatenate([v[pos[:17]],v[pos[17:20000]],v[pos[20000:]]]);np.testing.assert_array_equal(a,c)
    assert a.shape==(20003,768) and np.isfinite(a).all()
    immutable(ROOT/'reports'/f'reader-{ds}-v1.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),reader=r['reader'],
        roles=bind(s.role_path),dataset=ds,rows=20003,reversed_and_split_exact_parity=True,closed_role_denials_passed=True,
        source_bindings=s.source_bindings,monet_exact_digest_checks=s.verified_rows,source_read_seconds=s.read_seconds,pca_seconds=s.pca_seconds,
        source_values_are_training_role_only=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    s.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
