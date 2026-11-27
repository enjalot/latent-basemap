"""The qualified checkpoint accounting rule, with the two 16D owners included."""
from .common import *
from . import materialized_disk as base

REG=ROOT/'registrations/operations-materialized-disk-v46.json'


def usage(root,active):
    if not REG.exists():return base.usage(root,active)
    r=read(REG);checked(r['source']);checked(r['base_source'])
    assert read(checked(r['qualification']))['status']=='passed'
    eligible,proof=base.eligible_inodes(active,r['approved_owners'])
    result=base.snapshot([root,SECONDARY,DOCS,RUNTIME],active,eligible)
    result['ownership_evidence']=proof;result['registration']=bind(REG)
    return result
