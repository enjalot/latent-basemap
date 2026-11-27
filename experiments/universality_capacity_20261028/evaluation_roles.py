"""Freeze numerical evaluation panels before any capacity outcomes."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-evaluation-panels-v1.json'
ROLE_COUNTS={'dev':4096,'fitted_A':512,'fitted_B':512,'fitted_C':512,'calibration':1024}


def register():
    panels={}
    for ds in ['openalex','monet']:
        roles=read(ROOT/'data'/ds/'roles.json')
        # An outcome-independent selection inside the already frozen dev role.
        dense=np.sort(np.random.default_rng(271028).choice(4096,1024,replace=False))
        panels[ds]=dict(roles=bind(ROOT/'data'/ds/'roles.json'),dense_dev_positions=dense.tolist(),
            main_queries=[dict(role=k,count=v,selection='first rows of the frozen randomized role order') for k,v in ROLE_COUNTS.items()],
            primary_reference=dict(role='reference_clean',count=1000000),
            secondary_reference=dict(role='reference_clean',count=4000000),
            serving_references=[dict(role='reference_serving',count=n) for n in [1000000,4000000]],
            allowed_larger_ladders=roles['reference_ladders'] if 'reference_ladders' in roles else 'Declared in frozen roles.json; larger jobs require measured calibration and new admission.')
    immutable(REG,dict(status='registered',experiment_id='UC-U2-evaluation-panels-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),reader=bind(sources.__file__),datasets=panels,
        primary_scope='Conditional natural record-weighted means on 4096 frozen dev queries against identical clean 1M references. Whole source/exact-vector families are excluded across training/query/reference roles.',
        rotated_scope='512 queries from each of A/B/C 1M support against identical references. For the current stream-A fits, A is fitted and B/C are disjoint unseen support samples. These are separate populations, not paired fitted/unseen identities.',
        calibration_scope='First 1024 of the 16384 frozen calibration records, excluded from gradients; can define source-density strata and calibration-only reliability models. They never substitute for dev performance.',
        dense_scope='The fixed 1024-query dev subset is selected now, before fit or density outcomes, and reused at every reference tier. The separate 256-query cost panel is the first 256 calibration records.',
        geometry='All 16384 alignment-fit and 16384 independent alignment-check records; only alignment-fit estimates similarity transforms. Publish reflection, scale and native/aligned radius-normalized movement.',
        metrics='B15/B250/B2000 plus 0.01/0.1/1 percent budgets, exact fractional source/map cutoff ties; inverse budgets for 10/25/50/75/90 percent recovery, zero and lower-tail recovery, source-distance excess, coverage and density. Family-based intervals are conditional on the fixed fits.',
        confirmation='No confirmation numerical access; no old fresh outcomes or reserve.',
        forecast=dict(cpu_core_hours_bound=2,host_gib=4,new_disk_gib=.3)))
    for ds in panels:
        enqueue(spec('08-evaluation-panels-'+ds,MODULE+'.evaluation_roles',['prepare',ds],threads=4,memory=4,seconds=900,disk=.15,
            outputs=[ROOT/'data'/ds/'evaluation-v1/complete.json'],card='U0',experiment='UC-U2-evaluation-panels-v1',
            registration=REG,sources=[__file__,sources.__file__],category='preparation'),
            [dict(path=str(ROOT/'reports'/f'reader-{ds}-v1.json'),status='complete')])


def prepare(ds):
    t=time.monotonic();r=read(REG);checked(r['source']);checked(r['reader']);s=sources.Source(ds)
    assert bind(s.role_path)==r['datasets'][ds]['roles']
    out=ROOT/'data'/ds/'evaluation-v1';out.mkdir(exist_ok=True)
    xs=[];ids=[];families=[];global_rows=[];ranges={};cursor=0
    components=np.load(ROOT/'data'/ds/'components.u32.npy',mmap_mode='r')
    for role_name,count in ROLE_COUNTS.items():
        role=s.role(role_name,count);xs.append(role.materialize());ids.append(np.asarray(role.ids,dtype=np.int64))
        families.append(components[role.rows]);global_rows.append(role.rows);ranges[role_name]=[cursor,cursor+count];cursor+=count
    assert len(np.unique(np.concatenate(ids)))==cursor
    np.savez(out/'queries.npz',vectors=np.concatenate(xs),ids=np.concatenate(ids),families=np.concatenate(families),
        source_rows=np.concatenate(global_rows),dense_positions=np.asarray(r['datasets'][ds]['dense_dev_positions'],np.int64))
    align={}
    for name in ['alignment_fit','alignment_check']:
        role=s.role(name);path=out/(name+'.npz');np.savez(path,vectors=role.materialize(),ids=role.ids)
        align[name]=bind(path)
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        roles=bind(s.role_path),queries=bind(out/'queries.npz'),query_ranges=ranges,alignment=align,
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    s.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
