"""Prioritize six bounded descriptive checks needed for the next experiment."""
from .common import *
from . import density_owner as audit
from . import dimensional_annealing as annealing
from . import reference_voxel_refit as voxel
from . import support_reference_transfer as matched
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    audit.validate()
    models={matched.paths(2,1000000)['cold'],*annealing.case(2,1000000)['names'].values(),
        *voxel.paths(2,1000000)['names'].values()}
    assert len(models)==6
    plan=[]
    for rp in sorted((ROOT/'registrations/density-owner-decomposition').glob('*.json')):
        r=read(rp)
        if r['labels']['model'] not in models:continue
        ident='density-owner-'+rp.stem;qp=ROOT/'queue'/(ident+'.json');q=read(qp);s=read(q['job']['path'])
        assert not (ROOT/'jobs'/ident/'state.json').exists() and not Path(r['output']).exists()
        assert bind(q['job']['path'])==q['job'] and not s['gpu'] and not s['is_fit']
        assert s['seconds']==120 and s['memory_gib']==2 and s['threads']==1 and q['priority']==94
        plan.append(dict(original_id=ident,successor=ident+'-early-v1',model=r['labels']['model'],
            original_queue=bind(qp),original_job=q['job'],old_priority=q['priority'],new_priority=37))
    assert len(plan)==6 and {p['model'] for p in plan}==models
    reg=ROOT/'registrations/density-owner-early-readout-v1.json'
    immutable(reg,dict(status='registered',source=bind(Path(__file__)),audit=bind(audit.REG),plan=plan,
        purpose='Read the density decomposition of the unchanged native/3D/PCA and three R28 initial controls before choosing the next scientific round. No numerical-quality value chooses these six roles.',
        qualification='Successor specs are equal in every field except ID; numerical argv, outputs, dependencies, runtime, memory and threads remain identical. No started job is replaced; all canonical reservation and deadline rules remain active.',
        registered_utc=now()))
    revisions=[]
    for row in plan:
        q=read(row['original_queue']['path']);s=read(row['original_job']['path']);ident=row['original_id'];new=row['successor']
        assert not (ROOT/'jobs'/ident/'state.json').exists()
        immutable(ROOT/'queue-cancelled'/(ident+'.json'),dict(successor=new,registration=bind(reg),
            reason='Priority-only bounded descriptive check; original job specification retained.',cancelled_utc=now()))
        job(new,s['argv'],gpu=s['gpu'],fit=s['is_fit'],seconds=s['seconds'],threads=s['threads'],
            memory=s['memory_gib'],disk=s['disk_gib'],outputs=s['expected_outputs'],dependencies=q['dependencies'],priority=37,env=s['env'])
        sp=ROOT/'specs'/(new+'.job.json');ns=read(sp)
        assert {k:v for k,v in ns.items() if k!='id'}=={k:v for k,v in s.items() if k!='id'}
        validate(ns,read(ROOT/'campaign.json'))
        revisions.append(dict(original=row['original_job'],successor=bind(sp),exact_non_ID_spec_replay=True))
    immutable(ROOT/'reports/density-owner-early-readout-v1.json',dict(status='complete',registration=bind(reg),
        revisions=revisions,no_numerical_change=True,completed_utc=now()))
    print('Six density decomposition checks receive earlier priority; numerical work and hard bounds unchanged.',flush=True)


if __name__=='__main__':run()
