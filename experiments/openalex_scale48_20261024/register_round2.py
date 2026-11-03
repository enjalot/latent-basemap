from .common import *
from .queue import enqueue
from .jobs import spec
from .enqueue_reference import run as queries


def run():
    result=read(ROOT/'reports/round01-comparison-v1.json')
    assert all(r['selection_gate'] for r in result['records'])
    immutable(ROOT/'registrations/round02-scale-decision-v1.json',dict(status='registered',created_utc=now(),
        basis=bind(ROOT/'reports/round01-comparison-v1.json'),question='Do reference-only cold fitting and occupancy retain the1M gains at4M and8M references?',
        condition='Fixed512 owners inherited from corrected2M support. This changes reference population N, not support M.',
        arms=['warm2504M','cold10004M','cold1000+occupancy4M','cold10008M','cold1000+occupancy8M'],
        optimizer_exposure='65536 updates,batch256at4M,batch512at8M gives4.194304anchor exposures per reference; fixedLR.0025cosine,tau.1,penalty.01.',
        unusual_idea=dict(name='Finite-size scaling with matched particle exposure',adaptation='Treat reference occupancy as a particle system; hold per-particle anchor exposure and local movement units fixed while growing population. Test density-conditioned departures instead of extrapolating an update-count-only law.',sources=['https://arxiv.org/abs/2205.10287','https://docs.onetep.org/onetep_edft_documentation.html']),
        gate='PairedB15 lower>0 and B2000 lower>=-.005 versus warm+samequerypredictor at each scale. RetainFFR,cohorts,zero tails and cost even if gate fails.',protected_roles_opened=False))
    old=read(WINDOW/'registrations/round61-v1.json')
    envpython='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    for n,workers in [(4000000,8),(8000000,16)]:
        label=str(n//1000000)+'m'
        if n==4000000:
            pname='reference-prefix4000000-fixed512-v1';pf=ROOT/'partitions'/pname/'partition.json';gf=ROOT/'data/local-graphs'/pname/'complete.json'
            assert read(gf)['status']=='complete'
        else:pf=Path(old['partition']['path']);gf=Path(old['graph']['path'])
        arms=['warm250','cold1000'] if n==4000000 else ['cold1000']
        names={arm:f'reference{label}-N2-fixed512-{arm}-s42' for arm in arms}
        rp=ROOT/'registrations'/f'round02-reference-only-{label}-v1.json'
        reg=dict(status='registered',created_utc=now(),round=2,arms=arms,names=names,reference_count=n,workers=workers,seed=42,
            partition=bind(pf),graph=bind(gf),query_methods=['micro_source10','queryfermi_source10','querygeometry_source15_r1'],
            decision=bind(ROOT/'registrations/round02-scale-decision-v1.json'),protected_roles_opened=False)
        immutable(rp,reg)
        for arm in arms:
            identifier='r02-reference'+label+'-'+arm;p=ROOT/'specs'/f'{identifier}.job.json'
            seconds=1500 if arm=='warm250' else 4500 if n==4000000 else 7200
            fp=ROOT/'fits'/names[arm]/'fit.json'
            immutable(p,dict(id=identifier,argv=[envpython,'-m',MODULE+'.reference_layout',str(rp),arm],gpu=False,is_fit=True,
                seconds=seconds,threads=workers,memory_gib=16 if n==4000000 else 32,disk_gib=.25,expected_outputs=[str(fp)]))
            enqueue(p,priority=30 if n==4000000 else 35)
            queries(names[arm],'r02-'+label+'-'+arm,'reference_score_v2')
        name=f'reference{label}-N2-fixed512-cold1000-fermi-u65536-s42'
        template=read(ROOT/'registrations/round01-reference-occupancy-1m-v1.json')
        template.update(round=2,created_utc=now(),name=name,parent=str(ROOT/'fits'/names['cold1000']/'fit.json'),
            batch=256 if n==4000000 else 512,panel=f'projection-{n}',decision=bind(ROOT/'registrations/round02-scale-decision-v1.json'))
        rp2=ROOT/'registrations'/f'round02-reference-occupancy-{label}-v1.json';immutable(rp2,template)
        p=spec('r02-reference'+label+'-occupancy',MODULE+'.reference_occupancy',[rp2],gpu=True,fit=True,
            seconds=1500 if n==4000000 else 2400,threads=4,memory=36 if n==4000000 else 48,disk=.25,
            outputs=[ROOT/'fits'/name/'fit.json'])
        enqueue(p,dependencies=[template['parent']],priority=18)
        queries(name,'r02-'+label+'-occupancy','reference_score_v2')


if __name__=='__main__':run()
