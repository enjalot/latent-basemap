"""Matched projection-population controls for the reference-count scaling curve."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
import copy
import sys


def admit(count):
    n=int(count);label=f'{n//1000000}m';assert n in (1000000,2000000)
    pname=f'reference-prefix{n}-fixed512-v2'
    pf=ROOT/'partitions'/pname/'partition.json';gf=ROOT/'data/local-graphs'/pname/'complete.json'
    g=read(gf);p=read(pf)
    assert g['status']=='complete' and g['partition']==bind(pf)
    assert g['reference_rows_have_zero_query_endpoints'] and g['query_graph_rows_not_used_for_fit']
    assert g['reference_count']==p['reference_count']==n
    assert g['source']==bind(Path(__file__).with_name('reference_small_prefix.py'))
    reg=dict(status='registered',created_utc=now(),round=2,arms=['cold1000'],
        names={'cold1000':f'reference{label}-projection-N2-fixed512-cold1000-s42'},
        reference_count=n,workers=8,seed=42,partition=bind(pf),graph=bind(gf),
        query_methods=['micro_source10','queryfermi_source10','querygeometry_source15_r1'],
        decision=bind(ROOT/'registrations/nested-reference-scaling-v1.json'),protected_roles_opened=False)
    immutable(ROOT/'registrations'/f'nested-reference-{label}-v1.json',reg)


def stage():
    rp=ROOT/'registrations/nested-reference-scaling-v1.json'
    immutable(rp,dict(status='registered',created_utc=now(),round=2,
        question='Reference-count scaling at matched nested identities and fixed support, owners, layout recipe and optimizer exposure.',
        counts=[1000000,2000000,4000000,8000000],support_count=2000000,owners=512,
        reference_role='proj_8m',selection='Ordered role prefixes; same4096 excluded dev queries.',
        arms=['cold1000','cold1000+fermi65536'],
        exposure='Batch64/128/256/512 with65536 updates yields4.194304 anchor passes at every N.',
        existing_large_scales=bind(ROOT/'registrations/round02-scale-decision-v1.json'),
        graph='Fresh exhaustive within-owner normalized-FP32 source15 at1M/2M; qualified stable source90 restriction at4M/8M. Record near-tie arithmetic sensitivity; no ANN.',
        analysis='Fit descriptive logN and per-doubling slopes on1M/2M/4M; predict8M before incorporating its scores. Bootstrap paired query identities. Hold-out1M is reported separately, never treated as a nested-prefix point.',
        limitations='Fixed512 owner population grows with N; this is not a constant tile-capacity law. Cold1000 optimizer updates fixed, occupancy anchor exposure fixed. These are different compute controls.',
        unusual_idea=read(ROOT/'registrations/round02-scale-decision-v1.json')['unusual_idea'],
        protected_roles_opened=False))
    env='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    for n in (1000000,2000000):
        label=f'{n//1000000}m';pname=f'reference-prefix{n}-fixed512-v2'
        pf=ROOT/'partitions'/pname/'partition.json';gf=ROOT/'data/local-graphs'/pname/'complete.json'
        job(f'nested-reference-{label}-graph',[PYTHON,'-m',MODULE+'.reference_small_prefix',n],
            gpu=True,seconds=900,threads=4,memory=24,disk=.3,outputs=[pf,gf],priority=31)
        reg=ROOT/'registrations'/f'nested-reference-{label}-v1.json'
        job(f'nested-reference-{label}-admission',[PYTHON,'-m',MODULE+'.stage_nested_prefix','admit',n],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[reg],dependencies=[pf,gf],priority=25)
        name=f'reference{label}-projection-N2-fixed512-cold1000-s42';fit=ROOT/'fits'/name/'fit.json'
        job(f'nested-reference-{label}-cold1000',[env,'-m',MODULE+'.reference_layout_checkpoint',reg,'cold1000'],
            fit=True,seconds=3600 if n==1000000 else 5400,threads=8,memory=12,disk=.3,
            outputs=[fit],dependencies=[reg],priority=34)
        queries(name,f'nested-reference-{label}-cold1000','reference_score_v2')
        occ=copy.deepcopy(read(ROOT/'registrations/round01-reference-occupancy-1m-v1.json'))
        occ.update(round=2,created_utc=now(),name=name.replace('-s42','-fermi-u65536-s42'),
            parent=str(fit),batch=64 if n==1000000 else 128,panel=f'projection-{n}',decision=bind(rp))
        op=ROOT/'registrations'/f'nested-reference-{label}-occupancy-v1.json';immutable(op,occ)
        job(f'nested-reference-{label}-occupancy',[PYTHON,'-m',MODULE+'.reference_occupancy',op],
            gpu=True,fit=True,seconds=1200,threads=4,memory=20 if n==1000000 else 28,disk=.15,
            outputs=[ROOT/'fits'/occ['name']/'fit.json'],dependencies=[fit],priority=19)
        queries(occ['name'],f'nested-reference-{label}-occupancy','reference_score_v2')


if __name__=='__main__':
    if len(sys.argv)>1:admit(sys.argv[2])
    else:stage()
