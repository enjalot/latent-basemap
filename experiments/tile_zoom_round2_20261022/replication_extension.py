"""Outcome-motivated replication of the combined full-scale DINO method.

This is separate from the frozen selector for the original conditional cases.
The protocol is registered before seed 43 is fitted and receives lower GPU
priority after reserving all previously admitted work.
"""
from .common import *
import sys

PROTOCOL=ROOT/'registrations/combined-dino-replication-v1.json'
ADMISSION=ROOT/'registrations/combined-dino-replication-admission-v1.json'


def admit():
    from .scheduler import disk_used
    from .conditional import enqueue_case
    protocol=read(PROTOCOL);assert protocol['status']=='registered'
    original=read(ROOT/'registrations/conditional-followups-v1.json')
    source=read(ROOT/'reports/large-monet-dino-pca768-v1.json')
    assert source['decisions']['total']['passed'] and not source['decisions']['learning']['passed']
    assert read(ROOT/'reports/numerical-dino-scale-v1.json')['status']=='passed'
    assert read(ROOT/'reports/anchor-centred-readout-v1.json')['status']=='complete'
    contract=read(ROOT/'campaign.json');receipts=[read(p) for p in (ROOT/'jobs').glob('*/receipt.json')]
    remaining_gpu=contract['resources']['gpu_stage_hours_cap']*3600-sum(r['gpu_stage_seconds'] for r in receipts)
    remaining_cpu=contract['resources']['cpu_core_hours_cap']*3600-sum(r['cpu_seconds'] for r in receipts)
    remaining_disk=contract['resources']['new_disk_bytes_cap']-disk_used(ROOT)
    # Reserving each original case in full is conservative if it has started.
    prior_gpu=sum(c['reserved_gpu_seconds'] for c in original['cases'])
    prior_disk=sum(c['reserved_output_bytes'] for c in original['cases'])
    c=dict(id='combined-dino-seed43',dataset='monet-dino-pca768',n=2000000,
        variant='uniform3',seed=43,dimension=2,reserved_gpu_seconds=1250,
        reserved_output_bytes=int(.36*2**30),reason=protocol['reason'])
    for other in original['cases']:
        assert (other['dataset'],other['n'],other['variant'],other['seed'],other['dimension']) != (c['dataset'],c['n'],c['variant'],c['seed'],c['dimension'])
    checks=dict(GPU_reserve=remaining_gpu>=prior_gpu+1250+120,
        output_reserve=remaining_disk>=prior_disk+(.36+.2)*2**30,
        CPU_reserve=remaining_cpu>=30*3600,
        fit_cutoff=datetime.now(timezone.utc)<datetime.fromisoformat(contract['new_fit_cutoff_utc']))
    admitted=all(checks.values())
    immutable(ADMISSION,dict(status='registered',created_utc=now(),protocol=bind(PROTOCOL),
        cases=[c] if admitted else [],deferred=[] if admitted else [dict(**c,failed_resource_checks=[k for k,v in checks.items() if not v])],
        checks=checks,original_cases_reserved_in_full=True,remaining_before_reserves=dict(
            GPU_seconds=remaining_gpu,CPU_seconds=remaining_cpu,output_bytes=remaining_disk),
        prior_case_reserves=dict(GPU_seconds=prior_gpu,output_bytes=prior_disk),
        original_selection=bind(ROOT/'registrations/conditional-followups-v1.json')))
    if admitted:enqueue_case(c,registration=ADMISSION,
        readout_module='experiments.tile_zoom_round2_20261022.replication_extension',priority_offset=10)
    print('Combined DINO replication admitted:',admitted,checks,flush=True)


def readout(case_id):
    from .compare import comparison
    from .project import parent_key
    from .readout import retained,benefit
    reg=read(ADMISSION);c=next(c for c in reg['cases'] if c['id']==case_id)
    ds=c['dataset'];key=f'{ds}-2000000-N2-r2_uniform3-s43';rows=[]
    for panel in ('projection-8000000','mixed-10000000','heldout-1000000'):
        for contrast,control,z in [('parent',parent_key(ds,2000000),0),
            ('insertion',f'{ds}-2000000-N2-r2_parentinsertion-s42',3),
            ('seed42',f'{ds}-2000000-N2-r2_uniform3-s42',3)]:
            row=comparison(ds,2000000,panel,key,3,control,z);row['contrast']=contrast;rows.append(row)
    def decision(control):
        rows_for=[r for r in rows if r['contrast']==control and r['panel'] in ('projection-8000000','mixed-10000000')]
        primary=next(r for r in rows_for if r['panel']=='projection-8000000')
        value=dict(primary_control=control,benefit_passed=benefit(primary,.005),retention_passed=all(retained(r) for r in rows_for))
        value['passed']=value['benefit_passed'] and value['retention_passed'];return value
    write(ROOT/'reports'/f'conditional-{case_id}-v1.json',dict(status='complete',case=c,
        comparisons=rows,decision=decision('parent'),isolated_learning_decision=decision('insertion'),
        selection=bind(ADMISSION),protocol=bind(PROTOCOL),completed_utc=now(),
        limits='Outcome-motivated development replication registered before seed43. Fixed parent seed42 and insertion draws42. Both fit seeds reported; no best-seed selection or fresh-test claim.',
        protected_test_roles_opened=False))
    print('Combined DINO replication result:',decision('parent'),flush=True)


if __name__=='__main__':
    admit() if sys.argv[1]=='admit' else readout(sys.argv[1])
