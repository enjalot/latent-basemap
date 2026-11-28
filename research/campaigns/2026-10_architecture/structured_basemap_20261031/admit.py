"""External queue writer: exact independent review plus full cost commitments.

The generic worker enforces running resource caps. This queue boundary adds the
reviewed-spec allowlist and reservations for still-unqueued cost measurements.
Only this writer is used for new campaign queue entries.
"""
from . import operations_v2 as op
from .durable_common import *
import sys


def enqueue(review_path,*identifiers):
    review=read(review_path)
    assert review['status']=='passed' and not review['unresolved_material_objections']
    assert review['admission_writer']==bind(__file__),'Admission writer is not the independently reviewed source'
    permitted={Path(v['path']).stem:v for v in review['permitted_specs']}
    proposed=[]
    for ident in identifiers:
        assert ident in permitted,f'Not in independent exact-spec approval: {ident}'
        path=checked(permitted[ident]);spec=read(path);assert spec['id']==ident
        proposed.append((path,spec))
    with op.locked('.admission.lock'):
        queued={}
        for path in (ROOT/'queue').glob('*/*.json'):
            binding=read(path)['spec'];spec=read(checked(binding));queued[spec['id']]=spec
        for path,spec in proposed:
            if spec['id'] in queued:assert queued[spec['id']]==spec
            queued[spec['id']]=spec
        registrations={s['registration']['path']:s['registration'] for _,s in proposed}
        assert len(registrations)==1,'One reviewed cost tranche per admission transaction'
        forecasts=[]
        for binding in registrations.values():
            registration=read(checked(binding));tranche=registration['qualification_tranche']
            plans=registration['complete_measurement_roster'];budget={p['id']:p for p in plans}
            cohort=[s for s in queued.values() if s.get('tranche_id')==tranche['id']]
            assert all(s.get('reservation_id',s['id']) in budget for s in cohort)
            actual_cpu=actual_gpu=remaining_cpu=remaining_gpu=0.
            for key,planned in budget.items():
                members=[s for s in cohort if s.get('reservation_id',s['id'])==key]
                assert sum(s['cpu_seconds_bound'] for s in members)<=planned['cpu_seconds_bound']
                assert sum(s['gpu_seconds_bound'] for s in members)<=planned['gpu_seconds_bound']
                done_cpu=done_gpu=0.
                for spec in members:
                    path=ROOT/'jobs'/spec['id']/'receipt.json'
                    if path.exists():
                        receipt=read(path);actual_cpu+=receipt['charged_cpu_seconds'];actual_gpu+=receipt['gpu_stage_seconds']
                        done_cpu+=spec['cpu_seconds_bound'];done_gpu+=spec['gpu_seconds_bound']
                remaining_cpu+=planned['cpu_seconds_bound']-done_cpu
                remaining_gpu+=planned['gpu_seconds_bound']-done_gpu
            for path in (ROOT/'accounting').glob('*.json'):
                entry=read(path)
                if entry.get('tranche_id')==tranche['id']:
                    actual_cpu+=entry['cpu_seconds'];actual_gpu+=entry.get('gpu_stage_seconds',0)
            assert actual_cpu+remaining_cpu<=tranche['cpu_seconds_cap']
            assert actual_gpu+remaining_gpu<=tranche['gpu_seconds_cap']
            # Global phase commitment includes the unqueued planned measurement
            # reservations without also charging them as already occupied work.
            unqueued_cpu=sum(p['cpu_seconds_bound'] for p in plans)-sum(s['cpu_seconds_bound'] for s in cohort)
            unqueued_gpu=sum(p['gpu_seconds_bound'] for p in plans)-sum(s['gpu_seconds_bound'] for s in cohort)
            existing=op.spending(tranche['phase'])
            extra_cpu=extra_gpu=0.
            for _,spec in proposed:
                if not (ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(spec['id']+'.json')).exists():
                    extra_cpu+=spec['cpu_seconds_bound'];extra_gpu+=spec['gpu_seconds_bound']
            limits=read(ROOT/'ledger.json')['budgets'][tranche['phase']]
            assert existing['cpu_seconds']+extra_cpu+unqueued_cpu<=(limits['cpu_core_hours']-limits.get('protected_closeout_cpu_core_hours',0))*3600
            assert existing['gpu_stage_seconds']+extra_gpu+unqueued_gpu<=limits['gpu_stage_hours']*3600
            forecasts.append(dict(tranche=tranche['id'],actual_cpu_seconds=actual_cpu,actual_gpu_seconds=actual_gpu,
                remaining_cpu_seconds=remaining_cpu,remaining_gpu_seconds=remaining_gpu,unqueued_cpu_seconds=unqueued_cpu,unqueued_gpu_seconds=unqueued_gpu,
                scope='Bound complete cost roster, including future unqueued measurements. Actual occupied work and remaining reservations are distinct.'))
        record=dict(status='admitted_exact_reviewed_specs',review=bind(review_path),admission_writer=bind(__file__),
            specs=[bind(path) for path,_ in proposed],complete_cost_forecasts=forecasts,created_utc=now())
        # Write an auditable allowlist before making any job executable.
        receipt=ROOT/'admissions'/(Path(review_path).stem+'.json')
        if receipt.exists():
            previous=read(receipt)
            for key in ['status','review','admission_writer','specs']:assert previous[key]==record[key]
        else:immutable(receipt,record)
        for path,spec in proposed:
            immutable(ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(spec['id']+'.json'),dict(spec=bind(path),admission=bind(receipt)))
        with op.locked('.state.lock'):
            state=read(ROOT/'state.json');state['admitted_tasks']=sorted(set(state['admitted_tasks']+[s['id'] for _,s in proposed]))
            state['updated_utc']=now();write(ROOT/'state.json',state)
        write(ROOT/'cost-commitments.json',dict(updated_utc=now(),forecasts=forecasts))
    return receipt


if __name__=='__main__':print(enqueue(*sys.argv[1:]))
