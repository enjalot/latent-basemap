"""Exact reviewed complete-roster admission for phase A production only."""
from .durable_common import *
from . import operations_v2 as op
from datetime import timedelta
import sys,shutil


def enqueue(review_path):
    review=read(review_path)
    assert review['status']=='passed' and not review['unresolved_material_objections']
    assert review['admission_writer']==bind(__file__)
    registration=checked(review['registration']);r=read(registration)
    forecast_path=checked(r['measured_forecast']);forecast=read(forecast_path)
    assert review['measured_forecast']==bind(forecast_path)
    assert r['phase']=='A' and forecast['complete_path'] and forecast['status']=='measured_pending_independent_admission'
    specs=[(checked(b),read(checked(b))) for b in review['permitted_specs']]
    assert {s['id'] for _,s in specs}=={s['id'] for s in r['job_roster']}
    assert len(specs)==len(r['job_roster'])
    for path,spec in specs:
        assert spec['registration']==bind(registration) and spec['measured_forecast']==bind(forecast_path)
        core=read(checked(spec['admission_review']))
        assert core['status']=='passed' and not core['unresolved_material_objections'] and core['registration']==bind(registration)
        assert core['controller_source']==bind(op.__file__)
        assert spec['sources']==r['sources'] and spec['kind']=='production' and spec['phase']=='A'
        expected=next(v for v in r['job_roster'] if v['id']==spec['id'])
        assert {k:v for k,v in spec.items() if k not in ['registration','measured_forecast','admission_review','sources']}==expected
    for b in r['sources']:checked(b)
    for b in forecast['qualification_receipts']:
        assert read(checked(b))['status']=='complete'
    with op.locked('.admission.lock'):
        state=read(ROOT/'state.json');assert not state['phase_a_complete'] and not state['phase_b_numerical_authorized']
        pending={s['id']:s for s in op.outstanding()}
        roster_ids={s['id'] for _,s in specs}
        assert set(pending).issubset(roster_ids),'Unrelated pending work is not part of this complete production admission'
        #spending already includes every queued unfinished reservation and
        #terminal actual receipt; add only the still-unqueued exact roster.
        existing=op.spending('A');extra_cpu=extra_gpu=0.
        for _,s in specs:
            queued=ROOT/'queue'/('gpu' if s['gpu'] else 'cpu')/(s['id']+'.json')
            if not queued.exists():extra_cpu+=s['cpu_seconds_bound'];extra_gpu+=s['gpu_seconds_bound']
            else:assert read(checked(read(queued)['spec']))==s
        caps=read(ROOT/'ledger.json')['budgets']['A']
        assert existing['gpu_stage_seconds']+extra_gpu<=caps['gpu_stage_hours']*3600
        assert existing['cpu_seconds']+extra_cpu+forecast['administrative_cpu_seconds_reserve']<=(caps['cpu_core_hours']-caps['protected_closeout_cpu_core_hours'])*3600
        new_retained=sum(s['retained_gib_bound'] for _,s in specs if not (ROOT/'queue'/('gpu' if s['gpu'] else 'cpu')/(s['id']+'.json')).exists())
        assert op.retained_commitment('A')+new_retained<=caps['retained_gib']
        assert forecast['storage']['physical_gib_upper_bound']<=caps['physical_gib']
        for volume in ['/data','/data2']:
            assert shutil.disk_usage(volume).free>60*GIB+(forecast['storage']['physical_gib_upper_bound']*GIB if volume=='/data2' else 0)
        stop=datetime.fromisoformat(forecast['wall_stop_utc'])
        assert stop<=datetime.fromisoformat(state['numerical_started_utc'])+timedelta(hours=96)
        numerical_stop=datetime.fromisoformat(forecast['numerical_stop_utc'])
        assert numerical_stop+timedelta(seconds=forecast['protected_closeout_cpu_seconds'])==stop
        remaining_serial=sum(s['seconds']+20 for _,s in specs if not (ROOT/'jobs'/s['id']/'receipt.json').exists())
        assert datetime.now(timezone.utc)+timedelta(seconds=remaining_serial)<numerical_stop
        receipt=ROOT/'admissions'/(Path(review_path).stem+'.json')
        record=dict(status='admitted_complete_reviewed_roster',review=bind(review_path),registration=bind(registration),measured_forecast=bind(forecast_path),
            specs=[bind(p) for p,_ in specs],phase='A',existing_plus_remaining_gpu_seconds=existing['gpu_stage_seconds']+extra_gpu,
            existing_plus_remaining_cpu_seconds=existing['cpu_seconds']+extra_cpu,protected_closeout_cpu_seconds=28800,
            pending_ids=sorted(pending),remaining_numerical_serial_seconds=remaining_serial,created_utc=now())
        if receipt.exists():
            prior=read(receipt)
            for key in ['status','review','registration','measured_forecast','specs']:assert prior[key]==record[key]
        else:immutable(receipt,record)
        with op.locked('.state.lock'):
            state=read(ROOT/'state.json');state.update(phase='A_production',phase_a_wall_stop_utc=numerical_stop.isoformat(),phase_a_report_stop_utc=stop.isoformat(),
                phase_a_wall_stop_basis='Numerical execution cutoff8hours before the separately frozen report stop. Reviewed measured serial path plus finite coordination slack; both<=96h first numerical.',
                controller_review=specs[0][1]['admission_review'],
                production_admission=bind(receipt),next_work='Finish4full650874 controls,32new profiles,128comparison/geometry reports,learning/table and independent completion audit; then architecture decision record and phase B.',updated_utc=now())
            state['admitted_tasks']=sorted(set(state['admitted_tasks']+[s['id'] for _,s in specs]));write(ROOT/'state.json',state)
        for path,spec in specs:
            immutable(ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(spec['id']+'.json'),dict(spec=bind(path),admission=bind(receipt)))
    return receipt


if __name__=='__main__':print(enqueue(*sys.argv[1:]))
