"""Close the completed campaign, retaining immutable contracts and old failures."""
from .common import *
from .scheduler import alive, expenditure, disk_used, charged_cpu_seconds
from collections import Counter, defaultdict
import shutil
import subprocess


def main():
    final=ROOT/'reports/campaign-closeout-v1.json'
    assert not final.exists(), 'Already closed; never reset this campaign.'
    audit=read(ROOT/'reports/closeout-evidence-audit-v1.json');assert audit['all_checks_pass']
    for n in ['closeout-figures-v3','final-dispositions-v1']:
        assert read(ROOT/'reports'/f'{n}.json')['status']=='complete'
    recoveries={x['job']:x['recovered_by'] for x in audit['failures_and_interruptions']}
    jobs=[];identities=[];phase=defaultdict(lambda:[0.,0.]);current_sources={};regs={}
    for q in sorted((ROOT/'queue').glob('*.json')):
        s=read(checked(read(q)['spec']));folder=ROOT/'jobs'/s['id'];receipt=folder/'receipt.json';state=folder/'state.json'
        for b in s['source_bindings']:current_sources[b['path']]=bind(checked(b))
        regs[s['registration']['path']]=bind(checked(s['registration']))
        if state.exists():
            st=read(state)
            for key in ['controller','child']:
                if st.get(key):
                    identities.append(dict(job=s['id'],kind=key,identity=st[key],live=alive(st[key])))
        if receipt.exists():
            v=read(receipt);status=v['status'];cpu=charged_cpu_seconds(v,folder);gpu=v.get('gpu_stage_seconds',0)
            assert status in ['complete','failed'], (s['id'],status)
            if status=='complete':assert all(Path(p).is_file() for p in s['expected_outputs']),s['id']
        else:
            assert state.exists() and s['id'] in recoveries,s['id']
            status='interrupted_requires_review';cpu=(s['seconds']+20)*(s['threads']+1);gpu=s['seconds']+20 if s['gpu'] else 0
        if status!='complete':
            assert s['id'] in recoveries,s['id']
            for n in recoveries[s['id']]:assert read(ROOT/'jobs'/n/'receipt.json')['status']=='complete',n
        phase[s['budget_category']][0]+=cpu;phase[s['budget_category']][1]+=gpu
        jobs.append(dict(id=s['id'],raw_status=status,closeout_status='complete' if status=='complete' else 'historical_attempt_recovered',
                         recovered_by=recoveries.get(s['id'],[]),cpu_charge_seconds=cpu,gpu_charge_seconds=gpu,
                         receipt=bind(receipt) if receipt.exists() else None))
    assert not any(x['live'] for x in identities), 'Jobs still live; do not stop their controller.'
    # Operational correction only: existing charge values already use+20.
    correction=ROOT/'audits/closeout/accounting-prose-correction-v1.json'
    immutable(correction,dict(status='complete',created_utc=now(),original_audit=bind(ROOT/'reports/closeout-evidence-audit-v1.json'),
        correction='The earlier audit prose says interrupted wall reservation plus30seconds. Actual scheduler expenditure always uses plus20seconds. No amounts, gates or receipts change.',
        scheduler=bind(Path(__file__).with_name('scheduler.py')),
        interrupted_charges={j['id']:dict(cpu_seconds=j['cpu_charge_seconds'],gpu_stage_seconds=j['gpu_charge_seconds']) for j in jobs if j['raw_status']=='interrupted_requires_review'}))
    controller=read(ROOT/'controller.json')
    unit=Path('/home/enjalot/.config/systemd/user/basemap-design-space.service')
    before=unit.read_text();backup=ROOT/'audits/closeout/service-before-closure.service';backup.write_text(before)
    guard='ConditionPathExists=!'+str(final)
    if guard not in before:unit.write_text(before.replace('[Unit]\n','[Unit]\n'+guard+'\n',1))
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    subprocess.run(['systemctl','--user','disable','--now','basemap-design-space.service'],check=True)
    def system_state(verb):
        v=subprocess.run(['systemctl','--user',verb,'basemap-design-space.service'],capture_output=True,text=True)
        return dict(returncode=v.returncode,output=v.stdout.strip(),stderr=v.stderr.strip())
    service=dict(active=system_state('is-active'),enabled=system_state('is-enabled'),unit=bind(unit),previous_unit=bind(backup))
    assert service['active']['output']=='inactive' and service['enabled']['output']=='disabled',service
    assert not alive(controller)
    for i in identities:i['live']=alive(i['identity'])
    assert not any(x['live'] for x in identities)
    for p in (ROOT/'accounting').glob('*.json'):
        x=read(p)
        if 'cpu_seconds' in x:phase[x['category']][0]+=x['cpu_seconds'];phase[x['category']][1]+=x.get('gpu_stage_seconds',0)
    used=expenditure(ROOT);contract=read(ROOT/'campaign.json');closed=now()
    elapsed=(datetime.fromisoformat(closed)-datetime.fromisoformat(contract['created_utc'])).total_seconds()
    footprint=dict(artifact_root_allocated_bytes=disk_used(ROOT),runtime_directory_allocated_bytes=disk_used(Path(__file__).parent),
                   documentation_directory_allocated_bytes=disk_used(DOCS),external_metadata_and_final_record_allowance_bytes=1024**2)
    footprint['total_charged_retained_bytes']=sum(footprint.values())
    free={p:shutil.disk_usage(p).free for p in ['/','/data','/data2']}
    caps=contract['resources'];checks=dict(elapsed=elapsed<=7*86400,cpu=used['all'][0]<=caps['cpu_core_hours_cap']*3600,
        gpu=used['all'][1]<=caps['gpu_stage_hours_cap']*3600,screen_cpu=used['screen'][0]<=84*3600,screen_gpu=used['screen'][1]<=14*3600,
        storage=footprint['total_charged_retained_bytes']<=35*GIB,data_floor=free['/data']>=60*GIB,data2_floor=free['/data2']>=60*GIB,root_floor=free['/']>=20*GIB)
    assert all(checks.values()),checks
    resources=dict(cpu_core_hours=used['all'][0]/3600,gpu_stage_hours=used['all'][1]/3600,
        screening_cpu_core_hours=used['screen'][0]/3600,screening_gpu_stage_hours=used['screen'][1]/3600,
        phase_hours={k:dict(cpu_core_hours=v[0]/3600,gpu_stage_hours=v[1]/3600) for k,v in phase.items()},
        per_card_screening_hours={k:dict(cpu_core_hours=v[0]/3600,gpu_stage_hours=v[1]/3600) for k,v in used.items() if k.endswith(':screen')},
        footprint=footprint,free_bytes=free,paid_cloud_usd=0,
        accounting_policy='Completed measured usage; failed max(measuredCPU,wall*(threads+1)); interrupted full original reservation with20second margin; cleanup/preparation/controller/administration separately charged. Conservative allowances are not measured utilization.',
        inherited=bind(ROOT/'audits/closeout/inherited-dependencies-v1.json'))
    closure=dict(status='complete',campaign_status='closed',experiment_id='BDS-CLOSEOUT-v1',campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),closed_utc=closed,elapsed_hours=elapsed/3600,deadline_utc=contract['deadline_utc'],
        reason='All seven informative initial rosters and bounded diagnostics complete; selected reference-scale, growth and decoder-capacity follow-ups complete. Further unchanged tuning or query expansion would not resolve the remaining source of uncertainty. Ceilings are not spending targets.',
        original_jobs=jobs,raw_job_counts=dict(Counter(j['raw_status'] for j in jobs)),pending_jobs=0,active_job_identities=0,
        checked_process_identities=len(identities)+1,process_identity_checks=identities,
        controller_identity=controller,controller_live=False,service=service,resources=resources,ceiling_checks=checks,
        declared_source_bindings=list(current_sources.values()),registration_bindings=list(regs.values()),
        reports={k:bind(ROOT/'reports'/f'{k}.json') for k in ['closeout-evidence-audit-v1','closeout-figures-v3','final-dispositions-v1']},
        accounting_prose_correction=bind(correction),no_extension=True,confirmation_admitted=False,predecessor_reserve_opened=False,
        unresolved='Larger-growth useful threshold; model/arrival seed generalization; global teacher placement; propagation prevalence/optimization; serving cost; native3D reciprocity. See final dispositions and prospective next-investment document.',
        infrastructure='Own service disabled/stopped with a closure-file start guard. No own jobs or GPU holds remain. Other agents\' resources and coordination files are untouched. Historical failures/states and recoverable checkpoints retained.')
    immutable(final,closure)
    controller.update(status='closed',updated_utc=closed,closed_utc=closed,closeout=bind(final));write(ROOT/'controller.json',controller)
    coord_path=LABS/'coordination/gpu-basemap-design-space.json';coord=read(coord_path)
    coord.update(updated=closed,current=[],pending=[],status='closed',notes='Basemap Design Space closed within limits; service stopped/disabled, no resource holds. All admitted science complete; unresolved findings remain unresolved.',closeout=bind(final));write(coord_path,coord)
    for name in ['status.json','working-state.json']:
        state=read(ROOT/name)
        state.update(status='closed',phase='complete',updated_utc=closed,closed_utc=closed,closeout=bind(final),
            controller_verified_live=False,pending_jobs=0,next_required=[],next_review='Campaign closed. Proposals require a new prospective contract; do not restart this queue or reset its clock.',
            resources=resources,counts=closure['raw_job_counts'],historical_failed_and_interrupted_attempts_reconciled=True,
            confirmation_status='not_admitted',predecessor_reserve_opened=False)
        write(ROOT/name,state)
    print(json.dumps(dict(closed_utc=closed,elapsed_hours=closure['elapsed_hours'],counts=closure['raw_job_counts'],resources=resources,ceiling_checks=checks),indent=2))


if __name__=='__main__':main()
