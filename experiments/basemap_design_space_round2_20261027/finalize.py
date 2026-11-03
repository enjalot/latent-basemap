"""Stop only after every admitted round2 job and its evidence audit is terminal."""
from .common import *
from .scheduler import alive,expenditure,campaign_disk_used,charged_cpu_seconds
from collections import Counter,defaultdict
import subprocess,shutil,resource


def main():
    final=ROOT/'reports/round2-closeout-v1.json';assert not final.exists();contract=read(ROOT/'campaign.json');audit=read(ROOT/'reports/evidence-audit-v1.json');assert audit['all_checks_pass'];dispositions=read(ROOT/'reports/final-dispositions-v1.json');assert dispositions['status']=='complete'
    operational=read(ROOT/'audits/operational-dispositions-v1.json');jobs=[];identities=[];sources={};regs={};by_question=defaultdict(lambda:[0.,0.]);gpu_weighted=0;gpu_sampled_wall=0
    assert read(ROOT/'reports/publication-v2.json')['status']=='complete'
    assert read(ROOT/'reports/diagnostic-publication-v1.json')['status']=='complete'
    assert read(ROOT/'reports/continuation-publication-v1.json')['status']=='complete'
    assert read(ROOT/'reports/figure-layout-v2.json')['status']=='complete'
    for q in sorted((ROOT/'queue').glob('*.json')):
        spec=read(checked(read(q)['spec']));folder=ROOT/'jobs'/spec['id'];receipt=folder/'receipt.json';assert receipt.exists(),spec['id'];v=read(receipt);state=read(folder/'state.json') if (folder/'state.json').exists() else {}
        for b in spec['source_bindings']:sources[b['path']]=bind(checked(b))
        regs[spec['registration']['path']]=bind(checked(spec['registration']))
        for k in ['controller','child']:
            if state.get(k):identities.append(dict(job=spec['id'],role=k,identity=state[k],live=alive(state[k])))
        if v['status']=='complete':assert all(Path(p).is_file() for p in spec['expected_outputs']),spec['id']
        else:
            assert spec['id'] in operational['jobs'],spec['id']
            for recovery in operational['jobs'][spec['id']].get('recovered_by',[]):assert read(ROOT/'jobs'/recovery/'receipt.json')['status']=='complete'
        cpu=charged_cpu_seconds(v,folder);gpu=v.get('gpu_stage_seconds',0);by_question[spec['card']][0]+=cpu;by_question[spec['card']][1]+=gpu
        if gpu and v.get('mean_sampled_gpu_utilization_pct') is not None:gpu_weighted+=v['mean_sampled_gpu_utilization_pct']*gpu;gpu_sampled_wall+=gpu
        jobs.append(dict(id=spec['id'],status=v['status'],cpu_charge_seconds=cpu,gpu_stage_seconds=gpu,receipt=bind(receipt),operational_disposition=operational['jobs'].get(spec['id'])))
    assert not any(i['live'] for i in identities),'Job processes still live; no premature service shutdown.'
    checked(contract['phase1_closure']);controller=read(ROOT/'controller.json');unit=Path('/home/enjalot/.config/systemd/user/basemap-design-space-round2.service');assert 'ConditionPathExists=!'+str(final) in unit.read_text()
    subprocess.run(['systemctl','--user','disable','--now','basemap-design-space-round2.service'],check=True)
    def state(verb):
        r=subprocess.run(['systemctl','--user',verb,'basemap-design-space-round2.service'],capture_output=True,text=True);return dict(returncode=r.returncode,output=r.stdout.strip(),stderr=r.stderr.strip())
    service=dict(active=state('is-active'),enabled=state('is-enabled'),unit=bind(unit));assert service['active']['output']=='inactive' and service['enabled']['output']=='disabled';assert not alive(controller)
    # Explicit allowance covers unscheduled preparation/inspection/documentation/finalization.
    # It supplements measured queue/controller/numerical job receipts; it is not GPU utilization.
    admin=ROOT/'accounting/closeout-administration-v1.json';immutable(admin,dict(id='closeout-administration-v1',category='closeout',card='shared',cpu_seconds=600,gpu_stage_seconds=0,basis='Conservative ten CPU-minute allowance for ad-hoc read-only inspections, code compilation/registration, report edits and finalization. Opening preparation allowance and all scheduled numerical work remain separate.',created_utc=now()))
    used=expenditure(ROOT);old=contract['phase1_charges'];closed=now();elapsed=(datetime.fromisoformat(closed)-datetime.fromisoformat(contract['start_utc'])).total_seconds();roundelapsed=(datetime.fromisoformat(closed)-datetime.fromisoformat(contract['created_utc'])).total_seconds();footprint=campaign_disk_used(ROOT);free={p:shutil.disk_usage(p).free for p in ['/','/data','/data2']};totalcpu=old['cpu_core_hours']+used['all'][0]/3600;totalgpu=old['gpu_stage_hours']+used['all'][1]/3600
    checks=dict(original_elapsed=elapsed<=168*3600,aggregate_cpu=totalcpu<=1200,aggregate_gpu=totalgpu<=60,initial_screen_cpu=old['screening_cpu_core_hours']<=84,initial_screen_gpu=old['screening_gpu_stage_hours']<=14,combined_storage=footprint<=35*GIB,data_floor=free['/data']>=60*GIB,data2_floor=free['/data2']>=60*GIB,root_floor=free['/']>=20*GIB,no_live_jobs=not any(alive(i['identity']) for i in identities),original_deadline=closed<=contract['deadline_utc']);assert all(checks.values()),checks
    resources=dict(round2_cpu_core_hours=used['all'][0]/3600,round2_gpu_stage_hours=used['all'][1]/3600,phase1_cpu_core_hours=old['cpu_core_hours'],phase1_gpu_stage_hours=old['gpu_stage_hours'],total_cpu_core_hours=totalcpu,total_gpu_stage_hours=totalgpu,combined_retained_bytes=footprint,free_bytes=free,initial_screen_cpu_core_hours=old['screening_cpu_core_hours'],initial_screen_gpu_stage_hours=old['screening_gpu_stage_hours'],paid_cloud_usd=0,round2_by_card={k:dict(cpu_core_hours=v[0]/3600,gpu_stage_hours=v[1]/3600) for k,v in by_question.items()},gpu_stage_weighted_sampled_utilization_pct=gpu_weighted/gpu_sampled_wall if gpu_sampled_wall else None,gpu_utilization_scope='Stage-weighted sampled GPU utilization includes CPU/I/O portions of GPU-reserved stages; occupancy hours and utilization are distinct. Sampling is not an integral of device compute.',inherited_costs=bind(ROOT/'reports/method-resource-audit-v1.json'),accounting='Completed jobs use measured OSCPU; failed attempts use max(measuredCPU, wall*(threads+1)); superseded-before-execution jobs have zero numerical charge. Auxiliary opening/controller/closing allowances are additive. No inherited spending is relabeled as newly incurred or zero.')
    closure=dict(status='complete',campaign_status='round2_closed',experiment_id='BDS-R2-CLOSEOUT-v1',campaign=bind(ROOT/'campaign.json'),source=bind(__file__),closed_utc=closed,original_start_utc=contract['start_utc'],elapsed_hours_from_original_start=elapsed/3600,round2_elapsed_hours=roundelapsed/3600,deadline_utc=contract['deadline_utc'],reason='All four cross-dataset exploratory directions, fixed initial rosters and admitted bounded mechanism diagnostics complete. No seed replication or confirmation phase. Remaining alternative recipes, workloads and generalization questions stay open; this closes the requested round, not the research field.',jobs=jobs,job_counts=dict(Counter(v['status'] for v in jobs)),pending_jobs=0,live_jobs=0,controller_identity=controller,controller_live=False,service=service,process_identity_checks=identities,resources=resources,ceiling_checks=checks,declared_source_bindings=list(sources.values()),registration_bindings=list(regs.values()),reports={n:bind(ROOT/'reports'/(n+'.json')) for n in ['evidence-audit-v1','final-dispositions-v1','publication-v2','diagnostic-publication-v1','continuation-publication-v1','figure-layout-v2','method-resource-audit-v1']},phase1_closure=contract['phase1_closure'],original_gates_preserved=True,confirmation_admitted=False,predecessor_fresh_numerical_arrays_opened=False,predecessor_sealed_reserve_opened=False,extension_used=False,cleanup_scope='Existing phase1 byte-verified cache retirement remains in its original audit; no campaign evidence deleted in this round.')
    immutable(final,closure)
    coord=LABS/'coordination/gpu-basemap-design-space.json';current=read(coord);current.update(updated=closed,status='round2_closed',current=[],pending=[],notes='Requested four-direction exploratory round is complete and closed within original aggregate caps; own service stopped/disabled, no jobs or holds. Further hypotheses remain scientific open questions, not failures from budget exhaustion.',closeout=bind(final));write(coord,current)
    controller.update(status='closed',updated_utc=closed,closeout=bind(final));write(ROOT/'controller.json',controller)
    status=dict(status='closed',phase='round2_complete',updated_utc=closed,closed_utc=closed,closeout=bind(final),resources=resources,counts=closure['job_counts'],pending_jobs=0,next_required=[],confirmation_status='not_admitted',predecessor_reserve_opened=False,controller_verified_live=False)
    write(ROOT/'status.json',status);write(ROOT/'working-state.json',status)
    text='# Round 2 operations — closed\n\n'+f'Closed {closed}. Original deadline remains {contract["deadline_utc"]}.\n\n'
    text+=f'Round 2: {resources["round2_gpu_stage_hours"]:.4f} GPU-stage hours and {resources["round2_cpu_core_hours"]:.3f} CPU-core hours. Aggregate with phase 1: {totalgpu:.4f} / 60 GPU-stage hours and {totalcpu:.3f} / 1,200 CPU-core hours. Combined retained storage: {footprint/GIB:.3f} / 35 GiB. Free /data: {free["/data"]/GIB:.3f} GiB; /data2: {free["/data2"]/GIB:.3f} GiB. Both 60 GiB floors hold.\n\n'
    text+='No jobs or resource holds remain. The service is stopped, disabled and guarded against restart after closure. Original failed and superseded attempts remain in the ledger. Inherited costs are separate.\n\n'+f'[Verified closeout]({final}) · [Scientific report](report.md) · [Numerical profiles and figures](results.md)\n'
    (DOCS/'round2/operations.md').write_text(text)
    print(json.dumps(dict(closed_utc=closed,round2_elapsed_hours=roundelapsed/3600,resources=resources,checks=checks),indent=2))

if __name__=='__main__':main()
