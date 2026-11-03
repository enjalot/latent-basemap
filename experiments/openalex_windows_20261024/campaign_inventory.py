"""Auditable campaign status and conservative resource charges, without editing receipts."""
from .common import *
from .scheduler_v2 import charged_cpu_seconds,alive,disk_used
import csv
import sys


def run(tag):
    contract=read(ROOT/'campaign.json');items=[];raw_cpu=charged_cpu=gpu=0.;missing=[]
    for path in sorted((ROOT/'queue').glob('*.json')):
        item=read(path);assert bind(item['job']['path'])==item['job']
        spec=read(item['job']['path']);folder=ROOT/'jobs'/item['id']
        row=dict(id=item['id'],spec=item['job'],gpu=spec['gpu'],fit=spec['is_fit'],
            bound_seconds=spec['seconds'],threads=spec['threads'],memory_gib=spec['memory_gib'],
            queue=bind(path),dependencies=item['dependencies'])
        cancel=ROOT/'queue-cancelled'/path.name
        if (folder/'receipt.json').exists():
            receipt=read(folder/'receipt.json');row.update(status=receipt['status'],receipt=bind(folder/'receipt.json'),
                reason=receipt.get('reason'),wall_seconds=receipt['wall_seconds'],cpu_seconds=receipt['cpu_seconds'],
                charged_cpu_seconds=charged_cpu_seconds(receipt,folder),gpu_stage_seconds=receipt.get('gpu_stage_seconds',0))
            if receipt['status']=='complete':
                missing.extend(dict(job=item['id'],output=p) for p in spec.get('expected_outputs',[]) if not Path(p).exists())
        elif cancel.exists():row.update(status='cancelled_before_launch',cancellation=bind(cancel))
        elif (folder/'state.json').exists():
            state=read(folder/'state.json');row.update(status=state['status'],reason=state.get('reason'))
            if state['status']=='running':row['live_controller_or_child']=alive(state.get('controller',{})) or alive(state.get('child',{}))
        else:row.update(status='queued',missing_dependencies=[d for d in item['dependencies'] if not Path(d).exists()])
        items.append(row)
    # Receipts outside the queue still belong to the root budget.
    receipts=[]
    for path in sorted((ROOT/'jobs').glob('*/receipt.json')):
        r=read(path);c=charged_cpu_seconds(r,path.parent)
        raw_cpu+=r.get('cpu_seconds',0);charged_cpu+=c;gpu+=r.get('gpu_stage_seconds',0)
        receipts.append(dict(id=r['id'],status=r['status'],receipt=bind(path),measured_cpu_seconds=r.get('cpu_seconds',0),
            charged_cpu_seconds=c,gpu_stage_seconds=r.get('gpu_stage_seconds',0)))
    state_only=[]
    for path in (ROOT/'jobs').glob('*/state.json'):
        if (path.parent/'receipt.json').exists():continue
        state=read(path)
        if state['status']=='deferred':continue
        live=alive(state.get('controller',{})) or alive(state.get('child',{}))
        spec=state['spec'];charge=(spec['seconds']+20)*(spec['threads']+1)
        state_only.append(dict(id=state['id'],live=live,status=state['status'],full_reservation_cpu_seconds=charge,
            full_reservation_gpu_seconds=(spec['seconds']+20) if spec['gpu'] else 0))
    counts={s:sum(v['status']==s for v in items) for s in sorted({v['status'] for v in items})}
    out=ROOT/'reports'/f'{tag}-campaign-inventory.json';assert not out.exists()
    write(out,dict(status='complete',snapshot_utc=now(),queue_counts=counts,queue_items=items,receipts=receipts,
        completed_expected_outputs_missing=missing,state_only_attempts=state_only,
        measured_cpu_core_hours=raw_cpu/3600,conservatively_charged_cpu_core_hours=charged_cpu/3600,
        gpu_stage_hours=gpu/3600,campaign_allocated_bytes=disk_used(ROOT),caps=contract['resources'],
        charge_policy='Completed jobs: raw getrusage CPU. Failed groups: max(raw CPU,wall*(affinitythreads+1)). State-only interrupted attempts reserve full bound. Raw receipts unchanged.',
        receipt_totals_exclude_current_active_job=True,accounting_recovery=bind(ROOT/'registrations/cpu-accounting-recovery-v2.json'),
        campaign=bind(ROOT/'campaign.json'),source=bind(Path(__file__)),completed_utc=now()))
    with (ROOT/'delivery'/f'{tag}-jobs.csv').open('w',newline='') as f:
        keys=['id','status','gpu','fit','bound_seconds','threads','wall_seconds','cpu_seconds','charged_cpu_seconds','gpu_stage_seconds','reason']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(items)
    assert not missing
    print('CAMPAIGN INVENTORY',tag,counts,'CPU measured/charged',raw_cpu/3600,charged_cpu/3600,'GPU',gpu/3600,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
