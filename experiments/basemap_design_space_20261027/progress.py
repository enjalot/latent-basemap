"""Durable operational status, accounting and daily digest; no result selection."""
from collections import Counter
import shutil
from .common import *
from .scheduler import alive, expenditure, disk_used


def refresh():
    records=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        job=read(checked(read(p)['spec']))
        folder=ROOT/'jobs'/job['id']
        receipt=folder/'receipt.json';state=folder/'state.json'
        d=read(receipt) if receipt.exists() else read(state) if state.exists() else {}
        status=d.get('status','queued')
        if status=='running' and not (alive(d.get('controller',{})) or alive(d.get('child',{}))):
            status='interrupted_requires_review'
        records.append(dict(id=job['id'],experiment=job['experiment_id'],card=job['card'],
            status=status,reason=d.get('reason'),receipt=bind(receipt) if receipt.exists() else None))
    usage=expenditure(ROOT)
    resources=dict(charged_or_reserved_cpu_core_hours=usage['all'][0]/3600,
        charged_or_reserved_gpu_stage_hours=usage['all'][1]/3600,
        buckets_seconds=usage,allocated_bytes=disk_used(ROOT),
        free_bytes={p:shutil.disk_usage(p).free for p in ['/data','/data2','/']},
        accounting_scope='Actual completed/failed charges plus full unreceipted reservations and auxiliary accounting. Live reservations are conservative, not measured utilization.',
        inherited='Separate: audits/predecessor-closure-v1.json')
    # expenditure with no active list intentionally charges any unreceipted
    # running state at its full bound, also across controller restarts.
    outputs=[]
    for p in sorted((ROOT/'reports').glob('*.json')):
        d=read(p)
        if d.get('status') in ('complete','passed'):
            outputs.append(dict(report=bind(p),experiment=d.get('experiment_id'),
                                decisions=d.get('decisions'),learning=d.get('learning')))
    contract=read(ROOT/'campaign.json')
    expired=datetime.now(timezone.utc)>=datetime.fromisoformat(contract['deadline_utc'])
    controller=read(ROOT/'controller.json') if (ROOT/'controller.json').exists() else {}
    state=dict(name=contract['name'],status='closed_at_deadline' if expired else 'active',
        phase='deadline_closeout' if expired else 'registered_execution',updated_utc=now(),
        campaign=bind(ROOT/'campaign.json'),counts=dict(Counter(v['status'] for v in records)),
        jobs=records,reports=outputs,resources=resources,controller_verified_live=alive(controller),
        confirmation_status='not_admitted',predecessor_reserve_opened=False,
        next_review='Interpret completed reports; preserve independent branches and register any changed hypotheses before admission. Never infer scientific rejection from resource/deadline stops.')
    write(ROOT/'status.json',state)
    old=read(ROOT/'working-state.json') if (ROOT/'working-state.json').exists() else {}
    old.update(updated_utc=now(),status=state['status'],counts=state['counts'],
               resources=resources,completed_reports=outputs,controller_verified_live=state['controller_verified_live'])
    write(ROOT/'working-state.json',old)
    date=datetime.now(timezone.utc).strftime('%Y-%m-%d')
    # A separate generated appendix preserves the human scientific digest.
    directory=DOCS/'daily';directory.mkdir(exist_ok=True)
    lines=[f'# {date} operational digest', '', f'Updated {now()}.', '',
        '## Conclusions and meaningful results', '']
    learned=[v for v in outputs if v.get('learning')]
    if learned:
        for v in learned:
            lines += [f"- [{Path(v['report']['path']).stem}]({v['report']['path']}): {v['learning']}"]
    else:
        lines += ['No new scientific conclusion recorded yet. Completed engineering/identity checks are not quality results.']
    lines += ['', '## Work, failures and spending', '',
        f"Job states: {state['counts']}. CPU charged/reserved: {resources['charged_or_reserved_cpu_core_hours']:.3f} core-hours. GPU charged/reserved: {resources['charged_or_reserved_gpu_stage_hours']:.3f} stage-hours.", '',
        f"Campaign allocation: {resources['allocated_bytes']/GIB:.3f} GiB. Free /data2: {resources['free_bytes']['/data2']/GIB:.3f} GiB. Live reservations are ceilings until reconciled to actual receipts. Inherited costs remain separate.", '',
        'Next: review completed diagnostics; keep CPU evaluation and independent GPU work progressing within registered dependencies and caps. All seven cards need an informative initial disposition before larger allocation.', '']
    (directory/(date+'-operations.md')).write_text('\n'.join(lines))
    if expired:
        unresolved=[r for r in records if r['status']!='complete']
        write(ROOT/'reports/deadline-closeout.json',dict(status='complete',
            campaign_status='closed_at_deadline',completed_utc=now(),
            unfinished=unresolved,resources=resources,
            scientific_interpretation='Unfinished, resource-limited and inconclusive comparisons remain unresolved; budget exhaustion is not rejection.',
            no_extension=True,reports=outputs))
    return state


if __name__=='__main__':
    value=refresh()
    print(json.dumps(dict(status=value['status'],counts=value['counts'],resources=value['resources'])))
