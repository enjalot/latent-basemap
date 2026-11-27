"""Deadline enforcement for this batch only; safe on boot and repeated calls."""
from .common import *
from .operational import contract as effective_contract, CONTRACT
import subprocess
import sys

def run():
    contract=effective_contract()
    if datetime.now(timezone.utc)<datetime.fromisoformat(contract['deadline_utc']):return
    dest=ROOT/'reports/batch2-closeout-v1.json'
    if dest.exists():return
    units=['basemap-universality-capacity-batch2.service','basemap-universality-capacity-batch2-report.timer']
    for unit in [*units,'basemap-universality-capacity-batch2-report.service']:subprocess.run(['systemctl','--user','stop',unit],check=True)
    from .scheduler import process,alive,expenditure,campaign_disk_used
    remaining=[]
    for p in (ROOT/'jobs').glob('*/state.json'):
        v=read(p)
        if v['status']=='running' and (alive(v.get('child',{})) or alive(v.get('controller',{}))):remaining.append(v['id'])
    assert not remaining,remaining
    coord=LABS/'coordination/gpu-basemap-universality-capacity.json';old=read(coord)
    assert all(not process(v.get('pid',-1)) for v in old.get('current',[]))
    write(coord,dict(agent='basemap-universality-capacity',updated=now(),current=[],pending=[],requests=[],responses=[],notes='Authorized36-hour second batch closed; no further work or reservations.'))
    for unit in [*units,'basemap-universality-capacity-batch2-closeout.timer']:subprocess.run(['systemctl','--user','disable',unit],check=True)
    from . import audit
    audit_result=audit.run()
    immutable(dest,dict(artifact_audit=bind(ROOT/'reports/final-artifact-audit-v1.json'),audit_status=audit_result['status'],status='complete',completed_utc=now(),campaign=bind(ROOT/'campaign.json'),operational_amendment=bind(CONTRACT),resources=expenditure(ROOT)['all'],allocated_bytes=campaign_disk_used(ROOT),live_jobs=[],scientific_completion='See per-question dispositions; unfinished comparisons remain unresolved, never rejected because of time.',next_batch_authorized=False))
    from . import report
    report.refresh()

if __name__=='__main__':run()
