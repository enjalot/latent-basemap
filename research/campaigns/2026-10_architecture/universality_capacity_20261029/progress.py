"""Durable status; numerical consumers never depend on report timing."""
from .common import *
from .operational import contract as effective_contract, CONTRACT
def refresh():
    from . import scheduler
    states={}
    for p in (ROOT/'jobs').glob('*/state.json'):
        v=read(p);states[p.parent.name]={k:v.get(k) for k in ['status','reason','updated_utc','elapsed_seconds']}
    write(ROOT/'progress.json',dict(updated_utc=now(),jobs=states,expenditure=scheduler.expenditure(ROOT),allocated_bytes=scheduler.campaign_disk_used(ROOT),deadline=effective_contract()['deadline_utc']))
