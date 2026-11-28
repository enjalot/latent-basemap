"""Durable operations view; scientific interpretation remains in the report."""
from .common import *
from .scheduler import expenditure, campaign_disk_used, alive
import shutil


def refresh():
    contract=read(ROOT/'campaign.json');totals=expenditure(ROOT)['all'];states={}
    for path in (ROOT/'queue').glob('*.json'):
        name=path.stem;folder=ROOT/'jobs'/name
        if (folder/'receipt.json').exists():s=read(folder/'receipt.json')['status']
        elif (folder/'state.json').exists():
            v=read(folder/'state.json');s=v['status']
            if s=='running' and not(alive(v['controller']) or alive(v.get('child',{}))):s='interrupted_requires_review'
            if s=='deferred':s+=': '+v.get('reason','')
        else:s='pending'
        states[name]=s
    v=dict(status='active',updated_utc=now(),campaign=bind(ROOT/'campaign.json'),cpu_core_hours_charged_or_reserved=totals[0]/3600,gpu_stage_hours_charged_or_reserved=totals[1]/3600,allocated_bytes=campaign_disk_used(ROOT),free_bytes={p:shutil.disk_usage(p).free for p in ['/','/data','/data2']},jobs=states)
    write(ROOT/'progress.json',v)
    text='# Execution and resource accounting\n\nUpdated '+v['updated_utc']+'. The batch ends October29 at09:03Eastern /13:03UTC.\n\n'
    text+=f"Charged or outstanding reservations: **{totals[1]/3600:.3f}/34 GPU-stage hours**, **{totals[0]/3600:.3f}/864 CPU-core hours**. Retained **{v['allocated_bytes']/GIB:.3f}/20GiB**. Free /data **{v['free_bytes']['/data']/GIB:.2f}GiB**, /data2 **{v['free_bytes']['/data2']/GIB:.2f}GiB**; floors60GiB. Stage occupancy is separate from GPU utilization.\n\n"
    text+='Completed jobs use measured CPU; failed jobs conservatively charge max(measured,wall×(affinity threads+1)); interrupted unreceipted work holds its full reservation. Inherited embedding/PCA/model work is separate. Job count includes preparation/evaluation and is not a count of scientific fits.\n\n| Job | State |\n|---|---|\n'
    text+=''.join(f'| `{k}` | {s} |\n' for k,s in sorted(states.items()))
    (DOCS/'operations.md').write_text(text)
    return v


if __name__=='__main__':refresh()
