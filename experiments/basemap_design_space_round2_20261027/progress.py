"""Durable round2 status with original campaign aggregate accounting."""
from .common import *
from .scheduler import expenditure,campaign_disk_used,alive
import shutil

def refresh():
    c=read(ROOT/'campaign.json');t=expenditure(ROOT);old=c['phase1_charges'];states={}
    for p in (ROOT/'jobs').glob('*/state.json'):
        s=read(p);states[p.parent.name]=s['status']
    costs=dict(round2_cpu_core_hours=t['all'][0]/3600,round2_gpu_stage_hours=t['all'][1]/3600,
      total_cpu_core_hours=old['cpu_core_hours']+t['all'][0]/3600,
      total_gpu_stage_hours=old['gpu_stage_hours']+t['all'][1]/3600,
      combined_retained_gib=campaign_disk_used(ROOT)/GIB,
      free_gib={p:shutil.disk_usage(p).free/GIB for p in ['/','/data','/data2']})
    status=dict(status='active',updated_utc=now(),original_deadline=c['deadline_utc'],resources=costs,jobs=states,policy='Running/interrupted jobs retain full reservations; finished jobs measured/conservative failure charges. No seed replication or confirmation phase.')
    write(ROOT/'status.json',status)
    text='# Round 2 operations\n\nUpdated '+now()+'. Original deadline: '+c['deadline_utc']+'.\n\n'
    text+='Aggregate charged/reserved: %.4f /60 GPU-stage hours; %.3f /1200 CPU-core hours. Retained %.3f /35 GiB.\n\n'%(costs['total_gpu_stage_hours'],costs['total_cpu_core_hours'],costs['combined_retained_gib'])
    text+='Phase1 stays charged separately: %.4f GPU /%.3f CPU hours.\n\n'%(old['gpu_stage_hours'],old['cpu_core_hours'])
    text+='|Job|State|\n|---|---|\n'+''.join('|'+k+'|'+v+'|\n' for k,v in sorted(states.items()))
    (DOCS/'round2/operations.md').write_text(text)
    # Daily persistent machine digest complements interpreted learning journal.
    (DOCS/'round2'/('daily-'+now()[:10]+'.md')).write_text('# Daily operations digest\n\n'+text.split('\n\n',1)[1]+'\nScientific changes and next tests are in [the learning journal](journal.md).\n')

if __name__=='__main__':refresh()
