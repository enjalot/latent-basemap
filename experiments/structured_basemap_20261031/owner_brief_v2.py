"""Operational briefs with dated scientific context, not a frozen task narrative."""
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import fcntl,os,time
from .durable_common import ROOT,DOCS,read,write,now
from .owner_queue_v1 import RUN,spent,active


def text_atomic(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp-'+str(os.getpid()))
    with tmp.open('x') as f:f.write(value);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def main():
    begun=time.process_time();stamp=datetime.now(timezone.utc);eastern=stamp.astimezone(ZoneInfo('America/New_York'));usage=spent();live=active();state=read(ROOT/'state.json');context=read(RUN/'brief-context.json');status=read(RUN/'status.json')
    lines=['# Architecture brief — '+eastern.strftime('%B %d, %I:%M %p %Z'),'','Controls remain independently complete: 8.497572 GPU-stage hours and 13.590042 CPU-core hours, separate from architecture spending.','',f'Architecture settled charges: {usage["gpu"]/3600:.6f} GPU-stage hours / {usage["cpu"]/3600:.6f} CPU-core hours, against48/240. Historical conservative CPU allowances remain included; new task receipts use measured CPU. Running bounds are commitments, not additional settled spending.','','Live numerical work:','']
    for entry in live:
        spec=entry['spec'];detail=''
        for candidate in (Path(spec['output'])/'progress.json',Path(spec['output'])/'retained/fit/progress.json'):
            if not candidate.exists():continue
            p=read(candidate);done=p.get('successful_updates_each',p.get('successful_updates',p.get('completed_queries',p.get('successful_paired_updates'))));required=p.get('required_successful_updates_each',p.get('required_updates_each',p.get('required_updates',p.get('required_queries',p.get('required')))))
            if done is not None:detail=f'; saved progress {done:,}'+(f'/{required:,}' if required is not None else '')
            break
        lines.append(f'- {spec["id"]}{detail}. {"GPU" if spec["gpu"] else "CPU"}; original task bound{spec["seconds"]}seconds, host{spec["host_gib"]}GiB. [Artifacts]({spec["output"]}).')
    if not live:lines.append('- No numerical worker is active; [queue reasons]('+str(RUN/'status.json')+') distinguish dependencies and resource limits.')
    lines+=['','Scientific context last updated '+context['updated_user_time']+'; these are dated reviewed conclusions, not automatically inferred from task exit codes.','']
    lines.extend('- '+v for v in context['findings'])
    lines+=['','Audited completion records currently in durable state:','']
    for key in ('initial_family_completions','mandatory_completions'):
        records=state.get(key,{})
        if isinstance(records,dict):
            for name,record in records.items():
                binding=record if isinstance(record,dict) and 'path' in record else record.get('completion',{}) if isinstance(record,dict) else {}
                lines.append('- '+name+(': [completion record]('+binding['path']+').' if binding.get('path') else ': recorded in [campaign state]('+str(ROOT/'state.json')+').'))
    lines+=['','Next investigations, as selected in that dated context:','']+['- '+v for v in context['next']]
    lines+=['','Recent terminal work (status alone is not scientific completion):','']
    for p in sorted((RUN/'jobs').glob('*/receipt.json'),key=lambda p:p.stat().st_mtime)[-10:]:
        r=read(p);lines.append(f'- {r["id"]}: {r["status"]}; {r["gpu_stage_seconds"]:.2f} GPU-stage seconds / {r["charged_cpu_seconds"]:.2f} measured CPU seconds. [Receipt]({p}).')
    lines+=['','Engineering defects are repaired under new execution identities; no family is rejected by a harness failure. Validity, mechanism, application utility and promotion remain separate. Equal-time, resource-limited and incomplete comparisons retain their explicit scope.','',f'[Stable entry]({DOCS/"README.md"}) · [Report]({DOCS/"report.md"}) · [Queue]({RUN/"status.json"}) · [Dated context]({RUN/"brief-context.json"})','']
    path=DOCS/'briefs'/(stamp.strftime('%Y%m%dT%H%M%SZ')+'-owner.md');text_atomic(path,'\n'.join(lines))
    with (ROOT/'state.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=read(ROOT/'state.json');state['last_brief_utc']=stamp.isoformat();write(ROOT/'state.json',state);index=DOCS/'architecture-briefs.md';text_atomic(index,index.read_text()+'\n- ['+eastern.strftime('%B %d %I:%M %p %Z')+'](briefs/'+path.name+') — dated scientific context, current work and actual charges.\n')
    write(ROOT/'accounting'/('owner-brief-'+stamp.strftime('%Y%m%dT%H%M%SZ')+'.json'),dict(phase='B',cpu_seconds=time.process_time()-begun,gpu_stage_seconds=0,basis='Measured brief process CPU; v2 dated scientific context and live queue',updated_utc=now()));print(path)


if __name__=='__main__':main()
