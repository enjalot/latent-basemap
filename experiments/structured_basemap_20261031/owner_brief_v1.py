"""Persist a bounded operational brief while research jobs run independently."""
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import fcntl
import json
import resource
import time

from .durable_common import ROOT, DOCS, read, write, now
from .owner_queue_v1 import RUN, spent, active


def main():
    begun=time.process_time();stamp=datetime.now(timezone.utc)
    eastern=stamp.astimezone(ZoneInfo('America/New_York'))
    usage=spent(); live=active()
    lines=['# Architecture brief — '+eastern.strftime('%B %d, %I:%M %p %Z'),'',
        'The [owner process update](../process-update-20261101.md) governs execution. Engineering defects reopen for repair; no architecture has been rejected from the previous harness, loader or bookkeeping failures.', '',
        'Controls remain complete and independently reviewed. Their 8.497572 GPU-stage hours and 13.590042 CPU-core hours remain separate.', '',
        f'Architecture settled charges: {usage["gpu"]/3600:.6f} GPU-stage hours / {usage["cpu"]/3600:.6f} CPU-core hours. These include historical conservative CPU allowances. New task receipts use measured CPU. Live reservations below are not settled spending.', '']
    for v in live:
        spec=v['spec'];progress=Path(spec['output'])/'retained/fit/progress.json'
        detail=''
        if progress.exists():
            p=read(progress);detail=f'; {p["successful_updates"]:,}/{p["required_updates"]:,} successful paired updates'
        lines.append(f'- Running: {spec["id"]}{detail}. Bound {spec["seconds"]} seconds, {spec["host_gib"]} GiB host. Artifact path: `{spec["output"]}`.')
    if not live:lines.append('No numerical task is currently running; the durable queue status records dependencies or resource reasons.')
    lines += ['', 'Recent terminal work:', '']
    terminal=sorted((RUN/'jobs').glob('*/receipt.json'),key=lambda p:p.stat().st_mtime)
    for p in terminal[-12:]:
        v=read(p)
        lines.append(f'- {v["id"]}: {v["status"]}; {v["gpu_stage_seconds"]:.2f} GPU-stage seconds / {v["charged_cpu_seconds"]:.2f} measured CPU seconds. [Receipt]({p}).')
    lines += ['', 'Scientific interpretation: a completed fit is not a completed comparison. R4 still needs the registered hidden-metric and router profiles, uncertainty, utility and serving analysis before a claim. Training losses alone are not retrieval evidence.', '',
        'Next: finish both fresh R4 source pairs and evaluate their saved outputs; continue P4, P2, P3, P1 R1, M4, M2, M1 and M3. Density selection retains the fixed October 31 preference. CPU scoring and independent GPU training may overlap within their actual resource bounds.', '',
        '[Queue and spending state]('+str(RUN/'status.json')+') · [Registration review]('+str(RUN/'reviews/r4-dataset-registration-review-v1.md')+') · [Per-question record](../questions/B-DIM.md)', '']
    path=DOCS/'briefs'/(stamp.strftime('%Y%m%dT%H%M%SZ')+'-owner.md')
    path.write_text('\n'.join(lines))
    with (ROOT/'.state.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=read(ROOT/'state.json');state['last_brief_utc']=stamp.isoformat();write(ROOT/'state.json',state)
        index=DOCS/'architecture-briefs.md';text=index.read_text()
        index.write_text(text+'\n- ['+eastern.strftime('%B %d %I:%M %p %Z')+'](briefs/'+path.name+') — owner process, live fits and measured costs.\n')
    measured=time.process_time()-begun
    write(ROOT/'accounting'/('owner-brief-'+stamp.strftime('%Y%m%dT%H%M%SZ')+'.json'),
        dict(phase='B',cpu_seconds=measured,gpu_stage_seconds=0,basis='Measured brief process CPU',updated_utc=now()))
    print(path)


if __name__=='__main__':main()
