"""Concise daily learning updates, separate from exhaustive question reports."""
from .common import *
from zoneinfo import ZoneInfo


def refresh():
    stamp=now();date=stamp[:10];eastern=datetime.fromisoformat(stamp).astimezone(ZoneInfo('America/New_York'))
    events=[]
    for p in sorted((ROOT/'learning').glob('*.json')):
        r=read(p)
        if r['recorded_utc'][:10]==date:events.append((p,r))
    latest={}
    for p,r in sorted(events,key=lambda x:x[1]['recorded_utc']):latest[r['question']]=(p,r)
    fits=[read(p) for p in (SECONDARY/'fits').glob('*/fit.json')]
    long=sum(r.get('successful_updates')==650874 for r in fits);partial=len(fits)-long
    progress=read(ROOT/'progress.json');jobs=progress['jobs'];receipts=[read(p) for p in (ROOT/'jobs').glob('*/receipt.json')]
    failed=[r for r in receipts if r['status']=='failed'];today=[r for r in failed if r.get('ended_utc','')[:10]==date]
    cost=read(ROOT/'reports/resource-accounting-live.json');closed_gpu=sum(float(r.get('gpu_stage_seconds',0)) for r in receipts)
    lines=['# Daily learning digest — '+date,'',f"Updated {eastern.strftime('%B %d, %I:%M %p %Z')}. Filenames use UTC dates. [Findings](findings.md) · [Journal](journal.md) · [Full profiles and evidence](README.md)",'',
        f'{long} full-horizon neural fits and {partial} registered shorter stages have completed. Running or pending stages are not counted as results.','']
    if latest:
        for p,r in latest.values():lines.append('- '+r['summary']+' ['+r['link_text']+']('+r['report']+')')
    else:lines.append('No new question-level interpretation has been recorded for this UTC day yet. The [live reports](report.md) show completed stages and outstanding dependencies; earlier conclusions remain in the previous daily digest.')
    lines+=['','These are exploratory results across two embedding spaces. Query intervals condition on fixed fits/populations; they do not establish draw/fit robustness. Confirmation remains sealed and promotion is not assessed.','',
        f"**Spending:** closed stages {closed_gpu/3600:.2f} GPU-stage hours; including active reservations {cost['gpu_stage_seconds_with_outstanding_reservations']/3600:.2f}/34. Closed/accounted CPU charge {cost['closed_accounted_cpu_seconds']/3600:.1f} hours, of which {cost['measured_closed_stage_cpu_seconds']/3600:.1f} is measured stage usage; including reservations {cost['cpu_seconds_with_outstanding_reservations']/3600:.1f}/864. Retained storage {cost['physical_allocated_bytes']/GIB:.2f}/20 GiB. [Reconciliation](resource-accounting.md).",'',
        f'**Failures:** {len(today)} charged failed attempts today; {len(failed)} cumulative. Repair identities and engineering limits remain in [operations](operations.md); these do not reject model families.','']
    if progress.get('status')=='batch_closed':
        lines.append('**Next:** review the completed and unfinished comparisons at the 9:03 a.m. Eastern check-in and choose a costed next batch. No extension or further research is automatically authorized.')
    else:
        outstanding=[k for k,v in jobs.items() if v=='running'];lines.append('**Next:** finish the admitted large-width, native16D, insertion and dependent diagnostics within their bounds, then close the batch by October 29 at 9:03 a.m. Eastern. '+f'{len(outstanding)} numerical stage(s) currently running. '+'[Live operations](operations.md) separate scientific dependencies from resource deferrals.')
    (DOCS/f'daily-{date}.md').write_text('\n'.join(lines)+'\n')
    pages=sorted(DOCS.glob('daily-????-??-??.md'))
    (DOCS/'daily-digests.md').write_text('# Daily learning digests\n\n[Campaign](README.md) · [Learning journal](journal.md)\n\nDigest filenames use UTC dates. The batch check-in is October 29 at 9:03 a.m. Eastern. Each digest records changed conclusions, useful tradeoffs, failures, spending and next investigations. Detailed question reports and the journal preserve the complete evidence.\n\n'+'\n'.join(f'- [{p.stem[6:]}]({p.name})' for p in reversed(pages))+'\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['dated_learning_events']=[bind(p) for p in sorted((ROOT/'learning').glob('*.json'))];write(DOCS/'evidence/manifest.json',manifest)


if __name__=='__main__':refresh()
