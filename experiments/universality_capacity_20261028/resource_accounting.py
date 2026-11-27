"""Separate measured use, conservative charges, and active reservations."""
from .common import *
from . import scheduler


def refresh():
    measured=failed_extra=gpu=0.;n=0
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        r=read(p);cpu=float(r.get('cpu_seconds',0));measured+=cpu;failed_extra+=scheduler.charged_cpu_seconds(r,p.parent)-cpu;gpu+=r.get('gpu_stage_seconds',0);n+=1
    entries=[(p,read(p)) for p in (ROOT/'accounting').glob('*.json')]
    history=sum(r.get('cpu_seconds',0) for p,r in entries if p.name=='historical-admission-overhead-v1.json')
    admission=sum(r.get('cpu_seconds',0) for p,r in entries if p.name.startswith('admission-'))
    other=sum(r.get('cpu_seconds',0) for p,r in entries if p.name!='historical-admission-overhead-v1.json' and not p.name.startswith('admission-'))
    total=scheduler.expenditure(ROOT)['all'];charged=measured+failed_extra+history+admission+other
    rows=[('Closed numerical-stage measured CPU',measured/3600,'Raw child/controller usage in stage receipts.'),
          ('Additional failed-stage conservative charge',failed_extra/3600,'Failed attempts use the larger of measured CPU and wall × reserved cores including controller.'),
          ('Historical admission overhead bound',history/3600,'Conservative bound for previously unmetered scheduler startup/admission; includes lock wait and is not a measurement of CPU used.'),
          ('Instrumented admission overhead',admission/3600,'Measured scheduler startup/admission plus 0.02 CPU-second per attempt for exit/write overhead.'),
          ('Other bookkeeping/preparation charges',other/3600,'Measured queue/report CPU and separately stated preparation/closure allowances; detailed bases remain in accounting JSON.'),
          ('Total closed/accounted CPU charge',charged/3600,'Used for the resource ceiling; combines measured usage and declared conservative allowances.'),
          ('Closed/accounted plus outstanding CPU reservations',total[0]/3600,'Full reservations remain for active or unreceipted interrupted jobs. Pending, never admitted numerical jobs are not spending.')]
    lines=['# Resource accounting','',f'Updated {now()}. [Campaign](README.md) · [Operations](operations.md) · [Evidence](evidence/manifest.json)','',
        'Resource **charges** and measured consumption are different. This table makes the distinction explicit. The same 864 CPU-core-hour ceiling includes conservative charges and outstanding reservations. Historical scheduler admission work was initially missing from the ledger; it is now conservatively charged, and new admissions are instrumented. No resource ceiling was raised.','',
        '| CPU item | Core hours | Basis |','|---|---:|---|']
    lines += [f'| {label} | {hours:.3f} | {basis} |' for label,hours,basis in rows]
    lines += ['',f'Closed numerical GPU-stage time: **{gpu/3600:.3f} hours**. Accounted plus outstanding GPU reservation: **{total[1]/3600:.3f} / 34 hours**. GPU-stage charges include source loading and evaluation performed inside the GPU lease; they are not a measure of CUDA kernel time alone.','',
        f'Current physical campaign allocation: **{scheduler.campaign_disk_used(ROOT)/GIB:.3f} / 20 GiB**. Content-identical hardlinks count once per filesystem; verified compressed artifacts count at actual allocation. The long-lived queue can retain an older, more conservative duplicate-hardlink display, while fresh admission checks and this report use physical allocation. Free-space floors are unchanged.','',
        'Embedding/PCA corpus construction and other upstream dependencies remain inherited; unknown historical costs are not treated as zero. This batch charges its new source reads, target construction, failed attempts, fits, projection, evaluation, archival and reporting. [Immutable campaign limits]('+str(ROOT/'campaign.json')+') (gsv).',
        '', 'The historical admission bound is derived from retained scheduler decision logs and process-start ticks, with a conservative timing margin. See [the audit snapshot]('+str(ROOT/'audits/admission-overhead-history-snapshot-v1.json')+') (gsv) and [the accounting entry]('+str(ROOT/'accounting/historical-admission-overhead-v1.json')+') (gsv).']
    (DOCS/'resource-accounting.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\nResource totals include conservative allowances, particularly the historical admission-overhead bound. [Measured usage, charges and reservations are separated here](resource-accounting.md).\n')
    stamp=now()
    with (DOCS/f'daily-{stamp[:10]}.md').open('a') as f:f.write(f'\nAccounting correction: {history/3600:.3f} CPU-core hours are a conservative historical admission-overhead **charge**, not measured numerical use. Closed stages measured {measured/3600:.3f} CPU-core hours; other conservative and bookkeeping entries are separate. [Full reconciliation](resource-accounting.md).\n')
    write(ROOT/'reports/resource-accounting-live.json',dict(status='live_report',updated_utc=stamp,measured_closed_stage_cpu_seconds=measured,failed_extra_charge_seconds=failed_extra,
        historical_admission_bound_seconds=history,instrumented_admission_charge_seconds=admission,other_bookkeeping_seconds=other,closed_accounted_cpu_seconds=charged,
        cpu_seconds_with_outstanding_reservations=total[0],gpu_stage_seconds_with_outstanding_reservations=total[1],physical_allocated_bytes=scheduler.campaign_disk_used(ROOT),terminal_receipts=n))
