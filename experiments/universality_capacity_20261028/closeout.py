"""Deadline fallback: close the batch operationally and persist the check-in."""
from .common import *
from .scheduler import alive
from . import report_live,progress
import signal,subprocess,time


def close_resources():
    """Stop only this campaign's units and preserve actual terminal evidence."""
    units=['basemap-universality-capacity.service',
           'basemap-universality-capacity-report.timer',
           'basemap-universality-capacity-checkin.timer']
    subprocess.run(['systemctl','--user','stop',*units],check=True)
    subprocess.run(['systemctl','--user','disable',*units],check=True)
    states={}
    for unit in [*units,'basemap-universality-capacity-report.service']:
        result=subprocess.run(['systemctl','--user','show',unit,'-p','ActiveState','-p','UnitFileState'],
                              check=True,capture_output=True,text=True)
        states[unit]=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
        assert states[unit]['ActiveState']=='inactive',(unit,states[unit])
        if unit in units:assert states[unit]['UnitFileState']=='disabled',(unit,states[unit])
    live=[]
    for path in (ROOT/'jobs').glob('*/state.json'):
        record=read(path)
        for role in ['controller','child']:
            if alive(record.get(role,{})):live.append(dict(job=path.parent.name,role=role,process=record[role]))
    assert not live,('Campaign processes remain after service closure',live)
    coordinate=LABS/'coordination/gpu-basemap-universality-capacity.json'
    previous=read(coordinate) if coordinate.exists() else {}
    closed=dict(previous,agent='basemap-universality-capacity',updated=now(),current=[],pending=[],
        notes='The authorized36-hour batch is closed. No numerical jobs, future reservations or automatic extension remain. Other campaigns coordination files are untouched.')
    write(coordinate,closed)
    return dict(status='complete',completed_utc=now(),units=states,live_campaign_processes=live,
        coordination_after=closed,next_batch_authorized=False,
        scope='Only this campaign units/processes and coordination ownership; no claim that other research or the whole GPU is idle.')


def main():
    contract=read(ROOT/'campaign.json');end=datetime.fromisoformat(contract['deadline_utc'])
    assert datetime.now(timezone.utc)>=end,'This batch cannot be closed early by the deadline fallback.'
    path=ROOT/'reports/batch1-checkin-v1.json'
    if path.exists():return
    # Freeze periodic writers before taking the final evidence bindings.
    subprocess.run(['systemctl','--user','stop','basemap-universality-capacity-report.timer','basemap-universality-capacity-report.service'],check=False)
    write(ROOT/'accounting/batch-boundary.json',dict(id='batch-boundary',category='closeout',card='shared',cpu_seconds=60.,gpu_stage_seconds=0,basis='Conservative60CPU-second closeout allowance, in addition to measured report writer cost.',updated_utc=now()))
    interrupted=[]
    for p in (ROOT/'jobs').glob('*/state.json'):
        s=read(p)
        if s.get('status')!='running' or not alive(s.get('child',{})):continue
        child=s['child'];assert int(child['pgrp'])==int(child['pid'])
        # Scientific jobs were required to finish at least30minutes earlier.
        # A leftover group may not consume an unapproved extension. Its last
        # rolling full checkpoint remains available for a later admitted batch.
        os.killpg(int(child['pgrp']),signal.SIGTERM)
        interrupted.append(dict(job=s['id'],child=child,reason='Unexpected process remained at the hard36-hour deadline; stop requested, no extension.'))
    if interrupted:
        time.sleep(2)
        for item in interrupted:
            if alive(item['child']):os.killpg(int(item['child']['pgrp']),signal.SIGKILL)
    closure=close_resources();closure_path=ROOT/'reports/resource-closure-v1.json'
    if closure_path.exists():
        retained_closure=read(closure_path)
        assert retained_closure['status']=='complete' and not retained_closure['live_campaign_processes']
        closure=retained_closure
    else:immutable(closure_path,closure)
    operations=progress.refresh();operations['status']='batch_closed';operations['closed_utc']=now()
    operations['resource_closure']=closure
    write(ROOT/'progress.json',operations)
    op_path=DOCS/'operations.md';op_text=op_path.read_text()
    op_path.write_text(op_text.replace('# Execution and resource accounting\n',
        '# Execution and resource accounting\n\n**Batch closed.** Numerical controllers and report/check-in timers are stopped; campaign units are disabled. Unexecuted jobs remain unexecuted, and any interrupted reservation remains charged. No next batch is authorized.\n',1))
    report_live.refresh();fits,scores,graphs=report_live.collect();cost=report_live.resource_summary()
    source_errors=[];checked_count=0
    for p in (ROOT/'jobs').glob('*/spec.json'):
        s=read(p)
        for b in [s['registration'],*s['source_bindings']]:
            checked_count+=1
            if not Path(b['path']).exists() or sha(b['path'])!=b['sha256']:source_errors.append(dict(job=s['id'],binding=b))
    unfinished=[]
    for p in (ROOT/'queue').glob('*.json'):
        receipt=ROOT/'jobs'/p.stem/'receipt.json'
        if not receipt.exists():unfinished.append(p.stem)
    full=[name for name,(_,f) in fits.items() if f['scientific_horizon_status']=='complete']
    partial=[name for name,(_,f) in fits.items() if f['scientific_horizon_status']!='complete']
    audit_paths=sorted((ROOT/'reports').glob('artifact-audit-final-v*.json'))
    final_audit=bind(audit_paths[-1]) if audit_paths else None
    question_files=['window-report.md','collision-diagnostic-report.md','free-panel-report.md','findings.md','plan-coverage.md','quality-cost-report.md','cohort-report.md','local-dimension-report.md','geometry-conditioned-report.md','source-block-report.md','support-distance-report.md','support-reliability-report.md','disagreement-report.md','approx-support-report.md','multiscale-report.md','comparison-report.md','fitted-unseen-report.md','density-report.md','density-paired-report.md','dimension-density-report.md','daily-digests.md','geometry-report.md','regional-geometry-report.md','locality-loss-report.md','loss-diagnostic-report.md','reliability-report.md','native-baseline-report.md','representation-report.md','error-agreement-report.md','resource-accounting.md','open-questions.md']
    result=dict(status='batch_closed',created_utc=now(),campaign=bind(ROOT/'campaign.json'),start_utc=contract['start_utc'],deadline_utc=contract['deadline_utc'],
        scientific_plan_complete=False,complete_long_horizon_neural_stages=full,partial_common_schedule_stages=partial,
        scored_endpoint_reference_profiles=len(scores),resources=cost,unexecuted_or_unreceipted_jobs=unfinished,
        deadline_interventions=interrupted,resource_closure=bind(closure_path),source_binding_audit=dict(checked=checked_count,changed=source_errors,passed=not source_errors),
        evidence=bind(DOCS/'evidence/manifest.json'),question_reports=[bind(DOCS/n) for n in question_files if (DOCS/n).exists()],
        final_artifact_audit=final_audit,final_artifact_audit_passed=read(audit_paths[-1]).get('passed') if audit_paths else None,
        disposition='This36-hour batch is closed. Scientific work beyond its tested scope remains unresolved. Budget/time limitations are not technique-family rejection. Further execution requires the next owner-scheduled batch.',
        confirmation_outcomes_opened=False,next_batch_authorized=False)
    lines=['# 36-hour check-in — October 29, 2026','',
        'The authorized batch has ended. [Research report](report.md) · [Capacity table](capacity-table.csv) · [Register](register.md) · [Journal](journal.md) · [Resources](operations.md)','',
        f'Completed long-horizon neural stages: **{len(full)}**. Additional partial common-schedule stages: **{len(partial)}**. Scored endpoint/reference profiles: **{len(scores)}**. Preparation and scoring jobs are not counted as scientific fits.',
        '',f"Closed-stage/accounted spending: {cost['closed_or_accounted_gpu_stage_hours']:.3f} GPU-stage hours and {cost['closed_or_accounted_cpu_core_hours']:.3f} CPU-core hours. Retained storage: {cost['retained_gib']:.3f} GiB. CPU charges include conservative allowances; [measured use and charges are separated](resource-accounting.md). Outstanding interrupted reservations, if any, remain in operations rather than disappearing from accounting.",'',
        'The question report contains the completed learning curves and scoped quality/tail/coverage/cost profiles. Exact roles, numerical controls, failures and artifact identities remain in the evidence ledger. All conclusions are exploratory. Independent draw/fit variability, confirmation and untested operating ranges remain open. [Scientific findings](findings.md), [exact plan coverage](plan-coverage.md) and [cohort failures](cohort-report.md) preserve the interpretation and explicit gaps.','',
        '[Capacity/support contrasts](comparison-report.md) · [Density and fixed-target competition](density-report.md) · [Global geometry](geometry-report.md) · [Regional geometry](regional-geometry-report.md) · [Loss and scale](loss-diagnostic-report.md) · [Locality of targets](locality-loss-report.md) · [Error overlap](error-agreement-report.md) · [Reliability](reliability-report.md) · [Reusable native baseline](native-baseline-report.md) · [Representation/arithmetic](representation-report.md) · [Evidence audit](evidence-audit.md)','',
        '## Candidate next batch','',
        '| Remaining question | Discriminating observation | Initial cost basis |','|---|---|---|',
        '| Is the large network still improving? | Complete any admitted width-4096 Wshort states on their original common horizon; compare the remaining curve with medium-width fits. | Approximately 5–6 GPU-stage hours per remaining half, plus scoring; use the measured actual rate before admission. |',
        '| Does output dimension explain a 2D limit? | Matched d3/d8 or a continued 16D/2D pair where the first batch leaves ambiguity. | About 1.3–3.5 GPU-stage hours per full small/medium fit, plus support loading/evaluation. |',
        '| Does changing the sampler explain the support effect? | Cross a fixed absolute negative window with the1M/4M support contrast in both spaces. Keep graph, width and successful-update schedule fixed within each comparison. | Four small full fits cost roughly4.5–5.5 GPU-stage hours from observed rates, plus projection/scoring. Existing graph inputs are restorable. |',
        '| Can higher-dimensional gains survive full-density competition? | Complete any tiers left unresolved by the cost-gated native16D RAM evaluation, preserving current and fixed targets. | No new fit or source-truth scan. Use the measured native16D pilot and completed-tier rates; full MONET serving coordinates require 5.53 GiB of state, held in RAM by the current execution path. Admit remaining work under a fresh deadline and budget. |',
        '| Can global movement be reduced without losing local quality? | A prospectively specified shared-anchor or source-region constraint, assessed on separate movement and retrieval populations. The current regional alignment is only diagnostic. | One matched full fit per relevant space; about2.3–2.7 GPU-stage hours for a small pair, or about5.8 for a medium pair, plus scoring. |',
        '| Can predictable failures be handled at an acceptable total cost? | Freeze a calibration-only abstention/fallback policy, then measure its complete quality, coverage, source-search state and latency. | Retained risk curves and native-search/insertion timings provide the starting forecast; an end-to-end cost pilot is required before admission. |','',
        'These are candidate investigations, not a commitment to run all of them. The next batch should use the completed question-level evidence and measured rates to choose the most informative subset. Independent draw/seed replication remains necessary for universality and robustness claims, but is deferred from the default exploratory next batch under the owner\'s stated preference. No next batch or silent extension is authorized.','',
        f'Unexecuted/unreceipted queue entries: {len(unfinished)}. Source binding changes: {len(source_errors)}. Unexpected deadline process interventions: {len(interrupted)}. The retained JSON check-in records their exact identities.']
    (DOCS/'checkin-2026-10-29.md').write_text('\n'.join(lines)+'\n')
    entry=(DOCS/'README.md').read_text();entry=entry.replace('**First batch active:**','**First batch closed:**')
    entry=entry.replace('# Basemap Universality and Capacity\n','# Basemap Universality and Capacity\n\n[36-hour check-in and next-batch proposal](checkin-2026-10-29.md)\n',1)
    (DOCS/'README.md').write_text(entry)
    # Bind the final portable reports after their last planned write. The
    # manifest lives outside DOCS, avoiding a circular self-hash.
    portable=ROOT/'reports/portable-documents-final-v1.json'
    if portable.exists():
        portable=ROOT/'reports'/('portable-documents-final-recovery-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json')
    immutable(portable,dict(status='complete',created_utc=now(),files=[bind(p) for p in sorted(DOCS.rglob('*'))
        if p.is_file() and p.suffix in {'.md','.csv','.svg','.png','.json','.html'}],
        scope='Portable question reports, tables, figures and evidence manifest at the closed batch boundary. Numerical artifact integrity is assessed separately by the final artifact audit.'))
    result['portable_documents']=bind(portable)
    immutable(path,result)


if __name__=='__main__':main()
