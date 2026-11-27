"""Close the bounded campaign only after its deadline and clean controller exit."""
from .common import *
from . import campaign_inventory_v3,benchmark_progress,deferred_projection_report,campaign_handoff,research_overview
from urllib.parse import unquote
import shutil
import re

OUT=ROOT/'reports/campaign-closeout-v1.json'


def run():
    if OUT.exists():
        result=read(OUT);assert result['source']==bind(__file__)
        print('Campaign already closed:',OUT,flush=True);return
    contract=read(ROOT/'campaign.json');end=datetime.fromisoformat(contract['deadline_utc'])
    assert datetime.now(timezone.utc)>=end,'The authorized research window has not ended.'
    assert read(ROOT/'queue-status.json').get('status')=='deadline_reached','Queue has not reached its normal deadline exit.'
    for pid,module in [(1511450,'queue_phase_v20'),(3818788,'metric_label_maintenance')]:
        path=Path('/proc')/str(pid)/'cmdline'
        command=path.read_bytes() if path.exists() else b''
        assert (MODULE+'.'+module).encode() not in command,('Campaign controller still running',pid,module)
    campaign_inventory_v3.run()
    ip=read(ROOT/'reports/campaign-inventory-v3-latest.json')['inventory'];assert bind(ip['path'])==ip
    inventory=read(ip['path']);totals=inventory['benchmark_totals']
    assert not inventory['active_jobs']
    assert totals['conditions']==totals['fit_complete']==totals['fit_review_passed']==26
    assert totals['complete_public_score_panels']==totals['expected_public_score_panels']==150
    coverage=read(ROOT/'reports/metric-scope-coverage-latest.json')
    assert coverage['status']=='complete' and all(r['complete']==r['eligible'] for r in coverage['coverage'])
    paired=read(ROOT/'reports/canonical-2m-to-4m-tradeoffs-latest.json')
    assert paired['status']=='complete' and paired['paired_comparisons_complete']==26
    assert read(ROOT/'reports/best-experiment-artifact-bindings-final-v1.json')['status']=='passed'
    assert read(ROOT/'reports/owner-cardinality-ceiling-v1.json')['status']=='complete'
    cost=inventory['measured_completed_cost'];limits=contract['resources'];storage=inventory['resources']
    checks=dict(gpu_stage_hours=cost['gpu_stage_hours']<=limits['gpu_stage_hours_cap'],
        charged_cpu_core_hours=cost['charged_cpu_core_hours']<=limits['cpu_core_hours_cap'],
        physical_campaign_storage=storage['campaign_allocated_gib']*1024**3<=limits['new_disk_bytes_cap'],
        data_free_floor=storage['data_free_gib']>=limits['data_free_floor_gib'],
        root_free_floor=shutil.disk_usage('/').free/1024**3>=limits['root_free_floor_gib'],
        available_memory_floor=storage['available_memory_gib']>=limits['host_available_floor_gib'])
    assert all(checks.values()),checks
    benchmark_progress.run();deferred_projection_report.run();campaign_handoff.run();research_overview.run()
    doc=ROOT/'delivery/campaign-closeout.md'
    doc.write_text('\n'.join(['# Campaign closed','',f'The authorized 48-hour window ended at {contract["deadline_utc"]}. The queue and label-maintenance controllers exited normally; no campaign jobs remain active. Closeout observed {now()}.','',
        'All 26 canonical 4M condition comparisons and 150 valid public panels are complete. All declared eligible metric views in the final scope audit are complete. The coordinate/ownership artifact replay, all 62 direct artifact bindings and the final diagnostic qualifications passed.','',
        f'Charged work: {cost["gpu_stage_hours"]:.6f} GPU-stage hours and {cost["charged_cpu_core_hours"]:.6f} CPU-core hours. Physical campaign storage: {storage["campaign_allocated_gib"]:.3f}GiB; data-filesystem free space: {storage["data_free_gib"]:.3f}GiB. All original caps and final free-space floors passed.','',
        'Ten older frozen-support 8M insertion extensions and their 439 explicit pending jobs remain preserved and unevaluated. They are outside the completed canonical 4M roster and the completed reference-refitted 8M study. Closing the bounded campaign does not mark those unexecuted jobs successful.','',
        '[Decision brief and handoff](campaign-handoff.md) · [All public benchmark panels](canonical-4m-public-panels.md) · [Metric coverage](metric-scope-coverage.md) · [Deferred scope](deferred-frozen-support-projections.md) · [Research artifacts](best-experiment-artifacts.md)','']))
    pattern=re.compile(r'!?\[[^\]]*\]\((?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)');links=0;missing=[]
    documents=sorted((ROOT/'delivery').glob('*.md'))
    for path in documents:
        for match in pattern.finditer(path.read_text()):
            target=match.group(1) or match.group(2)
            if target.startswith(('#','http:','https:','mailto:','data:')):continue
            destination=(path.parent/unquote(target.split('#')[0])).resolve();links+=1
            if not destination.exists():missing.append(dict(document=str(path),target=target))
    assert not missing,missing
    deferred=read(ROOT/'reports/deferred-frozen-support-projections-latest.json')
    bindings={name:bind(ROOT/'reports'/name) for name in [
        'metric-scope-coverage-latest.json','canonical-4m-public-panels-latest.json','canonical-2m-to-4m-tradeoffs-latest.json',
        'campaign-handoff-latest.json','research-overview-latest.json','query-tail-coverage-latest.json',
        'owner-cardinality-ceiling-delivery-latest.json','best-experiment-artifact-bindings-final-v1.json',
        'deferred-frozen-support-projections-latest.json','scaling-law-synthesis-latest.json']}
    immutable(OUT,dict(status='complete',source=bind(__file__),contract=bind(ROOT/'campaign.json'),inventory=ip,
        benchmark_totals=totals,resource_checks=checks,resource_cost=cost,storage=storage,inputs=bindings,
        controllers_exited_normally=True,active_jobs=0,deferred_8m_placements=10,deferred_explicit_jobs=439,
        current_delivery_link_check=dict(documents=len(documents),links=links,missing=missing,
            scope='Top-level current delivery documents; the earlier historical recursive audit remains separate.'),
        scope='Bounded 48-hour campaign completed. Deferred optional jobs are retained as unexecuted, not successful or failed quality tests.',
        document=bind(doc),completed_utc=now()))
    write(ROOT/'reports/campaign-closeout-latest.json',dict(report=bind(OUT),document=bind(doc)))
    state=read(ROOT/'status.json');stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    immutable(ROOT/'reports/status-snapshots'/(stamp+'-before-closeout.json'),state)
    state.update(status='complete',phase='48-hour campaign closed: all 150 canonical public panels and eligible diagnostics complete; optional frozen-support 8M branch preserved as deferred.',updated_utc=now(),completed_utc=now(),closeout=bind(OUT))
    state['final_verification']['goal_window_still_active']=False
    state['final_resources']=dict(cost=cost,storage=storage,checks=checks)
    for key,name in [('campaign_handoff','campaign-handoff-latest.json'),('metric_scope_coverage','metric-scope-coverage-latest.json'),('query_tail_coverage','query-tail-coverage-latest.json'),('owner_cardinality_ceiling','owner-cardinality-ceiling-delivery-latest.json')]:state[key]=bind(ROOT/'reports'/name)
    write(ROOT/'status.json',state)
    coordination=LABS/'coordination/gpu-scale48-research.json';record=read(coordination)
    assert record['agent']=='scale48-research' and not record['current'] and not record['pending']
    record.update(updated=now().replace('+00:00','Z'),notes='The authorized 48-hour campaign closed after October 26 14:37 UTC. No current or pending GPU reservation. Deferred 8M jobs remain inactive in the preserved campaign queue; closure report: gsv:'+str(OUT))
    write(coordination,record)
    heading='### '+datetime.now(timezone.utc).strftime('%H:%M')+' UTC — The 48-hour campaign closes with all valid 4M benchmark panels complete'
    entry=f'''\n**Machine:** GSV
**Assets:** `gsv:{ROOT}/delivery/campaign-handoff.md`; `gsv:{OUT}`

The bounded campaign ends after its original deadline with both controllers exited normally and zero active numerical jobs. All 26 canonical 4M fit/score condition comparisons and 150/150 valid public panels are complete; every eligible final metric-scope denominator is complete. Charged execution is {cost['gpu_stage_hours']:.6f} GPU-stage hours and {cost['charged_cpu_core_hours']:.6f} CPU-core hours; physical campaign storage {storage['campaign_allocated_gib']:.3f} GiB, data free {storage['data_free_gib']:.3f} GiB. Original caps and final free-space floors pass.

The current top-level delivery audit covers {len(documents)} documents and {links} local links with zero missing targets. The historical recursive audit remains separate. Ten older frozen-support 8M placements and 439 explicit dependency jobs remain unexecuted and preserved; no optional pending job is relabeled successful. Public development selection and single actual 4M-support seed limitations remain in the handoff. Protected test numerical outcomes remain closed.
'''
    process=LABS/'logs/process/2026-10-24_openalex-scale48.md'
    with process.open('a') as handle:handle.write('\n'+heading+'\n'+entry)
    topic=LABS/'logs/topics/basemap.md';text=topic.read_text();at=text.index('\n## 2026-10-25')
    topic.write_text(text[:at]+'\n'+heading+'\n'+entry+text[at:])
    print('Campaign closed:',OUT,'; current delivery links',links,'; resource checks',checks,flush=True)


if __name__=='__main__':run()
