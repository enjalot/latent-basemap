"""Close the campaign from completed receipts; no numerical work is launched.

Run only after independent audits, the research decision, rendered-figure
review and delivery have finished. A pending or undisposed failed job blocks
closure, as does any score written after the final numerical audit.
"""
from .common import *
from .scheduler import disk_used, alive
from datetime import datetime


def run():
    contract=read(ROOT/'campaign.json');out=ROOT/'delivery'
    numeric=read(ROOT/'reports/numerical-final-v1.json')
    provenance=read(ROOT/'reports/provenance-final-v1.json')
    visual=read(ROOT/'reports/visual-review-v1.json')
    failure_review=read(ROOT/'reports/failure-disposition-v1.json')
    decision=read(ROOT/'reports/research-decision-v1.json')
    report=read(out/'report-manifest.json')
    assert numeric['status']==provenance['status']==visual['status']=='passed'
    assert report['status']==decision['status']=='complete'
    audited={x['score']['path']:x['score'] for x in numeric['scores']}
    current={str(p):bind(p) for p in (ROOT/'scores').glob('*/z*/*/summary.json')}
    assert audited==current,'Final numerical audit does not cover the current score set'
    for rec in numeric['comparison_files']:
        assert bind(rec['path'])==rec,'A comparison changed after the numerical audit'
    for rec in [report['report'],report['figures'],*report['tables']]:
        assert bind(rec['path'])==rec
    assert visual['figure_manifest']==report['figures']
    conditional=read(ROOT/'registrations/conditional-followups-v1.json')
    for case in conditional['cases']:
        assert (ROOT/'reports'/f"conditional-{case['id']}-v1.json").exists()
    extra=read(ROOT/'registrations/combined-dino-replication-admission-v1.json')
    for case in extra['cases']:
        assert (ROOT/'reports'/f"conditional-{case['id']}-v1.json").exists()
    assert (ROOT/'reports/anchor-centred-readout-v1.json').exists()
    assert (ROOT/'reports/anchor-step-size-readout-v1.json').exists()
    rows=[];cancelled=[];failures=[]
    for qp in sorted((ROOT/'queue').glob('*.json')):
        q=read(qp);cp=ROOT/'queue-cancelled'/qp.name
        assert bind(q['job']['path'])==q['job'],'Queued specification bytes changed'
        if cp.exists():
            assert not (ROOT/'jobs'/q['id']/'receipt.json').exists()
            cancelled.append(bind(cp));continue
        rp=ROOT/'jobs'/q['id']/'receipt.json'
        assert rp.exists(),f"Pending job prevents closure: {q['id']}"
    audited_jobs={x['job'] for x in provenance['jobs']}
    later_metadata_jobs=[]
    for sp in sorted((ROOT/'jobs').glob('*/state.json')):
        s=read(sp);rp=sp.with_name('receipt.json')
        assert not (alive(s.get('child',{})) or alive(s.get('controller',{}))),f"Job still alive: {s['id']}"
        assert rp.exists(),f"Unreceipted state: {s['id']}"
        r=read(rp)
        assert r['status'] in ('complete','failed')
        specification=read(ROOT/'specs'/f"{r['id']}.job.json")
        semantic_digest=hashlib.sha256(json.dumps(specification,sort_keys=True).encode()).hexdigest()
        assert semantic_digest==r['spec_sha256']==s['spec_sha256']
        assert specification==s['spec']==read(sp.with_name('spec.json'))
        if r['status']=='failed':failures.append(r['id'])
        else:
            for p in r['expected_outputs']:assert Path(p).exists(),p
        if r['id'] not in audited_jobs:
            assert not r['source_files_changed_during_job']
            assert s['spec']['argv'][2]=='experiments.tile_zoom_round2_20261022.audit'
            assert s['spec']['argv'][3] in ('provenance','cost')
            later_metadata_jobs.append(r['id'])
        rows.append(dict(id=r['id'],status=r['status'],GPU_job_seconds=r['gpu_stage_seconds'],
            CPU_seconds=r['cpu_seconds'],wall_seconds=r['wall_seconds'],receipt=bind(rp),
            sampled_GPU_utilization_pct=r['mean_sampled_gpu_utilization_pct']))
    dispositions={x['id']:x for x in failure_review['failures']}
    assert set(failures)==set(dispositions),'Every failed job requires an explicit disposition'
    for f in dispositions.values():
        assert read(ROOT/'jobs'/f['successful_replacement']/'receipt.json')['status']=='complete'
    gpu=sum(x['GPU_job_seconds'] for x in rows)/3600
    cpu=sum(x['CPU_seconds'] for x in rows)/3600
    carried=contract['carried_costs'];old_bytes=disk_used(OLDROOT)
    old_charged=max(old_bytes,carried['allocated_bytes_at_restart'])
    # Allocate the final artifact before the last filesystem measurement.
    target=out/'final-manifest.json';assert not target.exists()
    write(target,dict(status='finalizing'))
    write(ROOT/'status.json',dict(status='finalizing',final_manifest=str(target)))
    allocated=disk_used(ROOT)
    totals=dict(GPU_job_hours=gpu+carried['GPU_job_hours'],CPU_core_hours=cpu+carried['CPU_core_hours'],
        allocated_bytes=allocated+old_charged)
    caps=contract['cumulative_caps']
    assert totals['GPU_job_hours']<=caps['GPU_job_hours']
    assert totals['CPU_core_hours']<=caps['CPU_core_hours']
    assert totals['allocated_bytes']<=caps['output_bytes']
    elapsed=(datetime.now().astimezone()-datetime.fromisoformat(contract['created_utc'])).total_seconds()
    sampled=[x for x in rows if x['GPU_job_seconds'] and x['sampled_GPU_utilization_pct'] is not None]
    result=dict(status='complete',completed_utc=now(),original_deadline=contract['deadline_utc'],
        original_window_fully_elapsed=datetime.now().astimezone()>=datetime.fromisoformat(contract['deadline_utc']),
        contract=bind(ROOT/'campaign.json'),carried_costs=carried,source=bind(Path(__file__)),
        runtime_environment=bind(ROOT/'registrations/runtime-environment-v1.json'),
        this_round_totals=dict(GPU_job_hours=gpu,CPU_core_hours=cpu,allocated_bytes=allocated),
        cumulative_totals=totals,cumulative_caps=caps,old_root_allocated_bytes_observed=old_bytes,
        jobs=rows,failed_jobs_included=True,cancelled_before_start=cancelled,
        failure_review=bind(ROOT/'reports/failure-disposition-v1.json'),
        numerical_audit=bind(ROOT/'reports/numerical-final-v1.json'),
        provenance_audit=bind(ROOT/'reports/provenance-final-v1.json'),
        unchanged_metadata_audit_jobs_after_provenance=later_metadata_jobs,
        visual_review=bind(ROOT/'reports/visual-review-v1.json'),
        research_decision=bind(ROOT/'reports/research-decision-v1.json'),report_manifest=bind(out/'report-manifest.json'),
        conditional_admission=bind(ROOT/'registrations/conditional-followups-v1.json'),
        additional_replication_admission=bind(ROOT/'registrations/combined-dino-replication-admission-v1.json'),
        additional_small_study_registrations=[bind(ROOT/'registrations'/name) for name in ('anchor-centred-insertion-v1.json','anchor-step-size-v1.json')],
        metadata_finalization_amendments=[bind(p) for p in sorted((ROOT/'registrations').glob('finalizer-*-amendment-v1.json'))],
        current_queue_terminal=True,protected_test_roles_opened=False,
        GPU_job_stage_occupancy_fraction_this_round=gpu*3600/elapsed,
        wall_weighted_sampled_GPU_utilization_pct_during_GPU_jobs=(
            sum(x['sampled_GPU_utilization_pct']*x['GPU_job_seconds'] for x in sampled)/sum(x['GPU_job_seconds'] for x in sampled)) if sampled else None,
        accounting_note='Job-stage time and sampled GPU utilization are separate. Parent-model fitting is reused and excluded; failed jobs and all scheduled audits are charged. Metadata-only finalization is outside numerical job accounting.')
    # A second write accounts for the manifest's own allocated blocks.
    write(target,result)
    allocated=disk_used(ROOT)
    result['this_round_totals']['allocated_bytes']=allocated
    result['cumulative_totals']['allocated_bytes']=allocated+old_charged
    assert allocated+old_charged<=caps['output_bytes']
    write(target,result)
    write(ROOT/'status.json',dict(status='complete',completed_utc=now(),final_manifest=bind(target)))
    print('Campaign complete:',target)


if __name__=='__main__':run()
