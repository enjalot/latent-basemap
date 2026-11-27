"""Close a terminal campaign after scientific, export and document review."""
from __future__ import annotations
import csv
import shutil
from datetime import datetime
from .common import *
from .scheduler import alive,disk_used,memory_available

def run():
    contract=read(ROOT/'campaign.json');decision=read(ROOT/'reports/research-decision-v1.json')
    assert decision['status']=='complete'
    for name in ('numerical-final-v1.json','source-change-review-final-v1.json','figures-reviewed-v1.json'):
        assert read(ROOT/'reports'/name)['status']=='passed'
    assert (ROOT/'delivery/README.md').exists()
    completed=[];failed=[];queue=[]
    for p in sorted((ROOT/'jobs').glob('*/state.json')):
        state=read(p)
        assert not (state['status']=='running' and (alive(state.get('controller',{})) or alive(state.get('child',{})))),p
        receipt_path=p.with_name('receipt.json')
        if receipt_path.exists():
            r=read(receipt_path);assert r['status'] in ('complete','failed')
            ended=datetime.fromisoformat(r['ended_utc'])
            assert ended<=datetime.fromisoformat(contract['deadline_utc'])
            if state['spec'].get('is_fit'):assert ended<=datetime.fromisoformat(contract['new_fit_cutoff_utc'])
            row=dict(id=r['id'],status=r['status'],GPU_job_seconds=r['gpu_stage_seconds'],CPU_seconds=r['cpu_seconds'],
                wall_seconds=r['wall_seconds'],peak_RSS_bytes=r['peak_sampled_rss_bytes'],peak_VRAM_bytes=r['peak_sampled_vram_bytes'],
                is_fit=state['spec'].get('is_fit',False),started_utc=r['started_utc'],ended_utc=r['ended_utc'],receipt=bind(receipt_path))
            completed.append(row)
            if r['status']=='failed':failed.append(row)
        else:
            assert state['status']=='deferred',('unreceipted nondeferred job',p,state['status'])
    for p in sorted((ROOT/'queue').glob('*.json')):
        item=read(p);cancel=ROOT/'queue-cancelled'/p.name;rp=ROOT/'jobs'/item['id']/'receipt.json'
        assert rp.exists() or cancel.exists(),('unfinished queued job',item['id'])
        if rp.exists() and read(rp)['status']=='complete':
            for output in read(item['job']['path'])['expected_outputs']:assert Path(output).exists(),output
        queue.append(dict(id=item['id'],receipt=bind(rp) if rp.exists() else None,cancellation=bind(cancel) if cancel.exists() else None))
    failures={
        'containment-scheduler-qualification-v1':('Floating-point containment qualification failed before candidate fits; decoder corrected and v3 passed.','reports/containment-scheduler-qualification-v1.json'),
        'containment-scheduler-qualification-v2':('A second adversarial face case failed before candidate fits; stable endpoint arithmetic corrected and v3 passed.','reports/containment-scheduler-qualification-v1.json'),
        'openalex-truth-projection8m-v1':('Completed numerical source search used the wrong metadata filename in the final wrapper; retained arrays and full witnesses accepted by independent CPU review.','truth/openalex-denseon/projection-8000000/review.json'),
        'openalex-denseon-2000000-N2-reuse_ghost-s42-canary-v1':('Optional feature-reuse pilot exhausted its GPU allocation during a full-matrix finite check, before training. Branch closed after negative 65K quality; large feature path was not retried.','reports/feature-reuse-large-pilot-closeout-v1.json'),
        'monet-dino-pca768-2000000-N2-reuse_ghost-s42-canary-v1':('Optional feature-reuse pilot exhausted its GPU allocation during a full-matrix finite check, before training. Branch closed after negative 65K quality; large feature path was not retried.','reports/feature-reuse-large-pilot-closeout-v1.json'),
    }
    extra=ROOT/'reports/additional-failure-resolutions-v1.json'
    if extra.exists():
        for k,v in read(extra)['failures'].items():failures[k]=(v['resolution'],v['evidence_relative_path'])
    failure_review=[]
    for row in failed:
        assert row['id'] in failures,('unreviewed failure',row['id'])
        reason,evidence=failures[row['id']]
        failure_review.append(dict(job=row['id'],receipt=row['receipt'],resolution=reason,evidence=bind(ROOT/evidence)))
    # Required large comparisons are actual 2M adaptations, with all 4,096
    # development queries and every registered reference population.
    mandatory=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for arm in ('ghost','tile_only'):
            key=f'{ds}-2000000-N2-{arm}-s42';fp=ROOT/'fits'/key/'fit_receipt.json';f=read(fp)
            assert f['actual_updates']==32768 and f['binding']['train_rows']==2000000
            assert f['root_exact_branch'] and f['binding']['source_roles_opened_for_fit']==['train_2m']
            for z in (2,3):
                for panel in ['heldout-1000000']+[f'projection-{n}' for n in (1000000,2000000,4000000,8000000)]+['mixed-10000000']:
                    p=ROOT/'scores'/key/f'z{z}'/panel/'summary.json';s=read(p)
                    assert s['query_count']==4096 and s['global_eligibility'] and s['scalar_ranks_and_top15_passed']
                    mandatory.append(bind(p))
            review=read(ROOT/'reports'/f'{key}-fit-review-v1.json');assert review['status']=='passed'
            assert all(a['ownership_violations']==0 for role in review['ownership'].values() for a in role.values())
    exports=[]
    for p in sorted((ROOT/'local-exports').glob('*/deployment-10m.json')):
        e=read(p);assert e['status']=='complete' and e['total_unique_IDs']==10000000
        assert e['unique_ID_set_same_at_all_levels'] and e['parent_replaced_by_children_preserves_counts_and_IDs']
        exports.append(bind(p))
    assert len(exports)==9
    gpu=sum(r['GPU_job_seconds'] for r in completed)/3600;cpu=sum(r['CPU_seconds'] for r in completed)/3600
    allocated=disk_used(ROOT)/1024**3
    assert gpu<=8 and cpu<=120 and allocated<=15
    assert shutil.disk_usage('/data2').free>=100*1024**3 and shutil.disk_usage('/').free>=20*1024**3
    assert memory_available()>=20*1024**3
    start=datetime.fromisoformat(contract['created_utc']);end=datetime.fromisoformat(now())
    assert end<=datetime.fromisoformat(contract['deadline_utc'])
    totals=dict(GPU_job_hours=gpu,CPU_core_hours=cpu,allocated_GiB=allocated,elapsed_wall_hours=(end-start).total_seconds()/3600)
    cp=ROOT/'delivery/tables/final-job-costs.csv'
    with cp.open('w',newline='') as handle:
        fields=[k for k in completed[0] if k!='receipt'];writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in completed)
    audit=ROOT/'reports/campaign-closeout-audit-v1.json'
    assert not audit.exists()
    write(audit,dict(status='passed',totals=totals,caps=dict(GPU_job_hours=8,CPU_core_hours=120,allocated_GiB=15),
        all_scheduled_jobs_terminal=True,all_required_large_adaptations_and_panels_complete=True,
        jobs=completed,queue=queue,failed_attempts_included=failure_review,required_large_scores=mandatory,
        deployment_indexes=exports,all_fits_ended_before_hour_21=True,delivery_before_hour_24=True,
        cost_scope='All scheduled jobs, including failures, preparation, inference, audits and export; lightweight orchestration is not metered. Reused parent fitting is sunk and listed separately.',
        sealed_test_roles_opened=False,completed_utc=now()))
    manifest=ROOT/'delivery/final-manifest.json'
    write(manifest,dict(status='complete',report=bind(ROOT/'delivery/README.md'),artifacts=bind(ROOT/'delivery/artifacts.json'),
        decision=bind(ROOT/'reports/research-decision-v1.json'),closeout=bind(audit),cost_table=bind(cp),
        figure_review=bind(ROOT/'reports/figures-reviewed-v1.json'),deployment_indexes=exports,
        runtime_readme=bind(REPO/'experiments/tile_zoom_20261022/README.md'),
        report_source=bind(Path(__file__).with_name('report.py')),closeout_source=bind(Path(__file__)),
        completed_utc=now(),totals=totals))
    print('Campaign closeout passed',totals)

if __name__=='__main__':run()
