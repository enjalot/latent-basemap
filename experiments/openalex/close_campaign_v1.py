"""Publish the final handoff only after the original deadline and exit audit."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
import time

R = Path(__file__).parent
C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
L = Path('/home/enjalot/code/latent-labs')
DEADLINE = 1792283127


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def new(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def write(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run():
    assert time.time() >= DEADLINE, 'Original 24-hour window still active'
    audit_path = C / 'campaign-completion-audit-v1.json'
    audit = read(audit_path)
    assert audit['status'] == 'passed_complete_campaign_scope'
    assert audit['objective_complete']
    assert not audit['requirements']['full_24h_window_and_shutdown']['live_campaign_python_processes']
    preclose = read(C / 'campaign-preclose-audit-v1.json')
    exits = []
    for row in preclose['requirements']['full_24h_window_and_shutdown']['live_campaign_python_processes']:
        p = Path('/proc') / str(row['pid'])
        record = dict(row)
        if not p.exists():
            record['exit_observation'] = 'PID absent'
        else:
            stat = (p / 'stat').read_text().rsplit(')', 1)[1].split()
            assert stat[19] != row['start_ticks'] or stat[0] == 'Z', row
            record['exit_observation'] = 'PID reused' if stat[19] != row['start_ticks'] else 'Exited, awaiting reaping'
        exits.append(record)
    own = read(L / 'coordination/gpu-openalex.json')
    assert not own['current'] and not own['pending']
    free = shutil.disk_usage(C).free
    assert free >= 150 * 2**30
    now = datetime.now(timezone.utc)
    stamp = now.isoformat()
    clock = now.strftime('%H:%M')
    receipt_paths = [
        C / 'priority-v1/progress.json', C / 'dose-cohorts-v1/progress.json',
        C / 'density-2m-v1/scoring-progress.json', C / 'scoring-progress.json',
    ]
    receipts = {str(p): {'sha256': sha(p), 'value': read(p)} for p in receipt_paths}
    closure = {
        'status': 'original_window_finished_monitors_exited', 'utc': stamp,
        'deadline_utc': '2026-10-18T00:25:27Z', 'requested_window_seconds': 86400,
        'closure_elapsed_seconds_from_contract_start': now.timestamp() - (DEADLINE - 86400),
        'monitor_exit_observations': exits, 'final_original_progress_receipts': receipts,
        'scope': 'Observed PID/start-time exits and saved process receipts; absent processes alone do not establish their exit codes.',
        'completion_audit': str(audit_path), 'completion_audit_sha256': sha(audit_path),
        'GPU_claim_released': True, 'free_disk_bytes': free, 'source_sha256': sha(Path(__file__)),
    }
    new(C / 'campaign-monitor-closure-v1.json', closure)
    report = read(C / 'campaign-closeout-report-v1.json')
    report.pop('objective_marked_complete', None)
    report.update(
        status='complete_24h_research_campaign', utc=stamp,
        previous_report=str(C / 'campaign-closeout-report-v1.json'),
        previous_report_sha256=sha(C / 'campaign-closeout-report-v1.json'),
        user_facing_cutoff='Saturday, October 17, 8:25 p.m. EDT / 7:25 p.m. fixed EST',
        selected_recipe='2M-trained 300K native heads; short-refined 4M anchors; bounded affine start; independent fixed-anchor conditional t-SNE, 100 updates in 2D and 10 in 3D.',
        requirement_audit=str(audit_path), requirement_audit_sha256=sha(audit_path),
        objective_complete=True, requested_window_seconds=86400,
        actual_closure_utc=stamp,
        elapsed_seconds_through_closure=closure['closure_elapsed_seconds_from_contract_start'],
    )
    report['storage']['free_bytes'] = free
    report['monitoring'] = {
        'status': 'complete', 'fitting_and_final_evaluation_finished': True,
        'all_original_monitor_exits_verified': True,
        'closure_receipt': str(C / 'campaign-monitor-closure-v1.json'),
        'closure_receipt_sha256': sha(C / 'campaign-monitor-closure-v1.json'),
    }
    report_path = C / 'campaign-closeout-report-v2.json'
    new(report_path, report)
    progress_path = C / 'campaign-final-progress.json'
    new(progress_path, {
        'status': 'complete', 'utc': stamp, 'report': str(report_path),
        'completion_audit': str(audit_path), 'monitor_closure': str(C / 'campaign-monitor-closure-v1.json'),
        'deadline_utc': '2026-10-18T00:25:27Z', 'live_monitors': [],
        'final_test_queries_used': False, 'literal_1M_updates_completed': False,
        'full125M_projected': False,
    })
    comparison = read(R / 'comparison.json')
    campaign = comparison['fidelity_campaign']
    campaign.setdefault('historical_progress_pointers', []).append({
        'utc': stamp, 'progress': campaign['progress'], 'queue_status': campaign['queue_status'],
        'closeout_report': campaign['closeout_report'],
        'latest_campaign_snapshot': campaign['latest_campaign_snapshot'],
        'latest_record_check': campaign['latest_record_check'],
    })
    campaign.update(
        status='complete', progress=str(progress_path),
        queue_status='24-hour research campaign complete; all experiment jobs and original monitors exited. Full 125M projection and package remain pending.',
        closeout_report=str(report_path), completion_audit=str(audit_path),
        monitor_closure=str(C / 'campaign-monitor-closure-v1.json'),
        completed_utc=stamp, last_reconciled_utc=stamp,
        latest_campaign_snapshot=str(report_path), latest_record_check=str(audit_path),
        observed_free_disk_gib=free / 2**30,
        full_projection_complete=False, final_test_queries_used=False,
    )
    write(R / 'comparison.json', comparison)
    p = R / 'README.md'
    s = p.read_text()
    start = s.index('## Fidelity campaign update')
    end = s.index('The unchanged 2M neural dose branch ends at 400K updates.')
    top = f'''## Fidelity campaign complete — October 18, {clock} UTC

The 24-hour research campaign ended at **October 17, 8:25 p.m. EDT / 7:25 p.m.
fixed EST**. All fits, evaluations and original monitoring processes have exited.
The [final audit]({audit_path}) verifies 334 evidence files;
the [closeout report]({report_path}) records the results and remaining project work.

The selected recipe uses the 2M-trained 300K neural heads, 4M short-refined
t-SNE support points, bounded affine initialization and independent conditional
placement: 100 updates in 2D, 10 in 3D. A fixed 5,000-query replication passed
all native/affine gain, broader-recovery, cohort and movement checks.

| Fresh-query tight recovery | Native | Selected | Supplied atlas |
| --- | ---: | ---: | ---: |
| 2D, 250K references | 5.79% | 15.82% | 14.91% |
| 2D, 2M references | 1.42% | 10.15% | 10.00% |
| 3D, 250K references | 9.34% | 17.52% | — |
| 3D, 2M references | 3.06% | 11.78% | — |

The selected 2D map improves on the supplied map at 250K references; its dense
tight difference remains statistically unresolved. Provider fitting membership
is unknown. These are fixed-reference evaluations, not full-125M retrieval scores.
No tuning follows this replication, and the reserved final 5K tests remain sealed.

The [fresh-query curves]({C}/fresh-query-replication-figures-v1/recovery-curves.png),
[15K–400K neural dose curves]({C}/dose-final-400k-figures-v2/constant-dose-through400k.png)
and [56-endpoint development comparison]({C}/campaign-frontier-figures-v3/tight-broad-frontier.png)
show the main results. The [attempt ledger]({C}/campaign-attempt-ledger-v1.json)
preserves failed attempts and their separate recoveries. Relevant papers and
local findings are recorded in the literature library.

Full 125M maps and the Latent Craft package remain pending. The
[production handoff]({C}/production-handoff-v2.json) pins all six original
training heads and the replicated recipe. The selected coordinate pair needs
2.33 GiB; source embeddings must stream to preserve the 150 GiB free-space floor.
The final registered research storage allowance is 374.05 GiB.
[Measured placement costs]({C}/campaign-cost-summary-v2.json) imply roughly
4.84–7.05 hours for selected-dose optimization alone. Acquisition, nearest-neighbor
lookup, initialization, export and packaging are excluded; this is not a complete
delivery ETA. The full 8-thread placement path and treatment of anchor members
still require qualification before production.

'''
    s = s[:start] + top + s[end:]
    s = s.replace('The campaign storage plan is 368.05 GiB, including',
                  'The earlier campaign storage plan was 368.05 GiB, before the final late follow-ups, including', 1)
    p.write_text(s)
    entry = f'''
## 2026-10-18, {clock} UTC — 24-hour OpenAlex campaign complete

**Machine:** GSV · **Assets:** `gsv:{report_path}`, `gsv:{audit_path}`, `gsv:{C}/campaign-monitor-closure-v1.json`.

The original window ended at 00:25:27 UTC (October 17, 8:25 p.m. EDT / 7:25 p.m. fixed EST). All five original monitoring processes have now exited, verified by their PID/start-time identities. The final 334-file audit passes, the OpenAlex GPU claim is released, and {free / 2**30:.2f} GiB remains free against a 150 GiB floor. Failed attempts and successful successors remain separate in the attempt ledger. The full campaign wall time is 24 hours; overlapping phase durations are not added together as elapsed time.

Retain the 2M-trained 300K heads with 4M short-refined support and bounded conditional placement (2D 100 / 3D 10 updates). Fixed fresh-query tight recovery is 15.8227% / 10.1533% in 2D and 17.5200% / 11.7760% in 3D on the original/dense reference panels. All four native/affine practical screens pass. The supplied 2D atlas scores 14.9093% / 10.0013%; the dense difference is unresolved, and its fitting membership is unknown. No quality tuning follows replication. Reserved final tests remain sealed.

The unchanged neural trajectories finish at 400K successful updates. Their final 100K gives no resolved incremental tight gain, and 3D fails retention. The recorded conditional continuation decision does not justify another 600K unchanged updates; literal 1M was not completed. Same-anchor t-SNE and the subsequent 2M/4M support studies, matched 12M comparison, objective changes, deeper heads, local windows and placement alternatives are completed and reviewed. Negative findings and relevant primary papers are retained in the library.

Full 125M projection, shared titles-only pages, representative cluster labels and search-to-map integration remain next-phase work. The selected pair needs 2.33 GiB; full embeddings must stream. The measured 4.84–7.05-hour optimization-only estimate excludes acquisition, source NN search, initialization, export and package delivery. It is not an end-to-end ETA. The complete 8-thread path and anchor-member policy remain unqualified.
'''
    for p in [L / 'research/reviews/2026-10-17-openalex-local-fidelity.md',
              L / 'logs/process/2026-10-14_openalex-denseon-preflight.md']:
        with p.open('a') as f:
            f.write('\n' + entry)
    p = L / 'logs/topics/basemap.md'
    s = p.read_text()
    i = s.index('\n## 2026-10-18')
    topic = f'''
## 2026-10-18 — OpenAlex 24-hour campaign complete

**Machine:** GSV · **Assets:** `gsv:{report_path}`, `gsv:{audit_path}`.

The original 8:25 p.m. EDT cutoff has passed; all experiment jobs and five original monitors have exited. The final 334-file audit passes. Retain 2D 100 / 3D 10 conditional placement from the 2M native base and 4M support. Fresh-query tight recovery is 15.82% / 10.15% in 2D and 17.52% / 11.78% in 3D. Both dimensions pass broader/cohort retention; dense superiority over the supplied 2D atlas remains unresolved. Unchanged neural dose ends at 400K under the recorded conditional decision. Final tests remain sealed, GPU released, disk floor maintained, library updated. Full 125M projection and the package remain next-phase work. [Full record](../process/2026-10-14_openalex-denseon-preflight.md).

'''
    p.write_text(s[:i] + topic + s[i:])
    p = L / 'guides/research-guide.md'
    s = p.read_text()
    lines = s.splitlines()
    matches = [i for i, line in enumerate(lines) if line.startswith('> **OpenAlex update (2026-10-18, 00:00 UTC):**')]
    assert len(matches) == 1
    lines[matches[0]] = f'> **OpenAlex campaign complete (2026-10-18, {clock} UTC):** The full 24-hour window and final audit are complete; all workers and monitors have exited. Fixed 2D 100 / 3D 10 placement passes fresh 5K replication against native and 4M-affine controls. Tight recovery is 15.82% / 10.15% and 17.52% / 11.78%; supplied 2D is 14.91% / 10.00%, with dense superiority unresolved. Unchanged neural dose stops at 400K; further unchanged updates are not justified by its marginal results. Reserved final tests remain sealed. GPU released and disk floor maintained. Full 125M maps/package remain pending; the 4.84–7.05 h estimate covers placement optimization only. [Research review](../research/reviews/2026-10-17-openalex-local-fidelity.md).'
    p.write_text('\n'.join(lines) + '\n')
    new(C / 'campaign-closeout-document-receipt-v1.json', {
        'status': 'published_local_final_campaign_records', 'utc': stamp,
        'files_sha256': {str(p): sha(p) for p in [report_path, progress_path, R / 'comparison.json', R / 'README.md',
            L / 'research/reviews/2026-10-17-openalex-local-fidelity.md',
            L / 'logs/process/2026-10-14_openalex-denseon-preflight.md',
            L / 'logs/topics/basemap.md', L / 'guides/research-guide.md']},
        'scientific_selection_changed': False, 'full125M_projected': False,
    })
    print(json.dumps({'status': 'complete', 'report': str(report_path), 'utc': stamp,
                      'monitors_exited': len(exits), 'free_disk_gib': free / 2**30}))


if __name__ == '__main__':
    run()
