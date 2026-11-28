"""Create the new campaign without reopening or modifying the old campaign."""
from datetime import datetime, timedelta, timezone
import shutil
from .common import *


def main():
    for folder in ['registrations', 'reports', 'specs', 'queue', 'jobs', 'data',
                   'fits', 'scores', 'delivery', 'code/objects', 'queue-cancelled']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    path = ROOT / 'campaign.json'
    if path.exists():
        print(path)
        return
    start = datetime.now(timezone.utc)
    contract = {
        'schema': 'scale-explained-campaign-v1', 'name': 'Scale, Explained',
        'authorization': 'Owner requests a new goal executing research questions 1–4, including isolation of training updates from training-data size.',
        'created_utc': start.isoformat(), 'start_utc': start.isoformat(),
        'deadline_utc': (start + timedelta(hours=72)).isoformat(),
        'new_fit_cutoff_utc': (start + timedelta(hours=69)).isoformat(),
        'time_policy': '72-hour operational admission horizon chosen by the researcher, not a user-requested duration; stop when registered work is complete. Extension requires an explicit retained contract revision; never reset accounting.',
        'resources': {
            'cpu_threads_total_cap': 24, 'host_memory_job_aggregate_gib': 96,
            'host_available_floor_gib': 20, 'vram_cap_gib': 30,
            'cpu_core_hours_cap': 880, 'gpu_stage_hours_cap': 40,
            'new_disk_bytes_cap': 50 * 1024**3, 'data_free_floor_gib': 60,
            'root_free_floor_gib': 20, 'paid_cloud_budget_usd': 0,
        },
        'resource_policy': 'Initial local execution envelope; caps are limits, not utilization targets. New numerical data go on /data2. Existing /data and prior campaigns remain read-only except established GPU coordination locks.',
        'no_subagent_delegation': True,
        'tracks': [
            'Fresh family-disjoint confirmation and actual-4M-map replication',
            'Hard-query routing with matched payload and hierarchy-request budgets',
            'UMAP scale diagnosis with fixed/fractional windows and optimization controls',
            'Density/search/router composition and end-to-end cost; gated 3D extension',
            'Cross-cutting support-size by successful-update-budget factorial',
        ],
        'data_policy': 'Audit historical exposure using identities and receipts before selecting fresh confirmation families. Never call a reused development query fresh. Open confirmation numerical outcomes only after its immutable contract and frozen methods are registered.',
        'metric_policy': 'All six recall budgets, exact candidate-budget tails, false-neighbor severity, source-neighbor coverage, density with owner sensitivity, geometry, ownership and scoped resource costs remain separate. Conditional intervals do not establish generality.',
        'prior_closeout': bind(PRIOR / 'reports/campaign-closeout-v1.json'),
        'initial_storage_free_gib': {p: shutil.disk_usage(p).free / 1024**3
                                     for p in ['/data', '/data2', '/']},
        'source': bind(__file__),
    }
    immutable(path, contract)
    write(ROOT / 'status.json', {'status': 'active', 'phase': 'qualification_and_registration',
                              'updated_utc': now(), 'campaign': bind(path)})
    print(json.dumps({'campaign': str(path), 'name': contract['name'],
                      'storage': str(ROOT), 'status': 'active'}))


if __name__ == '__main__':
    main()
