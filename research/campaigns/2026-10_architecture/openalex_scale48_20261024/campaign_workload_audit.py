"""Delivery-only workload ledger; preserves all frozen runtime forecasts."""
from .common import *
import csv


def run():
    pointer = read(ROOT/'reports/campaign-inventory-v3-latest.json')['inventory']
    assert bind(pointer['path']) == pointer
    inventory = read(pointer['path']); campaign = read(ROOT/'campaign.json')
    timestamp = datetime.fromisoformat(inventory['observed_utc'])
    active = {r['id']: r for r in inventory['active_jobs']}
    forecast_path = ROOT/'registrations/benchmark-fit-cost-forecast-v1.json'
    forecast = read(forecast_path)
    queue = []
    for p in sorted((ROOT/'queue').glob('*.json')):
        if (ROOT/'queue-cancelled'/p.name).exists(): continue
        entry = read(p); spec = read(entry['job']['path'])
        if not spec['is_fit']: continue
        queue.append((entry, spec))
    rows = []
    for item in forecast['records']:
        review_path = Path(item['target_review'])
        if review_path.exists() and read(review_path)['status'] == 'passed': continue
        prefix = 'bench4m-'+item['dataset']+'-'+item['method']
        matches = [(e, s) for e, s in queue if e['id'] == prefix or e['id'].startswith(prefix+'-')]
        assert len(matches) == 1, (prefix, [e['id'] for e, s in matches])
        entry, spec = matches[0]; running = active.get(entry['id'])
        elapsed = running['elapsed_seconds'] if running else 0
        receipt_path=ROOT/'jobs'/entry['id']/'receipt.json'
        receipt=read(receipt_path) if receipt_path.exists() else None
        completed=receipt is not None and receipt['status']=='complete'
        rows.append(dict(dataset=item['dataset'], method=item['method'], job_id=entry['id'],
            state='fit_complete_review_pending' if completed else 'active' if running else 'unstarted', gpu=spec['gpu'], threads=spec['threads'],
            original_full_fit_forecast_hours={k: v/3600 for k, v in item['predictions_fit_seconds'].items()},
            declared_hard_hours=spec['seconds']/3600,
            remaining_declared_hard_hours=0. if completed else max(0, spec['seconds']-elapsed)/3600,
            active_scheduler_elapsed_hours=0. if completed else elapsed/3600, job=entry['job'],
            completed_fit_receipt=bind(receipt_path) if completed else None))
    groups = {}
    for label, gpu in [('neural_gpu', True), ('umap_cpu', False)]:
        subset = [r for r in rows if r['gpu'] == gpu]
        unstarted = [r for r in subset if r['state'] == 'unstarted']
        running = [r for r in subset if r['state'] == 'active']
        alternatives = {key: sum(r['original_full_fit_forecast_hours'].get(key,
            r['original_full_fit_forecast_hours']['linear_N']) for r in unstarted)
            for key in ['linear_N', 'two_point_power']}
        active_hard = sum(r['remaining_declared_hard_hours'] for r in running)
        groups[label] = dict(unfinished_conditions=len(subset), active_conditions=len(running),
            completed_fits_waiting_review=sum(r['state']=='fit_complete_review_pending' for r in subset),
            unstarted_conditions=len(unstarted), unstarted_full_fit_forecast_hours=alternatives,
            unstarted_missing_power_uses_registered_linear_count=sum('two_point_power' not in r['original_full_fit_forecast_hours'] for r in unstarted),
            active_remaining_declared_hard_hours=active_hard,
            unstarted_forecast_plus_active_hard_hours={k: v+active_hard for k, v in alternatives.items()},
            all_unfinished_remaining_declared_hard_hours=sum(r['remaining_declared_hard_hours'] for r in subset))
    projection_path = ROOT/'registrations/benchmark-projection-cost-forecast-v2.json'
    pending_projections = [r for r in read(projection_path)['records'] if not Path(r['target_projection']).exists()]
    projection = dict(unfinished_conditions=len(pending_projections),
        original_full_work_forecast_hours={key: sum(r['prediction']['insertion_seconds'].get(key,
            r['prediction']['insertion_seconds']['constant_per_row_seconds'])
            for r in pending_projections)/3600 for key in ['constant_per_row_seconds', 'two_support_power_seconds']},
        missing_power_uses_registered_constant_count=sum('two_support_power_seconds' not in r['prediction']['insertion_seconds'] for r in pending_projections),
        meaning='Full insertion work for unfinished conditions, including already completed pieces. Not remaining work or elapsed completion time. Original forecasts remain unchanged.')
    resources = campaign['resources']; used_gpu = inventory['completed_and_active_gpu_stage_hours']
    gpu_left = resources['gpu_stage_hours_cap']-used_gpu
    result = dict(status='complete', observed_utc=inventory['observed_utc'], inventory=pointer,
        campaign=bind(ROOT/'campaign.json'), fit_forecast=bind(forecast_path), projection_forecast=bind(projection_path),
        hours_to_deadline=(datetime.fromisoformat(campaign['deadline_utc'])-timestamp).total_seconds()/3600,
        hours_to_fit_cutoff=(datetime.fromisoformat(campaign['new_fit_cutoff_utc'])-timestamp).total_seconds()/3600,
        benchmark_totals=inventory['benchmark_totals'], groups=groups, unfinished_fit_conditions=rows,
        unfinished_projection_work=projection,
        gpu_stage_hours_remaining=gpu_left,
        gpu_hours_after_canonical_fit_scenarios={k: gpu_left-v for k, v in groups['neural_gpu']['unstarted_forecast_plus_active_hard_hours'].items()},
        cpu_core_hours_remaining=resources['cpu_core_hours_cap']-inventory['measured_completed_cost']['charged_cpu_core_hours'],
        physical_campaign_gib_remaining=resources['new_disk_bytes_cap']/1024**3-inventory['resources']['campaign_allocated_gib'],
        filesystem_gib_above_floor=inventory['resources']['data_free_gib']-resources['data_free_floor_gib'],
        limitations=[
            'Forecast alternatives are descriptive scenarios, not confidence bounds or completion guarantees.',
            'A successful scheduler fit receipt awaiting its separate review is reported explicitly and contributes zero remaining fit work; it is not counted as unstarted. Review and scoring still remain incomplete.',
            'Unstarted fit scenarios use receipt fit time; the active remainder uses scheduler hard time. The deliberately mixed envelope is a planning scenario, not a scientific runtime comparison.',
            'Active CPU optimizer progress is not inferred from an already exceeded runtime forecast.',
            'Where only one historical scale exists, the power-column sum uses the registered linear or constant-per-row alternative; no power exponent is inferred.',
            'GPU scenarios exclude remaining scoring, source graphs, voxel and reference transfers, occupancy, seed replications and future conditional branches.',
            'CPU work can overlap, but memory reservations, spectral stages, dependencies, I/O and available slots control elapsed time.',
            'No queue priorities, resource caps, registrations or numerical results are changed by this report.'
        ], source=bind(Path(__file__)), completed_utc=now())
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=ROOT/'reports/campaign-workload-audits'/(tag+'.json'); immutable(out, result)
    delivery=ROOT/'delivery'; doc=delivery/'campaign-workload.md'; table=delivery/'campaign-workload.csv'
    with table.open('w', newline='') as f:
        fields=['dataset','method','state','job_id','gpu','threads','linear_fit_hours','power_fit_hours',
            'active_scheduler_elapsed_hours','remaining_declared_hard_hours']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            row={k:r[k] for k in fields if k in r};pred=r['original_full_fit_forecast_hours']
            row.update(linear_fit_hours=pred['linear_N'],power_fit_hours=pred.get('two_point_power'))
            writer.writerow(row)
    counts=inventory['benchmark_totals'];g=groups['neural_gpu'];u=groups['umap_cpu']
    lines=[f'# Workload audit — {inventory["observed_utc"]}', '',
        f'{counts["fit_review_passed"]}/{counts["conditions"]} canonical fits reviewed; {counts["complete_public_score_panels"]}/{counts["expected_public_score_panels"]} public score panels complete. '
        f'{result["hours_to_deadline"]:.2f} hours remain to the deadline and {result["hours_to_fit_cutoff"]:.2f} to the fit cutoff.', '',
        f'The GPU budget has {gpu_left:.2f} stage-hours left. {g["unstarted_conditions"]} unstarted neural fits have frozen linear/power forecasts of '
        f'{g["unstarted_full_fit_forecast_hours"]["linear_N"]:.2f}/{g["unstarted_full_fit_forecast_hours"]["two_point_power"]:.2f} fit-hours. '
        f'The active fit has at most {g["active_remaining_declared_hard_hours"]:.2f} hours left under its existing scheduler bound. '
        f'Combining those quantities leaves {result["gpu_hours_after_canonical_fit_scenarios"]["linear_N"]:.2f}/{result["gpu_hours_after_canonical_fit_scenarios"]["two_point_power"]:.2f} GPU-hours for other work in these scenarios.', '',
        f'All unfinished neural fits consuming their full remaining declared bounds would require {g["all_unfinished_remaining_declared_hard_hours"]:.2f} GPU-hours. '
        'The current budget therefore does not guarantee every worst-case runtime. Measured scoring and transfer consumption must remain visible.', '',
        f'{u["active_conditions"]} CPU UMAP fits are active and {u["unstarted_conditions"]} have not started. '
        f'The latter have {u["unstarted_full_fit_forecast_hours"]["linear_N"]:.2f}/{u["unstarted_full_fit_forecast_hours"]["two_point_power"]:.2f} summed fit-hours in the two frozen scenarios. '
        'These are work sums, not elapsed completion estimates.', '',
        f'{g["completed_fits_waiting_review"]+u["completed_fits_waiting_review"]} completed fits await separate review. Their successful scheduler receipts are bound in the condition ledger; they contribute no remaining fit work and are not counted as unstarted.', '',
        f'{projection["unfinished_conditions"]} insertion pipelines remain incomplete. Their original full-work forecasts total '
        f'{projection["original_full_work_forecast_hours"]["constant_per_row_seconds"]:.2f}/{projection["original_full_work_forecast_hours"]["two_support_power_seconds"]:.2f} hours. '
        'Already completed pieces are included in those original totals; the separate projection ledger records actual work and pipeline span.', '',
        'Conditions with only one historical scale use their registered linear or constant-per-row forecast in both aggregate columns; no power exponent is inferred for them.', '',
        f'Physical campaign storage has {result["physical_campaign_gib_remaining"]:.2f} GiB to its cap; the filesystem has '
        f'{result["filesystem_gib_above_floor"]:.2f} GiB above its independent free-space floor. '
        f'{result["cpu_core_hours_remaining"]:.2f} charged CPU core-hours remain.', '',
        'Forecast scenarios exclude remaining noncanonical GPU work and do not account for resource contention. '
        'The report changes no scheduling or numerical policy.', '',
        '[Condition-level CSV](campaign-workload.csv) · [Projection accounting](benchmark-projection-costs-v3.md)', '',
        f'Evidence: `{out}`; original frozen fit and projection registrations are bound in that snapshot.', '']
    doc.write_text('\n'.join(lines))
    write(ROOT/'reports/campaign-workload-latest.json',dict(report=bind(out),document=bind(doc),csv=bind(table)))
    print(json.dumps(dict(path=str(out),groups=groups,gpu_stage_hours_remaining=gpu_left,
        gpu_hours_after_canonical_fit_scenarios=result['gpu_hours_after_canonical_fit_scenarios'])))


if __name__ == '__main__': run()
