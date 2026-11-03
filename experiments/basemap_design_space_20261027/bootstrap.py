"""Verify predecessor closure, then start the immutable seven-day clock."""
from datetime import timedelta
import shutil
from .common import *


def same_live_process(record):
    try:
        raw = Path(f'/proc/{record["pid"]}/stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        return fields[0] != 'Z' and int(fields[19]) == record['start_ticks']
    except (OSError, KeyError, ValueError):
        return False


def main():
    if (ROOT / 'campaign.json').exists():
        print('Already registered; start time and spending unchanged.')
        return
    closepath = PRIOR / 'reports/scale-explained-closeout-v1.json'
    close = read(closepath)
    assert close['status'] == 'complete' and close['no_registered_work_remaining']
    assert not close['controller_verified_live']
    assert close['reserve_unopened'] and not close['reserve_numerical_access_authorized']
    for key in ['campaign', 'completion_audit', 'controller_closeout', 'final_report',
                'artifact_review', 'final_evidence_bundle']:
        checked(close[key])
    assert read(checked(close['completion_audit']))['status'] == 'passed'
    controller = read(checked(close['controller_closeout']))
    assert controller['status'] == 'passed' and not controller['controller_alive_after']
    assert not same_live_process(controller['identity_before_signal'])
    assert all(not same_live_process(p) for p in controller['checked_job_processes'])
    for b in close['required_reports']:
        checked(b)
    coord = read(LABS / 'coordination/gpu-scale-explained.json')
    assert not coord['current'] and not coord['pending']
    free = {p: shutil.disk_usage(p).free for p in ['/data', '/data2', '/']}
    assert free['/data'] >= 60 * GIB and free['/data2'] >= 62 * GIB
    assert free['/'] >= 20 * GIB
    for folder in ['registrations', 'reports', 'specs', 'queue', 'queue-cancelled',
                   'jobs', 'data', 'fits', 'scores', 'figures', 'code/objects',
                   'audits', 'accounting', 'state']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc)
    inputs = [LABS / p for p in [
        'AGENTS.md', 'guides/plan-basemap-cross-domain-exploration-20261026.md',
        'guides/basemap-exploration-evaluation.md',
        'research/reviews/2026-10-26-basemap-exploration-review.md',
        'research/README.md', 'coordination/README.md', 'coordination/basemap-overseer.md']]
    parent_spec = RANK / 'specs/oa-2000000-N2-common-v3.json'
    parent_fit = Path(read(parent_spec)['output_dir']) / 'fit_receipt.json'
    fit = read(parent_fit)
    assert fit['status'] == 'complete'
    assert sha(fit['model_path']) == fit['model_sha256']
    closure = dict(status='passed', checked_utc=start.isoformat(),
        predecessor=bind(closepath), final_report=close['final_report'],
        completed_reports=close['required_reports'],
        predecessor_spending=close['resource_snapshot'],
        predecessor_status=bind(PRIOR / 'status.json'),
        controller_closeout=close['controller_closeout'],
        rechecked_process_count=len(controller['checked_job_processes']),
        live_predecessor_processes=0, free_bytes=free,
        reserve_unopened=True, reserve_numerical_access_authorized=False,
        inherited_science=close['conclusions'], limitations=close['limitations'],
        source_documents=[bind(p) for p in inputs],
        primary_neural_baseline=dict(spec=bind(parent_spec), fit=bind(parent_fit),
                                    model=dict(path=fit['model_path'], sha256=fit['model_sha256'])),
        baseline_rationale='Corrected 2M common-recipe head and exact graph identities are the controlled neural parent. Completed support/work/window controls do not establish a universal 4M replacement. The actual4M/direct512 atlas is a separate pipeline comparator; do not add coarse-neural and atlas effects.',
        fresh_outcome_policy='Predecessor confirmation is historical evidence only, never a tuning panel. Its sealed reserve remains unopened. No new confirmation is admitted until separate identities, exclusions, candidate roster and multiplicity procedure are frozen.')
    immutable(ROOT / 'audits/predecessor-closure-v1.json', closure)
    contract = dict(schema='basemap-design-space-campaign-v1', name='Basemap Design Space',
        authorization='Owner request in thread 01a17cf8-08ea-7d80-bb64-bd436496d3a3',
        start_utc=start.isoformat(), created_utc=start.isoformat(),
        deadline_utc=(start+timedelta(days=7)).isoformat(),
        new_fit_cutoff_utc=(start+timedelta(hours=156)).isoformat(),
        new_work_cutoff_utc=(start+timedelta(hours=164)).isoformat(),
        resources=dict(cpu_threads_total_cap=24, host_memory_job_aggregate_gib=96,
            host_available_floor_gib=20, vram_cap_gib=30, cpu_core_hours_cap=1200,
            gpu_stage_hours_cap=60, new_disk_bytes_cap=35*GIB,
            initial_working_disk_bytes_cap=19*GIB, data_free_floor_gib=60,
            root_free_floor_gib=20, paid_cloud_budget_usd=0),
        screening=dict(gpu_stage_hours_cap=14, cpu_core_hours_cap=84,
            initial_gpu_stage_hours_cap=11.9, initial_cpu_core_hours_cap=71.4,
            diagnostic_gpu_stage_hours_cap=2.1, diagnostic_cpu_core_hours_cap=12.6,
            per_card_gpu_stage_hours_cap=2, per_card_cpu_core_hours_cap=12,
            shared_dependencies_charged_once=True),
        closeout_reserve=dict(cpu_core_hours=12, gpu_stage_hours=0, disk_gib=1),
        resource_policy='All numerical construction, qualification, failed attempts, projection and evaluation enter job receipts. Auxiliary accounting includes preparation and recurring controller work. Inherited construction is separate, never silently free. Reserve worst-case concurrent work before launch. Floors on /data and /data2; new numerical artifacts only on /data2. No paid cloud.',
        no_subagent_delegation=True,
        exclusions=['GraphMAE/new relationships', 'new datasets/embeddings/annotations',
                    'predecessor fresh outcomes as tuning data', 'predecessor sealed reserve'],
        sequence=['P1 useful detail; P2A teacher quality; P2B context disagreement; P3 propagation diagnostics',
                  'P1 sharing across TWO learned scales when distinct targets are valid',
                  'P4 charts, P5 progressive codes, P6 growth independently',
                  'Forecast and register high-information followups only after all seven initial dispositions'],
        immutable_gates=True, confirmation_status='not_admitted',
        evaluation_framework=bind(LABS/'guides/basemap-exploration-evaluation.md'),
        predecessor_closure=bind(ROOT/'audits/predecessor-closure-v1.json'),
        stop_policy='No new fits after hour156 or new experiments after hour164. Preserve at least four hours for completion/checkpoint/report and 12 CPU-core hours for closure. Every job must fit its own worst-case bound plus30seconds before cutoff. Deadline and aggregate budgets override scientific continuation. No extension without owner authorization.',
        scientific_stop_policy='Identity, exclusion, numerical or serving invalidity stops interpretation. One bounded diagnostic per failed/ambiguous initial recipe, with a new ID and hypothesis; no unchanged sweeps. Inconclusive/resource-limited remains unresolved. All seven cards receive informative initial investigation or an evidence-based inability record before larger allocation.',
        entry_page=str(DOCS/'README.md'), source=bind(__file__))
    immutable(ROOT/'campaign.json',contract)
    # Conservative CPU allowance for initial audit/registration shell work.
    immutable(ROOT/'accounting/preparation-v1.json',dict(id='preparation-v1',
        category='screen_initial',card='shared',cpu_seconds=900,gpu_stage_seconds=0,
        basis='Conservative15CPU-minute allowance for initial document/receipt reads, hashing and registration; numerical experiments always scheduled separately.',created_utc=now()))
    write(ROOT/'status.json',dict(status='active',phase='registration',updated_utc=now(),
                                campaign=bind(ROOT/'campaign.json')))
    write(ROOT/'working-state.json',dict(name=contract['name'],phase='registration',
        updated_utc=now(),next_required=['Freeze follow-up register and data-role protocol',
            'Qualify resource controller', 'Register and run identity/context pilot'],
        protected_roles='No predecessor fresh arrays or sealed reserve access',
        entry_page=contract['entry_page']))
    print(json.dumps(dict(status='registered',start_utc=contract['start_utc'],
                         deadline_utc=contract['deadline_utc'],root=str(ROOT))))


if __name__ == '__main__':
    main()
