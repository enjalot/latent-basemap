"""Close the registered three-condition flat study from reviewed evidence."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from .bootstrap import ROOT, REPO, sha, write


def bound(path, status=None):
    path = Path(path)
    data = json.loads(path.read_text())
    if status is not None:
        assert data['status'] == status, path
    return data, dict(path=str(path), sha256=sha(path))


def run():
    registration, registration_ref = bound(ROOT/'reports/flat-ranking-registration-v1.json')
    retention, retention_ref = bound(ROOT/'reports/retention-interpretation-registration-v1.json')
    baseline, baseline_ref = bound(ROOT/'reports/common-2m-development-baseline-v1.json', 'passed')
    assert (baseline['conditions'], baseline['cells'], baseline['public_panels']) == (8, 24, 144)
    structural, structural_ref = bound(ROOT/'reports/two-level-structural-qualification-v1.json', 'passed')
    assert structural['exact_overview_after_training'] and structural['frozen_parameters_and_running_buffers']
    assert structural['static_residual_equivalence']['outputs_bitwise_equal']
    conditions = [c['dataset'] for c in registration['conditions']]
    assert set(conditions) == {'openalex-denseon', 'jina-fineweb-en', 'monet-dino-pca768'}
    primary_key = ('dev_queries', 'ref_heldout_1000000')
    summaries, costs, transfers, pools = [], [], [], []
    for dataset in conditions:
        for n in (524288, 2000000):
            key = f'{dataset}-{n}'
            comparison, comparison_ref = bound(ROOT/'reports'/f'{key}-ranking-comparison-v1.json', 'complete')
            decision, decision_ref = bound(ROOT/'reports'/f'{key}-decision-review-v1.json', 'passed')
            assert comparison['dataset'] == dataset and comparison['training_rows'] == n
            assert comparison['registration_sha256'] == registration_ref['sha256']
            assert decision['comparison'] == comparison_ref
            assert decision['interpretation_registration'] == retention_ref
            assert comparison['sealed_test_opened'] is False and decision['sealed_test_opened'] is False
            assert len(comparison['panels']) == 6
            assert len({(p['query_role'], p['reference_panel']) for p in comparison['panels']}) == 6
            for ref in comparison['score_reviews']:
                review, actual = bound(ref['path'], 'passed')
                assert ref == actual
            costs.append(dict(dataset=dataset, training_rows=n,
                              claim_scope='numerical qualification only' if n == 524288 else 'registered development comparison',
                              comparison=comparison_ref, **comparison['measured_costs']))
            if n == 524288:
                continue
            pool, pool_ref = bound(ROOT/'triplets'/key/'receipt.json', 'complete')
            assert pool['roles_opened'] == ['train'] and pool['development_opened'] is False
            assert pool['sealed_test_opened'] is False
            pools.append(dict(dataset=dataset, receipt=pool_ref, triplets=pool['triplets'],
                              candidate_anchors=pool['candidate_anchors'],
                              qualified_anchor_fraction_of_training=pool['triplets']/n,
                              refresh_policy=pool['refresh_policy']))
            assert decision['primary_all_six_budget_effects_and_intervals_independently_reproduced']
            assert decision['candidate_vs_frozen_parent_primary_effects_independently_reproduced']
            p = next(p for p in comparison['panels'] if (p['query_role'], p['reference_panel']) == primary_key)
            checks = comparison['primary_panel_checks']
            assert checks == decision['original_point_estimate_checks']
            tight_benefit = all(checks[k] for k in ('B15_gain', 'B250_gain', 'B250_positive_interval'))
            summaries.append(dict(dataset=dataset, comparison=comparison_ref, decision_review=decision_ref,
                primary_budgets=p['budgets'], candidate_vs_frozen_parent=p['candidate_vs_frozen_parent'],
                control_vs_frozen_parent=p['control_vs_frozen_parent'], original_checks=checks,
                uncertainty_retention_checks=decision['uncertainty_retention_checks'],
                advancement_eligible=decision['advancement_eligible'], registered_tight_benefit=tight_benefit,
                zero_B250_tail_difference=decision['zero_B250_tail_difference'],
                supported_cohorts=len(decision['supported_cohorts']),
                supported_cohorts_meeting_uncertainty_retention=sum(c['passes'] for c in decision['supported_cohorts']),
                all_panels=[dict(query_role=p['query_role'], reference_panel=p['reference_panel'],
                                 effects={b: p['budgets'][b] for b in ('B15', 'B250', 'B2000')})
                            for p in comparison['panels']],
                inference_latency_ratio=comparison['inference_latency_ratio']))
            transfer, transfer_ref = bound(ROOT/'reports'/f'{key}-dev-triplet-transfer-v1.json', 'complete')
            assert transfer['training_rows'] == 2000000 and transfer['dataset'] == dataset
            assert transfer['sealed_test_opened'] is False
            transfers.append(dict(dataset=dataset, report=transfer_ref, selected_queries=transfer['selected_queries'],
                                  results=transfer['results'], interpretation=transfer['interpretation']))
    assert len(summaries) == 3 and len(costs) == 6 and len(transfers) == 3
    benefit_conditions = [c['dataset'] for c in summaries if c['registered_tight_benefit']]
    retained_conditions = [c['dataset'] for c in summaries if c['advancement_eligible']]
    # This report does not automatically select a new architecture. If a useful
    # tight-budget gain exists, its retention tradeoff requires explicit analysis.
    if benefit_conditions:
        zoom = dict(status='requires_tradeoff_review', useful_detail_conditions=benefit_conditions,
                    quality_training_completed=False,
                    reason='Registered tight-budget benefit exists; inspect broader/cohort retention before a new two-level registration.')
    else:
        zoom = dict(status='not_triggered', useful_detail_conditions=[], quality_training_completed=False,
                    reason='No tested condition meets the registered tight-budget benefit criteria on unseen development queries/references. This intervention supplies no demonstrated useful detail endpoint to reconcile with the overview.',
                    limitation='This decision concerns the frozen intervention and three conditions; it does not rule out zoom models with a different useful objective.')
    aggregate_costs = {}
    for n in (524288, 2000000):
        selected = [c for c in costs if c['training_rows'] == n]
        start = min(datetime.fromisoformat(c['pair_started_utc']) for c in selected)
        end = max(datetime.fromisoformat(c['pair_reviewed_utc']) for c in selected)
        aggregate_costs[str(n)] = dict(
            incremental_gpu_job_seconds=sum(c['incremental_gpu_job_seconds'] for c in selected),
            cpu_evaluation_worker_seconds=sum(c['cpu_evaluation_worker_seconds'] for c in selected),
            training_only_mining_seconds=sum(c['training_only_mining_seconds'] for c in selected),
            phase_elapsed_seconds=(end-start).total_seconds(), first_fit_started_utc=start.isoformat(),
            last_score_reviewed_utc=end.isoformat(),
            scope='Six matched fits across three conditions through final score reviews; includes queueing/overlap, excludes earlier implementation/qualification, pool preparation and sunk parent/graph/truth work. Failed campaign jobs and diagnosis are reported separately in the campaign ledger.')
    output = ROOT/'reports/flat-ranking-research-decision-v1.json'
    assert not output.exists()
    write(output, dict(schema='flat-ranking-three-condition-research-decision-v1', status='complete',
        completed_utc=datetime.now(timezone.utc).isoformat(), registration=registration_ref,
        retention_interpretation_registration=retention_ref, common_baseline=baseline_ref,
        decision_scope='Three registered conditions at 2M; 512K supplies numerical qualification and timing only. No all-eight-condition generalization, seed replication or new sealed confirmation.',
        conditions=summaries, retained_conditions=retained_conditions,
        registered_training=registration['training'], registered_mining=registration['mining'],
        training_pools=pools,
        intervention_scope='The auxiliary task uses one frozen source-neighbor/competitor pair per selected anchor, in addition to the unchanged base objective. It does not test multiple refreshed positives or negatives per anchor.',
        flat_candidate_decision='reject_on_all_tested_conditions' if not retained_conditions else 'inspect_condition_specific_evidence',
        two_level_decision=zoom, two_level_structural_qualification=structural_ref,
        structural_qualification_limit=structural['consequence'],
        costs=costs, aggregate_costs=aggregate_costs, posthoc_transfer_diagnostics=transfers,
        mechanism_limit='Improvement of selected pairwise ordering on unseen roles does not establish improved full-neighborhood recovery. Fixed-pool refresh, loss reweighting and precision changes are untested repairs.',
        open_campaign_work='Corrected OpenAlex 3D and 4M baselines, their comparisons and the final campaign cost/requirement audit are separate outstanding work until verified.',
        sealed_test_opened=False))
    print(json.dumps(dict(status='complete', retained=retained_conditions, zoom=zoom['status'], output=str(output))))


def await_and_finalize():
    from .correction_scores import run_job
    contract = json.loads((ROOT/'campaign.json').read_text())
    deadline = datetime.fromisoformat(contract['deadline_utc'])
    registration = json.loads((ROOT/'reports/flat-ranking-registration-v1.json').read_text())
    keys = [f"{c['dataset']}-2000000" for c in registration['conditions']]
    remaining = set(keys)
    while remaining:
        assert datetime.now(timezone.utc) < deadline, 'finalization exceeded campaign deadline'
        for key in list(remaining):
            decision = ROOT/'reports'/f'{key}-decision-review-v1.json'
            if not decision.exists():
                continue
            bound(decision, 'passed')
            output = ROOT/'reports'/f'{key}-dev-triplet-transfer-v1.json'
            if not output.exists():
                job = dict(id=f'{key}-dev-triplet-transfer-v1', threads=2, memory_gib=4,
                           seconds=300, gpu=False, disk_gib=.01,
                           argv=[str(REPO/'.venv/bin/python'), '-m',
                                 'experiments.ranking_zoom_20261021.diagnose_dev_triplets', key],
                           expected_outputs=[str(output)])
                path = ROOT/'specs'/f"{job['id']}.job.json"
                if path.exists():
                    assert json.loads(path.read_text()) == job
                else:
                    write(path, job)
                assert run_job(str(path))['returncode'] == 0
            bound(output, 'complete')
            remaining.remove(key)
        write(ROOT/'research-finalization-progress.json', dict(pending=sorted(remaining),
              status='waiting_for_reviewed_comparisons' if remaining else 'summarizing'))
        if remaining:
            time.sleep(20)
    output = ROOT/'reports/flat-ranking-research-decision-v1.json'
    if not output.exists():
        job = dict(id='flat-ranking-research-decision-v1', threads=2, memory_gib=2,
                   seconds=120, gpu=False, disk_gib=.02,
                   argv=[str(REPO/'.venv/bin/python'), '-m',
                         'experiments.ranking_zoom_20261021.research_decision'],
                   expected_outputs=[str(output)])
        path = ROOT/'specs'/f"{job['id']}.job.json"
        if path.exists():
            assert json.loads(path.read_text()) == job
        else:
            write(path, job)
        assert run_job(str(path))['returncode'] == 0
    bound(output, 'complete')
    write(ROOT/'research-finalization-progress.json', dict(pending=[], status='complete',
          decision=dict(path=str(output), sha256=sha(output))))


if __name__ == '__main__':
    try:
        if sys.argv[1:] == ['--wait']:
            await_and_finalize()
        else:
            assert not sys.argv[1:]
            run()
    except BaseException as exc:
        write(ROOT/'research-finalization-error.json', dict(error=repr(exc),
              utc=datetime.now(timezone.utc).isoformat()))
        raise
