"""Close the bounded research campaign after all durable jobs have exited.

This is a semantic and operational review, not another numerical experiment.
It uses the independent study audits, then checks their current artifact audit,
failure dispositions, retained inputs, original deadlines and final documents.
Run in the foreground after runtime-attempt-accounting-v9 has terminated.
"""
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import time

from hierarchy_common import H, C, read, write, sha, guard, process_identity, now

OUT = H / 'campaign-completion-review-v2'
BINDINGS = {}
CHECKS = {}


def bind(path):
    path = Path(path)
    digest = sha(path)
    if str(path) in BINDINGS:
        assert BINDINGS[str(path)] == digest, str(path)
    BINDINGS[str(path)] = digest
    return path


def get(path):
    return read(bind(path))


def check(name, value):
    assert name not in CHECKS
    CHECKS[name] = bool(value)
    assert value, name


def receipt(name):
    folder = H / name
    terminal = get(folder / 'terminal.json')
    summary = get(folder / 'summary.json')
    assert terminal['status'] == summary['status'] == 'complete'
    assert terminal['worker_exited'] and terminal['returncode'] == 0
    assert terminal['summary_sha256'] == sha(folder / 'summary.json')
    return summary


def timestamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def live(identity):
    observed = process_identity(identity['pid'])
    return bool(observed and observed['start_ticks'] == identity['start_ticks'] and observed['state'] != 'Z')


def operations(contract):
    intervals = []
    terminals = {}
    owned_groups = set()
    minimum_available = 2**63
    minimum_free = {v: shutil.disk_usage(v).free for v in ['/data', '/data2']}
    for path in sorted(H.glob('*/launch.json')):
        launch = get(path)
        folder = path.parent
        terminal = get(folder / 'terminal.json')
        terminals[folder.name] = terminal
        assert launch['contract_sha256'] == sha(H / 'contract.json')
        assert launch['deadline_timestamp'] <= contract['fit_cutoff_timestamp']
        assert timestamp(terminal['utc']) <= contract['deadline_timestamp']
        assert not live(launch['controller']) and not live(launch['worker']), folder.name
        owned_groups.update([launch['controller']['process_group'], launch['worker']['process_group']])
        if terminal['status'] == 'complete':
            assert terminal['worker_exited'] and terminal['returncode'] == 0
            assert terminal['summary_sha256'] == sha(folder / 'summary.json')
        sample = read(folder / 'resource-progress.json') if (folder / 'resource-progress.json').exists() else {}
        available = terminal.get('minimum_available_host_bytes', sample.get('minimum_available_host_bytes'))
        free = terminal.get('minimum_free_bytes', sample.get('minimum_free_bytes', {}))
        if available is not None:
            minimum_available = min(minimum_available, available)
        for v, amount in free.items():
            minimum_free[v] = min(minimum_free[v], amount)
        intervals.append({'study': folder.name, 'start': timestamp(launch['utc']),
                          'end': timestamp(terminal['utc']),
                          'sampled_peak_group_RSS_bytes': terminal['peak_group_RSS_bytes']})
    remaining = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        identity = process_identity(int(proc.name))
        if identity and identity['state'] != 'Z' and identity['process_group'] in owned_groups:
            remaining.append(identity)
    check('all_owned_durable_jobs_terminal_and_identities_exited', bool(terminals) and not remaining)
    events = []
    for row in intervals:
        events.extend([(row['start'], 1, row), (row['end'], -1, row)])
    active = {}
    peak = {'summed_sampled_peaks': 0}
    for tick, sign, row in sorted(events, key=lambda x: (x[0], x[1])):
        if sign == 1:
            active[row['study']] = row['sampled_peak_group_RSS_bytes']
        else:
            active.pop(row['study'], None)
        total = sum(active.values())
        if total > peak['summed_sampled_peaks']:
            peak = {'summed_sampled_peaks': total,
                    'at_utc': datetime.fromtimestamp(tick, timezone.utc).isoformat(),
                    'study_peaks': dict(active)}
    watches = []
    resource_snapshots = []
    for path in sorted((H / 'resource-watches').glob('*.json')):
        value = get(path)
        if 'parent_pid' not in value:
            # Two explicitly named historical resource snapshots share this
            # directory with watcher receipts. Retain and check their actual
            # schema rather than interpreting them as watcher processes.
            identity_key = {'resources-062159Z.json': 'controller_start_tick_checks_passed',
                            'resources-064623Z.json': 'all_live_controller_worker_start_ticks_match'}[path.name]
            assert value[identity_key] is True
            assert value['aggregate_RSS_bytes'] <= 96 * 2**30
            minimum_available = min(minimum_available, value['host_available_bytes'])
            for volume, amount in value['free_bytes'].items():
                minimum_free[volume] = min(minimum_free[volume], amount)
            resource_snapshots.append({'path': str(path), 'sha256': sha(path),
                'aggregate_RSS_bytes': value['aggregate_RSS_bytes'],
                'host_available_bytes': value['host_available_bytes'], 'free_bytes': value['free_bytes']})
            continue
        assert not live({'pid': value['parent_pid'], 'start_ticks': value['parent_start_ticks']})
        watches.append({'path': str(path), 'sha256': sha(path), 'status': value['status'],
                        'peak_device_bytes': value['peak_device_bytes']})
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                  '--format=csv,noheader'], text=True).strip()
    check('GPU_compute_list_empty', not gpu)
    allocated = int(subprocess.check_output(['du', '-s', '--block-size=1', str(H)], text=True).split()[0])
    check('recorded_resource_envelope_within_limits',
          peak['summed_sampled_peaks'] <= 96 * 2**30 and minimum_available >= 16 * 2**30
          and min(minimum_free.values()) >= 150 * 2**30 and allocated <= 60 * 2**30
          and max(x['peak_device_bytes'] for x in watches) < 30_000_000_000)
    resource = {'status': 'recorded_resource_envelope_passed', 'utc': now(), 'attempts': len(terminals),
                'live_attempts_at_snapshot': [], 'maximum_overlap_sum_of_study_sampled_peak_RSS': peak,
                'minimum_recorded_available_host_bytes': minimum_available,
                'minimum_recorded_free_disk_bytes': minimum_free,
                'current_free_disk_bytes': {v: shutil.disk_usage(v).free for v in minimum_free},
                'campaign_allocated_bytes_upper_bound': allocated,
                'maximum_recorded_whole_device_bytes': max(x['peak_device_bytes'] for x in watches),
                'GPU_compute_observation': gpu, 'GPU_watches': watches,
                'separate_resource_snapshots': resource_snapshots, 'intervals': intervals,
                'CPU_scope': 'Configured 26-thread campaign ceiling reviewed through frozen scripts, intents and process-log scheduling. No continuous CPU trace inferred from wall time.',
                'limits_scope': 'Conservative sum of each study sampled peak across its entire launch-to-terminal interval, including waits. Controller overhead and between-sample spikes are not continuously measured. Recorded memory, disk and device bounds, not an assertion of continuous instrumentation.'}
    write(H / 'resource-envelope-review-v2.json', resource)
    bind(H / 'resource-envelope-review-v2.json')
    ledger = get(H / 'attempt-resolution-v1.json')
    failures = {name for name, value in terminals.items() if value['status'] != 'complete'}
    check('every_failed_attempt_has_recorded_resolution', failures == {x['attempt'] for x in ledger['entries']})
    for entry in ledger['entries']:
        folder, successor = H / entry['attempt'], H / entry['successor']
        assert sha(bind(folder / 'terminal.json')) == entry['failed_terminal_sha256']
        assert sha(bind(successor / 'terminal.json')) == entry['successor_terminal_sha256']
        assert sha(bind(successor / 'summary.json')) == entry['successor_summary_sha256']
        assert terminals[entry['successor']]['status'] == 'complete'
        for key, digest in entry.items():
            if key in ['worker.log_sha256', 'stop-reason.json_sha256']:
                assert sha(bind(folder / key.removesuffix('_sha256'))) == digest
    return resource, terminals


def run():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    contract = get(H / 'contract.json')
    guard(contract['deadline_timestamp'])
    check('original_contract_and_deadline_unchanged', sha(H / 'contract.json') ==
          '9e7f1bfdc7e25a9c51a1365c940c95cb0a83a2572a09af47deb1908ea2a9653b')
    check('initial_plan_preserved', sha(bind(H / 'initial-plan.md')) == contract['plan_sha256'])
    artifacts = receipt('campaign-artifact-integrity-v1')
    check('selected_artifacts_current_rehash_passed', artifacts['all_selected_bound_artifacts_current_and_exact']
          and artifacts['reviewed_figure_count'] == 27 and artifacts['completed_audit_roots'] == 23
          and artifacts['original_six_baseline_heads_rehashed'] and artifacts['selected1678input_inventory_rehashed'])
    prior_review_failure = get(H / 'campaign-completion-review-v1/failure.json')
    check('prior_foreground_review_failure_preserved',
          prior_review_failure['failure_type'] == 'resource_snapshot_schema' and
          prior_review_failure['scientific_results_changed'] is False)
    accounting = receipt('runtime-attempt-accounting-v9')
    check('runtime_retention_and_frozen_releases_audited', accounting['snapshot_audit_passed'] and
          not accounting['issues'] and accounting['prior_evidence_files_rehashed'] == 334)
    resource, terminals = operations(contract)
    reclaim = get(C / 'reclamation-20261018-v1/complete.json')
    reclaim_plan = get(C / 'reclamation-20261018-v1/plan.json')
    assert sha(C / 'reclamation-20261018-v1/plan.json') == reclaim['plan_sha256']
    journal_path = bind(C / 'reclamation-20261018-v1/deletion-journal.jsonl')
    import json
    journal = [json.loads(line) for line in journal_path.read_text().splitlines()]
    check('reclamation_tombstones_and_accounting', len(journal) == len(reclaim_plan['candidates']) == 13
          and {x['path'] for x in journal if x['removed']} == {x['path'] for x in reclaim_plan['candidates']}
          and reclaim['net_allocated_reclamation_bytes'] == 76967641575)
    for entry in reclaim_plan['candidates']:
        assert not Path(entry['path']).exists(), entry['path']
        replacement = entry['replacement']
        if replacement:
            assert sha(bind(replacement['path'])) == replacement['sha256']
    assert sha(bind(reclaim_plan['common_affinity_state'])) == reclaim_plan['common_affinity_state_sha256']
    closure = get(H / 'confirmation-selection-closure-v1.json')
    selection = get(closure['sole_existing_selection'])
    check('sole_fresh_selection_unchanged', sha(closure['sole_existing_selection']) == closure['sole_selection_sha256']
          and sorted(p.name for p in H.glob('*confirmation-selection-v*.json')) == ['openalex-confirmation-selection-v1.json'])
    for entry in closure['OpenAlex_3D_stages']:
        skipped = receipt(entry['stage'])
        assert sha(H / entry['stage'] / 'summary.json') == entry['summary_sha256']
        assert skipped['admitted'] is False
    check('fresh_3D_conditionally_skipped', len(closure['OpenAlex_3D_stages']) == 8)
    roles = receipt('monet-regional-roles-v1')
    check('MONET_native_family_and_reference_role_separation', len(roles['windows']) == 32
          and roles['new_development_rows'] == roles['new_confirmation_rows'] == 4096
          and roles['confirmation_quality_opened'] is False
          and all(x['family_disjoint_from_native_training'] and
                  x['query_identity_family_overlap_with_references'] ==
                  x['reserved_identity_family_overlap_with_references'] == 0 for x in roles['windows']))
    oa2 = receipt('openalex-confirmation-audit-v1')
    seed = receipt('openalex-secondary-seed-audit-v1')
    oa3 = receipt('openalex-3d-audit-v3')
    strength = receipt('openalex-3d-strength-audit-v1')
    check('OpenAlex_fresh2D_full_audit_pass', oa2['confirmation_screen_passed'] and
          oa2['all19_role_exclusions_rechecked'] and oa2['all_gates_reproduced'] and
          oa2['family_size'] == 27 and oa2['independent_bootstrap_draws'] == 100000 and
          oa2['all5000_routes_scalar_replayed'] and oa2['five_complete_maps_and_metadata_reconstructed'])
    check('OpenAlex_second_seed_old_development_pass', seed['development_screen_passed'] and
          seed['point_estimate_stability_passed'] and seed['all_gates_reproduced'] and
          seed['family_size'] == 18 and seed['independent_bootstrap_draws'] == 100000 and
          seed['confirmation_quality_opened'] is False)
    check('OpenAlex_3D_failure_preserved', oa3['all_gates_reproduced'] and
          oa3['full3D_development_screen_passed'] is False and oa3['new_confirmation_used'] is False and
          oa3['final_test_queries_used'] is False and strength['selected_candidate'] is None and
          strength['all45metrics_and100000paired_draws_reproduced'] and not strength['confirmation_admission'])
    graph = receipt('monet-clip4m-graph-audit-v1')
    check('MONET_existing4M_graph_gate_failure_preserved', graph['reference_rows'] == 4000000 and
          graph['graph_accuracy_gate_passed'] is False and graph['mean_tie_aware_recall'] < .995)
    coverage = receipt('monet-global-coverage-v1')
    expanded = receipt('monet-expanded-global-truth-v1')
    check('MONET_exact_global_source_coverage_qualified', coverage['reference_rows'] == expanded['reference_rows'] == 101076700
          and coverage['queries'] == 512 and expanded['queries'] == 1024 and
          expanded['old_global_queries_replayed_exactly'] == 128 and expanded['both_source_hash_passes_match_prior_full_scan']
          and expanded['CPU_witness_complete_truth_IDs_agree'] and expanded['exact_normalized_query_vectors_excluded_per_query'])
    mono = receipt('monet-scale-score1m-audit-v1')
    check('MONET1M_optimizer_and_budget_controls_audited', mono['family_size'] == 396 and
          mono['comparisons'] == 132 and mono['exact_regional_bootstrap_draws'] == 256 and
          mono['optimizer_range_strength_and_equal_update_controls_checked'] and mono['all_gates_reproduced'])
    followups = {}
    audit_roots = get(H / 'campaign-artifact-integrity-plan-v1.json')['independent_audit_roots']
    for name in audit_roots:
        followups[name] = receipt(name)
    check('MONET_small_matched_controls_complete',
          followups['pinned-comparison-audit-v1']['all_gates_reproduced'] and
          followups['context-comparison-audit-v1']['all_gates_reproduced'] and
          followups['monet-free-zoom-audit-v1']['all_gates_reproduced'] and
          followups['monet-halo-score-audit-v2']['all_six_map_assemblies_and96_core_budgets_checked'] and
          followups['monet-halo-score-audit-v2']['all_descriptive_gates_reproduced'])
    check('MONET_followup_numerical_decisions_audited',
          followups['monet-fit-insertion-audit-v1']['all108metrics_and256regional_draws_reproduced'] and
          followups['monet-graph-partition-audit-v2']['all_training_admission_gates_reproduced'] and
          followups['monet-graph-core-map-audit-v1']['all72metrics_and256regional_draws_reproduced'] and
          followups['monet-graph-core-map-audit-v1']['all_gates_reproduced'] and
          followups['monet-feedback-sweeps-audit-v1']['all120metrics_and256regional_draws_reproduced'] and
          followups['monet-feedback-sweeps-audit-v1']['all_gates_reproduced'] and
          followups['monet-expanded-global-audit-v1']['all72metrics_and256regional_resamples_reproduced'] and
          followups['monet-expanded-global-audit-v1']['all_gates_reproduced'])
    dose = followups['monet-insertion-dose-audit-v1']
    check('longer_insertion_audited_skip_not_failure', dose['experiment_executed'] is False and dose['conditional_skip_reproduced'])
    small = followups['monet-level-policy-audit-v1']
    scale = followups['monet-scale-levels-audit-v1']
    check('both_fixed_zoom_families_complete_and_audited', small['family_metrics'] == 72 and
          small['all100000_explicit_draws_reproduced'] and small['all_gates_reproduced'] and
          scale['all72metrics_and256draws_reproduced'] and scale['all_gates_reproduced'] and
          scale['public_placement_witnesses'] == 48 and scale['new_full_distance_witnesses'] == 384 and
          scale['training_transitions'] == 16 and scale['confirmation_opened'] is False)
    title = receipt('openalex-title-pack-browser-audit-v1')
    parallel = receipt('openalex-parallel-insert-canary-v3')
    inputs = receipt('openalex-reproducibility-inputs-v1')
    check('build_input_and_cost_qualifications_complete', title['actual_browser_decoder_and_mapper_passed_all_262144_records']
          and title['production_package_created'] is False and parallel['qualification_passed'] and
          parallel['primary_candidate_changed'] is False and inputs['verified_files'] == 1678 and
          inputs['all_saved_similarities_replay_exactly'] and inputs['original_final_test_used'] is False and
          inputs['full125M_coordinates_created'] is False)
    search = get(H / 'external-search-recheck-v1/summary.json')
    check('dated_external_search_probe_complete', search['existing_TypeScript_parser_passed'] and
          search['all_identities_resolved_in_pinned_cohort'] and search['returned_papers'] == 6 and
          search['abstracts'] is False and search['offline_projection_source_NN_still_required'])
    client = Path('/home/enjalot/code/latent-craft/frontend/src/text/ScienceMadeReadable.ts')
    check('search_client_unchanged_since_functional_probe', sha(bind(client)) ==
          '9349ca130988f4db25a8a42fe0f05fd70f32a813028e85418e0a33304711c9a4')
    base = Path('/home/enjalot/code/latent-labs')
    docs = [Path('/home/enjalot/code/latent-basemap/experiments/hierarchy/README.md'),
            base / 'guides/plan-hierarchical-relayout.md', base / 'logs/process/2026-10-18_hierarchy-campaign.md',
            base / 'logs/topics/basemap.md']
    # Final prose must be written before this review. Its bytes are bound here.
    for path in docs:
        bind(path)
    check('final_report_no_pending_scale_or_closeout', 'Final campaign report' in docs[0].read_text()
          and 'Final recommendations await' not in docs[0].read_text())
    index = bind(base / 'research/README.md').read_text()
    for filename in ['0237-umato.md', '0278-hierarchical-sne.md', '0279-humap.md', '0283-metis-multilevel-graph-partition.md']:
        bind(base / 'research/markdowns' / filename)
        assert filename in index
    check('relevant_literature_indexed', True)
    requirements = get(H / 'campaign-requirements-v7.json')
    conclusions = get(H / 'campaign-completion-conclusions-v2.json')
    ids = [x['id'] for x in requirements['requirements'] + requirements['additional_registered_followups']]
    check('all_original_and_registered_followup_requirements_reviewed', len(ids) == 29 and set(ids) == set(conclusions['requirements']))
    records = []
    for item in requirements['requirements'] + requirements['additional_registered_followups']:
        conclusion = conclusions['requirements'][item['id']]
        assert conclusion['finding'] and conclusion['limitations'] and conclusion['checks']
        assert all(CHECKS[name] for name in conclusion['checks'])
        evidence = []
        for path in conclusion['evidence']:
            bind(path)
            evidence.append({'path': path, 'sha256': BINDINGS[path]})
        assert evidence
        records.append({'id': item['id'], 'requirement': item.get('requirement', item['required_at_closeout']),
                        'disposition': conclusion['disposition'], 'finding': conclusion['finding'],
                        'limitations': conclusion['limitations'], 'checked_conditions': conclusion['checks'], 'evidence': evidence})
    check('original_ladder_disposition_complete', set(conclusions['original_ladder']) == {str(i) for i in range(1, 8)})
    guard(contract['deadline_timestamp'])
    bind(Path(__file__))
    bind(Path(__file__).parent / 'manifest.json')
    write(OUT / 'requirements.json', records)
    write(OUT / 'checks.json', CHECKS)
    write(OUT / 'input-bindings.json', BINDINGS)
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - started,
          'research_objective_completed': True, 'requirements_reviewed': len(records),
          'original_requirements': 20, 'additional_registered_followups': 9,
          'all_recorded_conditions_passed': all(CHECKS.values()), 'all_owned_durable_jobs_terminal': True,
          'attempts': len(terminals), 'attempt_status_counts': dict(Counter(t['status'] for t in terminals.values())),
          'separate_preserved_foreground_closeout_failures': 1,
          'original_deadline_unchanged': True, 'deadline_utc': contract['deadline_utc'],
          'artifact_rehash_files': artifacts['verified_files'], 'reviewed_figures': artifacts['reviewed_figure_count'],
          'recommendations': conclusions['recommendations'], 'original_ladder': conclusions['original_ladder'],
          'full_corpus_exports_created': False, 'production_promotion': False,
          'files': {p.name: sha(p) for p in OUT.glob('*.json') if p.name != 'summary.json'},
          'scope': 'Requirement-by-requirement semantic and operational closeout of the bounded research campaign. Study audits supply numerical evidence; this review does not recompute every score, establish corpus-wide validity, implement every optional research idea or qualify a production browser package.'})


if __name__ == '__main__':
    run()
