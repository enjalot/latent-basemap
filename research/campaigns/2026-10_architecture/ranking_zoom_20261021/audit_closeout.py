"""Reconcile completed campaign receipts and public-role evidence; no numeric data reads."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import xml.etree.ElementTree as ET

from .bootstrap import REPO, ROOT, sha, write
from .scheduler import alive, disk_used, GIB


CORRECTIONS = ['oa-524288-N2-common-v3', 'oa-2000000-N2-common-v3',
               'oa-2000000-N3-common-v3', 'oa-4000000-N2-common-v3']
CONDITIONS = ['jina-fineweb-en', 'monet-dino-pca768', 'openalex-denseon']
EXPECTED_FAILURES = {'oa-524288-N2-common-v2', 'jina-fineweb-en-524288-mine-v1',
                     'monet-dino-pca768-524288-mine-v1', 'saved-public-diagnosis-v1',
                     'common-density-qualification-v1', 'benchmark-expansion-planning-v1',
                     'benchmark-expansion-planning-v2'}


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def read(path):
    return json.loads(Path(path).read_text())


def accepted(path, status='passed'):
    value = read(path)
    assert value['status'] == status, (path, value['status'])
    return value


def check_bound(value):
    assert sha(value['path']) == value['sha256'], value
    return Path(value['path'])


def resources(contract):
    receipts, events, failed, active, orphans, memory_events = [], [], [], [], [], []
    sampled = dict(count=0, host_available_min_bytes=None, data2_free_min_bytes=None,
                   vram_max_bytes=0)
    for folder in sorted((ROOT/'jobs').iterdir()):
        if not folder.is_dir():
            continue
        state = read(folder/'state.json')
        if state['status'] == 'running':
            target = active if alive(state['controller']) or alive(state.get('child', {})) else orphans
            target.append(state['id'])
        path = folder/'receipt.json'
        if not path.exists():
            assert state['status'] == 'deferred', (folder, state['status'])
            continue
        job, spec = read(path), read(folder/'spec.json')
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        assert digest == job['spec_sha256'] and job['id'] == folder.name
        assert job['status'] in ('complete', 'failed')
        if job['status'] == 'complete':
            assert job['returncode'] == 0
            assert all(Path(p).exists() for p in job['expected_outputs'])
        else:
            failed.append(job['id'])
        for key in ('source_snapshot_before', 'source_snapshot_after'):
            snapshot = read(job[key]['path'])
            assert snapshot['identity_sha256'] == job[key]['identity_sha256']
            actual = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
            assert actual == snapshot['identity_sha256']
        assert job['gpu_stage_seconds'] == (job['wall_seconds'] if spec['gpu'] else 0)
        receipts.append(dict(**bind(path), **{k:job[k] for k in
            ('id', 'status', 'reason', 'started_utc', 'ended_utc', 'wall_seconds',
             'gpu_stage_seconds', 'cpu_seconds')}))
        for timestamp, sign in [(job['started_utc'], 1), (job['ended_utc'], -1)]:
            events.append((timestamp, sign, spec['threads'], spec['memory_gib'], int(spec['gpu'])))
        assert datetime.fromisoformat(job['ended_utc']) <= datetime.fromisoformat(contract['deadline_utc'])
        if spec.get('is_fit'):
            assert datetime.fromisoformat(job['started_utc']) < datetime.fromisoformat(contract['new_fit_cutoff_utc'])
        with (folder/'resources.jsonl').open() as handle:
            for line in handle:
                sample = json.loads(line); sampled['count'] += 1
                for source, target in [('host_available_bytes', 'host_available_min_bytes'),
                                       ('data2_free_bytes', 'data2_free_min_bytes')]:
                    old = sampled[target]
                    sampled[target] = sample[source] if old is None else min(old, sample[source])
                sampled['vram_max_bytes'] = max(sampled['vram_max_bytes'], sample.get('gpu', {}).get('memory_bytes', 0))
                if sample['rss_bytes'] > spec['memory_gib']*GIB:
                    memory_events.append(dict(job=job['id'], utc=sample['utc'], rss_bytes=sample['rss_bytes'],
                                              limit_gib=spec['memory_gib'], terminal_status=job['status']))
    assert not active and not orphans, (active, orphans)
    assert set(failed) == EXPECTED_FAILURES, failed
    current = [0, 0, 0]; peak = [0, 0, 0]
    for _, sign, *values in sorted(events):
        for i, value in enumerate(values):
            current[i] += sign*value
            peak[i] = max(peak[i], current[i])
    assert current == [0, 0, 0]
    cap = contract['resources']
    assert peak[0] <= cap['cpu_threads_total_cap']
    assert peak[1] <= cap['host_memory_job_aggregate_gib']
    assert peak[2] <= cap['gpu_slots']
    assert sampled['host_available_min_bytes'] >= cap['host_available_floor_gib']*GIB
    assert sampled['data2_free_min_bytes'] >= cap['data2_free_floor_gib']*GIB
    assert sampled['vram_max_bytes'] <= cap['vram_cap_gib']*GIB
    assert all(e['job'] == 'oa-524288-N2-common-v2' and e['terminal_status'] == 'failed' for e in memory_events)
    gpu = sum(j['gpu_stage_seconds'] for j in receipts)
    assert gpu <= cap['gpu_stage_hours_cap']*3600
    allocated = disk_used(ROOT)
    assert allocated <= cap['new_disk_bytes_cap']
    assert shutil.disk_usage(ROOT).free >= cap['data2_free_floor_gib']*GIB
    assert shutil.disk_usage('/').free >= cap['root_free_floor_gib']*GIB
    return dict(receipts=receipts, terminal_jobs=len(receipts), failed_jobs=failed,
        terminal_gpu_job_seconds=gpu, terminal_cpu_seconds=sum(j['cpu_seconds'] for j in receipts),
        active_jobs=active, orphan_running_jobs=orphans, sampled_resources=sampled,
        reservation_peaks=dict(zip(('threads', 'memory_gib', 'gpu'), peak)),
        job_memory_watchdog_events=memory_events, allocated_output_bytes=allocated,
        data2_free_bytes=shutil.disk_usage(ROOT).free, root_free_bytes=shutil.disk_usage('/').free,
        scope='All terminal scheduler jobs, including failed attempts; interactive control, documentation, preview and this metadata-only audit are excluded. Resource extrema are sampled, not continuous measurements.')


def closed_fit(key, research):
    folder = ROOT/('research' if research else 'correction')/key
    path = folder/'fit_receipt.json'; fit = accepted(path, 'complete')
    review_path = ROOT/'reports'/f'{key}-review.json'; review = accepted(review_path)
    assert review['fit_receipt'] == bind(path)
    assert fit['realized_positive_lr_updates'] == fit['target_updates']
    assert set(fit['inference_roles']) == {'train', 'dev_queries', 'projection', 'ref_heldout'}
    spec_path = ROOT/'specs'/f'{key}.json'; spec = read(spec_path)
    if research:
        assert sha(spec['parent_spec']) == spec['parent_spec_sha256']
        spec = read(spec['parent_spec'])
    assert set(spec['roles']) == set(fit['inference_roles'])
    assert all('test' not in role['manifest_role'] for role in spec['roles'].values())
    score_path = ROOT/'reports/score-reviews'/key/'review.json'; score = accepted(score_path)
    assert not score['sealed_test_opened'] and len(score['panels']) == 6
    plan = accepted(ROOT/'reports'/f'{key}-score-execution.json', 'complete')
    assert not plan['sealed_test_opened']
    supplemental_evidence = []
    supplement = None
    if any('coordinate_identity' not in p for p in score['panels']):
        assert key == 'oa-524288-N2-common-v3' and not research
        supplement_path = ROOT/'reports'/f'{key}-coordinate-identity-supplement-v1.json'
        supplement = accepted(supplement_path)
        assert supplement['original_review'] == bind(score_path)
        assert not supplement['sealed_test_opened'] and not supplement['source_vectors_read']
        assert len(supplement['panels']) == 6
        supplemental_job = ROOT/'jobs/legacy-512k-coordinate-identity-v1/receipt.json'
        accepted(supplemental_job, 'complete')
        supplemental_evidence = [bind(supplement_path), bind(supplemental_job)]
    for panel in score['panels']:
        identity = panel.get('coordinate_identity')
        if identity is None:
            matches = [p for p in supplement['panels'] if p['summary'] == panel['summary']]
            assert len(matches) == 1 and matches[0]['job_receipt'] == panel['job_receipt']
            identity = matches[0]['coordinate_identity']
        assert identity['fit_receipt'] == bind(path)
        assert identity['status'] == 'passed'
        assert identity['all_coordinates_bitwise_equal_reviewed_fit']
        assert identity['exact_registered_query_and_reference_order']
        assert panel['map_witness']['status'] == 'passed'
        accepted(check_bound(panel['arithmetic_review']))
        accepted(check_bound(panel['job_receipt']), 'complete')
    evidence = [bind(path), bind(review_path), bind(score_path), bind(spec_path)] + supplemental_evidence
    if not research:
        closure_path = ROOT/'diagnostics'/key/'complete.json'; closure = accepted(closure_path, 'complete')
        assert not closure['sealed_test_opened']
        for field in ('coordinate_review', 'independent_review'):
            accepted(check_bound(closure[field]))
        evidence.append(bind(closure_path))
    return dict(key=key, status='passed', inference_roles=sorted(fit['inference_roles']),
                public_score_panels=6, evidence=evidence)


def main():
    output = ROOT/'reports/campaign-closeout-audit-v1.json'
    assert not output.exists(), 'closeout is write-once'
    contract = read(ROOT/'campaign.json')
    assert not contract['scientific_policy']['test_access']
    fits = [closed_fit(key, False) for key in CORRECTIONS]
    fits += [closed_fit(f'{d}-{n}-{arm}-v1', True) for d in CONDITIONS
             for n in (524288, 2000000) for arm in ('control', 'ranking')]
    decision_path = ROOT/'reports/flat-ranking-research-decision-v1.json'
    decision = accepted(decision_path, 'complete')
    assert decision['flat_candidate_decision'] == 'reject_on_all_tested_conditions'
    assert decision['two_level_decision']['status'] == 'not_triggered'
    assert not decision['sealed_test_opened']
    synthesis_path = ROOT/'reports/dimension-growth-synthesis-v1/data.json'
    synthesis = accepted(synthesis_path, 'complete')
    assert not synthesis['sealed_test_opened'] and not synthesis['new_training']
    for binding in synthesis['inputs'] + synthesis['figures']:
        check_bound(binding)
    growth_path = ROOT/'reports/common-growth-stability-complete-v1.json'
    growth = accepted(growth_path, 'complete')
    assert not growth['sealed_test_opened'] and growth['gpu_job_seconds'] == 0
    accepted(check_bound(growth['output']), 'complete')
    growth_review = accepted(check_bound(growth['review']))
    assert growth_review['output'] == growth['output'] and not growth_review['test_values_read']
    for binding in growth['jobs']:
        accepted(check_bound(binding), 'complete')
    checkpoint_path = ROOT/'reports/campaign-requirements-checkpoint-20261021T233006Z.json'
    checkpoint = read(checkpoint_path)
    for requirement in checkpoint['requirements']:
        for binding in requirement['evidence']:
            check_bound(binding)
    tests_path = ROOT/'reports/common-recipe-final-regression-v1.xml'
    suite = ET.parse(tests_path).getroot().find('testsuite')
    assert int(suite.attrib['tests']) == 42
    assert all(int(suite.attrib[k]) == 0 for k in ('errors', 'failures', 'skipped'))
    tests_job = accepted(ROOT/'jobs/common-recipe-final-regression-v1/receipt.json', 'complete')
    snapshot = read(tests_job['source_snapshot_before']['path'])
    paths = ['basemap/pumap/parametric_umap/core.py', 'experiments/benchmark_20261019/parametric_fit.py',
             'experiments/benchmark_20261019/neural.py', 'experiments/benchmark_20261019/stage_matrix_templates.py',
             'experiments/benchmark_20261019/bind_matrix_artifacts.py']
    assert all(sha(REPO/p) == snapshot['files'][p] for p in paths)
    ledger = resources(contract)
    write(output, dict(schema='campaign-closeout-audit-v1', status='passed',
        created_utc=datetime.now(timezone.utc).isoformat(), campaign=bind(ROOT/'campaign.json'),
        source_code=bind(Path(__file__)), fits=fits, resources=ledger,
        accepted_prior_evidence=bind(checkpoint_path), research_decision=bind(decision_path),
        dimension_growth_synthesis=bind(synthesis_path), regression_tests=bind(tests_path),
        corrected_growth_stability=bind(growth_path),
        prior_control_audit_failure=bind(ROOT/'reports/closeout-audit-attempt-v2-error.json'),
        prior_control_audit_source=bind(ROOT/'reports/audit-closeout-initial-v2-source.py'),
        current_regression_source_matches=paths,
        role_scope='All 16 completed models expose only registered public inference roles; all 96 standard public panels and four corrected-model geometry closures are reviewed. Metadata-only check of retained execution and review evidence, not an operating-system file-access trace.',
        sealed_test_numeric_data_read_by_this_audit=False, goal_completion_requires_final_delivery=True))
    print(json.dumps(dict(status='passed', output=str(output), completed_models=len(fits),
                         terminal_jobs=ledger['terminal_jobs'], gpu_job_hours=ledger['terminal_gpu_job_seconds']/3600)))


def wait_and_run():
    deadline = datetime.fromisoformat(read(ROOT/'campaign.json')['deadline_utc'])
    progress = ROOT/'closeout-audit-progress.json'
    try:
        while (read(ROOT/'dimension-growth-synthesis-progress.json')['status'] != 'complete'
               or read(ROOT/'common-growth-progress.json')['status'] != 'complete'):
            assert datetime.now(timezone.utc) < deadline
            write(progress, dict(status='waiting_for_completed_synthesis_and_stability'))
            time.sleep(20)
        write(progress, dict(status='auditing'))
        main()
        write(progress, dict(status='complete', output=bind(ROOT/'reports/campaign-closeout-audit-v1.json')))
    except BaseException as exc:
        write(ROOT/'closeout-audit-error.json',
              dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == '__main__':
    wait_and_run() if sys.argv[1:] == ['--wait'] else main()
