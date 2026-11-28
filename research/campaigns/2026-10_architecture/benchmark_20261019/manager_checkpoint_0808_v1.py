"""Metadata closure of the 08:08 campaign checkpoint; no array/statistic reads."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bind(p):
    return {'path': str(Path(p).resolve()), 'sha256': sha(p)}


def bound(item):
    assert bind(item['path']) == item
    return read(item['path'])


def execute(job_id, deps, expected_spec=None):
    p = ROOT/'jobs'/job_id/'receipt.json'
    j, s = read(p), read(p.with_name('spec.json'))
    assert j['id'] == s['id'] == job_id
    assert j['status'] == 'complete' and j['returncode'] == 0
    assert j['spec_sha256'] == hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
    assert j['expected_outputs'] == s['expected_outputs']
    assert all(Path(x).is_file() for x in j['expected_outputs'])
    if expected_spec:
        assert bound(expected_spec) == s
    assert not set(deps).intersection(j['source_files_changed_during_job'])
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snap = read(j[key]['path'])
        assert hashlib.sha256(json.dumps(snap['files'], sort_keys=True).encode()).hexdigest() == snap['identity_sha256'] == j[key]['identity_sha256']
        for name, digest in deps.items():
            assert snap['files'][name] == digest == sha(REPO/name) == sha(ROOT/'code/objects'/digest)
    return {'receipt': bind(p), 'spec': bind(p.with_name('spec.json')),
            'unchanged_dependencies': deps,
            'unrelated_changes': j['source_files_changed_during_job']}


def save(p, value):
    value.update(status='passed', failures=[], reviewed_utc=datetime.now(timezone.utc).isoformat(),
                 reviewer=bind(__file__), source_arrays_or_score_values_read=False)
    with p.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps(bind(p)))


def main():
    previous = ROOT/'reports/openalex2m-diagnostics-manager-execution-closure-v1.json'
    assert sha(previous) == '68b4ddd03ee22e4d219aa2cf488256cbc056e22f703618810ccd548ec329579c'
    prior = read(previous)
    diag_dir = ROOT/'reports/diagnostics-refresh-v1'
    admission = read(diag_dir/'manager-independent-review-admission-v1.json')
    assert sha(diag_dir/'manager-independent-review-admission-v1.json') == '48587d6ffcfb5b0b0a4d879db92b5a90b5ebda93853128b42700869a746ef151'
    review_path = diag_dir/'independent-review-v1.json'
    assert sha(review_path) == '8fa9cfe24f74ee1833b625744310e938271e41456f7fc3ba742602aaf74835a9'
    review = read(review_path)
    assert review['status'] == 'passed' and not review['failures'] and review['test_queries_opened'] is False
    producer_admission = bound(admission['producer_admission'])
    assert producer_admission['status'] == 'admitted' and not producer_admission['failures']
    executions = [execute('diagnostics-refresh-v1-independent-review',
                          prior['executions'][0]['unchanged_dependencies'], admission['job'])]
    assert len(review['reviews']) == len(admission['cells']) == len(producer_admission['cells']) == 3
    for cell, numeric, producer in zip(admission['cells'], review['reviews'], producer_admission['cells']):
        assert (cell['dataset_id'], cell['method']) == (numeric['dataset_id'], numeric['method']) == (producer['dataset_id'], producer['method'])
        assert numeric['input'] == cell['diagnostic_output']
        bound(numeric['input'])
        assert numeric['training_rows'] == 2000000 and numeric['geometry_queries_replayed'] == 4096
        assert numeric['geometry_K_values'] == [5, 15, 50, 100, 250, 500, 1000]
        assert numeric['source_query_vectors_bit_exact'] is True
        assert len(numeric['collapse_panels']) == 3
        assert numeric['execution_review']['job'] == cell['producer_execution_receipt']
        job = bound(cell['producer_execution_receipt'])
        executions.append(execute(job['id'], prior['executions'][1]['unchanged_dependencies'], producer['scheduler_spec']))
    save(diag_dir/'manager-execution-closure-v1.json', {
        'schema': 'manager-diagnostics-execution-closure-v1', 'independent_review': bind(review_path),
        'producer_admission': admission['producer_admission'],
        'reviewer_admission': bind(diag_dir/'manager-independent-review-admission-v1.json'),
        'cells': admission['cells'], 'executions': executions, 'test_queries_opened': False})

    folder = ROOT/'reports/method-comparison/draft-inputs'
    admission_path = folder/'openalex-2m-three-method-report-manager-admission-v1.json'
    assert sha(admission_path) == '56cf9d56704b4327d49f372f90b5a82364bcf3b7367e2188a14250828d0d24f1'
    ad = read(admission_path)
    independent = folder/'openalex-denseon-2000k-three-method-report-v1-review-v3.json'
    nr = read(independent)
    assert nr['status'] == 'passed' and not nr.get('failures')
    assert nr['dataset_id'] == 'openalex-denseon' and nr['training_rows'] == 2000000
    assert nr['methods'] == ['N2', 'U2-d', 'U2-n60']
    assert nr['paired_cross_product_cells'] == 24 and nr['paired_budget_effects_checked'] == 144
    assert nr['fitted_dev_gaps_checked'] == 9 and nr['test_queries_or_vectors_opened'] is False
    assert nr['report']['sha256'] == '494a15655199a9e98e40bde6cbf4c9477aeb64b9b33458741c1b604ac79ebd16'
    bound(nr['report'])
    compat = bound(nr['manager_admission'])
    assert compat['compatibility_derivation']['compact_manager_admission'] == bind(admission_path)
    assert compat['qualified_source_sha256'] == ad['unchanged_dependencies']
    producer = execute('openalex-denseon-2000k-three-method-comparison-report-v1', ad['unchanged_dependencies'], ad['job'])
    adapter = 'experiments/benchmark_20261019/normalize_three_method_report_admission_v2.py'
    adapter_execution = execute('openalex-denseon-2m-three-method-report-admission-compat-v2', {adapter: '5b533015b51a0e83fda0319dd3fa826da56f2595a9380f0508d3b3bce9444f1f'})
    helper = 'experiments/benchmark_20261019/review_development_reports.py'
    reviewer = 'experiments/benchmark_20261019/review_method_comparison_report_output_v2.py'
    deps = {helper: 'a78726c87992316704d1522eec04e356fec70c8e993d47f2b7f3cc76ad8cfd1e', reviewer: sha(REPO/reviewer)}
    reviewer_execution = execute('openalex-denseon-2m-three-method-report-v1-independent-review-v3', deps)
    save(folder/'openalex-2m-three-method-report-manager-execution-closure-v1.json', {
        'schema': 'manager-method-comparison-execution-closure-v1',
        'dataset': 'openalex-denseon', 'training_rows': 2000000, 'methods': nr['methods'],
        'independent_review': bind(independent), 'report': nr['report'],
        'manager_admission': bind(admission_path),
        'executions': [producer, adapter_execution, reviewer_execution],
        'paired_budget_effects_checked': 144, 'paired_supported_cohort_effects_checked': nr['paired_supported_cohort_effects_checked'],
        'scope': 'Public development and fitted queries; conditional on fixed models and reference populations.'})

    fit_reviewer = 'experiments/benchmark_20261019/review_umap_fit.py'
    fit_execution = execute('manager-jina-multilingual-rowwise2m-U2-d-fit-review-v1',
                            {fit_reviewer: '96cc56f22ac0fd3c7da60eb48babc204e32df5ea7aeede32628f91d6df068927'})
    duplicate_path = ROOT/'jobs/manager-jina-multilingual-rowwise2m-U2-d-fit-review-v2/receipt.json'
    duplicate = read(duplicate_path)
    assert duplicate['status'] == 'failed' and duplicate['returncode'] == 1
    save(ROOT/'reports/jina-rowwise2m-U2-d-fit-review-execution-closure-v1.json', {
        'schema': 'manager-fit-review-execution-closure-v1', 'executions': [fit_execution],
        'fit_review': bind(ROOT/'reports/jina-multilingual-rowwise2m-U2-d-manager-fit-review-v1.json'),
        'duplicate_attempt': bind(duplicate_path),
        'duplicate_reason': 'Root and baseline reviewer launch overlapped; v2 refused existing v1 output. Both measured attempts remain charged; manager-* ownership is root only unless explicitly delegated.'})


if __name__ == '__main__':
    main()
