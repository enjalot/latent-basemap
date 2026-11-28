"""Review FineWeb diagnostic execution and independently total captured costs."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha


def save(path, data):
    data.update(status='passed', failures=[], reviewer=bind(__file__),
                reviewed_utc=datetime.now(timezone.utc).isoformat(),
                source_arrays_or_score_values_read=False)
    with path.open('x') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps(bind(path)))


def diagnostics():
    prior = read(ROOT/'reports/diagnostics-refresh-v1/manager-execution-closure-v1.json')
    reviewer_deps = prior['executions'][0]['unchanged_dependencies']
    producer_deps = prior['executions'][1]['unchanged_dependencies']
    admission_path = ROOT/'reports/fineweb2m-N2-U2d-diagnostics-manager-admission-v1.json'
    assert sha(admission_path) == '9384bdecfcf1a41fc06d6d0437dcc7fcbb125260d8880915d7c55cc9b0f18946'
    admission = read(admission_path)
    cells, executions = [], []
    for method in ('N2', 'U2-d'):
        path = ROOT/f'reports/fineweb2m-{method}-diagnostics-manager-review-v1.json'
        review = read(path)
        assert review['status'] == 'passed' and not review['failures']
        assert review['test_queries_opened'] is False and len(review['reviews']) == 1
        nr = review['reviews'][0]
        assert (nr['dataset_id'], nr['method'], nr['training_rows']) == ('jina-fineweb-en', method, 2000000)
        assert nr['geometry_queries_replayed'] == 4096
        assert nr['geometry_K_values'] == [5, 15, 50, 100, 250, 500, 1000]
        assert nr['source_query_vectors_bit_exact'] is True
        assert [c['rows'] for c in nr['collapse_panels']] == [2000000, 1000000, 6000000]
        bound(nr['input'])
        producer = bound(nr['execution_review']['job'])
        admitted = next(v for v in admission['jobs'] if v['method'] == method)
        executions.append(execute(producer['id'], producer_deps, admitted['job']))
        executions.append(execute(f'manager-fineweb2m-{method}-diagnostics-review-v1', reviewer_deps))
        cells.append({'dataset_id': nr['dataset_id'], 'method': method,
                      'diagnostic_output': nr['input'], 'independent_review': bind(path),
                      'producer_execution_receipt': nr['execution_review']['job']})
    save(ROOT/'reports/fineweb2m-N2-U2d-diagnostics-manager-execution-closure-v1.json', {
        'schema': 'manager-diagnostics-execution-closure-v1', 'cells': cells,
        'executions': executions, 'producer_admission': bind(admission_path),
        'test_queries_opened': False})


def costs():
    lp = ROOT/'reports/campaign-cost-ledger-20261020T1030Z-v10.json'
    rp = ROOT/'reports/campaign-cost-ledger-v10-all-attempt-reconciliation-20261020T1053Z-v1.json'
    assert sha(lp) == '2fd095e139f0a374f98f7ba40e4d4d81336f0c7a9b0351e1a5d3336c08524c42'
    assert sha(rp) == '8b141a64f1555ccb24ec108eab9446b71ec95d9b140d98cf457efa87c42f5d0c'
    ledger, reconciled = read(lp), read(rp)
    cutoff = datetime.fromisoformat(ledger['snapshot_cutoff_utc'])
    sums = {s: {k: 0.0 for k in ('cpu_seconds', 'gpu_stage_seconds', 'wall_seconds', 'reserved_thread_seconds')}
            for s in ('complete', 'failed')}
    counts = {'complete': 0, 'failed': 0}
    seen = set()
    for row in ledger['inventory']:
        assert row['job_id'] not in seen
        seen.add(row['job_id'])
        state = row['status_at_cutoff']
        if state not in sums:
            continue
        snapshots = {}
        for key in ('receipt_snapshot', 'spec_snapshot'):
            b = row[key]
            assert sha(b['snapshot_path']) == b['sha256']
            snapshots[key] = read(b['snapshot_path'])
        receipt, spec = snapshots['receipt_snapshot'], snapshots['spec_snapshot']
        assert receipt['id'] == spec['id'] == row['job_id']
        assert receipt['status'] == state and datetime.fromisoformat(receipt['ended_utc']) <= cutoff
        counts[state] += 1
        for k in ('cpu_seconds', 'gpu_stage_seconds', 'wall_seconds'):
            v = float(receipt.get(k) or 0)
            assert math.isfinite(v) and v >= 0
            assert math.isclose(v, float(row['measured'].get(k) or 0), abs_tol=1e-8)
            sums[state][k] += v
        reserved = float(receipt['wall_seconds']) * spec['threads']
        assert math.isclose(reserved, row['measured']['reserved_thread_seconds'], abs_tol=1e-8)
        sums[state]['reserved_thread_seconds'] += reserved
    target = reconciled['v10_attempt_receipt_totals']
    assert target['complete_receipt_jobs'] == counts['complete']
    assert target['failed_receipt_jobs'] == counts['failed']
    for key in sums['complete']:
        for state in sums:
            assert math.isclose(sums[state][key], target['measured'][key][state], abs_tol=1e-6)
        assert math.isclose(sum(sums[s][key] for s in sums), target['measured'][key]['all_attempts_with_receipts'], abs_tol=1e-6)
    ledger_code = 'experiments/benchmark_20261019/campaign_cost_ledger_v2.py'
    executions = [execute('campaign-cost-ledger-20261020T1030Z-v10', {ledger_code: '098a53afdcb2a7f75a8f2ba6629d9e8d6717928ba93102f4bb37f3ef88e81700'})]
    save(ROOT/'reports/campaign-cost-ledger-v10-manager-reconciliation-review-v1.json', {
        'schema': 'manager-campaign-cost-reconciliation-review-v1', 'ledger': bind(lp),
        'reconciliation': bind(rp), 'snapshot_cutoff_utc': ledger['snapshot_cutoff_utc'],
        'receipt_counts': counts, 'independently_summed_receipt_measurements': sums,
        'executions': executions, 'failed_attempts_charged': True,
        'live_elapsed_not_added_to_completed_measurements': True,
        'scope': 'Independent measured CPU/GPU/wall/reserved-thread totals from retained receipt bytes at the ledger cutoff; storage and later live observations remain separately timestamped.'})


if __name__ == '__main__':
    diagnostics()
    costs()
