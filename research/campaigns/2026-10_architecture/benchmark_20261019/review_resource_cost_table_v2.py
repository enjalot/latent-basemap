"""Independently reconcile the cost table against retained receipts and CSV bytes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')



def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def bound(b):
    assert digest(b['path']) == b['sha256'], b['path']
    return read(b['path'])


def binding(p):
    return {'path': str(p), 'sha256': digest(p)}


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-6), (a, b)


def main():
    parser = argparse.ArgumentParser()
    for key in ('candidate', 'csv', 'output', 'junit'):
        parser.add_argument('--'+key, type=Path, required=True)
    for key in ('candidate-sha256', 'producer-job', 'qualification-job'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    P, OUT = args.candidate, args.output
    assert not OUT.exists()
    table = read(P)
    assert digest(P) == args.candidate_sha256
    assert table["schema"] == "latent-basemap-resource-cost-table-candidate-v9"
    ledger = bound(table['inputs']['ledger'])
    board = bound(table['inputs']['reviews_snapshot'])
    audit = bound(table['inputs']['all_attempts_reconciliation'])
    freeze = read(R / 'registrations/evaluation-freeze-v1.json')
    expected = {(c['dataset'], c['training_size'], c['method']) for c in freeze['cells']}
    rows = {(c['dataset'], c['training_rows'], c['method']): c for c in table['cell_rows']}
    assert len(table['cell_rows']) == len(rows) == 88 and set(rows) == expected
    board_rows = {(c['dataset'], c['size'], c['method']): c for c in board['cells']}
    evidence = {(c['cell']['dataset'], c['cell']['training_rows'], c['cell']['method']): c
                for c in table['cell_evidence'] if isinstance(c['cell'], dict)}
    accepted = projected = 0
    for key, row in rows.items():
        c = board_rows[key]
        assert row['board_status'] == c['status']
        if not c.get('fit_review'):
            assert row['fit_review_status'] is None and row['fit_seconds'] is None
            assert row['null_reasons']['fit_seconds'] == 'no_fit_review_in_accepted_board_snapshot'
            continue
        e = evidence[key]
        review = bound(e['fit_review'])
        assert e['fit_review']['path'] == c['fit_review']
        assert review['status'] == row['fit_review_status'] == 'passed' and not review['failures']
        assert {k: e['fit_receipt'][k] for k in ['path', 'sha256']} == review['fit_receipt']
        fit = bound(e['fit_receipt'])
        job = bound(e['fit_scheduler_receipt'])
        assert row['fit_seconds'] == fit.get('fit_seconds', fit.get('elapsed_seconds'))
        assert row['fit_scheduler_wall_seconds'] == job['wall_seconds']
        assert row['fit_scheduler_cpu_seconds'] == job['cpu_seconds']
        assert row['fit_scheduler_peak_sampled_vram_bytes'] == job.get('peak_sampled_vram_bytes')
        assert row['fit_peak_vram_allocated_bytes'] == fit.get('torch_peak_allocated_bytes')
        assert row['fit_peak_vram_reserved_bytes'] == fit.get('torch_peak_reserved_bytes')
        rss = fit.get('max_rss_bytes') or fit.get('resource', {}).get('max_rss_bytes') or job.get('peak_sampled_rss_bytes')
        assert row['fit_peak_rss_bytes'] == rss
        for artifact in e['fit_artifacts_stat_only']:
            if artifact['exists']:
                assert Path(artifact['path']).stat().st_size == artifact['stat_bytes']
        roles = e['projection_roles']
        if roles is None:
            assert row['projection_rows_per_second'] is None and row['projection_rows'] is None
        else:
            source = bound(e['projection_receipt']) if key[2].startswith('U') else fit
            raw_roles = source['projection_roles'] if key[2].startswith('U') else source['inference_roles']
            assert all(x['name'] != 'train' for x in roles)
            for x in roles:
                rr = raw_roles[x['name']]
                shape = rr.get('shape') or rr.get('projection', {}).get('shape') or rr.get('coordinates', {}).get('shape')
                count = rr.get('rows') if rr.get('rows') is not None else shape[0]
                seconds = rr.get('projection_seconds')
                if seconds is None:
                    seconds = count / rr['rows_per_second']
                assert x['rows'] == count
                close(x['seconds'], seconds)
            assert row['projection_rows'] == sum(x['rows'] for x in roles)
            close(row['projection_seconds'], sum(x['seconds'] for x in roles))
            close(row['projection_rows_per_second'], row['projection_rows'] / row['projection_seconds'])
            assert row['projection_role_names'] == [x['name'] for x in roles]
            projected += 1
        accepted += 1
    csv_path = args.csv
    csv_rows = list(csv.DictReader(csv_path.open()))
    assert len(csv_rows) == 88
    for original, copied in zip(table['cell_rows'], csv_rows, strict=True):
        for k, v in original.items():
            expected_text = '' if v is None else json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
            assert copied[k] == expected_text, (original['dataset'], k)
    attempts = table['campaign_attempts']
    assert len(attempts) == len(ledger['inventory']) == table['campaign_attempt_count']
    assert f"All {len(attempts):,} input ledger rows" in table['methodology']['attempts']
    assert len({x['job_id'] for x in attempts}) == len(attempts)
    for copied, original in zip(attempts, ledger['inventory'], strict=True):
        assert copied['job_id'] == original['job_id']
        assert copied['status_at_cutoff'] == original['status_at_cutoff']
        assert copied['measured'] == original['measured']
        rb = original.get('receipt_snapshot') or {}
        assert copied['receipt_path'] == rb.get('path') and copied['receipt_sha256'] == rb.get('sha256')
    totals = {}
    for field in ['wall_seconds', 'cpu_seconds', 'gpu_stage_seconds', 'reserved_thread_seconds']:
        values = [x['measured'][field] for x in ledger['inventory']
                  if x['status_at_cutoff'] in ['complete', 'failed'] and x['measured'][field] is not None]
        totals[field] = sum(values)
        close(totals[field], table['reconciled_attempt_cost_totals']['complete_plus_failed_measured_actuals'][field])
        close(totals[field], audit['v10_attempt_receipt_totals']['measured'][field]['all_attempts_with_receipts'])
    # Reconstruct every terminal measurement from captured receipt/spec bytes,
    # independently of both ledger arithmetic and the table producer.
    reconstructed = {key: 0.0 for key in totals}
    receipt_count = 0
    for row in ledger['inventory']:
        if row['status_at_cutoff'] not in ('complete', 'failed'):
            continue
        receipt_ref, spec_ref = row['receipt_snapshot'], row['spec_snapshot']
        assert digest(receipt_ref['snapshot_path']) == receipt_ref['sha256']
        assert digest(spec_ref['snapshot_path']) == spec_ref['sha256']
        receipt, spec = read(receipt_ref['snapshot_path']), read(spec_ref['snapshot_path'])
        assert receipt['id'] == spec['id'] == row['job_id']
        assert receipt['status'] == row['status_at_cutoff']
        assert receipt['spec_sha256'] == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        for field in totals:
            value = receipt.get(field) if field != 'reserved_thread_seconds' else receipt['wall_seconds'] * spec['threads']
            observed = row['measured'][field]
            if value is None:
                assert observed is None
            else:
                close(float(value), float(observed))
                reconstructed[field] += float(value)
        receipt_count += 1
    for field in totals:
        close(reconstructed[field], totals[field])
    dependencies = ['experiments/benchmark_20261019/resource_cost_table_v9.py',
                    'experiments/benchmark_20261019/tests/test_resource_cost_table_v9.py']
    jobs = []
    for jid in [args.qualification_job, args.producer_job]:
        rp = R / 'jobs' / jid / 'receipt.json'
        j = read(rp)
        assert j['status'] == 'complete' and j['returncode'] == 0
        spec = read(rp.parent / 'spec.json')
        assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == j['spec_sha256']
        for snap_name in ['source_snapshot_before', 'source_snapshot_after']:
            snap = read(j[snap_name]['path'])
            assert hashlib.sha256(json.dumps(snap['files'], sort_keys=True).encode()).hexdigest() == j[snap_name]['identity_sha256']
            for name in dependencies:
                sha = digest(REPO / name)
                assert snap['files'][name] == sha and digest(R / 'code/objects' / sha) == sha
        jobs.append(binding(rp))
    junit = args.junit
    suites = ET.parse(junit).getroot().findall('.//testsuite')
    assert sum(int(x.attrib['tests']) for x in suites) == 7
    assert not sum(int(x.attrib.get(k, 0)) for x in suites for k in ['errors', 'failures', 'skipped'])
    lower = bound(table['inputs']['interrupted_sampled_lower_bound'])
    classification = bound(table['inputs']['interrupted_status_classification'])
    assert lower == table['interrupted_sampled_lower_bound']
    assert classification == table['interrupted_status_classification']
    assert lower['attempt']['terminal_receipt_present'] is False
    assert lower['attempt']['included_in_complete_failed_actuals'] is False
    interruption = bound(lower['source_reconciliation'])['train_job_reconciliation']
    assert interruption['attempt_classification'] == 'interrupted_unaccepted'
    assert interruption['terminal_receipt_present'] is False
    samples = lower['resource_samples']
    assert digest(samples['path']) == samples['sha256']
    records = [json.loads(line) for line in Path(samples['path']).read_text().splitlines()]
    assert len(records) == samples['sample_count'] == 51
    assert records[-1]['elapsed_seconds'] == samples['last_observed_elapsed_seconds']
    assert max(x['rss_bytes'] for x in records) == samples['max_sampled_rss_bytes']
    status_snapshot = bound(classification['captured_status_snapshot'])
    counts = classification['bucket_counts']
    assert counts['match'] is False and counts['difference'] == {'interrupted': 1}
    assert counts['watcher_job_counts_field'] == status_snapshot['job_counts']
    assert {**counts['reconciler_job_record_counts'], 'interrupted': 1} == counts['watcher_job_counts_field']
    assert classification['interrupted_job']['terminal_runtime_inferred'] is False
    assert classification['reconciliation'] == {k: table['inputs']['all_attempts_reconciliation'][k] for k in ('path', 'sha256')}
    result = {'schema': 'manager-resource-cost-table-review-v2', 'status': 'passed', 'failures': [],
              'reviewed_utc': datetime.now(timezone.utc).isoformat(), 'candidate': binding(P),
              'csv': binding(csv_path), 'inputs': table['inputs'], 'jobs': jobs, 'junit': binding(junit),
              'cells': 88, 'accepted_fits': accepted, 'receipt_timed_projection_cells': projected,
              'attempts': len(attempts), 'all_terminal_attempt_totals': totals,
              'captured_receipt_reconstruction': {'terminal_receipts': receipt_count, 'totals': reconstructed, 'unfinished_samples_added_to_actuals': False},
              'scope': 'Campaign totals stop at the bound ledger cutoff; accepted per-cell receipt measurements may postdate it. Storage is receipt-declared/stat metadata, not a new content audit. Conditional model costs do not apportion shared stages. Failed attempt measurements remain included.',
              'reviewer': binding(__file__)}
    with OUT.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write('\n')
    print(json.dumps({'status': 'passed', 'output': binding(OUT)}))


if __name__ == '__main__':
    main()
