import json
from pathlib import Path

from experiments.benchmark_20261019.campaign_cost_ledger import build_ledger, classify


def test_cost_classification_records_shared_vs_method_and_uncertainty():
    assert classify("openalex-rowwise512k-U2-d-source-search-v1", {}) == {
        "stage": "source_search", "stage_basis": "job_id_tokens", "method": "U2-d",
        "method_basis": "unique_method_token_in_job_id", "ownership": "shared_stage"}
    unknown = classify("unlabeled-work", {})
    assert unknown["ownership"] == "unattributed"
    assert "no_explicit" in unknown["stage_basis"]


def test_cost_ledger_binds_receipts_counts_unique_outputs_and_keeps_failures(tmp_path):
    jobs = tmp_path / "jobs"; jobs.mkdir()
    output = tmp_path / "model.bin"; output.write_bytes(b"model")
    success = jobs / "test-method-N2-fit-v1"; success.mkdir()
    (success / "spec.json").write_text(json.dumps({"id":"test-method-N2-fit-v1","threads":2,"memory_gib":3,"expected_outputs":[str(output)]}))
    (success / "receipt.json").write_text(json.dumps({"status":"complete","started_utc":"2026-10-19T00:00:00+00:00","ended_utc":"2026-10-19T00:00:02+00:00","wall_seconds":2,"cpu_seconds":1.5,"gpu_stage_seconds":1,"peak_sampled_rss_bytes":100}))
    failed = jobs / "manager-failure-v1"; failed.mkdir()
    (failed / "spec.json").write_text(json.dumps({"id":"manager-failure-v1","threads":1,"expected_outputs":[str(tmp_path/"missing")]}))
    (failed / "state.json").write_text(json.dumps({"status":"failed","started_utc":"2026-10-19T00:00:00+00:00"}))
    ledger_path = tmp_path / "ledger.json"
    ledger = build_ledger(jobs, ledger_path, "2026-10-19T00:01:00+00:00")
    assert ledger["totals"]["unique_jobs"] == 2
    assert ledger["totals"]["wall_seconds"] == 2
    assert ledger["totals"]["reserved_thread_seconds"] == 4
    assert ledger["method_attributed_stages"]["N2"]["fit"]["job_count"] == 1
    assert ledger["shared_and_support_stages"]["manager_review"]["job_count"] == 1
    assert ledger["output_storage"]["unique_files"] == 1
    assert ledger["output_storage"]["apparent_bytes"] == 5
    assert ledger["output_storage"]["missing_expected_output_paths"] == [str(tmp_path/"missing")]
    assert json.loads(ledger_path.read_text())["snapshot_cutoff_utc"] == "2026-10-19T00:01:00+00:00"
