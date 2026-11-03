import json

from experiments.benchmark_20261019.campaign_cost_ledger_v2 import build_ledger, classify


def _job(root, name, spec, state=None, receipt=None):
    d = root / name
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"id": name, **spec}))
    if state is not None:
        (d / "state.json").write_text(json.dumps(state))
    if receipt is not None:
        (d / "receipt.json").write_text(json.dumps(receipt))
    return d


def test_fit_classification_requires_fit_flag_and_registered_executable():
    real = classify("condition-N2", {
        "is_fit": True,
        "argv": ["/env/python", "/repo/experiments/benchmark_20261019/native_fit.py", "spec.json"],
    })
    assert real["stage"] == "fit"
    assert real["stage_basis"] == "is_fit_true_and_registered_fit_executable"
    assert real["ownership"] == "method_attributed"
    manager = classify("manager-fit-review-N2", {
        "is_fit": True,
        "argv": ["/env/python", "-m", "experiments.review_fit", "--job", "N2"],
    })
    assert manager["stage"] == "manager_review"
    assert manager["ownership"] == "campaign_support"
    fake = classify("looks-like-fit-N2", {
        "is_fit": False,
        "argv": ["/env/python", "/repo/experiments/benchmark_20261019/native_fit.py", "spec.json"],
    })
    assert fake["stage"] == "unclassified"


def test_active_job_separates_live_elapsed_from_unknown_cpu_and_snapshots_state(tmp_path):
    jobs = tmp_path / "jobs"; jobs.mkdir()
    _job(jobs, "active-N2", {"threads": 4, "is_fit": True,
                               "argv": ["python", "/x/native_fit.py"]},
         state={"status": "running", "started_utc": "2026-10-19T11:59:00+00:00",
                "elapsed_seconds": 60.0})
    output = tmp_path / "ledger.json"
    ledger = build_ledger(jobs, output, "2026-10-19T12:00:00+00:00")
    row = ledger["inventory"][0]
    assert row["status_at_cutoff"] == "running"
    assert row["measured"]["wall_seconds"] is None
    assert row["measured"]["cpu_seconds"] is None
    assert row["measured"]["gpu_stage_seconds"] is None
    assert row["captured_live"]["elapsed_seconds"] == 60
    assert row["elapsed_to_cutoff_seconds"] == 60
    snapshot = row["state_snapshot"]
    assert snapshot["sha256"]
    assert snapshot["path"] != snapshot["snapshot_path"]
    assert json.loads(open(snapshot["snapshot_path"]).read())["status"] == "running"
    assert ledger["totals"]["completed_receipt_measurements"]["cpu_seconds"] is None
    assert ledger["totals"]["live_elapsed_observed_seconds"] == 60


def test_receipt_crossing_past_cutoff_is_not_counted_as_completed(tmp_path):
    jobs = tmp_path / "jobs"; jobs.mkdir()
    _job(jobs, "finished-later-score", {"threads": 2},
         state={"status": "complete", "started_utc": "2026-10-19T11:00:00+00:00",
                "elapsed_seconds": 120},
         receipt={"status": "complete", "started_utc": "2026-10-19T11:00:00+00:00",
                  "ended_utc": "2026-10-19T13:00:00+00:00", "wall_seconds": 7200,
                  "cpu_seconds": 5000, "gpu_stage_seconds": 600})
    ledger = build_ledger(jobs, tmp_path / "ledger.json", "2026-10-19T12:00:00+00:00")
    row = ledger["inventory"][0]
    assert row["status_at_cutoff"] == "running_at_cutoff"
    assert row["measured"]["wall_seconds"] is None
    assert row["measured"]["cpu_seconds"] is None
    assert row["measured"]["gpu_stage_seconds"] is None
    assert row["ended_utc_at_cutoff"] is None
    assert row["elapsed_to_cutoff_seconds"] == 3600
    assert ledger["totals"]["completed_receipt_measurements"]["wall_seconds"] is None


def test_campaign_storage_reports_hardlink_paths_and_unique_inode(tmp_path):
    jobs = tmp_path / "campaign" / "jobs"; jobs.mkdir(parents=True)
    artifact = tmp_path / "campaign" / "artifact.bin"
    artifact.write_bytes(b"0123456789")
    (artifact.parent / "hardlink.bin").hardlink_to(artifact)
    (artifact.parent / "link.bin").symlink_to(artifact)
    _job(jobs, "done", {}, receipt={"status": "complete",
                                     "started_utc": "2026-10-19T10:00:00+00:00",
                                     "ended_utc": "2026-10-19T10:00:01+00:00",
                                     "wall_seconds": 1, "cpu_seconds": 1,
                                     "gpu_stage_seconds": 0})
    ledger = build_ledger(jobs, tmp_path / "ledger.json", "2026-10-19T12:00:00+00:00",
                          campaign_root=jobs.parent)
    storage = ledger["campaign_storage"]
    assert storage["path_count"] == 4  # artifact, hardlink, spec, receipt; symlink excluded
    assert storage["unique_inode_count"] == 3
    assert storage["path_apparent_bytes"] > storage["unique_inode_apparent_bytes"]
    assert storage["hardlink_path_groups"] == [[str(artifact), str(artifact.parent / "hardlink.bin")]]
    assert storage["symlink_policy"].startswith("do not follow")
