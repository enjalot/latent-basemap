import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.publish_source_search_gate_minilm2m_recovery_v1 import (
    verify_minilm2m_output_recovery,
)


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _binding(path: Path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _case(tmp_path):
    root = tmp_path
    out = root / "matrix" / "source-search" / "producer"
    out.mkdir(parents=True)
    producer_receipt = _write(out / "search_receipt.json", {"status": "complete"})
    expected_wrapper = out / "wrapper_receipt.json"
    actual_wrapper = out.parent / "wrapper_receipt.json"
    _write(actual_wrapper, {"status": "complete", "producer_status": "complete"})
    producer_spec = _write(root / "specs" / "producer.json", {"output_dir": str(out)})
    wrapper_spec = _write(root / "specs" / "wrapper.json", {
        "schema": "benchmark-verified-read-cache-wrapper-v2",
        "receipt_path": str(actual_wrapper),
    })
    scheduler_spec = _write(root / "jobs" / "job" / "spec.json", {
        "id": "minilm-mix-rowwise-v5-2m-v3-verified-cache-public-source-search",
        "expected_outputs": [str(producer_receipt), str(expected_wrapper)],
    })
    scheduler_receipt = _write(root / "jobs" / "job" / "receipt.json", {
        "id": "minilm-mix-rowwise-v5-2m-v3-verified-cache-public-source-search",
        "status": "failed", "returncode": 0,
        "reason": f"exit_code=0, missing_outputs={[str(expected_wrapper)]!r}",
        "source_snapshot_before": {"path": "before", "identity_sha256": "a"},
        "source_snapshot_after": {"path": "after", "identity_sha256": "b"},
    })
    manifest = _write(root / "roles" / "manifest.json", {})
    audit = _write(root / "roles" / "audit.json", {})
    stage = _write(root / "cache" / "stage.json", {})
    cache_review = _write(root / "cache" / "review.json", {})
    cache_admission_v4 = _write(root / "cache" / "admission-v4.json", {})
    role_manifest = _binding(manifest)
    role_audit = _binding(audit)
    stage_b = _binding(stage)
    cache_review_b = _binding(cache_review)
    cache_admission_b = _binding(cache_admission_v4)
    execution = {
        "scheduler_receipt": _binding(scheduler_receipt),
        "scheduler_spec": _binding(scheduler_spec),
        "wrapper_spec": _binding(wrapper_spec),
        "wrapper_receipt": _binding(actual_wrapper),
        "producer_spec": _binding(producer_spec),
        "stage_receipt": stage_b,
        "cache_review": cache_review_b,
        "cache_admission_v4": cache_admission_b,
        "output_recovery_review": None,
        "output_recovery_admission": None,
    }
    request = {
        "dataset": "minilm-mix", "training_size": 2000000,
        "role_manifest": role_manifest, "role_audit": role_audit,
        "base_search_receipt": _binding(producer_receipt),
        "verified_cache_execution": execution,
    }
    recovery = {
        "schema": "manager-minilm2m-cache-output-recovery-review-v1",
        "status": "passed", "failures": [],
        "failed_scheduler_receipt": execution["scheduler_receipt"],
        "failed_scheduler_spec": execution["scheduler_spec"],
        "wrapper_spec": execution["wrapper_spec"],
        "actual_wrapper_receipt": execution["wrapper_receipt"],
        "producer_spec": execution["producer_spec"],
        "producer_search_receipt": request["base_search_receipt"],
        "role_manifest": role_manifest, "role_audit": role_audit,
        "cache_admission_v4": cache_admission_b,
        "cache_review": cache_review_b, "stage_receipt": stage_b,
        "scheduler_failure_preserved": True,
        "producer_rerun": False, "wrapper_receipt_synthesized": False,
        "test_role_values_read": False,
        "source_snapshot_before": scheduler_receipt and json.loads(scheduler_receipt.read_text())["source_snapshot_before"],
        "source_snapshot_after": json.loads(scheduler_receipt.read_text())["source_snapshot_after"],
        "expected_wrapper_output": {"path": str(expected_wrapper), "sha256": None},
        "verified_output_artifacts": [_binding(producer_receipt) | {"bytes": producer_receipt.stat().st_size}],
    }
    review_path = _write(root / "reports" / "recovery-review.json", recovery)
    recovery_binding = _binding(review_path)
    admission = {
        "schema": "manager-minilm2m-cache-output-recovery-admission-v1",
        "status": "admitted", "failures": [],
        "packet": execution["wrapper_spec"],
        "prior_cache_admission_v4": cache_admission_b,
        "output_recovery_review": recovery_binding,
        "failed_scheduler_receipt": execution["scheduler_receipt"],
        "wrapper_spec": execution["wrapper_spec"],
        "wrapper_receipt": execution["wrapper_receipt"],
        "producer_search_receipt": request["base_search_receipt"],
        "stage_receipt": stage_b,
        "scheduler_failure_preserved": True, "test_role_values_read": False,
    }
    admission_path = _write(root / "reports" / "recovery-admission.json", admission)
    execution["output_recovery_review"] = recovery_binding
    execution["output_recovery_admission"] = _binding(admission_path)
    return root, request, wrapper_spec, actual_wrapper, scheduler_receipt, scheduler_spec, producer_spec, stage, cache_admission_v4, cache_review, review_path, admission_path


def _rebind_scheduler_fixture(case, field, recovery_field):
    """Keep fixture hashes consistent to exercise semantic rejection checks."""
    execution = case[1]["verified_cache_execution"]
    recovery = json.loads(case[10].read_text())
    recovery[recovery_field] = execution[field]
    _write(case[10], recovery)
    execution["output_recovery_review"] = _binding(case[10])
    admission = json.loads(case[11].read_text())
    admission["output_recovery_review"] = execution["output_recovery_review"]
    if field == "scheduler_receipt":
        admission["failed_scheduler_receipt"] = execution[field]
    _write(case[11], admission)
    execution["output_recovery_admission"] = _binding(case[11])


def _verify(case):
    root, request, wrapper_spec, actual_wrapper, scheduler_receipt_path, scheduler_spec_path, producer_spec, stage, cache_admission, cache_review, _, _ = case
    wrapper = json.loads(wrapper_spec.read_text())
    receipt = json.loads(actual_wrapper.read_text())
    scheduler_receipt = json.loads(scheduler_receipt_path.read_text())
    scheduler_spec = json.loads(scheduler_spec_path.read_text())
    return verify_minilm2m_output_recovery(
        root, request, {}, "benchmark-verified-read-cache-wrapper-v2", wrapper,
        receipt, scheduler_receipt, scheduler_spec, scheduler_spec_path, wrapper_spec, producer_spec,
        stage, cache_admission, cache_review)


def test_minilm2m_exact_rc0_output_path_recovery_passes(tmp_path):
    case = _case(tmp_path)
    review, admission = _verify(case)
    assert review["producer_rerun"] is False
    assert review["wrapper_receipt_synthesized"] is False
    assert admission["scheduler_failure_preserved"] is True


def test_minilm2m_recovery_rejects_nonzero_scheduler_exit(tmp_path):
    case = list(_case(tmp_path))
    scheduler_path = case[4]
    scheduler = json.loads(scheduler_path.read_text())
    scheduler["returncode"] = 1
    _write(scheduler_path, scheduler)
    case[1]["verified_cache_execution"]["scheduler_receipt"] = _binding(scheduler_path)
    _rebind_scheduler_fixture(case, "scheduler_receipt", "failed_scheduler_receipt")
    with pytest.raises(ValueError, match="failed status with rc=0"):
        _verify(tuple(case))


def test_minilm2m_recovery_rejects_review_hash_substitution(tmp_path):
    case = list(_case(tmp_path))
    case[1]["verified_cache_execution"]["output_recovery_review"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="output-recovery binding changed"):
        _verify(tuple(case))


def test_minilm2m_recovery_rejects_misbound_wrapper_receipt(tmp_path):
    case = list(_case(tmp_path))
    execution = case[1]["verified_cache_execution"]
    execution["wrapper_receipt"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="output-recovery binding changed|exact actual_wrapper_receipt"):
        _verify(tuple(case))


def test_minilm2m_recovery_rejects_unlisted_missing_artifact(tmp_path):
    case = list(_case(tmp_path))
    scheduler_spec_path = case[5]
    spec = json.loads(scheduler_spec_path.read_text())
    spec["expected_outputs"].append(str(tmp_path / "matrix" / "missing.npy"))
    _write(scheduler_spec_path, spec)
    case[1]["verified_cache_execution"]["scheduler_spec"] = _binding(scheduler_spec_path)
    _rebind_scheduler_fixture(case, "scheduler_spec", "failed_scheduler_spec")
    with pytest.raises(ValueError, match="scheduler expected-output set"):
        _verify(tuple(case))


def test_minilm2m_recovery_rejects_changed_public_artifact(tmp_path):
    case = _case(tmp_path)
    public_receipt = Path(case[1]["base_search_receipt"]["path"])
    public_receipt.write_text('{"status":"tampered"}\n')
    with pytest.raises(ValueError, match="output-recovery binding changed"):
        _verify(case)


def test_minilm2m_recovery_rejects_missing_review(tmp_path):
    case = list(_case(tmp_path))
    case[1]["verified_cache_execution"]["output_recovery_review"] = None
    with pytest.raises(ValueError, match="lacks output-recovery review/admission"):
        _verify(tuple(case))


def test_minilm2m_recovery_rejects_other_dataset(tmp_path):
    case = list(_case(tmp_path))
    case[1]["dataset"] = "jina-fineweb-en"
    with pytest.raises(ValueError, match="restricted to the reviewed Mini2M"):
        _verify(tuple(case))
