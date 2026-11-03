import hashlib
import json

import pytest

from experiments.benchmark_20261019.run_method_comparison_report_legacy_oa512_v1 import (
    _fit_artifact_binding,
)


def record(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def fixture(tmp_path):
    summary_fit = tmp_path / "complete.json"
    manager_fit = tmp_path / "fit_receipt.json"
    payload = b'{"same": "accepted fit artifact bytes"}\n'
    summary_fit.write_bytes(payload)
    manager_fit.write_bytes(payload)
    review_path = tmp_path / "fit-review.json"
    manager_record = record(manager_fit)
    review_path.write_text(
        json.dumps({"status": "passed", "failures": [], "fit_receipt": manager_record})
    )
    fit_digest = hashlib.sha256(payload).hexdigest()
    user = {
        "fit_complete_receipt": str(summary_fit.resolve()),
        "fit_complete_receipt_sha256": fit_digest,
    }
    panel = {
        "fit_receipt": record(summary_fit),
        "fit_receipt_sha256": fit_digest,
        "fit_review": record(review_path),
        "manager_reviewed_fit_receipt": manager_record,
        "fit_alias_sha256_equivalent": True,
    }
    return user, panel


def test_legacy_fit_alias_requires_exact_accepted_hash_binding(tmp_path):
    user, panel = fixture(tmp_path)
    path, digest, proof = _fit_artifact_binding(user, panel, tmp_path)
    assert path == tmp_path / "complete.json"
    assert digest == panel["fit_receipt_sha256"]
    assert proof["same_bytes_sha256"] is True
    assert proof["manager_reviewed_artifact"]["path"].endswith("fit_receipt.json")


def test_legacy_fit_alias_rejects_mismatched_staged_path(tmp_path):
    user, panel = fixture(tmp_path)
    panel["fit_receipt"]["path"] = str((tmp_path / "other.json").resolve())
    with pytest.raises(ValueError, match="staged path/hash proof"):
        _fit_artifact_binding(user, panel, tmp_path)


def test_legacy_fit_alias_rejects_different_manager_reviewed_bytes(tmp_path):
    user, panel = fixture(tmp_path)
    manager_path = tmp_path / "fit_receipt.json"
    manager_path.write_text('{"different": true}\n')
    panel["manager_reviewed_fit_receipt"] = record(manager_path)
    panel["fit_review"]["sha256"] = hashlib.sha256(
        json.dumps(
            {
                "status": "passed",
                "failures": [],
                "fit_receipt": panel["manager_reviewed_fit_receipt"],
            }
        ).encode()
    ).hexdigest()
    (tmp_path / "fit-review.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "failures": [],
                "fit_receipt": panel["manager_reviewed_fit_receipt"],
            }
        )
    )
    with pytest.raises(ValueError, match="exact manager-reviewed artifact equivalence"):
        _fit_artifact_binding(user, panel, tmp_path)
