import hashlib
import json

import pytest

from experiments.benchmark_20261019.normalize_openalex512_legacy_report_bundle import (
    accepted_fit_binding,
)


def record(path):
    return {"path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fixture(tmp_path):
    selected = tmp_path / "legacy-complete.json"
    accepted = tmp_path / "reviewed-fit.json"
    payload = b'{"accepted_fit":true}\n'
    selected.write_bytes(payload)
    accepted.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    fit_review = tmp_path / "fit-review.json"
    fit_review.write_text(json.dumps({
        "status": "passed", "failures": [], "fit_receipt": record(accepted)
    }))
    user = {
        "fit_complete_receipt": str(selected),
        "fit_complete_receipt_sha256": digest,
        "fit_review_sha256": hashlib.sha256(fit_review.read_bytes()).hexdigest(),
    }
    panel = {
        "fit_receipt": record(selected),
        "fit_alias_sha256_equivalent": True,
        "legacy_fit_metadata_fields": {"path_field": "fit_complete_receipt"},
        "fit_review": record(fit_review),
    }
    return user, panel


def test_legacy_complete_path_requires_exact_accepted_review_bytes(tmp_path):
    user, panel = fixture(tmp_path)
    proof = accepted_fit_binding(tmp_path, user, panel, tmp_path / "summary.json")
    assert proof["path_field"] == "fit_complete_receipt"
    assert proof["sha256"] == proof["accepted_sha256"]
    assert proof["path"] != proof["accepted_path"]


def test_present_but_wrong_primary_receipt_does_not_fall_back_to_legacy_alias(tmp_path):
    user, panel = fixture(tmp_path)
    wrong = tmp_path / "wrong-primary.json"
    wrong.write_text("not the accepted fit\n")
    user["fit_receipt"] = str(wrong)
    user["fit_receipt_sha256"] = hashlib.sha256(wrong.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="exact accepted fit-review byte proof"):
        accepted_fit_binding(tmp_path, user, panel, tmp_path / "summary.json")


def test_legacy_alias_rejects_changed_fit_review_bytes(tmp_path):
    user, panel = fixture(tmp_path)
    review_path = tmp_path / "fit-review.json"
    review_path.write_text(json.dumps({"status": "passed", "failures": [],
                                       "fit_receipt": {"path": "missing", "sha256": "bad"}}))
    with pytest.raises(ValueError, match="accepted fit review bytes mismatch"):
        accepted_fit_binding(tmp_path, user, panel, tmp_path / "summary.json")
