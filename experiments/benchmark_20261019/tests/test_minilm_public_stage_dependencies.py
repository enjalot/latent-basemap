import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import projection_search, source_store
from experiments.benchmark_20261019 import stage_minilm_public_source_roles as stage


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_stage_rejects_changed_numerical_dependency_before_reads_or_output(tmp_path, monkeypatch):
    implementation = Path(stage.__file__).resolve()
    projection_path = Path(projection_search.__file__).resolve()
    store_path = Path(source_store.__file__).resolve()
    output = tmp_path / "must-not-be-created"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "schema": "benchmark-minilm-public-source-role-stage-job-v1",
        "implementation_path": str(implementation),
        "implementation_sha256": _sha(implementation),
        "numerical_dependencies": {
            "projection_search": {"path": str(projection_path), "sha256": _sha(projection_path)},
            "source_store": {"path": str(store_path), "sha256": "0" * 64},
        },
        # These deliberately do not exist: dependency validation must fail first.
        "role_manifest_path": str(tmp_path / "missing-manifest.json"),
        "role_audit_path": str(tmp_path / "missing-audit.json"),
        "output_dir": str(output),
    }))

    def forbidden(*args, **kwargs):
        pytest.fail("source or bound-input read happened before dependency rejection")

    monkeypatch.setattr(source_store, "open_verified_store", forbidden)
    monkeypatch.setattr(stage, "_bound_json", forbidden)
    with pytest.raises(ValueError, match="bound numerical dependency changed: source_store"):
        stage.stage_minilm_public_source_roles(spec_path)
    assert not output.exists()


def test_preflight_and_stage_share_checked_dependency_contract(tmp_path):
    spec = {"numerical_dependencies": {
        "projection_search": {"path": str(Path(projection_search.__file__).resolve()),
                               "sha256": _sha(projection_search.__file__)},
        "source_store": {"path": str(Path(source_store.__file__).resolve()),
                         "sha256": _sha(source_store.__file__)},
    }}
    assert stage._checked_numerical_dependencies(spec) == {
        "projection_search": {"path": str(Path(projection_search.__file__).resolve()),
                              "sha256": _sha(projection_search.__file__)},
        "source_store": {"path": str(Path(source_store.__file__).resolve()),
                         "sha256": _sha(source_store.__file__)},
    }
