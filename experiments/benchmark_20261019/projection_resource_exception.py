"""Validate root-issued, exact-job UMAP insertion resource exceptions.

This module validates only the resource envelope and measured peer receipts.
Callers remain responsible for the full frozen fit, source, role, search,
coordinate, and insertion checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _binding(path: str | Path) -> dict:
    return {"path": str(path), "sha256": _sha(path)}


def verify_projection_resource_exception(
    *,
    root: Path,
    exception_path: Path,
    expected_exception_sha256: str,
    job_path: Path,
    config_path: Path,
    job: dict,
    config: dict,
    dataset: str,
    training_rows: int,
    method: str,
) -> dict:
    """Require an exact root grant and verify all measured peer bindings."""
    root = Path(root).resolve()
    exception_path = Path(exception_path).resolve()
    job_path = Path(job_path).resolve()
    config_path = Path(config_path).resolve()
    assert exception_path == root / "reports" / exception_path.name
    assert _sha(exception_path) == expected_exception_sha256
    grant = _read(exception_path)
    assert grant["schema"] == "manager-exact-projection-resource-exception-v1"
    assert grant["status"] == "authorized" and grant["issued_by"] == "/root"
    assert grant["dataset"] == dataset
    assert grant["training_rows"] == training_rows
    assert grant["method"] == method
    assert grant["target_job"] == _binding(job_path)
    assert grant["target_config"] == _binding(config_path)

    envelope = grant["resource_envelope"]
    assert set(envelope) == {"threads", "memory_gib", "seconds", "disk_gib", "gpu"}
    assert job["threads"] == envelope["threads"]
    assert job["memory_gib"] == envelope["memory_gib"]
    assert job["seconds"] == envelope["seconds"]
    assert job["disk_gib"] == envelope["disk_gib"]
    assert job["gpu"] is envelope["gpu"] is False
    assert job["is_fit"] is False and job["threads"] == 4
    assert config["method"] == method

    peers = grant["measured_peers"]
    assert isinstance(peers, list) and len(peers) >= 1
    checked = []
    seen = set()
    for peer in peers:
        receipt_binding = peer["receipt"]
        scheduler_binding = peer["scheduler_spec"]
        assert set(receipt_binding) == {"path", "sha256"}
        assert set(scheduler_binding) == {"path", "sha256"}
        assert receipt_binding["path"] not in seen
        seen.add(receipt_binding["path"])
        assert _sha(receipt_binding["path"]) == receipt_binding["sha256"]
        assert _sha(scheduler_binding["path"]) == scheduler_binding["sha256"]
        receipt = _read(receipt_binding["path"])
        scheduler = _read(scheduler_binding["path"])
        canonical_spec_sha = hashlib.sha256(
            json.dumps(scheduler, sort_keys=True).encode()
        ).hexdigest()
        assert receipt["status"] == "complete" and receipt["returncode"] == 0
        assert receipt["id"] == scheduler["id"]
        assert receipt["spec_sha256"] == canonical_spec_sha
        assert peer["wall_seconds"] == receipt["wall_seconds"]
        assert peer["peak_sampled_rss_bytes"] == receipt["peak_sampled_rss_bytes"]
        assert peer["wall_seconds"] <= scheduler["seconds"]
        assert scheduler["threads"] == envelope["threads"]
        assert scheduler["memory_gib"] == envelope["memory_gib"]
        assert scheduler["gpu"] is False and scheduler["is_fit"] is False
        checked.append({"receipt": receipt_binding,
                        "scheduler_spec": scheduler_binding,
                        "wall_seconds": receipt["wall_seconds"],
                        "peak_sampled_rss_bytes": receipt["peak_sampled_rss_bytes"]})

    allocation = grant["allocation"]
    assert set(allocation) == {"path", "sha256"}
    assert _sha(allocation["path"]) == allocation["sha256"]
    return {"exception": _binding(exception_path),
            "resource_envelope": envelope,
            "measured_peers": checked,
            "allocation": allocation,
            "verified_exact_target_job_and_config": True}
