"""Attest a full-dose fit whose scheduler expected-output path was misplaced.

This records the completed model chain without editing or replacing the
original scheduler or fit receipts. It is deliberately narrow: the original
fit must report a complete full-dose status and every bound artifact must
hash correctly; the scheduler failure must be solely a missing expected path.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def attest(fit_spec_path: Path, fit_receipt_path: Path,
           scheduler_receipt_path: Path, output_path: Path) -> dict:
    spec, fit, scheduler = map(read, (fit_spec_path, fit_receipt_path,
                                      scheduler_receipt_path))
    fit_spec_path, fit_receipt_path = fit_spec_path.resolve(), fit_receipt_path.resolve()
    scheduler_receipt_path, output_path = scheduler_receipt_path.resolve(), output_path.resolve()
    train_rows = int(spec["roles"]["train"]["rows"])
    if fit.get("status") != "complete" or int(fit.get("rows", -1)) != train_rows:
        raise ValueError("fit receipt is not a complete fit for the staged support")
    if (int(fit.get("successful_updates", -1)) != int(spec["updates"])
            or int(fit.get("target_updates", -1)) != int(spec["updates"])):
        raise ValueError("full frozen training dose was not completed")
    if (fit.get("role_manifest_id") != spec.get("role_manifest_id")
            or fit.get("role_manifest_sha256") != spec.get("role_manifest_sha256")):
        raise ValueError("fit receipt role-manifest identity differs from the staged fit")
    if scheduler.get("status") != "failed" or scheduler.get("returncode") != 0:
        raise ValueError("scheduler receipt is not a clean process with output-path failure")
    if fit_receipt_path.parent.resolve() != Path(spec["output_dir"]).resolve():
        raise ValueError("fit receipt directory differs from the runner output_dir")
    expected = [Path(path).resolve() for path in scheduler.get("expected_outputs", [])]
    actual_complete = fit_receipt_path.parent / "complete.json"
    missing_in_spec = actual_complete.resolve() not in expected
    if not missing_in_spec or not actual_complete.is_file():
        raise ValueError("scheduler and runner output paths do not show the known nesting mismatch")
    reason = str(scheduler.get("reason", ""))
    if "missing_outputs" not in reason:
        raise ValueError("scheduler failure has a cause beyond missing expected output")

    binding_path = fit_receipt_path.parent / "fit_binding.json"
    model_path = Path(fit["model_path"]).resolve()
    checkpoint_path = Path(fit["checkpoint_path"]).resolve()
    for path, key in ((model_path, "model_sha256"),
                      (checkpoint_path, "checkpoint_sha256")):
        if not path.is_file() or sha(path) != fit.get(key):
            raise ValueError(f"fit artifact hash mismatch: {path}")
    binding = read(binding_path)
    binding_sha = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False).encode()).hexdigest()
    if binding_sha != fit.get("binding_sha256"):
        raise ValueError("fit binding does not match the fit receipt")
    if (binding.get("role_manifest_id") != fit.get("role_manifest_id")
            or binding.get("role_manifest_sha256") != fit.get("role_manifest_sha256")
            or int(binding.get("updates", -1)) != int(spec["updates"])):
        raise ValueError("fit binding identity or dose differs from the staged fit")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite recovery attestation: {output_path}")

    result = {
        "schema": "completed-native-fit-output-path-recovery-v1",
        "status": "verified_complete_model_path_recovery",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reason": "scheduler expected-output path omitted the runner's method subdirectory; the unchanged fit receipt reports full-dose completion at the bound runner output_dir",
        "fit": {"spec_path": str(fit_spec_path), "spec_sha256": sha(fit_spec_path),
                "receipt_path": str(fit_receipt_path), "receipt_sha256": sha(fit_receipt_path),
                "binding_path": str(binding_path), "binding_file_sha256": sha(binding_path),
                "binding_sha256": binding_sha,
                "model_path": str(model_path), "model_sha256": sha(model_path),
                "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": sha(checkpoint_path),
                "role_manifest_id": fit["role_manifest_id"],
                "role_manifest_sha256": fit["role_manifest_sha256"],
                "rows": int(fit["rows"]), "dimension": int(fit["dimension"]),
                "successful_updates": int(fit["successful_updates"]),
                "target_updates": int(fit["target_updates"])},
        "scheduler": {"receipt_path": str(scheduler_receipt_path),
                      "receipt_sha256": sha(scheduler_receipt_path),
                      "job_id": scheduler.get("id"), "status": scheduler.get("status"),
                      "returncode": scheduler.get("returncode"),
                      "reason": scheduler.get("reason"),
                      "expected_outputs": [str(path) for path in expected]},
        "runner_output_dir": str(fit_receipt_path.parent),
        "actual_complete_receipt_path": str(actual_complete.resolve()),
        "test_role_read": False,
        "retrained": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-spec", type=Path, required=True)
    parser.add_argument("--fit-receipt", type=Path, required=True)
    parser.add_argument("--scheduler-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(attest(args.fit_spec, args.fit_receipt, args.scheduler_receipt,
                            args.output), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
