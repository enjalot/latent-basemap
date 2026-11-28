"""Write an immutable completed-model attestation for inference-only recovery.

This preserves the original failed receipt while binding the frozen full-dose
fit, the unchanged model/checkpoint, and the successful inference recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def make_attestation(failed_receipt: Path, fit_spec_path: Path,
                     fit_binding_path: Path, model_path: Path,
                     checkpoint_path: Path, graph_path: Path,
                     recovery_receipt_path: Path,
                     failed_job_receipt: Path,
                     recovery_job_receipt: Path) -> dict:
    paths = {"fit_spec": fit_spec_path, "fit_binding": fit_binding_path,
             "model": model_path, "checkpoint": checkpoint_path,
             "graph_receipt": graph_path,
             "failed_job_receipt": failed_job_receipt,
             "recovery_job_receipt": recovery_job_receipt}
    failed = json.loads(failed_receipt.read_text())
    fit_spec = json.loads(fit_spec_path.read_text())
    binding = json.loads(fit_binding_path.read_text())
    recovery = json.loads(recovery_receipt_path.read_text())
    failed_job = json.loads(failed_job_receipt.read_text())
    recovery_job = json.loads(recovery_job_receipt.read_text())
    if failed.get("status") != "failed":
        raise ValueError("source fit receipt must retain its failed status")
    if recovery.get("status") != "complete" or recovery.get("completion_kind") != "trained fit inference recovery":
        raise ValueError("recovery receipt is not a successful inference-only recovery")
    failed_link = recovery.get("source_failed_fit_receipt", {})
    if (failed_link.get("path") != str(failed_receipt.resolve())
            or failed_link.get("sha256") != sha(failed_receipt)):
        raise ValueError("recovery receipt does not bind this exact original failed receipt")
    if recovery.get("model_path") != str(model_path.resolve()):
        raise ValueError("recovery receipt points to another model")
    if recovery.get("checkpoint_path") != str(checkpoint_path.resolve()):
        raise ValueError("recovery receipt points to another checkpoint")
    if recovery.get("checkpoint_sha256") != sha(checkpoint_path):
        raise ValueError("terminal checkpoint changed after recovery")
    model_sha = sha(model_path)
    if recovery.get("model_sha256_before") != model_sha or recovery.get("model_sha256_after") != model_sha:
        raise ValueError("model file changed during or after inference recovery")
    if recovery.get("model_state_sha256_before") != recovery.get("model_state_sha256_after"):
        raise ValueError("recovery changed the trained model tensor state")
    if recovery.get("checkpoint_replay_validation") != "model and terminal checkpoint tensor state matched before inference recovery":
        raise ValueError("recovery did not validate the terminal checkpoint against the model")
    if (failed_job.get("status") != "failed"
            or failed_job.get("id") != "openalex-train-2m-native2d-v1"
            or recovery_job.get("status") != "complete"
            or recovery_job.get("id") != "openalex-train-2m-native2d-infer-recovery-v1"):
        raise ValueError("scheduler receipts do not show the expected failed fit and successful recovery")
    updates = int(fit_spec["updates"])
    if (int(recovery.get("successful_updates", -1)) != updates
            or int(recovery.get("target_updates", -1)) != updates
            or int(recovery.get("updates", -1)) != updates):
        raise ValueError("failed fit/recovery does not preserve the complete registered update horizon")
    if recovery.get("binding_sha256") != canonical_sha(binding):
        raise ValueError("recovery binding hash differs from saved fit binding")
    import torch
    from experiments.openalex import native
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    if (payload.get("binding") != binding
            or payload.get("binding_sha256") != canonical_sha(binding)
            or int(payload.get("successful_updates", -1)) != updates
            or int(payload.get("dimension", -1)) != int(fit_spec["dimension"])):
        raise ValueError("saved model payload does not carry the full-dose fit binding")
    model = native.make_model(int(fit_spec["dimension"]), seed=int(binding["model_seed"]))
    model.load_state_dict(payload["model"])
    actual_state_sha = native.state_hash(model)
    if actual_state_sha != recovery.get("model_state_sha256_after"):
        raise ValueError("loaded model tensor state differs from recovery attestation")
    if (recovery.get("role_manifest_id") != fit_spec.get("role_manifest_id")
            or recovery.get("role_manifest_sha256") != fit_spec.get("role_manifest_sha256")
            or recovery.get("graph_receipt_sha256") != sha(graph_path)):
        raise ValueError("recovered model does not match frozen role manifest and graph")
    if binding.get("role_manifest_id") != fit_spec.get("role_manifest_id"):
        raise ValueError("saved fit binding differs from frozen fit specification")
    return {
        "schema": "native-completed-model-attestation-v1", "status": "complete",
        "completion_kind": "full-dose native model with inference-only recovery",
        "dataset": fit_spec["dataset"], "method": f"N{int(fit_spec['dimension'])}",
        "training_rows": int(fit_spec["roles"]["train"]["rows"]),
        "dimension": int(fit_spec["dimension"]), "target_updates": updates,
        "successful_updates": updates,
        "original_fit_receipt": {"path": str(failed_receipt.resolve()), "sha256": sha(failed_receipt),
                                  "status": failed["status"]},
        "recovery_receipt": {"path": str(recovery_receipt_path.resolve()),
                             "sha256": sha(recovery_receipt_path)},
        "artifacts": {name: {"path": str(path.resolve()), "sha256": sha(path)}
                      for name, path in paths.items()},
        "scheduler_attempts": {
            "failed_fit": {"id": failed_job["id"], "status": failed_job["status"],
                           "receipt_sha256": sha(failed_job_receipt)},
            "recovery": {"id": recovery_job["id"], "status": recovery_job["status"],
                         "receipt_sha256": sha(recovery_job_receipt)},
        },
        "binding_sha256": canonical_sha(binding), "model_sha256": model_sha,
        "model_state_sha256": recovery["model_state_sha256_after"],
        "checkpoint_sha256": sha(checkpoint_path),
        "role_manifest_id": fit_spec["role_manifest_id"],
        "role_manifest_path": str(Path(fit_spec["role_manifest_path"]).resolve()),
        "role_manifest_sha256": fit_spec["role_manifest_sha256"],
        "graph_receipt_sha256": sha(graph_path),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Attestation preserves the failed original fit receipt; recovery reran inference only and verified the already-trained full-dose model/checkpoint state.",
    }


def main() -> int:
    p = argparse.ArgumentParser()
    for key in ("failed-receipt", "fit-spec", "fit-binding", "model", "checkpoint",
                "graph-receipt", "recovery-receipt", "failed-job-receipt",
                "recovery-job-receipt", "output"):
        p.add_argument(f"--{key}", required=True, type=Path)
    args = vars(p.parse_args())
    output = args.pop("output")
    attestation = make_attestation(
        failed_receipt=args["failed_receipt"], fit_spec_path=args["fit_spec"],
        fit_binding_path=args["fit_binding"], model_path=args["model"],
        checkpoint_path=args["checkpoint"], graph_path=args["graph_receipt"],
        recovery_receipt_path=args["recovery_receipt"],
        failed_job_receipt=args["failed_job_receipt"],
        recovery_job_receipt=args["recovery_job_receipt"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(attestation, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "complete", "path": str(output), "sha256": sha(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
