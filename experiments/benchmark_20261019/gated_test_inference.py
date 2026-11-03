"""Test-only inference adapters guarded by the manager's sealed-test grant.

Production baseline fitters continue to reject sealed roles.  This module is
the separate, inference-only entrypoint used after model recipes are frozen.
It verifies the grant before it reads the test selector or stable-ID arrays.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode()).hexdigest()


def _validate_native_fit_links(*, spec: dict, fit_receipt: dict,
                               fit_spec: dict, fit_spec_path: Path,
                               fit_binding: dict, model_payload: dict,
                               graph_receipt: dict, graph_receipt_path: Path,
                               role_contract: dict) -> None:
    """Check the saved model, fit config, verified roles and graph are one fit."""
    if fit_receipt.get("status") != "complete":
        raise ValueError("sealed inference requires a completed frozen fit")
    if _sha(fit_spec_path) != spec["fit_spec_sha256"]:
        raise ValueError("gate-bound native fit specification changed")
    if (fit_spec.get("role_manifest_id") != fit_receipt.get("role_manifest_id")
            or fit_spec.get("role_manifest_sha256") != fit_receipt.get("role_manifest_sha256")
            or fit_spec.get("role_manifest_path") != fit_receipt.get("role_manifest_path")):
        raise ValueError("native fit specification and receipt role manifest differ")
    if (fit_spec.get("role_manifest_id") != spec.get("role_manifest_id")
            or fit_spec.get("role_manifest_sha256") != spec.get("role_manifest_sha256")):
        raise ValueError("native fit does not use the authorized role manifest")
    required_contract_keys = {
        "role_manifest_id", "role_manifest_path", "role_manifest_sha256",
        "role_id_file_sha256", "role_id_content_sha256", "role_id_manifest_sha256",
        "role_store_rows_file_sha256", "role_store_rows_content_sha256",
        "role_store_rows_manifest_sha256", "source_vector_store_path",
        "source_vector_store_bytes", "source_vector_store_mtime_ns",
        "source_vector_store_upstream_sha256",
        "source_vector_store_verification_receipt_sha256",
    }
    for stored in (fit_receipt.get("audited_role_contract"),
                   fit_binding.get("audited_role_contract")):
        if not isinstance(stored, dict) or not required_contract_keys.issubset(stored):
            raise ValueError("native model lacks its complete frozen role/source audit contract")
        if any(role_contract.get(key) != value for key, value in stored.items()):
            raise ValueError("native fit role contract differs from verified fit inputs")
    binding_sha = _canonical_sha(fit_binding)
    if (fit_receipt.get("binding_sha256") != binding_sha
            or model_payload.get("binding_sha256") != binding_sha
            or model_payload.get("binding") != fit_binding):
        raise ValueError("native saved-model binding content hash or payload mismatch")
    for name in ("dataset", "dimension", "rows", "role_manifest_id",
                 "role_manifest_path", "role_manifest_sha256",
                 "source_vector_store_identity", "graph_receipt_sha256", "graph_identity"):
        if fit_receipt.get(name) != fit_binding.get(name):
            raise ValueError(f"native fit receipt and model binding disagree on {name}")
    if (fit_spec.get("dataset") != fit_binding.get("dataset")
            or int(fit_spec.get("roles", {}).get("train", {}).get("rows", -1)) != int(fit_binding.get("rows", -2))
            or int(fit_spec.get("dimension", -1)) != int(fit_binding.get("dimension", -2))):
        raise ValueError("native fit specification dimensions differ from the frozen model binding")
    train_role = fit_spec["roles"]["train"]
    train_ids_path = Path(train_role["ids"]).resolve()
    train_ids = np.load(train_ids_path, mmap_mode="r", allow_pickle=False)
    expected_train_identity = {
        "name": "train", "ids_path": str(train_ids_path),
        "ids_sha256": _sha(train_ids_path),
        "ordered_ids_sha256": hashlib.sha256(
            np.ascontiguousarray(train_ids).view(np.uint8)).hexdigest(),
        "rows": int(train_role["rows"]), "id_dtype": str(train_ids.dtype),
        "identity": train_role.get("identity"),
        "role_manifest_id": fit_spec["role_manifest_id"],
    }
    if (fit_binding.get("train_role") != expected_train_identity
            or fit_receipt.get("train_role") != expected_train_identity):
        raise ValueError("native model train-ID binding differs from the frozen fit specification")
    if int(model_payload.get("dimension", -1)) != int(fit_binding["dimension"]):
        raise ValueError("native saved-model dimension differs from its fit binding")
    if spec.get("method") != f"N{int(fit_binding['dimension'])}":
        raise ValueError("native sealed-inference method does not match the frozen model dimension")
    source_inputs = fit_spec.get("inputs", {})
    source_manifest = source_inputs.get("source_vector_store_manifest")
    if (fit_binding.get("source_vector_store_identity")
            != fit_binding.get("audited_role_contract")):
        raise ValueError("native model source/role identity differs from its immutable fit audit")
    if source_manifest is not None:
        expected_source_identity = {
            "vector_manifest_path": str(Path(source_manifest["vector_manifest_path"]).resolve()),
            "vector_manifest_sha256": source_manifest["vector_manifest_sha256"],
            "vector_receipt_path": str(Path(source_manifest["vector_receipt_path"]).resolve()),
            "vector_receipt_sha256": source_manifest["vector_receipt_sha256"],
        }
        if role_contract.get("source_vector_store_identity") != expected_source_identity:
            raise ValueError("native fit sharded-source identity differs from its fit inputs")
    else:
        expected_source_identity = fit_spec.get("source_vector_store_identity", {})
        if (not expected_source_identity
                or str(Path(source_inputs.get("source_vector_store", "")).resolve())
                != str(Path(expected_source_identity.get("path", "")).resolve())
                or role_contract.get("source_vector_store_path") != expected_source_identity.get("path")
                or role_contract.get("source_vector_store_bytes") != expected_source_identity.get("bytes")
                or role_contract.get("source_vector_store_mtime_ns") != expected_source_identity.get("mtime_ns")
                or role_contract.get("source_vector_store_upstream_sha256") != expected_source_identity.get("sha256")
                or role_contract.get("source_vector_store_verification_receipt_sha256")
                   != expected_source_identity.get("verification_receipt_sha256")):
            raise ValueError("native fit source-store identity differs from its verified fit inputs")
    if int(fit_receipt.get("successful_updates", -1)) != int(fit_receipt.get("target_updates", -2)):
        raise ValueError("native fit did not complete its registered update horizon")
    if (int(model_payload.get("successful_updates", -1)) != int(fit_receipt["successful_updates"])
            or int(fit_binding.get("updates", -1)) != int(fit_receipt["target_updates"])):
        raise ValueError("native model update count differs from the completed full-dose fit")
    if (int(fit_spec.get("updates", -1)) != int(fit_receipt["target_updates"])
            or int(fit_spec.get("model_seed", -1)) != int(fit_binding.get("model_seed", -2))
            or int(fit_spec.get("sampler_seed", -1)) != int(fit_binding.get("sampler_seed", -2))):
        raise ValueError("native fit config horizon or seeds differ from the frozen model binding")
    from experiments.openalex import native
    if (fit_binding.get("recipe") != native.CONFIG
            or int(fit_binding.get("batch_size", -1)) != int(native.BATCH)
            or int(fit_binding.get("positive_pairs", -1)) != int(native.POSITIVES)):
        raise ValueError("native fit binding differs from the registered native training recipe")
    if _sha(graph_receipt_path) != fit_binding.get("graph_receipt_sha256"):
        raise ValueError("native model was fitted against a different graph receipt")
    if (graph_receipt.get("status") != "complete"
            or graph_receipt.get("role_identity") != fit_binding.get("graph_identity")
            or fit_receipt.get("graph_identity") != graph_receipt.get("role_identity")):
        raise ValueError("native model graph identity differs from the actual fit graph")
    graph_spec = fit_spec.get("graph", {})
    expected_graph_path = Path(graph_spec.get("directory", "")) / "graph_receipt.json"
    if expected_graph_path.resolve() != graph_receipt_path.resolve():
        raise ValueError("native fit specification points to a different graph receipt")


def authorize_and_load_test_role(spec: dict, *, purpose: str, artifacts: dict[str, str]):
    """Require a valid grant before opening the sealed selector or IDs."""
    from experiments.benchmark_20261019.test_gate import require_test_gate

    role_manifest_path = Path(spec["role_manifest_path"]).resolve()
    if _sha(role_manifest_path) != spec["role_manifest_sha256"]:
        raise ValueError("sealed test role manifest SHA256 mismatch")
    context = spec.get("test_gate_context", {})
    gate_receipt = require_test_gate(
        spec, purpose=purpose, dataset=spec["dataset"],
        role_manifest_path=role_manifest_path, context=context,
        artifacts={name: str(Path(path).resolve()) for name, path in artifacts.items()})

    # The gate checks each array's current file SHA against both the immutable
    # role assignment and grant. Only after that point may the consumer load it.
    manifest = json.loads(role_manifest_path.read_text())
    selector_path = Path(manifest["role_arrays"]["test_queries"])
    ids_path = Path(manifest["role_id_arrays"]["test_queries"])
    if not selector_path.is_absolute():
        selector_path = role_manifest_path.parent / selector_path
    if not ids_path.is_absolute():
        ids_path = role_manifest_path.parent / ids_path
    selector_path = selector_path.resolve()
    ids_path = ids_path.resolve()
    selector = np.load(selector_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if (selector.ndim != 1 or selector.dtype.kind not in "iu"
            or (selector.dtype.kind == "i" and selector.size and int(selector.min()) < 0)):
        raise ValueError("authorized test source selector must be a nonnegative integer vector")
    if (ids.ndim != 1 or ids.shape != selector.shape or ids.dtype.kind not in "iu"
            or (ids.dtype.kind == "u" and ids.size and int(ids.max()) > np.iinfo(np.int64).max)):
        raise ValueError("authorized test stable IDs must align and be int64-representable")
    if len(np.unique(ids)) != len(ids) or len(np.unique(selector)) != len(selector):
        raise ValueError("authorized test stable IDs and source selectors must be unique")
    return {"gate": gate_receipt, "manifest": manifest,
            "selector": selector, "ids": ids,
            "selector_path": selector_path, "ids_path": ids_path}


def run_native_test_inference(spec_path: str) -> dict:
    """Project one authorized test role through a completed native N2/N3 fit."""
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    spec = json.loads(Path(spec_path).resolve().read_text())
    started = time.monotonic()
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"test-inference output directory must be empty: {out}")
    fit_receipt_path = Path(spec["fit_receipt_path"]).resolve()
    fit_spec_path = Path(spec["fit_spec_path"]).resolve()
    model_path = Path(spec["model_path"]).resolve()
    graph_receipt_path = Path(spec["graph_receipt_path"]).resolve()
    recovered = bool(spec.get("completion_attestation_path"))
    completion_attestation_path = (Path(spec["completion_attestation_path"]).resolve()
                                   if recovered else None)
    recovery_receipt_path = (Path(spec["recovery_receipt_path"]).resolve()
                             if recovered else None)
    artifacts = {"fit_receipt": str(fit_receipt_path), "fit_spec": str(fit_spec_path),
                 "model": str(model_path),
                 "graph_receipt": str(graph_receipt_path)}
    if recovered:
        artifacts["completion_attestation"] = str(completion_attestation_path)
        artifacts["recovery_receipt"] = str(recovery_receipt_path)

    # This is the first operation that can read test role arrays or data.
    authorized = authorize_and_load_test_role(spec, purpose="inference", artifacts=artifacts)
    if (_sha(fit_receipt_path) != spec["fit_receipt_sha256"]
            or _sha(fit_spec_path) != spec["fit_spec_sha256"]):
        raise ValueError("gate-bound native fit receipt or specification changed")
    if _sha(model_path) != spec["model_sha256"] or _sha(graph_receipt_path) != spec["graph_receipt_sha256"]:
        raise ValueError("gate-bound model or graph receipt changed")
    original_fit_receipt = json.loads(fit_receipt_path.read_text())
    fit_spec = json.loads(fit_spec_path.read_text())
    recovery_receipt = None
    if recovered:
        if (_sha(completion_attestation_path) != spec["completion_attestation_sha256"]
                or _sha(recovery_receipt_path) != spec["recovery_receipt_sha256"]):
            raise ValueError("gate-bound native recovery attestation or receipt changed")
        attestation = json.loads(completion_attestation_path.read_text())
        recovery_receipt = json.loads(recovery_receipt_path.read_text())
        if attestation.get("status") != "complete" or attestation.get("schema") != "native-completed-model-attestation-v1":
            raise ValueError("native recovery attestation is not a completed-model attestation")
        if attestation.get("original_fit_receipt", {}).get("path") != str(fit_receipt_path):
            raise ValueError("recovery attestation points to a different original fit receipt")
        if attestation["original_fit_receipt"].get("sha256") != _sha(fit_receipt_path):
            raise ValueError("original failed fit receipt differs from recovery attestation")
        if attestation.get("recovery_receipt", {}).get("path") != str(recovery_receipt_path):
            raise ValueError("recovery attestation points to a different inference recovery receipt")
        if attestation["recovery_receipt"].get("sha256") != _sha(recovery_receipt_path):
            raise ValueError("recovery receipt differs from recovery attestation")
        for key, item in attestation.get("artifacts", {}).items():
            path = Path(item.get("path", "")).resolve()
            if not path.is_file() or item.get("sha256") != _sha(path):
                raise ValueError(f"recovery attestation artifact changed: {key}")
        expected_artifacts = {"fit_spec": fit_spec_path, "model": model_path,
                              "graph_receipt": graph_receipt_path,
                              "fit_binding": Path(attestation["artifacts"]["fit_binding"]["path"]).resolve(),
                              "checkpoint": Path(attestation["artifacts"]["checkpoint"]["path"]).resolve(),
                              "failed_job_receipt": Path(attestation["artifacts"]["failed_job_receipt"]["path"]).resolve(),
                              "recovery_job_receipt": Path(attestation["artifacts"]["recovery_job_receipt"]["path"]).resolve()}
        for key, path in expected_artifacts.items():
            item = attestation.get("artifacts", {}).get(key, {})
            if item.get("path") != str(path) or item.get("sha256") != _sha(path):
                raise ValueError(f"recovery attestation {key} binding mismatch")
        failed_job = json.loads(Path(attestation["artifacts"]["failed_job_receipt"]["path"]).read_text())
        recovery_job = json.loads(Path(attestation["artifacts"]["recovery_job_receipt"]["path"]).read_text())
        attempts = attestation.get("scheduler_attempts", {})
        if (failed_job.get("status") != "failed"
                or recovery_job.get("status") != "complete"
                or attempts.get("failed_fit", {}).get("id") != failed_job.get("id")
                or attempts.get("failed_fit", {}).get("status") != "failed"
                or attempts.get("recovery", {}).get("id") != recovery_job.get("id")
                or attempts.get("recovery", {}).get("status") != "complete"
                or attempts.get("failed_fit", {}).get("receipt_sha256") != _sha(Path(attestation["artifacts"]["failed_job_receipt"]["path"]))
                or attempts.get("recovery", {}).get("receipt_sha256") != _sha(Path(attestation["artifacts"]["recovery_job_receipt"]["path"]))):
            raise ValueError("attested scheduler attempt statuses or IDs are invalid")
        if (attestation.get("role_manifest_id") != spec.get("role_manifest_id")
                or attestation.get("role_manifest_sha256") != spec.get("role_manifest_sha256")
                or attestation.get("graph_receipt_sha256") != _sha(graph_receipt_path)):
            raise ValueError("completed-model attestation role or graph differs from test operation")
        if (recovery_receipt.get("status") != "complete"
                or recovery_receipt.get("completion_kind") != "trained fit inference recovery"
                or recovery_receipt.get("source_failed_fit_receipt", {}).get("path") != str(fit_receipt_path)
                or recovery_receipt.get("source_failed_fit_receipt", {}).get("sha256") != _sha(fit_receipt_path)):
            raise ValueError("recovery receipt does not attest the original failed fit")
        if (recovery_receipt.get("model_path") != str(model_path)
                or recovery_receipt.get("model_sha256_before") != _sha(model_path)
                or recovery_receipt.get("model_sha256_after") != _sha(model_path)
                or recovery_receipt.get("model_state_sha256_before") != recovery_receipt.get("model_state_sha256_after")
                or int(recovery_receipt.get("successful_updates", -1)) != int(recovery_receipt.get("target_updates", -2))):
            raise ValueError("recovered model state or full-dose update count is not stable")
        if (int(recovery_receipt.get("target_updates", -1)) != int(fit_spec.get("updates", -2))
                or recovery_receipt.get("binding_sha256") != _canonical_sha(json.loads(Path(attestation["artifacts"]["fit_binding"]["path"]).read_text()))):
            raise ValueError("recovery receipt differs from the frozen fit horizon or binding")
        if (attestation.get("model_state_sha256") != recovery_receipt.get("model_state_sha256_after")
                or attestation.get("model_sha256") != _sha(model_path)):
            raise ValueError("completed-model attestation state differs from recovered model")
        # The original failure is preserved as an immutable input. Only after
        # validating the complete recovery chain do we use its recovery receipt
        # as the completed-fit evidence consumed by the common link auditor.
        fit_receipt = dict(recovery_receipt)
        fit_receipt["model_path"] = str(model_path)
        fit_receipt["model_sha256"] = _sha(model_path)
        fit_receipt["model_state_sha256"] = recovery_receipt["model_state_sha256_after"]
        fit_receipt["graph_identity"] = recovery_receipt["graph_identity"]
        fit_receipt["source_vector_store_identity"] = recovery_receipt["source_vector_store_identity"]
        fit_receipt["train_role"] = json.loads(Path(attestation["artifacts"]["fit_binding"]["path"]).read_text())["train_role"]
        fit_receipt["audited_role_contract"] = recovery_receipt["audited_role_contract"]
        fit_receipt["binding_sha256"] = recovery_receipt["binding_sha256"]
        fit_receipt["recipe"] = recovery_receipt["recipe"]
        fit_receipt["batch_size"] = recovery_receipt["batch_size"]
        fit_receipt["positive_pairs"] = recovery_receipt["positive_pairs"]
        fit_receipt["updates"] = recovery_receipt["updates"]
        fit_receipt["model_seed"] = recovery_receipt["model_seed"]
        fit_receipt["sampler_seed"] = recovery_receipt["sampler_seed"]
        fit_receipt["dimension"] = recovery_receipt["dimension"]
        fit_receipt["dataset"] = recovery_receipt["dataset"]
        fit_receipt["role_manifest_path"] = recovery_receipt["role_manifest_path"]
        fit_receipt["role_manifest_sha256"] = recovery_receipt["role_manifest_sha256"]
        fit_receipt["role_manifest_id"] = recovery_receipt["role_manifest_id"]
        fit_receipt["rows"] = recovery_receipt["rows"]
        fit_receipt["target_updates"] = recovery_receipt["target_updates"]
        fit_receipt["successful_updates"] = recovery_receipt["successful_updates"]
    else:
        fit_receipt = original_fit_receipt
    if (Path(fit_receipt.get("model_path", "")).resolve() != model_path
            or fit_receipt.get("model_sha256") != spec["model_sha256"]):
        raise ValueError("native completed fit receipt points to a different saved model")
    registered_batch = int(fit_spec.get("inference_batch_size", -1))
    requested_batch = int(spec.get("inference_batch_size", registered_batch))
    if registered_batch <= 0 or requested_batch != registered_batch:
        raise ValueError("native inference batch size differs from the frozen fit recipe")
    expected_context = {"method": spec.get("method"),
                        "training_size": int(fit_receipt["rows"])}
    if spec.get("test_gate_context") != expected_context:
        raise ValueError("test gate context does not match the completed model")
    import torch
    from experiments.benchmark_20261019.native_fit import audit_spec_contract, normalized
    from experiments.benchmark_20261019.source_store import open_verified_store
    from experiments.openalex import native

    if fit_receipt.get("role_manifest_path") != str(Path(spec["role_manifest_path"]).resolve()):
        raise ValueError("native fit receipt points to a different role manifest")
    role_contract = audit_spec_contract(fit_spec)
    graph = json.loads(graph_receipt_path.read_text())
    model_payload = torch.load(model_path, map_location="cpu", weights_only=False)
    fit_binding = model_payload.get("binding")
    if not isinstance(fit_binding, dict):
        raise ValueError("native saved model has no immutable fit binding")
    _validate_native_fit_links(spec=spec, fit_receipt=fit_receipt,
                               fit_spec=fit_spec, fit_spec_path=fit_spec_path,
                               fit_binding=fit_binding, model_payload=model_payload,
                               graph_receipt=graph, graph_receipt_path=graph_receipt_path,
                               role_contract=role_contract)
    if not graph.get("exact_sample_audit", {}).get("gate", {}).get("passed"):
        raise ValueError("frozen model graph receipt is not qualified")
    source_spec = fit_spec["inputs"].get("source_vector_store_manifest")
    if source_spec is None:
        # The source manifest carries the registered shape/dtype/preprocessing;
        # the fit spec carries the independently verified file identity. Reuse
        # both contracts, then compare the opened store identity below.
        source_spec = dict(authorized["manifest"]["source"])
        source_spec["source_store_identity"] = fit_spec["source_vector_store_identity"]
    source = open_verified_store(source_spec)
    if source.identity != role_contract.get("source_vector_store_identity"):
        source.close()
        raise ValueError("opened source store identity differs from the frozen fit contract")
    try:
        selector = authorized["selector"]
        ids = authorized["ids"]
        if selector.size and int(selector.max()) >= len(source):
            raise ValueError("authorized test selector exceeds the verified source store")
        dimension = int(model_payload["dimension"])
        torch.set_num_threads(int(spec.get("torch_threads", 4)))
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = native.make_model(dimension, seed=int(model_payload["binding"]["model_seed"]))
        model.load_state_dict(model_payload["model"])
        model.eval().cuda()
        state_before = native.state_hash(model)
        if fit_receipt.get("model_state_sha256") != state_before:
            raise ValueError("native model weights differ from the completed fit receipt")
        out.mkdir(parents=True, exist_ok=True)
        rows = len(ids)
        order = np.argsort(selector, kind="stable").astype(np.int64)
        coords_path = out / "test_queries.coords.f32.npy"
        coords = np.lib.format.open_memmap(coords_path, mode="w+", dtype="<f4",
                                           shape=(rows, dimension))
        batch = int(spec.get("inference_batch_size", 8192))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for start in range(0, rows, batch):
                end = min(start + batch, rows)
                out_rows = order[start:end]
                vectors = source.read_rows(selector[out_rows], dtype=np.float32)
                block = normalized(vectors)
                projected = model(torch.from_numpy(block).cuda()).float().cpu().numpy()
                if not np.isfinite(projected).all():
                    raise ValueError("native test inference produced nonfinite coordinates")
                coords[out_rows] = projected
                source.release()
                require_active_lease()
        coords.flush()
        if native.state_hash(model) != state_before or _sha(model_path) != spec["model_sha256"]:
            raise RuntimeError("sealed inference changed frozen model weights")
        receipt = {
            "status": "complete", "purpose": "inference", "dataset": spec["dataset"],
            "method": spec["method"], "method_id": spec.get("method_id", spec["method"]),
            "dimension": dimension,
            "training_size": fit_receipt["rows"],
            "training_rows": fit_receipt["rows"], "train_rows": fit_receipt["rows"],
            "successful_updates": fit_receipt["successful_updates"],
            "test_gate": authorized["gate"],
            "test_selector_path": str(authorized["selector_path"]),
            "test_selector_sha256": _sha(authorized["selector_path"]),
            "test_ids_path": str(authorized["ids_path"]),
            "test_ids_sha256": _sha(authorized["ids_path"]),
            "source_identity": source.identity,
            "model_path": str(model_path), "model_sha256": spec["model_sha256"],
            "model_state_sha256": state_before,
            "coordinates": {"path": str(coords_path), "sha256": _sha(coords_path),
                            "shape": list(coords.shape), "dtype": "float32"},
            "inference_roles": {"test_queries": {
                "coordinates": {"path": str(coords_path), "sha256": _sha(coords_path),
                                "shape": list(coords.shape), "dtype": "float32"},
                "ids_path": str(authorized["ids_path"]),
                "ids_sha256": _sha(authorized["ids_path"]),
                "rows": rows,
            }},
            "selector_read_order_sha256": hashlib.sha256(np.ascontiguousarray(order).view(np.uint8)).hexdigest(),
            "compute_precision": "CUDA FP16 autocast; stored coordinates float32",
            "elapsed_seconds": time.monotonic() - started,
            "gpu_lease_controller_id": lease.get("controller_id"),
        }
        (out / "complete.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        return receipt
    finally:
        source.close()


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} SPEC.json")
    result = run_native_test_inference(sys.argv[1])
    print(json.dumps({key: result.get(key) for key in
                      ("status", "dataset", "method", "training_size", "elapsed_seconds")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
