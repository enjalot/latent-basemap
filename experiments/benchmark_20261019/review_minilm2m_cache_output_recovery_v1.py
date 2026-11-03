"""Independently verify retained MiniLM 2M cached-search outputs.

This is an output audit for one already-run public search. It never launches
the producer, creates a wrapper receipt, or changes the failed scheduler
record. Array payloads are hashed and checked through bounded mmap windows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TRAIN_ROWS = 2_000_000
ROLE_ROWS = {"dev_queries": 4096, "ref_heldout": 1_000_000, "projection": 4_000_000}
K_RETURNED = 15
BLOCK_ROWS = 65_536


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _binding(record: dict) -> None:
    path = Path(record["path"]).resolve()
    if not path.is_file() or _sha(path) != record["sha256"]:
        raise ValueError(f"input binding mismatch: {path}")


def _finite_or_index(path: Path, *, shape: tuple[int, ...], dtype: str,
                     upper: int | None = None, permutation: bool = False) -> dict:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if tuple(arr.shape) != shape or arr.dtype.str != dtype:
        raise ValueError(f"array header mismatch for {path.name}: {arr.shape}/{arr.dtype.str}")
    if arr.dtype.kind == "f":
        for start in range(0, arr.shape[0], BLOCK_ROWS):
            if not np.isfinite(arr[start:start + BLOCK_ROWS]).all():
                raise ValueError(f"non-finite values in {path.name}")
    elif upper is not None:
        seen = np.zeros(shape[0], dtype=np.bool_) if permutation else None
        for start in range(0, arr.shape[0], BLOCK_ROWS):
            block = np.asarray(arr[start:start + BLOCK_ROWS])
            if block.size and (int(block.min()) < 0 or int(block.max()) >= upper):
                raise ValueError(f"index outside [0,{upper}) in {path.name}")
            if seen is not None:
                if np.unique(block).size != block.size or seen[block].any():
                    raise ValueError(f"read order is not a permutation in {path.name}")
                seen[block] = True
        if seen is not None and not seen.all():
            raise ValueError(f"read order has missing rows in {path.name}")
    return {"shape": list(arr.shape), "dtype": arr.dtype.str, "bytes": path.stat().st_size}


def _artifact_records(receipt: dict) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for item in receipt.get("artifacts", {}).values():
        records[item["path"]] = item
    for role in receipt.get("query_results", {}).values():
        for item in role.get("artifacts", {}).values():
            if item["path"] in records:
                raise ValueError("duplicate artifact path in producer receipt")
            records[item["path"]] = item
    return records


def _snapshot_files(snapshot_binding: dict) -> dict:
    snapshot_path = Path(snapshot_binding["path"]).resolve()
    snap = _read(snapshot_path)
    files = snap.get("files")
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if identity != snapshot_binding.get("identity_sha256") or snap.get("identity_sha256") != identity:
        raise ValueError(f"snapshot identity mismatch: {snapshot_path}")
    return files


def _validate_scheduler_binding(admitted_job: dict, scheduler_spec_path: Path,
                               scheduler_spec: dict) -> None:
    """Admission may point to a staged spec; execution must use canonical copy."""
    staged = Path(admitted_job["path"]).resolve()
    canonical = scheduler_spec_path.resolve()
    if _sha(staged) != admitted_job["sha256"]:
        raise ValueError("admitted staged scheduler spec hash changed")
    staged_spec = _read(staged)
    if staged_spec != scheduler_spec or _sha(staged) != _sha(canonical):
        raise ValueError("staged and canonical scheduler specs are not byte-identical")


def _validate_output_location(expected_outputs: list[str], expected_reason: str,
                              producer_dir: Path, actual_wrapper_path: Path,
                              search_path: Path) -> dict:
    expected = [Path(x).resolve() for x in expected_outputs]
    if (len(expected) != 2 or expected.count(search_path.resolve()) != 1
            or any(p.parent != producer_dir.resolve() for p in expected)):
        raise ValueError("scheduler expected-output list is not the exact two-file producer contract")
    missing = [p for p in expected if not p.exists()]
    if len(missing) != 1 or missing[0].name != "wrapper_receipt.json":
        raise ValueError("scheduler is missing outputs beyond the single wrapper receipt")
    if missing[0] != producer_dir.resolve() / "wrapper_receipt.json":
        raise ValueError("missing wrapper path is not the producer-directory path")
    if actual_wrapper_path.resolve() == missing[0] or not actual_wrapper_path.is_file():
        raise ValueError("configured wrapper receipt path is missing or aliases the wrong path")
    if expected_reason != f"exit_code=0, missing_outputs={[str(missing[0])]!r}":
        raise ValueError("scheduler failure reason differs from the sole missing wrapper output")
    return {"path": str(missing[0]), "sha256": None}


def _validate_producer_identity(wrapper_producer: dict, wrapper_config_producer: dict,
                                producer_spec_path: Path, producer_spec_sha: str,
                                search_path: Path, search_sha: str) -> None:
    for key in ("module", "path", "sha256"):
        if wrapper_producer.get(key) != wrapper_config_producer.get(key):
            raise ValueError(f"wrapper receipt producer {key} differs from wrapper config")
    if (Path(wrapper_producer.get("spec_path", "")).resolve() != producer_spec_path.resolve()
            or wrapper_producer.get("spec_sha256") != producer_spec_sha
            or Path(wrapper_producer.get("search_receipt_path", "")).resolve() != search_path.resolve()
            or wrapper_producer.get("search_receipt_sha256") != search_sha):
        raise ValueError("wrapper receipt producer execution/spec/search binding differs")


def review(packet_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError(f"review output already exists: {output_path}")
    packet = _read(packet_path)
    if packet.get("schema") != "minilm2m-cache-output-recovery-review-packet-v1":
        raise ValueError("unexpected output-recovery packet schema")
    for name in ("scheduler_spec", "scheduler_receipt", "old_cache_admission", "wrapper_spec",
                 "producer_spec", "wrapper_receipt", "role_manifest", "role_audit",
                 "stage_receipt", "cache_review", "reviewer_implementation"):
        _binding(packet[name])
    if Path(packet["reviewer_implementation"]["path"]).resolve() != Path(__file__).resolve():
        raise ValueError("reviewer packet binds a different implementation")

    sched_spec_path = Path(packet["scheduler_spec"]["path"]).resolve()
    scheduler_spec = _read(sched_spec_path)
    scheduler_receipt = _read(Path(packet["scheduler_receipt"]["path"]))
    if Path(packet["scheduler_receipt"]["path"]).resolve() != sched_spec_path.parent / "receipt.json":
        raise ValueError("scheduler receipt is not canonical for the selected job")
    if scheduler_spec["id"] != scheduler_receipt["id"]:
        raise ValueError("scheduler ID differs from canonical spec")
    spec_digest = hashlib.sha256(json.dumps(scheduler_spec, sort_keys=True).encode()).hexdigest()
    if spec_digest != scheduler_receipt.get("spec_sha256"):
        raise ValueError("scheduler canonical spec digest mismatch")
    if (scheduler_receipt.get("status") != "failed" or scheduler_receipt.get("returncode") != 0
            or scheduler_receipt.get("reason") != packet["expected_scheduler_failure_reason"]):
        raise ValueError("scheduler failure is not the specifically retained missing-output case")
    if scheduler_spec.get("expected_outputs") != scheduler_receipt.get("expected_outputs"):
        raise ValueError("scheduler outputs differ from canonical job spec")
    if packet["expected_scheduler_failure_reason"].count("wrapper_receipt.json") != 1:
        raise ValueError("failure reason does not identify only the mislocated wrapper receipt")

    admission = _read(Path(packet["old_cache_admission"]["path"]))
    wrapper_spec_path = Path(packet["wrapper_spec"]["path"]).resolve()
    wrapper_spec = _read(wrapper_spec_path)
    if (admission.get("status") != "admitted" or admission.get("failures")
            or admission.get("wrapper_spec") != packet["wrapper_spec"]):
        raise ValueError("prior admission does not bind this exact wrapper spec and job")
    _validate_scheduler_binding(admission["wrapper_job"], sched_spec_path, scheduler_spec)
    if admission.get("test_role_values_read") is not False:
        raise ValueError("cache admission allowed sealed role values")
    if (admission.get("cache_review") != packet["cache_review"]
            or admission.get("stage_receipt") != packet["stage_receipt"]):
        raise ValueError("prior cache admission differs from the exact cache review/stage bindings")
    if Path(scheduler_spec["argv"][-1]).resolve() != wrapper_spec_path:
        raise ValueError("canonical scheduler argv differs from the admitted wrapper spec")
    producer_record = packet["producer_spec"]
    producer_spec_path = Path(producer_record["path"]).resolve()
    producer_spec = _read(producer_spec_path)
    if wrapper_spec.get("producer_spec") != {
            "path": str(producer_spec_path), "sha256": producer_record["sha256"],
            "derived_from_path": wrapper_spec["producer_spec"]["derived_from_path"],
            "derived_from_sha256": wrapper_spec["producer_spec"]["derived_from_sha256"]}:
        raise ValueError("wrapper config does not bind the reviewed producer config")
    base_spec_path = Path(wrapper_spec["producer_spec"]["derived_from_path"]).resolve()
    base_spec = _read(base_spec_path)
    base_sha = _sha(base_spec_path)
    if (wrapper_spec["producer_spec"].get("derived_from_sha256") != base_sha
            or admission.get("base_spec") != {"path": str(base_spec_path), "sha256": base_sha}):
        raise ValueError("derived base-search config differs from the admitted direct-search spec")
    expected_producer = dict(base_spec)
    expected_producer["output_dir"] = producer_spec.get("output_dir")
    if producer_spec != expected_producer:
        raise ValueError("derived producer config changed fields beyond output_dir")
    if (producer_spec.get("dataset") != "minilm-mix-rowwise-2m-59dbe0122f-source-search-direct-v2"
            or producer_spec.get("candidate_count") != 128
            or producer_spec.get("role_manifest_id") != "59dbe0122f60b0f7caef1b21198eb94359b954cb02a24bab5827e62faf16b5a4"):
        raise ValueError("producer does not bind audited MiniLM v5 roles")
    if producer_spec["roles"]["train"]["rows"] != TRAIN_ROWS:
        raise ValueError("producer training reference is not 2M")
    if producer_spec.get("query_roles") != ["dev_queries", "ref_heldout", "projection"]:
        raise ValueError("producer public role order differs")
    if "test_queries" in producer_spec.get("roles", {}):
        raise ValueError("producer config includes sealed test rows")

    wrapper_receipt_path = Path(packet["wrapper_receipt"]["path"]).resolve()
    if Path(wrapper_spec["receipt_path"]).resolve() != wrapper_receipt_path:
        raise ValueError("actual wrapper receipt path differs from exact wrapper config")
    if not wrapper_receipt_path.is_file():
        raise FileNotFoundError("wrapper config receipt_path does not exist")
    wrapper_receipt = _read(wrapper_receipt_path)
    search_path = Path(producer_spec["output_dir"]).resolve() / "search_receipt.json"
    search_path_record = Path(packet["search_receipt"]["path"]).resolve()
    _binding(packet["search_receipt"])
    if search_path != search_path_record:
        raise ValueError("search receipt is not at the bound producer output path")
    search_receipt = _read(search_path)
    expected_wrapper_output = _validate_output_location(
        scheduler_spec["expected_outputs"], scheduler_receipt["reason"],
        Path(producer_spec["output_dir"]), wrapper_receipt_path, search_path)
    if (wrapper_receipt.get("status") != "complete" or wrapper_receipt.get("producer_status") != "complete"
            or search_receipt.get("status") != "complete"):
        raise ValueError("producer and wrapper receipts are not both complete")
    if (search_receipt.get("dataset") != producer_spec["dataset"]
            or search_receipt.get("code_sha256") != wrapper_spec["producer"]["sha256"]
            or search_receipt.get("role_manifest_id") != producer_spec["role_manifest_id"]
            or search_receipt.get("role_manifest_sha256") != producer_spec["role_manifest_sha256"]
            or search_receipt.get("reference_rows") != TRAIN_ROWS):
        raise ValueError("producer search receipt differs from its exact frozen config/role identity")
    if wrapper_receipt.get("schema") != "benchmark-verified-read-cache-execution-v2":
        raise ValueError("unexpected wrapper execution receipt schema")
    if wrapper_receipt.get("wrapper_spec") != packet["wrapper_spec"]:
        raise ValueError("wrapper receipt does not bind exact wrapper config")
    if (tuple(wrapper_receipt.get("source_identity", {}).get("shape", [])) != (405_547_778, 384)
            or wrapper_receipt.get("source_identity", {}).get("dtype") != "<f4"
            or search_receipt.get("dimensions") != 384):
        raise ValueError("wrapper/search identity dimension or source dtype differs from MiniLM source")
    for receipt_key, spec_key in (("wrapper_implementation", "implementation"),
                                  ("source_store_implementation", "source_store_implementation"),
                                  ("cache_verifier", "cache_verifier")):
        if wrapper_receipt.get(receipt_key) != wrapper_spec.get(spec_key):
            raise ValueError(f"wrapper receipt differs from wrapper config: {receipt_key}")
    _validate_producer_identity(wrapper_receipt.get("producer", {}), wrapper_spec.get("producer", {}),
                                producer_spec_path, producer_record["sha256"], search_path, _sha(search_path))
    if wrapper_receipt.get("producer_status") != search_receipt.get("status"):
        raise ValueError("wrapper and producer status differ")
    if wrapper_receipt.get("cache_review") != wrapper_spec.get("cache"):
        raise ValueError("wrapper does not bind the reviewed cache bundle")
    if (wrapper_spec["cache"].get("manager_review_path") != packet["cache_review"]["path"]
            or wrapper_spec["cache"].get("manager_review_sha256") != packet["cache_review"]["sha256"]
            or wrapper_spec["cache"].get("stage_receipt_path") != packet["stage_receipt"]["path"]
            or wrapper_spec["cache"].get("stage_receipt_sha256") != packet["stage_receipt"]["sha256"]):
        raise ValueError("wrapper config cache review/stage bindings differ from packet")
    if wrapper_receipt.get("stage_receipt") != {
            "path": wrapper_spec["cache"]["stage_receipt_path"],
            "sha256": wrapper_spec["cache"]["stage_receipt_sha256"]}:
        raise ValueError("wrapper does not bind the cache staging receipt")
    if wrapper_receipt.get("role_bindings") is None:
        raise ValueError("wrapper receipt lacks role bindings")
    manifest_path = Path(packet["role_manifest"]["path"]).resolve()
    role_manifest = _read(manifest_path)
    audited_roles = {"dev_queries": "dev_queries", "ref_heldout": "ref_heldout",
                     "proj_4m": "proj_4m"}
    if set(wrapper_receipt["role_bindings"]) != set(audited_roles):
        raise ValueError("wrapper bindings do not contain exactly three public cached roles")
    for cache_name, manifest_role in audited_roles.items():
        bound = wrapper_receipt["role_bindings"][cache_name]
        expected_n = ROLE_ROWS["projection" if cache_name == "proj_4m" else cache_name]
        expected_selector = (manifest_path.parent / role_manifest["role_arrays"][manifest_role]).resolve()
        if (bound.get("requested_rows") != expected_n or bound.get("rows") != expected_n
                or bound.get("shape") != [expected_n, 384] or bound.get("dtype") != "<f4"
                or Path(bound.get("selector_path", "")).resolve() != expected_selector):
            raise ValueError(f"wrapper role binding differs from audited source role: {cache_name}")
        expected_vectors = Path(packet["stage_receipt"]["path"]).parent / f"{cache_name}.vectors.npy"
        if Path(bound.get("vectors_path", "")).resolve() != expected_vectors.resolve():
            raise ValueError(f"wrapper role cache path differs: {cache_name}")
        if Path(bound.get("row_digests_path", "")).resolve() != (
                expected_vectors.parent / f"{cache_name}.row_digests.v16.npy").resolve():
            raise ValueError(f"wrapper row-digest path differs: {cache_name}")
    expected_source = producer_spec["inputs"]["source_vector_store_manifest"]
    if wrapper_receipt.get("source_identity") != expected_source:
        raise ValueError("wrapper source identity differs from the executed producer config")
    if wrapper_receipt.get("source_calls") != {
            "open_calls": 2, "read_calls": 39479, "requested_rows": 5_004_480}:
        raise ValueError("wrapper source-read counters differ from executed public role workload")

    role_audit = _read(Path(packet["role_audit"]["path"]))
    stage_receipt = _read(Path(packet["stage_receipt"]["path"]))
    cache_review = _read(Path(packet["cache_review"]["path"]))
    if (role_manifest.get("manifest_id") != producer_spec["role_manifest_id"]
            or role_audit.get("status") != "passed" or role_audit.get("failures")
            or role_audit.get("manifest_sha256") != packet["role_manifest"]["sha256"]):
        raise ValueError("role manifest/audit binding did not pass")
    if stage_receipt.get("status") != "complete" or cache_review.get("status") != "passed":
        raise ValueError("public cache stage/review is incomplete")
    if (wrapper_receipt.get("cache_review") != packet["cache_review"]
            and (wrapper_receipt.get("cache_review", {}).get("manager_review_path") != packet["cache_review"]["path"]
                 or wrapper_receipt.get("cache_review", {}).get("manager_review_sha256") != packet["cache_review"]["sha256"])):
        raise ValueError("wrapper cache review identity mismatch")
    if wrapper_receipt.get("stage_receipt", {}).get("path") != packet["stage_receipt"]["path"]:
        raise ValueError("wrapper stage receipt path mismatch")

    # Verify the exact producer output set and every declared artifact digest.
    output_dir = Path(producer_spec["output_dir"]).resolve()
    declared = _artifact_records(search_receipt)
    actual_npy = {str(p.resolve()) for p in output_dir.glob("*.npy")}
    declared_paths = {str(Path(p).resolve()) for p in declared}
    if actual_npy != declared_paths:
        raise ValueError("producer .npy inventory differs from the complete receipt artifact inventory")
    role_audits = search_receipt["query_results"]
    checked_arrays = []
    artifact_index = {}
    for path_string, record in sorted(declared.items()):
        path = Path(path_string).resolve()
        if not path.is_file() or path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"artifact missing or byte-count mismatch: {path}")
        digest = _sha(path)
        if digest != record["sha256"]:
            raise ValueError(f"artifact SHA mismatch: {path}")
        artifact_index[str(path)] = {"bytes": path.stat().st_size, "sha256": digest}
        name = path.name
        if name == "reference_read_order.npy":
            array_info = _finite_or_index(path, shape=(TRAIN_ROWS,), dtype="<i8",
                                          upper=TRAIN_ROWS, permutation=True)
        else:
            role_prefix, suffix = name.split(".", 1)
            role = "projection" if role_prefix == "projection" else role_prefix
            if role not in ROLE_ROWS:
                raise ValueError(f"unexpected artifact role {role}")
            n = ROLE_ROWS[role]
            if suffix == "audit_query_rows.npy":
                array_info = _finite_or_index(path, shape=(128,), dtype="<i4", upper=n)
            elif suffix == "read_order.npy":
                array_info = _finite_or_index(path, shape=(n,), dtype="<i8", upper=n, permutation=True)
            elif suffix == "nearest_indices.npy":
                array_info = _finite_or_index(path, shape=(n, K_RETURNED), dtype="<i4", upper=TRAIN_ROWS)
            elif suffix == "cosine_similarities.npy":
                array_info = _finite_or_index(path, shape=(n, K_RETURNED), dtype="<f4")
            else:
                raise ValueError(f"unexpected producer artifact filename: {name}")
        checked_arrays.append({"path": str(path), "sha256": digest, **array_info})

    checked_arrays.append({"path": str(search_path), "sha256": _sha(search_path),
                           "bytes": search_path.stat().st_size, "kind": "producer_search_receipt"})

    for role, n in ROLE_ROWS.items():
        record = role_audits[role]
        if record["query_rows"] != n or record["exact_sample_audit"]["queries"] != 128:
            raise ValueError(f"query row count/audit count mismatch for {role}")
        audit = record["exact_sample_audit"]
        gate = audit.get("gate", {})
        if (audit.get("method") != "exhaustive FP32 cosine against complete frozen reference support"
                or gate.get("passed") is not True
                or audit.get("mean_recall_at_15", -1) < 0.95
                or audit.get("p10_recall_at_15", -1) < 0.9
                or gate.get("mean_minimum") != 0.95 or gate.get("p10_minimum") != 0.9):
            raise ValueError(f"full-reference audit gate did not pass for {role}")
        qrows = np.load(record["artifacts"]["audit_query_rows"]["path"], mmap_mode="r", allow_pickle=False)
        if qrows.shape != (128,) or qrows.dtype.str != "<i4" or np.unique(qrows).size != 128:
            raise ValueError(f"sample audit query selectors invalid for {role}")

    # The scheduler retained full source snapshots. Verify every execution
    # dependency against both snapshots, current files, and content-addressed
    # retained objects; unrelated concurrent edits remain untouched.
    repo = Path(__file__).resolve().parents[2]
    before = _snapshot_files(scheduler_receipt["source_snapshot_before"])
    after = _snapshot_files(scheduler_receipt["source_snapshot_after"])
    used = [wrapper_spec[k] for k in ("implementation", "producer", "source_store_implementation",
                                      "cache_verifier", "cache_facade", "projection_search_implementation")]
    used += [{"path": wrapper_spec["cache"]["stage_implementation_path"],
              "sha256": wrapper_spec["cache"]["stage_implementation_sha256"]}]
    used.append({"path": str(repo / "experiments/benchmark_20261019/native_fit.py"),
                 "sha256": "3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a"})
    source_bindings = []
    for item in used:
        path = Path(item["path"]).resolve()
        rel = path.relative_to(repo).as_posix()
        expected = item["sha256"]
        if before.get(rel) != expected or after.get(rel) != expected or _sha(path) != expected:
            raise ValueError(f"used source changed across execution: {rel}")
        obj = Path(packet["campaign_root"]) / "code" / "objects" / expected
        if not obj.is_file() or _sha(obj) != expected:
            raise ValueError(f"retained source object missing or corrupt: {rel}")
        source_bindings.append({"path": str(path), "sha256": expected})

    result = {
        "schema": "manager-minilm2m-cache-output-recovery-review-v1",
        "status": "passed",
        "failures": [],
        "failed_scheduler_receipt": packet["scheduler_receipt"],
        "failed_scheduler_spec": packet["scheduler_spec"],
        "actual_wrapper_receipt": {"path": str(wrapper_receipt_path), "sha256": _sha(wrapper_receipt_path)},
        "producer_search_receipt": {"path": str(search_path), "sha256": _sha(search_path)},
        "cache_admission_v4": packet["old_cache_admission"],
        "source_snapshot_before": scheduler_receipt["source_snapshot_before"],
        "source_snapshot_after": scheduler_receipt["source_snapshot_after"],
        "verified_output_artifacts": checked_arrays,
        "packet": {"path": str(packet_path.resolve()), "sha256": _sha(packet_path.resolve())},
        "scheduler_spec": {"path": str(sched_spec_path), "sha256": _sha(sched_spec_path)},
        "scheduler_receipt": {"path": str(Path(packet["scheduler_receipt"]["path"]).resolve()),
                              "sha256": _sha(Path(packet["scheduler_receipt"]["path"]).resolve()),
                              "status": scheduler_receipt["status"], "reason": scheduler_receipt["reason"],
                              "returncode": scheduler_receipt["returncode"],
                              "wall_seconds": scheduler_receipt["wall_seconds"],
                              "gpu_stage_seconds": scheduler_receipt["gpu_stage_seconds"],
                              "cpu_seconds": scheduler_receipt["cpu_seconds"],
                              "peak_sampled_rss_bytes": scheduler_receipt["peak_sampled_rss_bytes"],
                              "peak_sampled_vram_bytes": scheduler_receipt["peak_sampled_vram_bytes"]},
        "scheduler_failure_preserved": True,
        "scheduler_expected_outputs": scheduler_spec["expected_outputs"],
        "failure_interpretation": "Scheduler marked failed solely because it expected wrapper_receipt.json under producer/, while the exact wrapper config receipt_path is the existing parent-directory wrapper_receipt.json. Producer and wrapper both report complete; original failed status and all charged GPU time are retained.",
        "old_cache_admission": packet["old_cache_admission"],
        "wrapper_spec": packet["wrapper_spec"],
        "producer_spec": packet["producer_spec"],
        "wrapper_receipt": {"path": str(wrapper_receipt_path), "sha256": _sha(wrapper_receipt_path)},
        "search_receipt": {"path": str(search_path), "sha256": _sha(search_path)},
        "role_manifest": packet["role_manifest"], "role_audit": packet["role_audit"],
        "stage_receipt": packet["stage_receipt"], "cache_review": packet["cache_review"],
        "training_rows": TRAIN_ROWS, "reference_rows": search_receipt["reference_rows"],
        "role_rows": ROLE_ROWS, "topk_returned": K_RETURNED, "candidate_count": producer_spec["candidate_count"],
        "full_reference_audit": {role: role_audits[role]["exact_sample_audit"] for role in ROLE_ROWS},
        "wrapper_receipt_location_mismatch": {
            "scheduler_expected": scheduler_spec["expected_outputs"][1],
            "wrapper_config_receipt_path": str(wrapper_receipt_path),
            "scheduler_expected_exists": Path(scheduler_spec["expected_outputs"][1]).exists(),
            "configured_receipt_exists": wrapper_receipt_path.is_file()},
        "expected_wrapper_output": expected_wrapper_output,
        "producer_output_dir": str(output_dir),
        "verified_artifact_count": len(checked_arrays),
        "artifact_hashes": artifact_index,
        "unchanged_execution_sources": source_bindings,
        "before_snapshot": scheduler_receipt["source_snapshot_before"],
        "after_snapshot": scheduler_receipt["source_snapshot_after"],
        "unrelated_source_changes_during_job": scheduler_receipt.get("source_files_changed_during_job", []),
        "test_role_values_read": False,
        "producer_rerun": False,
        "wrapper_receipt_synthesized": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = review(args.packet, args.output)
    print(json.dumps({"status": result["status"], "artifacts": result["verified_artifact_count"],
                      "scheduler_status": result["scheduler_receipt"]["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
