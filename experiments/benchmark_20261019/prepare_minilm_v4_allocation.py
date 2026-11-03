"""Freeze the post-R0171 MiniLM protection union and role-allocation spec.

This is a metadata-only preparation step. It consumes a fully completed and
reviewed Pile token-bridge receipt, preserves the earlier conservative shared
family exclusions, adds every verified MiniLM Pile family key, then writes a
fresh allocation spec/job under unique v4 paths. It never starts the allocator
or opens embedding payloads.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: str | Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def prepare(bridge_receipt_path: Path, prior_union_receipt_path: Path,
            prior_union_keys_path: Path, template_spec_path: Path,
            output_identity_dir: Path, allocation_spec_path: Path,
            allocation_job_path: Path, review_path: Path) -> dict:
    outputs = [output_identity_dir, allocation_spec_path, allocation_job_path, review_path]
    if any(path.exists() for path in outputs):
        raise FileExistsError("all MiniLM v4 preparation outputs must be fresh")
    bridge_receipt_path = bridge_receipt_path.resolve()
    prior_union_receipt_path = prior_union_receipt_path.resolve()
    prior_union_keys_path = prior_union_keys_path.resolve()
    template_spec_path = template_spec_path.resolve()
    bridge = json.loads(bridge_receipt_path.read_text())
    prior = json.loads(prior_union_receipt_path.read_text())
    spec = json.loads(template_spec_path.read_text())

    if bridge.get("schema") != "benchmark-shared-prior-pile-document-token-bridge-v6":
        raise ValueError("unexpected R0171 bridge receipt schema")
    if bridge.get("status") != "complete_with_matches_and_unmatched":
        raise ValueError("R0171 bridge must finish with explicit complete/matched/unmatched status")
    query_coverage = bridge.get("query_selector_coverage", {})
    if (query_coverage.get("missing_rows") or query_coverage.get("missing_family_keys") or
            query_coverage.get("covered_row_count") != bridge.get("selected_historical_source_row_count") or
            query_coverage.get("covered_family_key_count") != bridge.get("selected_historical_family_count")):
        raise ValueError("bridge did not cover every registered selected source row and family key")
    scan = bridge.get("candidate_metadata_scan", {})
    scan_files = scan.get("source_files", [])
    mini_receipt_item = next((x for x in bridge.get("source_receipts", [])
                              if "minilm" in x.get("path", "").lower()), None)
    if mini_receipt_item is None:
        raise ValueError("bridge receipt does not bind the MiniLM source-family receipt")
    mini_receipt_path = Path(mini_receipt_item["path"]).resolve()
    if sha256_file(mini_receipt_path) != mini_receipt_item["sha256"]:
        raise ValueError("MiniLM source-family receipt changed")
    mini_source_receipt = json.loads(mini_receipt_path.read_text())
    expected_pile = {str(Path(x["parquet_path"]).resolve()): int(x["parquet_rows"])
                     for x in mini_source_receipt["sources"] if x["corpus"] == "pile"}
    observed_pile = {str(Path(x["path"]).resolve()): int(x["rows_read"])
                     for x in scan_files}
    if (scan.get("source_files_scanned") != scan.get("source_file_count") or
            len(scan_files) != scan.get("source_file_count") or
            observed_pile != expected_pile or
            scan.get("rows_read") != sum(expected_pile.values())):
        raise ValueError("MiniLM candidate metadata scan is incomplete")
    if prior.get("status") != "verified_with_conditional_token_id_bridge":
        raise ValueError("prior shared text union is not the registered v3 union")
    if spec.get("dataset_id") != "minilm-mix" or spec.get("seed") != 20261019:
        raise ValueError("allocation template identity or seed changed")
    if spec.get("output_dir") not in (None, ""):
        raise ValueError("allocation template must not carry an output directory")

    target = bridge.get("protected_minilm_family_keys", {})
    target_path = Path(target.get("path", "")).resolve()
    if not target_path.is_file() or sha256_file(target_path) != target.get("sha256"):
        raise ValueError("bridge family-key sidecar does not match its receipt")
    prior_meta = prior.get("output", {})
    if (prior_meta.get("path") != str(prior_union_keys_path) or
            sha256_file(prior_union_keys_path) != prior_meta.get("sha256")):
        raise ValueError("prior union path/hash does not match its v3 receipt")
    old_keys = np.load(prior_union_keys_path, mmap_mode="r", allow_pickle=False)
    bridge_keys = np.load(target_path, mmap_mode="r", allow_pickle=False)
    if (old_keys.dtype.kind != "V" or old_keys.dtype.itemsize != 16 or
            bridge_keys.dtype.kind != "V" or bridge_keys.dtype.itemsize != 16):
        raise ValueError("shared MiniLM family keys must both be V16")
    if (len(old_keys) != prior_meta.get("rows") or
            len(bridge_keys) != target.get("rows")):
        raise ValueError("family-key row count differs from bound receipt")

    out = output_identity_dir.resolve()
    out.mkdir(parents=True)
    union_path = out / "shared-text-protected-family-keys-v4.v16.npy"
    merged = np.unique(np.concatenate((np.asarray(old_keys), np.asarray(bridge_keys))))
    np.save(union_path, merged, allow_pickle=False)
    del merged, old_keys, bridge_keys
    union_binding = binding(union_path)
    bridge_binding = binding(bridge_receipt_path)
    old_receipt_binding = binding(prior_union_receipt_path)
    receipt = {
        "schema": "benchmark-minilm-shared-text-protection-union-v4",
        "dataset_id": "minilm-mix",
        "status": "verified_metadata_only_union",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "prior_conservative_union_v3": {**old_receipt_binding,
                "keys": {**binding(prior_union_keys_path), "rows": int(prior_meta["rows"])}},
            "r0171_exact_token_stream_bridge_v6": {**bridge_binding,
                "keys": {**binding(target_path), "rows": int(target["rows"])}},
        },
        "output": {**union_binding, "rows": int(len(np.load(union_path, mmap_mode="r", allow_pickle=False))),
                    "dtype": "V16"},
        "counts": {
            "prior_union_keys_preserved": int(prior_meta["rows"]),
            "bridge_exact_matched_minilm_family_keys": int(target["rows"]),
            "new_unique_keys_added": None,
            "total_unique_protected_family_keys": None,
            "selected_source_rows": int(bridge["selected_historical_source_row_count"]),
            "selected_jina_family_keys": int(bridge["selected_historical_family_count"]),
            "exact_cross_chunker_token_stream_matches": int(bridge["exact_cross_chunker_token_stream_matches"]),
            "unmatched_or_unverified_families": len(bridge["unmatched_or_unverified_families"]),
        },
        "limitations": list(bridge.get("limitations", [])) + [
            "Prior v3 shared-family keys are retained conservatively, including same-stem ordinal Pile candidate keys whose cross-chunker lineage was not established.",
            "Observed exact token-ID matches are conditional on the historical unpinned bert-base-uncased tokenizer resolving to the same vocabulary revision.",
            "Unmatched/unverified Pile families are not evidence that the documents are absent from MiniLM; the bridge only establishes matches when complete token streams match.",
            "No embedding values, query vectors, quality outcomes, inference, or scores were read or computed by this union step.",
        ],
        "checks": {"embedding_payloads_opened": False, "query_vectors_opened": False,
                   "outcomes_read": False, "all_bridge_query_rows_covered": True,
                   "all_bridge_family_keys_covered": True, "prior_union_fully_preserved": True},
        "union_code": binding(__file__),
    }
    # Fill additive counts from the arrays just written, without changing bytes.
    previous = np.load(prior_union_keys_path, mmap_mode="r", allow_pickle=False)
    final_keys = np.load(union_path, mmap_mode="r", allow_pickle=False)
    receipt["counts"]["new_unique_keys_added"] = int(len(final_keys) - len(previous))
    receipt["counts"]["total_unique_protected_family_keys"] = int(len(final_keys))
    del previous, final_keys
    union_receipt_path = out / "shared-text-protection-union-v4-receipt.json"
    write_new(union_receipt_path, receipt)
    union_receipt_binding = binding(union_receipt_path)

    identity_evidence_path = out / "identity-evidence-v4.json"
    evidence = {
        "schema": "benchmark-minilm-mix-identity-evidence-v4",
        "status": "verified_inputs_for_fresh_role_allocation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prior_identity_evidence": spec["identity_audit"]["evidence_path"],
        "prior_identity_evidence_sha256": spec["identity_audit"]["evidence_sha256"],
        "prior_shared_text_union_v3": old_receipt_binding,
        "r0171_bridge_v6": bridge_binding,
        "shared_text_union_v4": union_receipt_binding,
        "protected_family_keys_v4": union_binding,
        "policy": "Preserve existing MiniLM-local heldout/query/quarantine protections, prior conservative cross-text family keys, and add every exact R0171 token-stream matched MiniLM family key. Equal-third source quotas and the frozen seed/order remain unchanged.",
        "claims": {"embedding_values_opened": False, "sealed_role_vectors_opened": False,
                   "test_outcomes_read": False, "family_union_inputs_verified": True},
        "limitations": receipt["limitations"],
    }
    write_new(identity_evidence_path, evidence)
    evidence_binding = binding(identity_evidence_path)

    role_spec = deepcopy(spec)
    role_spec["identity_audit"]["evidence_path"] = str(identity_evidence_path.resolve())
    role_spec["identity_audit"]["evidence_sha256"] = evidence_binding["sha256"]
    role_spec["identity_audit"]["receipt_sha256"] = evidence_binding["sha256"]
    role_spec["identity_audit"]["external_protected_keys"]["families"]["family"] = {
        "path": str(union_path.resolve()), "sha256": union_binding["sha256"]}
    role_spec["identity_audit"]["sidecars"] = [
        x for x in role_spec["identity_audit"]["sidecars"]
        if x.get("name") != "shared text protected family union"
    ]
    role_spec["identity_audit"]["sidecars"].extend([
        {"name": "shared text protected family union v4", **union_binding},
        {"name": "shared text protection union v4 receipt", **union_receipt_binding},
        {"name": "R0171 exact token stream bridge v6 receipt", **bridge_binding},
        {"name": "identity evidence v4", **evidence_binding},
    ])
    role_spec["identity_audit"]["source_identity_receipts"].extend([
        {"name": "shared text protection union v4 receipt", **union_receipt_binding},
        {"name": "R0171 exact token stream bridge v6 receipt", **bridge_binding},
    ])
    role_spec_path = allocation_spec_path.resolve()
    write_new(role_spec_path, role_spec)
    job = {
        "id": "minilm-mix-roles-v4",
        "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python",
                 "-m", "experiments.benchmark_20261019.data",
                 "--spec", str(role_spec_path), "--output",
                 "/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v4"],
        "threads": 4, "memory_gib": 64, "disk_gib": 12, "seconds": 5400,
        "gpu": False, "is_fit": False,
        "expected_outputs": ["/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v4/manifest.json"],
        "admission_note": "Do not launch until the parent completes bridge review and explicitly clears aggregate memory reservations.",
    }
    write_new(allocation_job_path, job)
    review = {
        "schema": "benchmark-minilm-v4-protection-and-allocation-review-v1",
        "status": "staged_pending_bridge_review_and_resource_admission",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bridge_receipt": bridge_binding,
        "prior_union_receipt": old_receipt_binding,
        "new_union_receipt": union_receipt_binding,
        "new_union_keys": union_binding,
        "identity_evidence": evidence_binding,
        "allocation_spec": binding(role_spec_path),
        "allocation_job_spec": binding(allocation_job_path),
        "role_allocator_code_sha256": sha256_file(Path(__file__).with_name("data.py")),
        "role_allocator_ordering": role_spec.get("source_label_names", {"0":"fineweb","1":"redpajama","2":"pile"}),
        "seed": role_spec["seed"],
        "output_directory": job["argv"][-1],
        "execution_started": False,
        "test_vectors_opened": False,
        "allocation_resources": {"threads": 4, "memory_gib": 64, "disk_gib": 12, "seconds": 5400},
    }
    write_new(review_path.resolve(), review)
    return {"union_receipt": union_receipt_binding, "allocation_spec": binding(role_spec_path),
            "allocation_job": binding(allocation_job_path), "review": binding(review_path)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bridge-receipt", type=Path, required=True)
    p.add_argument("--prior-union-receipt", type=Path, required=True)
    p.add_argument("--prior-union-keys", type=Path, required=True)
    p.add_argument("--template-spec", type=Path, required=True)
    p.add_argument("--output-identity-dir", type=Path, required=True)
    p.add_argument("--allocation-spec", type=Path, required=True)
    p.add_argument("--allocation-job", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.bridge_receipt, a.prior_union_receipt,
                             a.prior_union_keys, a.template_spec,
                             a.output_identity_dir, a.allocation_spec,
                             a.allocation_job, a.review), sort_keys=True))


if __name__ == "__main__":
    main()
