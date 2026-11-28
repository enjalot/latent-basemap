"""Stage a fresh MiniLM allocation using the full recovered Jina Pile key set.

Metadata-only: unions the prior shared-text registry, reusable v6 matches, and
the two repaired Jina target streams. It writes a new role spec/job but never
starts allocation or opens embedding arrays.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bind(path: Path) -> dict:
    path = path.resolve()
    return {"path": str(path), "sha256": sha(path)}


def bind_json(value) -> dict:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return {"canonical_json_sha256": hashlib.sha256(payload).hexdigest()}


def save_new(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def prepare(v6_path: Path, recovery_path: Path, reuse_audit_path: Path,
            consolidated_path: Path, prior_receipt_path: Path,
            prior_keys_path: Path, template_path: Path, identity_dir: Path,
            role_spec_path: Path, role_job_path: Path, review_path: Path) -> dict:
    outputs = [identity_dir, role_spec_path, role_job_path, review_path]
    if any(p.exists() for p in outputs):
        raise FileExistsError("MiniLM v5 preparation outputs must all be new")
    v6_path, recovery_path = v6_path.resolve(), recovery_path.resolve()
    reuse_audit_path, consolidated_path = reuse_audit_path.resolve(), consolidated_path.resolve()
    prior_receipt_path, prior_keys_path = prior_receipt_path.resolve(), prior_keys_path.resolve()
    template_path = template_path.resolve()
    v6, recovery = json.loads(v6_path.read_text()), json.loads(recovery_path.read_text())
    reuse_audit = json.loads(reuse_audit_path.read_text())
    consolidated = json.loads(consolidated_path.read_text())
    prior, spec = json.loads(prior_receipt_path.read_text()), json.loads(template_path.read_text())

    if v6.get("schema") != "benchmark-shared-prior-pile-document-token-bridge-v6":
        raise ValueError("unexpected prior bridge schema")
    coverage = v6.get("query_selector_coverage", {})
    if (coverage.get("missing_rows") or coverage.get("missing_family_keys") or
            coverage.get("covered_row_count") != v6.get("selected_historical_source_row_count") or
            coverage.get("covered_family_key_count") != v6.get("selected_historical_family_count")):
        raise ValueError("v6 bridge does not cover every selected historical row/family")
    invalid = {r["run_id"] for r in v6.get("families", [])
               if not r["jina_reconstruction_valid"] or not r["complete_document_boundary"]}
    target_ids = {r["run_id"] for r in recovery.get("corrected_jina_target_runs", [])}
    if invalid != target_ids or len(invalid) != 2:
        raise ValueError("recovery does not resolve exactly the two v6 incomplete Jina runs")
    if (reuse_audit.get("status") != "complete_prior_matches_reusable_except_two_recovered_runs" or
            reuse_audit.get("v6_receipt", {}).get("sha256") != sha(v6_path)):
        raise ValueError("reuse audit does not bind the exact v6 receipt")
    if (consolidated.get("schema") != "benchmark-shared-prior-pile-document-token-bridge-v7" or
            consolidated.get("status") != "complete_all_registered_runs_with_exact_matches_and_explicit_unmatched" or
            consolidated.get("inputs", {}).get("v6_incomplete_receipt", {}).get("sha256") != sha(v6_path) or
            consolidated.get("inputs", {}).get("v6_reuse_audit", {}).get("sha256") != sha(reuse_audit_path) or
            consolidated.get("inputs", {}).get("target_recovery_receipt", {}).get("sha256") != sha(recovery_path) or
            consolidated.get("counts", {}).get("total_registered_runs") != 18_785 or
            consolidated.get("counts", {}).get("reused_v6_runs") != 18_783 or
            consolidated.get("counts", {}).get("recovered_target_runs") != 2):
        raise ValueError("consolidated v7 receipt does not bind complete all-run coverage")
    scan = recovery.get("minilm_metadata_scan", {})
    if (recovery.get("schema") != "jina-minilm-pile-targeted-token-bridge-recovery-v1" or
            recovery.get("status") != "complete_exact_target_scan" or
            scan.get("source_shards_scanned") != 177 or scan.get("source_shards_expected") != 177 or
            scan.get("rows_scanned") != sum(int(x["rows"]) for x in scan.get("files", [])) or
            not recovery.get("claims", {}).get("whole_miniLM_pile_metadata_covered")):
        raise ValueError("targeted recovery is incomplete")
    if (scan.get("discontinuous_runs") or scan.get("orphan_continuation_rows") or
            scan.get("truncated_full_tail_runs")):
        raise ValueError("MiniLM Pile metadata scan contains incomplete source coverage")

    minilm_receipt = recovery.get("minilm_family_receipt", {})
    minilm_source_binding = next((x for x in v6.get("source_receipts", [])
                                  if "minilm" in x.get("path", "").lower()), None)
    if minilm_source_binding is None or minilm_source_binding != minilm_receipt:
        raise ValueError("v6 and recovery do not bind the same MiniLM family receipt")
    minilm_receipt_doc = json.loads(Path(minilm_receipt["path"]).read_text())
    expected_pile = {s["parquet_path"]: int(s["parquet_rows"])
                     for s in minilm_receipt_doc["sources"] if s["corpus"] == "pile"}
    observed_pile = {s["path"]: int(s["rows"])
                     for s in scan.get("files", [])}
    if len(expected_pile) != 177 or expected_pile != observed_pile:
        raise ValueError("recovery did not bind complete ordered MiniLM Pile source coverage")

    if prior.get("status") != "verified_with_conditional_token_id_bridge" or \
            prior.get("output", {}).get("path") != str(prior_keys_path):
        raise ValueError("prior shared-text union is not the registered source identity")
    if sha(prior_keys_path) != prior["output"]["sha256"]:
        raise ValueError("prior shared-text keys fail the v3 receipt hash")
    if spec.get("dataset_id") != "minilm-mix" or spec.get("seed") != 20261019:
        raise ValueError("unexpected MiniLM template identity or seed")

    v6_keys_record = v6.get("protected_minilm_family_keys", {})
    recovery_keys_record = recovery.get("new_protected_minilm_family_keys", {})
    key_paths = [Path(v6_keys_record.get("path", "")), Path(recovery_keys_record.get("path", ""))]
    for p, record in zip(key_paths, (v6_keys_record, recovery_keys_record)):
        if not p.is_file() or sha(p) != record.get("sha256"):
            raise ValueError(f"bridge key sidecar does not match receipt: {p}")
    old = np.load(prior_keys_path, mmap_mode="r", allow_pickle=False)
    v6_keys = np.load(key_paths[0], mmap_mode="r", allow_pickle=False)
    recovered = np.load(key_paths[1], mmap_mode="r", allow_pickle=False)
    arrays = (old, v6_keys, recovered)
    for arr in arrays:
        if arr.ndim != 1 or arr.dtype.kind != "V" or arr.dtype.itemsize != 16:
            raise ValueError("protection-key inputs must be one-dimensional V16 arrays")
    if (len(old) != prior["output"]["rows"] or len(v6_keys) != v6_keys_record["rows"] or
            len(recovered) != recovery_keys_record["count"]):
        raise ValueError("registered protection-key counts differ from sidecars")
    oldset, v6set, recoveredset = ({bytes(x) for x in a} for a in arrays)
    merged = np.asarray(sorted(oldset | v6set | recoveredset), dtype="V16")

    identity_dir = identity_dir.resolve()
    identity_dir.mkdir(parents=True)
    union_path = identity_dir / "shared-text-protected-family-keys-v5.v16.npy"
    with union_path.open("xb") as f:
        np.save(f, merged, allow_pickle=False)
    del old, v6_keys, recovered
    union_binding = bind(union_path)
    union_receipt = {
        "schema": "benchmark-minilm-shared-text-protection-union-v5",
        "dataset_id": "minilm-mix", "status": "verified_metadata_only_union",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"prior_shared_text_union_v3": {**bind(prior_receipt_path),
                    "keys": {**bind(prior_keys_path), "rows": len(oldset)}},
                   "reusable_v6_minilm_pile_matches": {**bind(v6_path),
                    "keys": {**bind(key_paths[0]), "rows": len(v6set)}},
                   "repaired_two_target_matches": {**bind(recovery_path),
                    "keys": {**bind(key_paths[1]), "rows": len(recoveredset)}},
                   "v6_reuse_audit": bind(reuse_audit_path),
                   "consolidated_all_run_bridge_v7": bind(consolidated_path)},
        "counts": {"prior_keys": len(oldset), "v6_keys": len(v6set),
                   "recovery_keys": len(recoveredset),
                   "unique_union_keys": len(merged),
                   "new_unique_keys_vs_prior": len((v6set | recoveredset) - oldset),
                   "recovery_keys_already_in_prior": len(recoveredset & oldset),
                   "recovery_keys_already_in_v6": len(recoveredset & v6set)},
        "output": {**union_binding, "rows": len(merged), "dtype": "V16"},
        "limitations": [
            "R0171 token-ID equality is conditional on historical Jina and MiniLM producers using the same bert-base-uncased vocabulary revision.",
            "The token bridge proves only byte-exact token-ID stream matches; unmatched source documents are not claimed absent.",
            "No embedding values, test vectors, inference, scores, or outcomes were read by this metadata-only preparation.",
        ],
    }
    union_receipt_path = identity_dir / "shared-text-protection-union-v5-receipt.json"
    save_new(union_receipt_path, union_receipt)
    evidence_path = identity_dir / "identity-evidence-v5.json"
    evidence = {"schema": "benchmark-minilm-mix-identity-evidence-v5",
                "status": "verified_inputs_for_fresh_role_allocation",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "prior_identity_evidence": spec["identity_audit"]["evidence_path"],
                "prior_identity_evidence_sha256": spec["identity_audit"]["evidence_sha256"],
                "shared_text_protection_union_v5": bind(union_receipt_path),
                "protected_family_keys_v5": union_binding,
                "jina_bridge_v6": bind(v6_path), "jina_target_recovery_v3": bind(recovery_path),
                "jina_bridge_reuse_audit": bind(reuse_audit_path),
                "jina_consolidated_bridge_v7": bind(consolidated_path),
                "policy": "Keep existing heldout/quarantine and shared text protections, union reusable complete v6 Pile matches, and add every newly recovered exact token-stream MiniLM family key. Apply full-source transitive family/vector closure in role allocation.",
                "claims": {"embedding_values_opened": False, "test_vectors_opened": False,
                           "outcomes_read": False, "role_assignment_executed": False}}
    save_new(evidence_path, evidence)

    role_spec = deepcopy(spec)
    role_spec["identity_audit"]["evidence_path"] = str(evidence_path.resolve())
    role_spec["identity_audit"]["evidence_sha256"] = sha(evidence_path)
    role_spec["identity_audit"]["receipt_sha256"] = sha(evidence_path)
    role_spec["identity_audit"]["external_protected_keys"]["families"]["family"] = {
        "path": str(union_path.resolve()), "sha256": union_binding["sha256"]}
    role_spec["protected_family_key_arrays"]["family"] = str(union_path.resolve())
    role_spec["identity_audit"]["sidecars"] = [x for x in role_spec["identity_audit"]["sidecars"]
                                                   if x.get("name") != "shared text protected family union"]
    role_spec["identity_audit"]["sidecars"].extend([
        {"name": "shared text protected family union v5", **union_binding},
        {"name": "shared text protection union v5 receipt", **bind(union_receipt_path)},
        {"name": "Jina Pile bridge v6 receipt", **bind(v6_path)},
        {"name": "Jina Pile target recovery v3 receipt", **bind(recovery_path)},
        {"name": "Jina Pile bridge reuse audit", **bind(reuse_audit_path)},
        {"name": "Jina consolidated Pile bridge v7 receipt", **bind(consolidated_path)},
        {"name": "identity evidence v5", **bind(evidence_path)},
    ])
    role_spec["identity_audit"].setdefault("source_identity_receipts", []).extend([
        {"name": "shared text protection union v5 receipt", **bind(union_receipt_path)},
        {"name": "Jina Pile bridge v6 receipt", **bind(v6_path)},
        {"name": "Jina Pile target recovery v3 receipt", **bind(recovery_path)},
        {"name": "Jina Pile bridge reuse audit", **bind(reuse_audit_path)},
        {"name": "Jina consolidated Pile bridge v7 receipt", **bind(consolidated_path)},
    ])
    role_spec["output_dir"] = None
    invariant_fields = ["dataset_id", "seed", "source", "source_labels_path", "source_label_names",
                        "source_label_identity", "identity_array_paths", "family_key_arrays",
                        "global_source_rows", "protected_rows_path", "protected_vector_digests_path"]
    if any(role_spec.get(k) != spec.get(k) for k in invariant_fields):
        raise ValueError("MiniLM source, source labels, seed, or candidate contract changed from template")
    for k in ("invalid_row_quarantine", "prior_protected_rows", "protected_exclusions",
              "quarantine_registration", "family_ids", "exact_vector_digests"):
        if role_spec["identity_audit"].get(k) != spec["identity_audit"].get(k):
            raise ValueError(f"MiniLM identity/quarantine template field changed: {k}")
    role_spec_path = role_spec_path.resolve()
    save_new(role_spec_path, role_spec)
    job = {"id": "minilm-mix-roles-v5",
           "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python",
                    "-m", "experiments.benchmark_20261019.data", "--spec", str(role_spec_path),
                    "--output", "/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5"],
           "threads": 4, "memory_gib": 64, "disk_gib": 12, "seconds": 5400,
           "gpu": False, "is_fit": False,
           "expected_outputs": ["/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5/manifest.json"],
           "admission_note": "Pending independent review of both bridge receipts and explicit parent resource admission."}
    save_new(role_job_path.resolve(), job)
    review = {"schema": "benchmark-minilm-v5-protection-and-allocation-review-v1",
              "status": "staged_pending_bridge_review_and_resource_admission",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "union_receipt": bind(union_receipt_path), "union_keys": union_binding,
              "identity_evidence": bind(evidence_path), "role_spec": bind(role_spec_path),
              "role_job_spec": bind(role_job_path), "seed": role_spec["seed"],
              "unchanged_template_fields": {k: bind_json(role_spec[k]) for k in invariant_fields},
              "unchanged_identity_fields": {k: bind_json(role_spec["identity_audit"][k])
                                            for k in ("invalid_row_quarantine", "prior_protected_rows",
                                                      "protected_exclusions", "quarantine_registration",
                                                      "family_ids", "exact_vector_digests")},
              "allocator_code": bind(Path(__file__).with_name("data.py")),
              "output_directory": job["argv"][-1], "execution_started": False,
              "test_vectors_opened": False,
              "allocation_resources": {"threads": 4, "memory_gib": 64, "disk_gib": 12, "seconds": 5400}}
    save_new(review_path.resolve(), review)
    return {"union_receipt": bind(union_receipt_path), "union_keys": union_binding,
            "role_spec": bind(role_spec_path), "role_job": bind(role_job_path),
            "review": bind(review_path)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v6-receipt", type=Path, required=True)
    p.add_argument("--recovery-receipt", type=Path, required=True)
    p.add_argument("--reuse-audit", type=Path, required=True)
    p.add_argument("--consolidated-receipt", type=Path, required=True)
    p.add_argument("--prior-union-receipt", type=Path, required=True)
    p.add_argument("--prior-union-keys", type=Path, required=True)
    p.add_argument("--template-spec", type=Path, required=True)
    p.add_argument("--identity-dir", type=Path, required=True)
    p.add_argument("--role-spec", type=Path, required=True)
    p.add_argument("--role-job", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.v6_receipt, a.recovery_receipt,
                             a.reuse_audit, a.consolidated_receipt,
                             a.prior_union_receipt, a.prior_union_keys,
                             a.template_spec, a.identity_dir, a.role_spec,
                             a.role_job, a.review), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
