"""Consolidate reusable v6 Pile matches and repaired target runs (metadata only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def binding(path: Path) -> dict:
    path = path.resolve()
    return {"path": str(path), "sha256": sha(path)}


def consolidate(v6_path: Path, reuse_path: Path, recovery_path: Path,
                descriptor_path: Path, output_path: Path) -> dict:
    v6_path, reuse_path = v6_path.resolve(), reuse_path.resolve()
    recovery_path, descriptor_path = recovery_path.resolve(), descriptor_path.resolve()
    v6, reuse = json.loads(v6_path.read_text()), json.loads(reuse_path.read_text())
    recovery = json.loads(recovery_path.read_text())
    descriptor = json.loads(descriptor_path.read_text())
    if v6.get("status") != "incomplete" or reuse.get("status") != \
            "complete_prior_matches_reusable_except_two_recovered_runs":
        raise ValueError("unexpected v6/reuse audit status")
    if reuse["v6_receipt"]["sha256"] != sha(v6_path):
        raise ValueError("reuse audit does not bind this exact v6 receipt")
    if recovery.get("status") != "complete_exact_target_scan":
        raise ValueError("target recovery is incomplete")
    if recovery.get("target_descriptors", {}).get("sha256") != sha(descriptor_path):
        raise ValueError("target recovery does not bind this exact descriptor receipt")
    if descriptor.get("status") != "complete_two_registered_targets":
        raise ValueError("target descriptor is incomplete")
    if recovery["v6_receipt"]["sha256"] != sha(v6_path):
        raise ValueError("recovery does not bind the same v6 receipt")

    original = v6["families"]
    audited = {x["run_id"]: x for x in reuse["runs"]}
    recovered = {x["run_id"]: x for x in recovery["corrected_jina_target_runs"]}
    descriptor_runs = {x["run_id"]: x for x in descriptor["target_runs"]}
    invalid_ids = {x["run_id"] for x in original if
                   not x["jina_reconstruction_valid"] or not x["complete_document_boundary"]}
    if len(original) != 18_785 or len(audited) != len(original) or \
            len(invalid_ids) != 2 or set(recovered) != invalid_ids or set(descriptor_runs) != invalid_ids:
        raise ValueError("run inventory does not equal 18,783 reusable + two recovered")

    jina_receipt_path = Path(v6["source_receipts"][0]["path"])
    jina_receipt = json.loads(jina_receipt_path.read_text())
    pile = next(x for x in jina_receipt["blocks"] if x["block"] == "en-pile")
    offset = int(pile["global_start"])
    by_shard = {}
    for src in pile["parquet_sources"]:
        shard = Path(src["path"]).name.split("-")[1]
        by_shard[shard] = {**src, "shard": shard, "global_start": offset,
                           "global_stop": offset + int(src["rows_used"])}
        offset += int(src["rows_used"])
    if offset != int(pile["global_stop"]):
        raise ValueError("Jina Pile shard bindings do not cover registered source rows")

    all_runs = []
    reused_count = recovered_count = match_count = 0
    selected_pairs = set()
    for rec in original:
        run_id = rec["run_id"]
        audit = audited[run_id]
        shard = str(rec["jina_shard"])
        source = by_shard.get(shard)
        start, stop = int(rec["jina_row_start"]), int(rec["jina_row_stop"])
        if source is None or start < 0 or stop <= start or stop > int(source["rows_used"]):
            raise ValueError(f"invalid shard-local row coordinates: {run_id}")
        global_start, global_stop = int(source["global_start"]) + start, int(source["global_start"]) + stop
        if (audit["shard"], audit["row_start"], audit["row_stop"], audit["global_start"],
                audit["global_stop"]) != (shard, start, stop, global_start, global_stop):
            raise ValueError(f"source row coordinates differ in manager reuse audit: {run_id}")
        selected = [int(x) for x in rec["selected_source_rows"]]
        if any(x < start or x >= stop for x in selected):
            raise ValueError(f"selected source row escapes its family run: {run_id}")
        selected_pairs.update((shard, x) for x in selected)
        if run_id in invalid_ids:
            fresh, desc = recovered[run_id], descriptor_runs[run_id]
            for field in ("shard", "row_start", "row_stop", "global_start", "global_stop",
                          "novel_token_count", "stream_sha256", "corrected_family_key_hex"):
                if fresh.get(field) != desc.get(field):
                    raise ValueError(f"target descriptor/recovery mismatch for {run_id}: {field}")
            if fresh["novel_token_count"] != int(rec["token_count"]):
                raise ValueError(f"recovered target token count changed: {run_id}")
            token_sha = fresh["stream_sha256"]
            family_key = fresh["corrected_family_key_hex"]
            matches = [dict(x) for x in recovery["exact_token_stream_matches"]
                       if x["jina_run_id"] == run_id]
            origin = "recovered_from_descriptor_bound_token_stream"
            recovered_count += 1
        else:
            if not audit["jina_reconstruction_valid"] or not audit["complete_document_boundary"]:
                raise ValueError(f"unrecovered invalid run marked reusable: {run_id}")
            if not audit["corrected_key_equals_old"] or audit["token_stream_sha256"] != rec["token_stream_sha256"]:
                raise ValueError(f"v6 token/family checkpoint changed: {run_id}")
            token_sha = rec["token_stream_sha256"]
            family_key = audit["corrected_family_key_hex"]
            matches = [dict(x) for x in rec["minilm_exact_document_matches"]]
            origin = "reused_from_v6_after_corrected_family_audit"
            reused_count += 1
        match_count += len(matches)
        all_runs.append({
            "run_id": run_id, "shard": shard,
            "shard_local_rows": [start, stop], "global_source_rows": [global_start, global_stop],
            "selected_shard_local_rows": selected,
            "source_file": {"path": source["path"], "rows_used": int(source["rows_used"]),
                            "bytes": int(source["bytes"]), "mtime_ns": int(source["mtime_ns"]),
                            "inode": int(source["inode"]),
                            "parquet_metadata_sha256": source["metadata_sha256"]},
            "corrected_family_key_hex": family_key,
            "novel_token_count": int(rec["token_count"]), "token_stream_sha256": token_sha,
            "boundary_complete": True, "token_stream_valid": True,
            "evidence_origin": origin, "minilm_exact_document_matches": matches,
        })
    if reused_count != 18_783 or recovered_count != 2:
        raise ValueError("consolidated run counts differ from the registered design")
    if len(selected_pairs) != int(v6["selected_historical_source_row_count"]):
        raise ValueError("consolidated selector rows fail v6 coverage cardinality")
    query_cov = v6["query_selector_coverage"]
    if (query_cov.get("missing_rows") or query_cov.get("missing_family_keys") or
            query_cov.get("covered_row_count") != len(selected_pairs) or
            query_cov.get("covered_family_key_count") != len(all_runs)):
        raise ValueError("consolidated selector/family coverage is incomplete")
    expected_occurrences = sum(len(r["minilm_exact_document_matches"]) for r in original) + \
        len(recovery["exact_token_stream_matches"])
    expected_matched_runs = int(v6["exact_cross_chunker_token_stream_matches"]) + \
        len({r["jina_run_id"] for r in recovery["exact_token_stream_matches"]})
    observed_matched_runs = sum(bool(r["minilm_exact_document_matches"]) for r in all_runs)
    if match_count != expected_occurrences or observed_matched_runs != expected_matched_runs:
        raise ValueError("consolidated exact match occurrence/run counts differ from source receipts")

    result = {
        "schema": "benchmark-shared-prior-pile-document-token-bridge-v7",
        "status": "complete_all_registered_runs_with_exact_matches_and_explicit_unmatched",
        "inputs": {"v6_incomplete_receipt": binding(v6_path),
                   "v6_reuse_audit": binding(reuse_path),
                   "target_recovery_receipt": binding(recovery_path),
                   "target_descriptors": binding(descriptor_path),
                   "jina_family_receipt": binding(jina_receipt_path),
                   "minilm_family_receipt": recovery["minilm_family_receipt"]},
        "selector_bindings": reuse["protected_selectors"],
        "selected_historical_source_row_count": len(selected_pairs),
        "selected_historical_family_count": len(all_runs),
        "query_selector_coverage": {"target_row_count": len(selected_pairs),
                                    "covered_row_count": len(selected_pairs), "missing_rows": [],
                                    "target_family_key_count": len(all_runs),
                                    "covered_family_key_count": len(all_runs),
                                    "missing_family_keys": []},
        "counts": {"total_registered_runs": len(all_runs), "reused_v6_runs": reused_count,
                   "recovered_target_runs": recovered_count,
                   "jina_runs_with_exact_minilm_match": observed_matched_runs,
                   "exact_minilm_document_match_occurrences": match_count,
                   "unmatched_runs": sum(not r["minilm_exact_document_matches"] for r in all_runs)},
        "source_checkpoints": {"jina_unchanged_file_count": len(reuse["unchanged_source_files"]),
                               "minilm_unchanged_candidate_file_count": len(reuse["unchanged_minilm_candidate_source_files"]),
                               "v6_candidate_scan_rows": int(v6["candidate_metadata_scan"]["rows_read"]),
                               "recovery_metadata_rows": int(recovery["minilm_metadata_scan"]["rows_scanned"]),
                               "v6_minilm_match_key_set": reuse["v6_minilm_match_key_set"],
                               "recovery_minilm_match_key_set": recovery["new_protected_minilm_family_keys"]},
        "tokenizer_identity_equivalence": recovery["claims"]["tokenizer_identity_equivalence"],
        "runs": all_runs,
        "claims": {"embedding_values_opened": False, "historical_query_embeddings_opened": False,
                   "scores_or_outcomes_opened": False, "all_v6_valid_token_digests_reused": True,
                   "two_invalid_v6_runs_reconstructed_from_descriptor_bound_streams": True},
    }
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as f:
        f.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    result["receipt_path"] = str(output_path)
    result["receipt_sha256"] = sha(output_path)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v6-receipt", type=Path, required=True)
    p.add_argument("--reuse-audit", type=Path, required=True)
    p.add_argument("--recovery-receipt", type=Path, required=True)
    p.add_argument("--target-descriptors", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(consolidate(a.v6_receipt, a.reuse_audit, a.recovery_receipt,
                                 a.target_descriptors, a.output), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
