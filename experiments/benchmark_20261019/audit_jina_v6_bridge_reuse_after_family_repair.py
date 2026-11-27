"""Prove which v6 Pile token matches remain reusable after the sidecar repair."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audit(v6_path: Path, jina_family_receipt_path: Path,
          corrected_family_receipt_path: Path, minilm_family_receipt_path: Path,
          selectors: list[Path],
          v6_bridge_keys_path: Path, output: Path) -> dict:
    v6 = json.loads(v6_path.read_text())
    jr = json.loads(jina_family_receipt_path.read_text())
    cr = json.loads(corrected_family_receipt_path.read_text())
    mr = json.loads(minilm_family_receipt_path.read_text())
    sidecar_path = Path(cr["corrected_family_sidecar"]["path"])
    if sha(sidecar_path) != cr["corrected_family_sidecar"]["sha256"]:
        raise ValueError("corrected full family sidecar SHA mismatch")
    if sha(v6_bridge_keys_path) != v6["protected_minilm_family_keys"]["sha256"]:
        raise ValueError("v6 bridge family-key array differs from its receipt")
    block = next(x for x in jr["blocks"] if x["block"] == "en-pile")
    global_start, global_stop = int(block["global_start"]), int(block["global_stop"])
    block_source_by_shard = {}
    source_offset = global_start
    for source in block["parquet_sources"]:
        shard = Path(source["path"]).name.split("-")[1]
        if shard in block_source_by_shard:
            raise ValueError(f"duplicate Jina source shard binding: {shard}")
        block_source_by_shard[shard] = {**source, "shard": shard,
                                        "global_start": source_offset,
                                        "global_stop": source_offset + int(source["rows_used"])}
        source_offset += int(source["rows_used"])
    if source_offset != global_stop:
        raise ValueError("Jina Pile ordered source files do not cover the registered block")
    family = np.load(sidecar_path, mmap_mode="r", allow_pickle=False)
    if family.shape != (30_000_000,) or family.dtype != np.dtype("V16"):
        raise ValueError("corrected family sidecar shape/dtype mismatch")

    selector_records = []
    selected_global: set[int] = set()
    for path in selectors:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim != 1 or arr.dtype.kind not in "iu":
            raise ValueError(f"invalid protected selector: {path}")
        rows = set(map(int, np.asarray(arr, dtype=np.int64)))
        selector_records.append({"path": str(path.resolve()), "sha256": sha(path),
                                 "rows": len(arr), "unique_rows": len(rows)})
        selected_global.update(rows)
    pile_selected_by_shard = {}
    for row in selected_global:
        if not (global_start <= row < global_stop):
            continue
        source = next((s for s in block_source_by_shard.values()
                       if s["global_start"] <= row < s["global_stop"]), None)
        if source is None:
            raise ValueError(f"protected global row has no Jina Pile shard: {row}")
        pile_selected_by_shard.setdefault(source["shard"], set()).add(row - source["global_start"])
    pile_selected_pairs = {(shard, row) for shard, rows in pile_selected_by_shard.items()
                           for row in rows}
    if len(pile_selected_pairs) != int(v6["selected_historical_source_row_count"]):
        raise ValueError("protected selector Pile-row cardinality disagrees with v6 receipt")

    families = v6["families"]
    covered_pairs: set[tuple[str, int]] = set()
    all_runs, valid_runs, invalid_runs, matched_valid = [], [], [], []
    reused_key_bytes: set[bytes] = set()
    for rec in families:
        start, stop = int(rec["jina_row_start"]), int(rec["jina_row_stop"])
        shard = str(rec["jina_shard"])
        source = block_source_by_shard.get(shard)
        if source is None or start < 0 or stop <= start or stop > int(source["rows_used"]):
            raise ValueError(f"invalid v6 shard-local Jina run range: {rec['run_id']}")
        corrected_start = int(source["global_start"]) + start
        corrected_stop = int(source["global_start"]) + stop
        keys = family[corrected_start:corrected_stop]
        if len(keys) != stop-start:
            raise ValueError(f"short corrected family range for {rec['run_id']}")
        newkey = bytes(keys[0])
        is_constant = bool(np.all(keys == keys[0]))
        selected_rows = [int(x) for x in rec["selected_source_rows"]]
        if any(row < start or row >= stop for row in selected_rows):
            raise ValueError(f"selected source row escapes its v6 run: {rec['run_id']}")
        if not is_constant:
            raise ValueError(f"corrected family key is not constant for {rec['run_id']}")
        covered_pairs.update((shard, row) for row in selected_rows)
        item = {"run_id": rec["run_id"], "shard": shard,
                "row_start": start, "row_stop": stop,
                "global_start": corrected_start, "global_stop": corrected_stop,
                "selected_rows": selected_rows, "corrected_family_key_hex": newkey.hex(),
                "old_family_key_hex": rec["jina_family_key_hex"],
                "corrected_key_equals_old": newkey.hex() == rec["jina_family_key_hex"],
                "jina_reconstruction_valid": bool(rec["jina_reconstruction_valid"]),
                "complete_document_boundary": bool(rec["complete_document_boundary"]),
                "token_stream_sha256": rec["token_stream_sha256"],
                "exact_match_count": len(rec["minilm_exact_document_matches"])}
        all_runs.append(item)
        if rec["jina_reconstruction_valid"] and rec["complete_document_boundary"]:
            if newkey.hex() != rec["jina_family_key_hex"]:
                raise ValueError(f"previously valid run family key changed: {rec['run_id']}")
            if not rec["token_stream_sha256"]:
                raise ValueError(f"valid v6 run has no token digest: {rec['run_id']}")
            valid_runs.append(item)
            if rec["minilm_exact_document_matches"]:
                matched_valid.append(item)
                for match in rec["minilm_exact_document_matches"]:
                    reused_key_bytes.add(bytes.fromhex(match["family_key_hex"]))
        else:
            invalid_runs.append(item)
    if covered_pairs != pile_selected_pairs:
        raise ValueError(f"v6 selected-row coverage differs from registered Pile selectors: "
                         f"missing={len(pile_selected_pairs-covered_pairs)} extra={len(covered_pairs-pile_selected_pairs)}")
    expected_invalid = {"jina-00003-16746-64708", "jina-00007-69325-262106"}
    if {x["run_id"] for x in invalid_runs} != expected_invalid:
        raise ValueError("unexpected v6 incomplete run set")

    old_keys_arr = np.load(v6_bridge_keys_path, mmap_mode="r", allow_pickle=False)
    old_keys = {bytes(x) for x in old_keys_arr}
    if reused_key_bytes != old_keys:
        raise ValueError(f"reused valid-match family-key set differs from v6 output: "
                         f"new_only={len(reused_key_bytes-old_keys)}, old_only={len(old_keys-reused_key_bytes)}")

    # Compare the source file identities used by the earlier scan with the
    # source family receipt; no token or vector payload is read here.
    old_files = {r["path"]: r for r in v6["jina_metadata_scan"]["source_files"]}
    current_files = {s["path"]: s for s in block["parquet_sources"]}
    if set(old_files) != set(current_files):
        raise ValueError("Jina Pile source-file set changed since v6")
    file_identity_checks = []
    for path, current in current_files.items():
        old = old_files[path]
        before, after = old["stat_before"], old["stat_after"]
        now = {"bytes": int(current["bytes"]), "mtime_ns": int(current["mtime_ns"]),
               "inode": int(current["inode"])}
        actual_stat = Path(path).stat()
        actual = {"bytes": int(actual_stat.st_size), "mtime_ns": int(actual_stat.st_mtime_ns),
                  "inode": int(actual_stat.st_ino)}
        pf = pq.ParquetFile(path)
        actual_metadata_sha = hashlib.sha256(json.dumps(
            pf.metadata.to_dict(), sort_keys=True, separators=(",", ":"), default=str
        ).encode()).hexdigest()
        if (before != after or now != before or actual != now or
                old["metadata_sha256"] != current["metadata_sha256"] or
                actual_metadata_sha != current["metadata_sha256"]):
            raise ValueError(f"Jina Pile source identity changed since v6: {path}")
        file_identity_checks.append({"path": path, "source_identity_unchanged": True,
                                     "metadata_sha256": current["metadata_sha256"],
                                     "registered_stat": now, "actual_stat": actual,
                                     "actual_parquet_metadata_sha256": actual_metadata_sha})

    # Bind the old full MiniLM metadata scan to the exact same 177 Pile source
    # files in the current family receipt, then recheck live stat and Parquet
    # metadata. No token/vector columns are read here.
    old_minilm_files = {r["path"]: r for r in v6["candidate_metadata_scan"]["source_files"]}
    current_minilm_files = {s["parquet_path"]: s for s in mr["sources"] if s["corpus"] == "pile"}
    if len(old_minilm_files) != 177 or set(old_minilm_files) != set(current_minilm_files):
        raise ValueError("v6 MiniLM candidate sources differ from the 177 current Pile family sources")
    minilm_identity_checks = []
    for path, current in current_minilm_files.items():
        old = old_minilm_files[path]
        old_before, old_after = old["stat_before"], old["stat_after"]
        registered = {"bytes": int(current["parquet_bytes"]),
                      "mtime_ns": int(current["parquet_mtime_ns"]),
                      "inode": int(current["parquet_inode"])}
        actual_stat = Path(path).stat()
        actual = {"bytes": int(actual_stat.st_size), "mtime_ns": int(actual_stat.st_mtime_ns),
                  "inode": int(actual_stat.st_ino)}
        pf = pq.ParquetFile(path)
        actual_metadata_sha = hashlib.sha256(json.dumps(
            pf.metadata.to_dict(), sort_keys=True, separators=(",", ":"), default=str
        ).encode()).hexdigest()
        if (old_before != old_after or old_before != registered or actual != registered or
                old["metadata_sha256"] != current["parquet_metadata_sha256"] or
                actual_metadata_sha != current["parquet_metadata_sha256"]):
            raise ValueError(f"MiniLM candidate metadata source identity changed: {path}")
        if int(old["rows_read"]) != int(current["parquet_rows"]):
            raise ValueError(f"MiniLM candidate source row count changed: {path}")
        minilm_identity_checks.append({"path": path, "source_identity_unchanged": True,
                                       "registered_stat": registered, "actual_stat": actual,
                                       "actual_parquet_metadata_sha256": actual_metadata_sha,
                                       "rows": int(current["parquet_rows"])})

    result = {
        "schema": "jina-v6-pile-bridge-reuse-after-family-repair-audit-v1",
        "status": "complete_prior_matches_reusable_except_two_recovered_runs",
        "v6_receipt": {"path": str(v6_path.resolve()), "sha256": sha(v6_path)},
        "jina_family_receipt": {"path": str(jina_family_receipt_path.resolve()),
                                "sha256": sha(jina_family_receipt_path)},
        "minilm_family_receipt": {"path": str(minilm_family_receipt_path.resolve()),
                                  "sha256": sha(minilm_family_receipt_path)},
        "corrected_family_receipt": {"path": str(corrected_family_receipt_path.resolve()),
                                     "sha256": sha(corrected_family_receipt_path)},
        "corrected_family_sidecar": {"path": str(sidecar_path), "sha256": sha(sidecar_path)},
        "protected_selectors": selector_records,
        "protected_pile_source_rows": len(pile_selected_pairs),
        "covered_pile_source_rows": len(covered_pairs),
        "run_counts": {"total": len(all_runs), "valid_complete": len(valid_runs),
                       "invalid_reconstructed_pending_recovery": len(invalid_runs),
                       "valid_with_exact_minilm_matches": len(matched_valid)},
        "v6_minilm_match_key_set": {"path": str(v6_bridge_keys_path.resolve()),
                                    "sha256": sha(v6_bridge_keys_path),
                                    "distinct_match_keys": len(old_keys),
                                    "reused_key_set_exactly_equal": True},
        "unchanged_source_files": file_identity_checks,
        "unchanged_minilm_candidate_source_files": minilm_identity_checks,
        "runs": all_runs,
        "checks": {"vectors_opened": False, "outcomes_opened": False,
                   "historical_query_embeddings_opened": False,
                   "prior_exact_token_digests_read_from_v6_receipt": True,
                   "newly_invalid_runs_not_claimed_reusable": True},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["receipt_path"] = str(output.resolve())
    result["receipt_sha256"] = sha(output)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v6-receipt", type=Path, required=True)
    p.add_argument("--jina-family-receipt", type=Path, required=True)
    p.add_argument("--corrected-family-receipt", type=Path, required=True)
    p.add_argument("--minilm-family-receipt", type=Path, required=True)
    p.add_argument("--selectors-json", type=Path, required=True)
    p.add_argument("--v6-bridge-keys", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    selectors = [Path(x) for x in json.loads(a.selectors_json.read_text())]
    print(json.dumps(audit(a.v6_receipt, a.jina_family_receipt,
                           a.corrected_family_receipt, a.minilm_family_receipt, selectors,
                           a.v6_bridge_keys, a.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
