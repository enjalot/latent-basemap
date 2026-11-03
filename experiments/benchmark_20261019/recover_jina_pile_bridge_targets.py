"""Recover the two Jina Pile runs obscured by the historical family-key bug.

The MiniLM pass first scans only chunk_index and chunk_token_count over all 177
Pile metadata shards, then loads chunk_tokens only from row groups containing a
complete candidate run with one of the two target novel-token counts. It never
opens embeddings, scores, or outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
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


def stat_record(path: Path, expected: dict, prefix: str = "parquet_") -> dict:
    st = path.stat()
    got = {"bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "inode": int(st.st_ino)}
    want = {"bytes": int(expected[prefix + "bytes"]),
            "mtime_ns": int(expected[prefix + "mtime_ns"]),
            "inode": int(expected[prefix + "inode"])}
    if got != want:
        raise ValueError(f"source stat mismatch: {path}: {got} != {want}")
    return got


def metadata_sha(pf: pq.ParquetFile) -> str:
    return hashlib.sha256(json.dumps(
        pf.metadata.to_dict(), sort_keys=True, separators=(",", ":"), default=str
    ).encode()).hexdigest()


def find_complete_candidates(path: Path, source: dict, targets: set[int], batch_rows=8192):
    """Return complete local row intervals whose novel-token count is targeted."""
    before = stat_record(path, source)
    pf = pq.ParquetFile(path)
    msha = metadata_sha(pf)
    if msha != source["parquet_metadata_sha256"]:
        raise ValueError(f"metadata identity mismatch: {path}")
    if "chunk_index" not in pf.schema_arrow.names or "chunk_token_count" not in pf.schema_arrow.names:
        raise ValueError(f"missing chunk metadata columns: {path}")
    candidates = []
    scan_stats = {"complete_runs": 0, "discontinuous_runs": 0,
                  "orphan_continuation_rows": 0, "truncated_full_tail_runs": 0}
    ordered_metadata_hash = hashlib.sha256()
    row = 0
    current = None

    def close(terminal: bool):
        nonlocal current
        if current is not None and terminal:
            scan_stats["complete_runs"] += 1
            if current["novel_tokens"] in targets:
                candidates.append({"path": str(path), "local_start": current["start"],
                                   "local_stop": current["stop"],
                                   "novel_tokens": current["novel_tokens"],
                                   "row_count": current["stop"] - current["start"]})
        elif current is not None:
            scan_stats["discontinuous_runs"] += 1
        current = None

    for batch in pf.iter_batches(columns=["chunk_index", "chunk_token_count"],
                                  batch_size=batch_rows, use_threads=False):
        indices = batch.column(0).to_numpy(zero_copy_only=False)
        counts = batch.column(1).to_numpy(zero_copy_only=False)
        pairs = np.column_stack((np.asarray(indices, dtype="<i8"),
                                 np.asarray(counts, dtype="<i8")))
        ordered_metadata_hash.update(pairs.tobytes(order="C"))
        for index_raw, count_raw in zip(indices, counts):
            index, count = int(index_raw), int(count_raw)
            if count <= 0 or count > 120 or index < 0:
                raise ValueError(f"invalid MiniLM Pile chunk metadata at {path}:{row}")
            if row == 0 and index != 0:
                raise ValueError(f"MiniLM Pile shard does not start at a document boundary: {path}")
            if index == 0:
                # A reset is an explicit document boundary, including when the
                # prior document's last chunk was exactly full-size.
                close(terminal=True)
                current = {"start": row, "stop": row + 1, "next_index": 1,
                           "novel_tokens": count, "last_count": count}
            elif current is None:
                # An initial or post-gap continuation is not a complete document.
                scan_stats["orphan_continuation_rows"] += 1
            elif (index == current["next_index"] and current["last_count"] >= 120
                  and count >= 12):
                current["stop"] = row + 1
                current["next_index"] += 1
                current["novel_tokens"] += count - 12
                current["last_count"] = count
                if count < 120:
                    close(terminal=True)
            else:
                close(terminal=False)
                scan_stats["orphan_continuation_rows"] += 1
                # A nonzero index cannot start a known complete run.
            row += 1
    if current is not None and current["last_count"] == 120:
        scan_stats["truncated_full_tail_runs"] += 1
        close(terminal=False)
    else:
        close(terminal=current is not None)
    if row != int(source["parquet_rows"]):
        raise ValueError(f"metadata scan row count mismatch for {path}: {row}")
    if stat_record(path, source) != before:
        raise ValueError(f"source changed during metadata scan: {path}")
    for item in candidates:
        item["global_start"] = int(source["global_start"]) + item["local_start"]
        item["shard"] = path.name.split("-")[1]
        item["metadata_sha256"] = msha
    return candidates, {"path": str(path), "rows": row, "bytes": before["bytes"],
                        "mtime_ns": before["mtime_ns"], "inode": before["inode"],
                        "metadata_sha256": msha, "candidate_runs": len(candidates),
                        "ordered_chunk_metadata_sha256": ordered_metadata_hash.hexdigest(),
                        **scan_stats}


def rowgroups_for_candidates(pf: pq.ParquetFile, candidates: list[dict]):
    bounds = []
    cursor = 0
    for rg in range(pf.metadata.num_row_groups):
        stop = cursor + pf.metadata.row_group(rg).num_rows
        bounds.append((rg, cursor, stop))
        cursor = stop
    groups = defaultdict(list)
    for ci, c in enumerate(candidates):
        for rg, start, stop in bounds:
            if c["local_start"] < stop and c["local_stop"] > start:
                groups[rg].append((ci, max(c["local_start"], start), min(c["local_stop"], stop), start))
    return groups, bounds


def index_jina_pile_sources(block: dict) -> dict[str, dict]:
    """Map receipt-bound shard IDs to exact global offsets in the vector store."""
    offset = int(block["global_start"])
    by_shard = {}
    for src in block["parquet_sources"]:
        shard = Path(src["path"]).name.split("-")[1]
        if shard in by_shard:
            raise ValueError(f"duplicate Jina Pile shard binding: {shard}")
        by_shard[shard] = {**src, "shard": shard, "global_start": offset,
                           "global_stop": offset + int(src["rows_used"])}
        offset += int(src["rows_used"])
    if offset != int(block["global_stop"]):
        raise ValueError("Jina Pile source-file offsets do not cover registered block")
    return by_shard


def hash_candidate_runs(candidates: list[dict]) -> list[dict]:
    """Read tokens only for candidate-containing row groups and verify streams."""
    by_path = defaultdict(list)
    for i, c in enumerate(candidates):
        c["_candidate_index"] = i
        by_path[c["path"]].append(c)
    states = [{"hasher": hashlib.sha256(), "last": None, "count": 0,
               "rows": 0, "valid": True} for _ in candidates]
    for raw_path, group_candidates in by_path.items():
        path = Path(raw_path)
        # Source stat and metadata were already checked in the prefilter. Check
        # again before token payload reads to close the time-of-check gap.
        source = next((s for s in group_candidates[0]["_source_records"]
                       if s["parquet_path"] == raw_path), None)
        if source is None:
            raise ValueError(f"missing source binding for {path}")
        before = stat_record(path, source)
        pf = pq.ParquetFile(path)
        if metadata_sha(pf) != source["parquet_metadata_sha256"]:
            raise ValueError(f"metadata changed before token read: {path}")
        groups, _ = rowgroups_for_candidates(pf, group_candidates)
        for rg in sorted(groups):
            group_start = sum(pf.metadata.row_group(k).num_rows for k in range(rg))
            batch_start = group_start
            for table in pf.iter_batches(batch_size=1024, row_groups=[rg],
                                         columns=["chunk_index", "chunk_token_count", "chunk_tokens"]):
                batch_stop = batch_start + table.num_rows
                for local_ci, range_left, range_right, _ in groups[rg]:
                    left = max(range_left, batch_start)
                    right = min(range_right, batch_stop)
                    if right <= left:
                        continue
                    candidate = group_candidates[local_ci]
                    ci = int(candidate["_candidate_index"])
                    state = states[ci]
                    local_candidate_start = candidate["local_start"]
                    for local in range(left, right):
                        pos = local - batch_start
                        index = int(table.column("chunk_index")[pos].as_py())
                        n = int(table.column("chunk_token_count")[pos].as_py())
                        tokens = table.column("chunk_tokens")[pos].as_py()
                        if tokens is None or len(tokens) != n:
                            state["valid"] = False
                            continue
                        if local == local_candidate_start:
                            if index != 0:
                                state["valid"] = False
                            novel = tokens
                        else:
                            if state["last"] is None or index != state["rows"]:
                                state["valid"] = False
                            if state["last"] is None or state["last"][-12:] != tokens[:12]:
                                state["valid"] = False
                            novel = tokens[12:]
                        state["hasher"].update(np.asarray(novel, dtype="<i8").tobytes())
                        state["count"] += len(novel)
                        state["rows"] += 1
                        state["last"] = tokens
                batch_start = batch_stop
                del table
        if stat_record(path, source) != before:
            raise ValueError(f"source changed during token read: {path}")
    result = []
    for c, state in zip(candidates, states):
        result.append({**{k: v for k, v in c.items() if not k.startswith("_") and k != "_source_records"},
                       "stream_sha256": state["hasher"].hexdigest(),
                       "actual_novel_tokens": state["count"],
                       "actual_rows": state["rows"],
                       "token_stream_valid": bool(state["valid"] and
                                                   state["count"] == c["novel_tokens"] and
                                                   state["rows"] == c["row_count"])})
    return result


def reconstruct_jina_target_runs(v6: dict, family_path: Path, source_receipt: dict,
                                  chunk_size=500, overlap=50) -> list[dict]:
    family = np.load(family_path, mmap_mode="r", allow_pickle=False)
    pile_block = next(x for x in source_receipt["blocks"] if x["block"] == "en-pile")
    base = int(pile_block["global_start"])
    bad = [r for r in v6["families"] if not r["jina_reconstruction_valid"] or
           not r["complete_document_boundary"]]
    if len(bad) != 2:
        raise ValueError(f"expected two historical invalid runs, found {len(bad)}")
    # `stream_docs` resets local_row per parquet file; v6 run ranges are shard
    # local, not block local. Rebuild the exact block-global start for each
    # registered ordered source file and join by the receipt-bound shard stem.
    source_by_shard = index_jina_pile_sources(pile_block)
    if int(pile_block["global_stop"]) - base != 5_000_000:
        raise ValueError("Jina Pile ordered source rows do not total 5M")

    recovered = []
    for run in bad:
        local_start, local_stop = int(run["jina_row_start"]), int(run["jina_row_stop"])
        if local_stop <= local_start:
            raise ValueError("invalid Jina target interval")
        shard = str(run["jina_shard"])
        src = source_by_shard.get(shard)
        if src is None or local_stop > int(src["rows_used"]):
            raise ValueError(f"Jina target row interval is outside bound shard {shard}")
        global_start = int(src["global_start"]) + local_start
        global_stop = int(src["global_start"]) + local_stop
        keys = family[global_start:global_stop]
        if len(keys) != local_stop - local_start or np.any(keys != keys[0]):
            raise ValueError(f"corrected Jina family is not constant for {run['run_id']}")
        h = hashlib.sha256(); last = None; last_count = None
        novel_count = 0; expected_index = 0
        covered = 0; complete = True
        path = Path(src["path"]); before = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                int(src["bytes"]), int(src["mtime_ns"]), int(src["inode"])):
            raise ValueError(f"Jina Pile source stat mismatch: {path}")
        pf = pq.ParquetFile(path)
        if metadata_sha(pf) != src["metadata_sha256"]:
            raise ValueError(f"Jina Pile source metadata mismatch: {path}")
        rg_start = 0
        payload_rowgroups_read = []
        payload_batches_read = 0
        for rg in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg).num_rows
            rg_stop = rg_start + rg_rows
            l, r = max(local_start, rg_start), min(local_stop, rg_stop)
            if r > l:
                payload_rowgroups_read.append(rg)
                batch_start = rg_start
                for table in pf.iter_batches(batch_size=1024, row_groups=[rg],
                                             columns=["chunk_index", "chunk_token_count", "chunk_tokens"]):
                    payload_batches_read += 1
                    batch_stop = batch_start + table.num_rows
                    left, right = max(l, batch_start), min(r, batch_stop)
                    for loc in range(left, right):
                        pos = loc - batch_start
                        index = int(table.column("chunk_index")[pos].as_py())
                        count = int(table.column("chunk_token_count")[pos].as_py())
                        tokens = table.column("chunk_tokens")[pos].as_py()
                        if (tokens is None or len(tokens) != count or count <= 0 or
                                count > chunk_size or index != expected_index or
                                (last_count is not None and last_count < chunk_size)):
                            complete = False
                        if index == 0:
                            novel = tokens or []
                        else:
                            if (last is None or len(last) < overlap or len(tokens or []) < overlap or
                                    last[-overlap:] != (tokens or [])[:overlap]):
                                complete = False
                            novel = (tokens or [])[overlap:]
                        h.update(np.asarray(novel, dtype="<i8").tobytes())
                        novel_count += len(novel)
                        last = tokens
                        last_count = count
                        expected_index += 1
                        covered += 1
                    batch_start = batch_stop
                    del table
            rg_start = rg_stop
        after = path.stat()
        if (after.st_size, after.st_mtime_ns, after.st_ino) != (
                before.st_size, before.st_mtime_ns, before.st_ino):
            raise ValueError(f"Jina Pile source changed during read: {path}")
        if covered != local_stop - local_start:
            raise ValueError(f"Jina target interval coverage mismatch: {run['run_id']}")
        terminal = last is not None and last_count is not None and last_count < chunk_size
        item = {"run_id": run["run_id"], "shard": shard,
                "row_start": local_start, "row_stop": local_stop,
                "global_start": global_start, "global_stop": global_stop,
                "novel_token_count": novel_count, "stream_sha256": h.hexdigest(),
                "payload_rowgroups_read": payload_rowgroups_read,
                "payload_batches_read": payload_batches_read,
                "payload_batch_size_max": 1024,
                "corrected_family_key_hex": bytes(keys[0]).hex(),
                "corrected_family_constant": True, "sequential_indices": complete,
                "overlap_valid": complete, "terminal_chunk_complete": bool(terminal),
                "complete": bool(complete and terminal)}
        if not item["complete"] or novel_count != int(run["token_count"]):
            raise ValueError(f"corrected Jina token reconstruction failed: {item}")
        recovered.append(item)
    return recovered


def run(args) -> dict:
    out = Path(args.output_dir).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    v6_path, jf_path = Path(args.v6_receipt).resolve(), Path(args.jina_family_receipt).resolve()
    mf_path = Path(args.minilm_family_receipt).resolve()
    corrected_receipt_path = Path(args.corrected_family_receipt).resolve()
    target_descriptor_path = Path(args.target_descriptors).resolve()
    target_descriptors_sha = sha(target_descriptor_path)
    target_descriptors = json.loads(target_descriptor_path.read_text())
    if (target_descriptors.get("schema") != "jina-pile-target-stream-descriptors-v1" or
            target_descriptors.get("status") != "complete_two_registered_targets"):
        raise ValueError("target descriptor receipt is not complete/recognized")
    corrected_receipt = json.loads(corrected_receipt_path.read_text())
    family_path = Path(corrected_receipt["corrected_family_sidecar"]["path"])
    if sha(family_path) != corrected_receipt["corrected_family_sidecar"]["sha256"]:
        raise ValueError("corrected family sidecar binding mismatch")
    v6 = json.loads(v6_path.read_text())
    jreceipt = json.loads(jf_path.read_text())
    mreceipt = json.loads(mf_path.read_text())
    if mreceipt.get("status") not in ("verified", "verified_with_registered_quarantine") or jreceipt.get("dataset_id") != "jina-multilingual":
        raise ValueError("unverified family receipt input")
    minilm_family_path = Path(mreceipt["family_sidecar"]["path"])
    minilm_family_sha_before = sha(minilm_family_path)
    if minilm_family_sha_before != mreceipt["family_sidecar"]["sha256"]:
        raise ValueError("MiniLM family sidecar hash differs from its identity receipt")
    jina_targets = reconstruct_jina_target_runs(v6, family_path, jreceipt)
    registered_targets = {x["run_id"]: x for x in target_descriptors["target_runs"]}
    if len(registered_targets) != 2:
        raise ValueError("target descriptor must bind exactly two registered runs")
    for target in jina_targets:
        prior = registered_targets.get(target["run_id"])
        fields = ("shard", "row_start", "row_stop", "global_start", "global_stop",
                  "novel_token_count", "stream_sha256", "corrected_family_key_hex")
        if prior is None or any(prior.get(k) != target.get(k) for k in fields):
            raise ValueError(f"reconstructed Jina run differs from target descriptor: {target['run_id']}")
    target_counts = {int(r["novel_token_count"]) for r in jina_targets}

    pile_sources = [dict(s, _source_records=None) for s in mreceipt["sources"] if s["corpus"] == "pile"]
    if len(pile_sources) != 177:
        raise ValueError(f"expected 177 MiniLM Pile metadata shards, found {len(pile_sources)}")
    pile_sources.sort(key=lambda s: int(s["global_start"]))
    expected_rows = int(v6["candidate_metadata_scan"]["rows_read"])
    cursor = int(pile_sources[0]["global_start"])
    for source in pile_sources:
        if int(source["global_start"]) != cursor:
            raise ValueError("MiniLM Pile metadata source records are not globally contiguous")
        cursor += int(source["parquet_rows"])
    if cursor - int(pile_sources[0]["global_start"]) != expected_rows:
        raise ValueError("MiniLM Pile source row total differs from prior full metadata receipt")
    meta = []; candidate_runs = []
    for s in pile_sources:
        p = Path(s["parquet_path"])
        found, record = find_complete_candidates(p, s, target_counts)
        for c in found:
            c["_source_records"] = pile_sources
        candidate_runs.extend(found); meta.append(record)
    if sum(x["rows"] for x in meta) != expected_rows:
        raise ValueError("MiniLM Pile metadata scan did not cover the bound full source row count")
    token_runs = hash_candidate_runs(candidate_runs) if candidate_runs else []
    matches = []
    minilm_families = np.load(minilm_family_path, mmap_mode="r", allow_pickle=False)
    jina_by_digest = {x["stream_sha256"]: x for x in jina_targets}
    for candidate in token_runs:
        target = jina_by_digest.get(candidate["stream_sha256"])
        if target is None:
            continue
        if not candidate["token_stream_valid"]:
            raise ValueError("token candidate stream validation failed")
        start, stop = int(candidate["global_start"]), int(candidate["global_start"]) + int(candidate["row_count"])
        keys = minilm_families[start:stop]
        if len(keys) != stop-start or np.any(keys != keys[0]):
            raise ValueError("MiniLM candidate run does not map to one protected family key")
        matches.append({"jina_run_id": target["run_id"], "minilm_shard": candidate["shard"],
                        "minilm_global_start": start, "minilm_global_stop": stop,
                        "minilm_family_key_hex": bytes(keys[0]).hex(),
                        "novel_token_count": candidate["novel_tokens"],
                        "token_stream_sha256": candidate["stream_sha256"]})
    del minilm_families
    minilm_family_sha_after = sha(minilm_family_path)
    if minilm_family_sha_after != minilm_family_sha_before:
        raise ValueError("MiniLM family sidecar changed during candidate matching")
    keys = np.asarray(sorted({bytes.fromhex(x["minilm_family_key_hex"]) for x in matches}), dtype="V16")
    keys_path = out / "recovered-minilm-pile-protected-family-keys.v16.npy"
    with keys_path.open("wb") as f: np.save(f, keys, allow_pickle=False)
    result = {
        "schema": "jina-minilm-pile-targeted-token-bridge-recovery-v1",
        "status": "complete_exact_target_scan",
        "v6_receipt": {"path": str(v6_path), "sha256": sha(v6_path)},
        "jina_family_receipt": {"path": str(jf_path), "sha256": sha(jf_path)},
        "corrected_family_receipt": {"path": str(corrected_receipt_path), "sha256": sha(corrected_receipt_path)},
        "target_descriptors": {"path": str(target_descriptor_path),
                               "sha256": target_descriptors_sha},
        "minilm_family_receipt": {"path": str(mf_path), "sha256": sha(mf_path)},
        "minilm_family_receipt_status": mreceipt.get("status"),
        "minilm_registered_quarantine": mreceipt.get("quarantined_shards", []),
        "corrected_jina_target_runs": jina_targets,
        "minilm_metadata_scan": {"source_shards_expected": 177, "source_shards_scanned": len(meta),
                                 "rows_scanned": sum(x["rows"] for x in meta),
                                 "complete_document_runs": sum(x["complete_runs"] for x in meta),
                                 "discontinuous_runs": sum(x["discontinuous_runs"] for x in meta),
                                 "orphan_continuation_rows": sum(x["orphan_continuation_rows"] for x in meta),
                                 "truncated_full_tail_runs": sum(x["truncated_full_tail_runs"] for x in meta),
                                 "candidate_runs_found": len(candidate_runs), "files": meta},
        "minilm_family_sidecar": {"path": str(minilm_family_path),
                                  "sha256_before": minilm_family_sha_before,
                                  "sha256_after": minilm_family_sha_after},
        "minilm_token_candidate_reads": token_runs,
        "exact_token_stream_matches": matches,
        "new_protected_minilm_family_keys": {"path": str(keys_path), "sha256": sha(keys_path),
                                              "count": len(keys), "dtype": "V16"},
        "claims": {"whole_miniLM_pile_metadata_covered": len(meta) == 177,
                   "token_payload_read_only_for_target_candidate_rowgroups": True,
                   "embeddings_opened": False, "scores_or_outcomes_opened": False,
                   "tokenizer_identity_equivalence": "conditional on historical Jina and MiniLM producers using the same bert-base-uncased vocabulary; byte-exact token-ID equality only"},
    }
    receipt = out / "receipt.json"
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["receipt_path"] = str(receipt)
    result["receipt_sha256"] = sha(receipt)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v6-receipt", required=True)
    p.add_argument("--jina-family-receipt", required=True)
    p.add_argument("--corrected-family-receipt", required=True)
    p.add_argument("--target-descriptors", required=True)
    p.add_argument("--minilm-family-receipt", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    print(json.dumps(run(a), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
