"""Re-encode R0037's source metadata into MiniLM's family-key contract."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key(value: str) -> np.void:
    return np.void(hashlib.blake2b(value.encode("utf-8"), digest_size=16).digest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jina-family-receipt", required=True)
    parser.add_argument("--jina-protected-rows", required=True)
    parser.add_argument("--minilm-family-receipt", required=True)
    parser.add_argument("--minilm-family-keys", required=True)
    parser.add_argument("--minilm-source-labels", required=True)
    parser.add_argument("--output-keys", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    jina_receipt = json.loads(Path(args.jina_family_receipt).read_text())
    minilm_receipt = json.loads(Path(args.minilm_family_receipt).read_text())
    qrows = np.load(args.jina_protected_rows, mmap_mode="r", allow_pickle=False).astype(np.int64)
    out_keys: list[np.void] = []
    counts = {"fineweb": 0, "redpajama": 0, "pile": 0}
    unmapped = {"fineweb": 0, "redpajama": 0, "pile": 0}
    shard_witnesses: list[dict] = []
    name_to_minilm_pile_shard = {
        Path(x["parquet_path"]).name: int(i)
        for i, x in enumerate([s for s in minilm_receipt["sources"] if s["corpus"] == "pile"])
    }
    for corpus, block_name, field in (
        ("fineweb", "en-fineweb-edu", "url"),
        ("redpajama", "en-redpajama", "doc_id"),
        ("pile", "en-pile", "chunk_index"),
    ):
        block = next(x for x in jina_receipt["blocks"] if x["block"] == block_name)
        lo, hi = int(block["global_start"]), int(block["global_stop"])
        block_rows = qrows[(qrows >= lo) & (qrows < hi)] - lo
        counts[corpus] = int(len(block_rows))
        file_start = 0
        for source in block["parquet_sources"]:
            used = int(source["rows_used"])
            local_rows = block_rows[(block_rows >= file_start) & (block_rows < file_start + used)] - file_start
            file_start += used
            if not len(local_rows):
                continue
            path = Path(source["path"])
            if corpus == "pile":
                if path.name not in name_to_minilm_pile_shard:
                    # A missing 120-token source shard has no rows in MiniLM
                    # to protect; keep the unmapped count visible in receipt.
                    unmapped[corpus] += int(len(local_rows))
                    shard_witnesses.append({"corpus": corpus, "jina_parquet": str(path),
                                            "selected_rows": int(len(local_rows)),
                                            "mapping": "no matching source shard in MiniLM; no MiniLM rows exist for this shard"})
                    continue
                shard_index = name_to_minilm_pile_shard[path.name]
            else:
                shard_index = -1
            pf = pq.ParquetFile(path)
            target = {int(r): None for r in local_rows}
            local_offset = run = 0
            selected_rows = set(target)
            for batch in pf.iter_batches(columns=[field], batch_size=65_536):
                values = batch.column(0).to_pylist() if corpus != "pile" else np.asarray(batch.column(0))
                for value in values:
                    if local_offset in selected_rows:
                        if corpus == "pile":
                            target[local_offset] = key(f"{shard_index}:{run}")
                        else:
                            if value is None or not str(value):
                                raise ValueError(f"missing family value at {path}:{local_offset}")
                            target[local_offset] = key(str(value))
                    if corpus == "pile" and int(value) == 0:
                        run += 1
                    local_offset += 1
                    if local_offset >= max(selected_rows) + 1:
                        break
                if local_offset >= max(selected_rows) + 1:
                    break
            if not all(value is not None for value in target.values()):
                raise ValueError(f"parquet failed to provide all selected family rows: {path}")
            out_keys.extend(target[int(r)] for r in local_rows)
            shard_witnesses.append({"corpus": corpus, "jina_parquet": str(path),
                                    "jina_parquet_sha256": sha256(path),
                                    "miniLM_pile_shard_index": shard_index if corpus == "pile" else None,
                                    "selected_rows": int(len(local_rows)),
                                    "source_field": field})
    mapped_count = len(out_keys)
    if mapped_count + sum(unmapped.values()) != len(qrows):
        raise ValueError(f"mapped {mapped_count} plus left {sum(unmapped.values())} unmapped of {len(qrows)} R0037 rows")
    unique_keys = np.unique(np.asarray(out_keys, dtype="V16"))
    output = Path(args.output_keys)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.save(stream, unique_keys, allow_pickle=False)
    families = np.load(args.minilm_family_keys, mmap_mode="r", allow_pickle=False)
    labels = np.load(args.minilm_source_labels, mmap_mode="r", allow_pickle=False)
    label_numbers = {"fineweb": 0, "redpajama": 1, "pile": 2}
    present: dict[str, dict] = {}
    for name, label in label_numbers.items():
        count, hits = 0, []
        for start in range(0, len(families), 4_000_000):
            stop = min(len(families), start + 4_000_000)
            fam = families[start:stop]
            source_labels = labels[start:stop]
            selected = fam[source_labels == label]
            matched = np.isin(selected, unique_keys)
            count += int(np.count_nonzero(matched))
            if np.any(matched):
                hits.append(np.unique(selected[matched]))
        found = np.unique(np.concatenate(hits)) if hits else np.empty(0, dtype="V16")
        present[name] = {"matching_source_rows": count,
                         "query_family_keys_present": int(len(found)),
                         "query_family_keys_total": int(np.count_nonzero(unique_keys.size))}
    # Replace the compact expression above with an auditable number in the receipt.
    for info in present.values():
        info["query_family_keys_total"] = int(len(unique_keys))
    Path(args.receipt).write_text(json.dumps({
        "schema": "benchmark-minilm-r0037-family-rederivation-v1",
        "status": "verified" if not any(unmapped.values()) else "partial",
        "historical_source_family_rows": {"path": args.jina_protected_rows,
                                          "sha256": sha256(args.jina_protected_rows),
                                          "rows": int(len(qrows)), "rows_by_corpus": counts,
                                          "rows_rederived": mapped_count, "rows_without_minilm_shard": unmapped},
        "jina_family_source_receipt": {"path": args.jina_family_receipt,
                                       "sha256": sha256(args.jina_family_receipt)},
        "minilm_family_receipt": {"path": args.minilm_family_receipt,
                                  "sha256": sha256(args.minilm_family_receipt)},
        "minilm_family_key_contract": "FineWeb raw str(url); RedPajama raw str(doc_id); Pile BLAKE2b-128(str(corpus_shard_index)+':'+zero-based per-shard chunk_index run)",
        "external_protected_family_keys": {"path": str(output), "sha256": sha256(output),
                                           "rows": int(len(unique_keys)), "dtype": "V16"},
        "matched_minilm_families": present,
        "source_shard_witnesses": shard_witnesses,
        "limits": "Pile family equivalence depends on matching source-shard stem and chunk_index document-run ordinal between the 500-token and 120-token source chunkers. No vectors or outcomes were read.",
        "checks": {"embedding_payloads_opened": False, "old_sealed_query_vectors_opened": False,
                   "vector_values_opened": False, "inference_or_scoring_performed": False,
                   "test_outcomes_read": False},
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
