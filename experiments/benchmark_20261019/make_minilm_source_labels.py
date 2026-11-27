"""Materialize a compact base-corpus stratum label per MiniLM source row."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


LABELS = {"fineweb": 0, "redpajama": 1, "pile": 2}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(manifest_path: Path, output_path: Path, receipt_path: Path) -> dict:
    manifest_path = manifest_path.resolve()
    manifest_sha = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    records = manifest.get("source_records", [])
    if not records or set(record.get("corpus") for record in records) != set(LABELS):
        raise ValueError("MiniLM source manifest must contain exactly FineWeb, RedPajama, and Pile")
    expected_rows = int(manifest["expected_rows"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.uint8, shape=(expected_rows,))
    cursor = 0
    source_runs = []
    for record in records:
        corpus = record["corpus"]
        rows = int(record["shape"][0])
        start, stop = cursor, cursor + rows
        if stop > expected_rows:
            raise ValueError("source manifest row counts exceed expected_rows")
        labels[start:stop] = LABELS[corpus]
        source_runs.append({"corpus": corpus, "label": LABELS[corpus], "start": start,
                            "stop": stop, "rows": rows, "path": record["path"],
                            "dtype": record["dtype"], "shape": record["shape"],
                            "ignored_trailing_bytes": record.get("ignored_trailing_bytes", 0)})
        cursor = stop
    if cursor != expected_rows:
        raise ValueError(f"source manifest row total {cursor} != expected_rows {expected_rows}")
    labels.flush(); labels._mmap.close()
    result = {"schema": "benchmark-minilm-source-strata-v1", "status": "verified",
        "dataset_id": manifest["dataset_id"],
        "source_vector_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "labels": {"path": str(output_path), "dtype": "uint8", "shape": [expected_rows],
                   "bytes": output_path.stat().st_size, "sha256": sha(output_path)},
        "label_values": {str(value): name for name, value in LABELS.items()},
        "source_runs": source_runs,
        "checks": {"embedding_values_opened": False, "metadata_values_opened": False,
                   "row_labels_derived_only_from_ordered_source_manifest": True},
        "extractor_code_sha256": sha(Path(__file__).resolve())}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.manifest, args.output, args.receipt), indent=2))


if __name__ == "__main__":
    main()
