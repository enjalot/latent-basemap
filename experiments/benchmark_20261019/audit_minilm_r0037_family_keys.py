"""Bind historical R0037 Jina family keys against MiniLM identity families."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jina-family-keys", required=True)
    parser.add_argument("--jina-protected-rows", required=True)
    parser.add_argument("--minilm-family-keys", required=True)
    parser.add_argument("--minilm-source-labels", required=True)
    parser.add_argument("--output-keys", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    jina_families = np.load(args.jina_family_keys, mmap_mode="r", allow_pickle=False)
    rows = np.load(args.jina_protected_rows, mmap_mode="r", allow_pickle=False).astype(np.int64)
    minilm_families = np.load(args.minilm_family_keys, mmap_mode="r", allow_pickle=False)
    labels = np.load(args.minilm_source_labels, mmap_mode="r", allow_pickle=False)
    if (jina_families.dtype != np.dtype("V16") or minilm_families.dtype != np.dtype("V16")
            or labels.shape != minilm_families.shape or np.any(rows >= len(jina_families))):
        raise ValueError("family source arrays have incompatible shapes or dtypes")
    keys = np.unique(jina_families[rows])
    keys = keys[keys != np.void(bytes(16))]
    out = Path(args.output_keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as stream:
        np.save(stream, keys, allow_pickle=False)
    label_names = {0: "fineweb", 1: "redpajama", 2: "pile"}
    matches = {}
    counts = {name: 0 for name in label_names.values()}
    found = {name: [] for name in label_names.values()}
    for start in range(0, len(minilm_families), 4_000_000):
        stop = min(len(minilm_families), start + 4_000_000)
        fam_block = minilm_families[start:stop]
        label_block = labels[start:stop]
        for label, name in label_names.items():
            selected = fam_block[label_block == label]
            matched = np.isin(selected, keys)
            counts[name] += int(np.count_nonzero(matched))
            if np.any(matched):
                found[name].append(np.unique(selected[matched]))
    for name in label_names.values():
        matches[name] = {
            "source_rows": counts[name],
            "unique_query_family_keys_present": int(len(np.unique(np.concatenate(found[name])))) if found[name] else 0,
        }
    Path(args.receipt).write_text(json.dumps({
        "schema": "benchmark-minilm-r0037-family-crossrepresentation-audit-v1",
        "historical_protected_rows": {"path": args.jina_protected_rows,
                                      "sha256": sha256(args.jina_protected_rows),
                                      "rows": int(len(rows))},
        "historical_family_identity": {"path": args.jina_family_keys,
                                      "sha256": sha256(args.jina_family_keys),
                                      "encoding": "registered Jina multilingual V16 family key at mapped R0037 source rows"},
        "minilm_family_identity": {"path": args.minilm_family_keys,
                                   "sha256": sha256(args.minilm_family_keys),
                                   "source_labels_path": args.minilm_source_labels,
                                   "source_labels_sha256": sha256(args.minilm_source_labels)},
        "external_protected_family_keys": {"path": str(out), "sha256": sha256(out),
                                           "rows": int(len(keys)), "dtype": "V16"},
        "matching_rows_by_minilm_source": matches,
        "interpretation": "Only byte-identical source family keys match. Unmatched historical family keys remain a mapping gap; this audit makes no cross-chunking inference.",
        "checks": {"embedding_payloads_opened": False,
                   "old_sealed_query_vectors_opened": False,
                   "vector_values_opened": False,
                   "inference_or_scoring_performed": False,
                   "test_outcomes_read": False},
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
