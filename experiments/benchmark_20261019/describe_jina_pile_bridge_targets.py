"""Reconstruct only the two registered Jina Pile streams with bad v6 labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .recover_jina_pile_bridge_targets import (
    index_jina_pile_sources,
    reconstruct_jina_target_runs,
    sha,
)


EXPECTED = {
    "00003": {"start": 64708, "stop": 67969, "rows": 3261, "tokens": 1467430},
    "00007": {"start": 262106, "stop": 262147, "rows": 41, "tokens": 18249},
}


def build(v6_path: Path, jina_receipt_path: Path, corrected_receipt_path: Path) -> dict:
    v6 = json.loads(v6_path.read_text())
    jina_receipt = json.loads(jina_receipt_path.read_text())
    corrected = json.loads(corrected_receipt_path.read_text())
    family_record = corrected["corrected_family_sidecar"]
    family_path = Path(family_record["path"])
    if sha(family_path) != family_record["sha256"]:
        raise ValueError("corrected family sidecar SHA mismatch")
    pile = next(x for x in jina_receipt["blocks"] if x["block"] == "en-pile")
    source_by_shard = index_jina_pile_sources(pile)
    family = np.load(family_path, mmap_mode="r", allow_pickle=False)
    reconstructed = reconstruct_jina_target_runs(v6, family_path, jina_receipt)
    if len(reconstructed) != len(EXPECTED):
        raise ValueError("unexpected reconstructed target count")
    descriptors = []
    for item in reconstructed:
        shard = item["shard"]
        expected = EXPECTED.get(shard)
        if expected is None:
            raise ValueError(f"unexpected target shard {shard}")
        if (item["row_start"], item["row_stop"], item["row_stop"] - item["row_start"],
                item["novel_token_count"]) != (expected["start"], expected["stop"],
                                                expected["rows"], expected["tokens"]):
            raise ValueError(f"target does not match registered exact range/counts: {item}")
        source = source_by_shard[shard]
        global_rows = np.arange(item["global_start"], item["global_stop"], dtype="<u8")
        descriptor = dict(item)
        descriptor["source_binding"] = {
            "path": source["path"], "rows_used": int(source["rows_used"]),
            "shard_global_start": int(source["global_start"]),
            "shard_global_stop": int(source["global_stop"]),
            "registered_bytes": int(source["bytes"]),
            "registered_mtime_ns": int(source["mtime_ns"]),
            "registered_inode": int(source["inode"]),
            "parquet_metadata_sha256": source["metadata_sha256"],
        }
        descriptor["global_source_rows_sha256"] = hashlib.sha256(global_rows.tobytes()).hexdigest()
        descriptor["family_key_verified_against_corrected_sidecar"] = bool(
            np.all(family[item["global_start"]:item["global_stop"]] ==
                   np.asarray(bytes.fromhex(item["corrected_family_key_hex"]), dtype="V16")))
        if not descriptor["family_key_verified_against_corrected_sidecar"]:
            raise ValueError("family key sidecar check failed")
        descriptors.append(descriptor)
    descriptors.sort(key=lambda x: x["shard"])
    return {
        "schema": "jina-pile-target-stream-descriptors-v1",
        "status": "complete_two_registered_targets",
        "v6_receipt": {"path": str(v6_path.resolve()), "sha256": sha(v6_path)},
        "jina_family_receipt": {"path": str(jina_receipt_path.resolve()),
                                "sha256": sha(jina_receipt_path)},
        "corrected_family_receipt": {"path": str(corrected_receipt_path.resolve()),
                                     "sha256": sha(corrected_receipt_path)},
        "corrected_family_sidecar": {"path": str(family_path.resolve()),
                                     "sha256": family_record["sha256"]},
        "target_runs": descriptors,
        "claims": {"only_two_registered_jina_runs_selected_and_verified": True,
                   "token_payload_read_from_intersecting_rowgroups_only": True,
                   "token_payload_streaming_batch_rows_max": 1024,
                   "physical_decode_granularity": "Parquet pages in row groups intersecting the exact target ranges",
                   "miniLM_payload_read": False, "embeddings_opened": False,
                   "scores_or_outcomes_opened": False,
                   "tokenizer_identity_equivalence":
                       "conditional on the historical Jina producer using the bound token vocabulary; token-ID stream equality only"},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v6-receipt", type=Path, required=True)
    p.add_argument("--jina-family-receipt", type=Path, required=True)
    p.add_argument("--corrected-family-receipt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    result = build(a.v6_receipt, a.jina_family_receipt, a.corrected_family_receipt)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    out = a.output_dir / "target-descriptors.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["receipt_path"] = str(out.resolve())
    result["receipt_sha256"] = sha(out)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
