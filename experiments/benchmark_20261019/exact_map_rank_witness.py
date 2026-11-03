"""Independent FP64 scalar checks for saved exact-map rank intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar_witness(summary_path: str | Path, query_map_path: str | Path,
                   reference_map_path: str | Path, query_ids_path: str | Path,
                   reference_ids_path: str | Path, truth_dir: str | Path,
                   output_path: str | Path) -> dict:
    summary_path = Path(summary_path).resolve()
    query_map_path, reference_map_path = Path(query_map_path).resolve(), Path(reference_map_path).resolve()
    query_ids_path, reference_ids_path = Path(query_ids_path).resolve(), Path(reference_ids_path).resolve()
    truth_dir, output_path = Path(truth_dir).resolve(), Path(output_path).resolve()
    summary = json.loads(summary_path.read_text())
    query_map = np.load(query_map_path, mmap_mode="r", allow_pickle=False)
    reference_map = np.load(reference_map_path, mmap_mode="r", allow_pickle=False)
    query_ids = np.load(query_ids_path, mmap_mode="r", allow_pickle=False)
    reference_ids = np.load(reference_ids_path, mmap_mode="r", allow_pickle=False)
    offsets = np.load(truth_dir / "offsets.i64.npy", mmap_mode="r", allow_pickle=False)
    truth_ids = np.load(truth_dir / "ids.i64.npy", mmap_mode="r", allow_pickle=False)
    rank_strict = np.load(summary_path.parent / summary["arrays"]["rank_strictly_closer"],
                          mmap_mode="r", allow_pickle=False)
    rank_ties = np.load(summary_path.parent / summary["arrays"]["rank_tie_count"],
                        mmap_mode="r", allow_pickle=False)
    if query_map.shape[0] != len(query_ids) or reference_map.shape[0] != len(reference_ids):
        raise ValueError("map coordinate and stable-ID array lengths disagree")
    if len(np.unique(query_ids)) != len(query_ids) or len(np.unique(reference_ids)) != len(reference_ids):
        raise ValueError("scalar witness requires unique stable IDs")
    # ID lookup permits reference permutation while preserving the exact same set.
    sort_order = np.argsort(reference_ids, kind="stable")
    sorted_ids = np.asarray(reference_ids[sort_order], dtype=np.int64)
    if (offsets.ndim != 1 or len(offsets) != len(query_ids) + 1
            or len(offsets) == 0 or int(offsets[0]) != 0
            or np.any(np.diff(offsets) < 0)
            or int(offsets[-1]) != len(truth_ids)
            or rank_strict.ndim != 1 or rank_strict.shape != truth_ids.shape
            or rank_ties.ndim != 1 or rank_ties.shape != truth_ids.shape):
        raise ValueError("malformed truth CSR offsets or rank arrays")
    if (query_map.ndim != 2 or reference_map.ndim != 2
            or query_map.shape[1] != reference_map.shape[1]
            or query_ids.ndim != 1 or reference_ids.ndim != 1
            or len(sorted_ids) != len(reference_ids)):
        raise ValueError("malformed map coordinates or stable-ID arrays")
    if not np.isfinite(query_map).all() or not np.isfinite(reference_map).all():
        raise ValueError("non-finite map coordinates in scalar witness inputs")
    witnesses = []
    sample_queries = sorted(set((0, max(0, len(query_ids)//3),
                                 max(0, 2*len(query_ids)//3), len(query_ids)-1)))
    for query_index in sample_queries:
        query_vector = np.asarray(query_map[query_index], dtype=np.float64)
        delta = np.asarray(reference_map, dtype=np.float64) - query_vector[None, :]
        distances = delta[:, 0] * delta[:, 0]
        for dimension in range(1, delta.shape[1]):
            distances += delta[:, dimension] * delta[:, dimension]
        other_ids = np.asarray(reference_ids) != int(query_ids[query_index])
        start, stop = map(int, offsets[query_index:query_index + 2])
        members = []
        for truth_position in range(start, stop):
            truth_id = int(truth_ids[truth_position])
            sorted_position = int(np.searchsorted(sorted_ids, truth_id))
            if sorted_position >= len(sorted_ids) or int(sorted_ids[sorted_position]) != truth_id:
                raise ValueError(f"truth ID {truth_id} is absent from map reference IDs")
            reference_position = int(sort_order[sorted_position])
            target_distance = distances[reference_position]
            expected_strict = int(np.count_nonzero((distances < target_distance) & other_ids))
            expected_ties = int(np.count_nonzero((distances == target_distance) & other_ids))
            observed_strict = int(rank_strict[truth_position])
            observed_ties = int(rank_ties[truth_position])
            if (expected_strict, expected_ties) != (observed_strict, observed_ties):
                raise ValueError(
                    f"rank witness mismatch at query {query_index}, truth ID {truth_id}: "
                    f"expected {(expected_strict, expected_ties)}, got {(observed_strict, observed_ties)}")
            members.append({"truth_id": truth_id, "expected_strict": expected_strict,
                            "saved_strict": observed_strict, "expected_ties": expected_ties,
                            "saved_ties": observed_ties})
        witnesses.append({"query_index": int(query_index),
                          "query_id": int(query_ids[query_index]),
                          "truth_members": len(members), "all_rank_intervals_exact": True,
                          "members": members})

    input_bindings = {
        "score_summary": summary_path,
        "query_map": query_map_path,
        "reference_map": reference_map_path,
        "query_ids": query_ids_path,
        "reference_ids": reference_ids_path,
        "truth_offsets": truth_dir / "offsets.i64.npy",
        "truth_ids": truth_dir / "ids.i64.npy",
        "saved_rank_strict": summary_path.parent / summary["arrays"]["rank_strictly_closer"],
        "saved_rank_ties": summary_path.parent / summary["arrays"]["rank_tie_count"],
    }
    code_path = Path(__file__).resolve()
    receipt = {
        "schema": "benchmark-independent-map-rank-scalar-witness-v2",
        "status": "passed",
        "arithmetic": "FP64 coordinate subtraction; componentwise squares and ordered sum; exact equality; self excluded by stable ID",
        "implementation": {"path": str(code_path), "sha256": sha256(code_path)},
        "inputs": {name: {"path": str(path), "sha256": sha256(path)}
                   for name, path in input_bindings.items()},
        "query_identity": summary["query_artifact_identity"],
        "reference_identity": summary["reference_artifact_identity"],
        "comparison_identity": summary["comparison_identity"],
        "witnesses": witnesses,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    receipt["output_sha256"] = sha256(output_path)
    print(json.dumps({"path": str(output_path), "sha256": receipt["output_sha256"],
                      "witnesses": len(witnesses)}))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--query-map", required=True)
    parser.add_argument("--reference-map", required=True)
    parser.add_argument("--query-ids", required=True)
    parser.add_argument("--reference-ids", required=True)
    parser.add_argument("--truth-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    scalar_witness(args.summary, args.query_map, args.reference_map, args.query_ids,
                   args.reference_ids, args.truth_dir, args.out)


if __name__ == "__main__":
    main()
