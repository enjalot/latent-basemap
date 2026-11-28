"""Map prior MiniLM base-corpus val/test source selectors to current rows.

The original selector stores per-corpus raw source row positions. This maps
those positions through the current ordered source manifest; no old embedding
arrays, coordinates, or outcomes are opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = ("fineweb", "redpajama", "pile")
OLD_HELDOUTS = {
    "minilm-base-2m": Path("/data2/monet/minilm-base-2m/held_out.json"),
    "minilm-mixpilot-2m": Path("/data2/monet/minilm-mixpilot-2m/held_out.json"),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract(manifest_path: Path, output_path: Path, receipt_path: Path,
            heldout_paths: dict[str, Path] | None = None) -> dict:
    manifest_path = manifest_path.resolve()
    manifest_sha = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    records = manifest.get("source_records", [])
    if not records:
        raise ValueError("empty MiniLM source manifest")
    source_intervals: dict[str, list[tuple[int, int, Path]]] = {name: [] for name in BASE}
    cursor = 0
    for record in records:
        corpus = record["corpus"]
        rows = int(record["shape"][0])
        start, stop = cursor, cursor + rows
        if corpus in source_intervals:
            source_intervals[corpus].append((start, stop, Path(record["path"]).resolve()))
        cursor = stop
    if cursor != int(manifest["expected_rows"]):
        raise ValueError("MiniLM source record row sum differs from expected_rows")
    roots = {name: source_intervals[name][0][2].parents[0] for name in BASE}
    # The original draw's Corpus.gather uses sorted(glob(<corpus>/train/*.npy).
    # Check that every current shard list is that same sorted list.
    for name in BASE:
        paths = [item[2] for item in source_intervals[name]]
        if paths != sorted(paths):
            raise ValueError(f"current source shard order is not lexical for {name}")
        if any(path.parent != roots[name] for path in paths):
            raise ValueError(f"source root changed within corpus {name}")
    inputs = OLD_HELDOUTS if heldout_paths is None else heldout_paths
    global_rows: list[int] = []
    source_records = []
    per_draw_counts: dict[str, dict[str, dict[str, int]]] = {}
    selector_rows_by_draw: dict[str, np.ndarray] = {}
    for draw_name, path in inputs.items():
        path = path.resolve()
        value = json.loads(path.read_text())
        draw_arrays: list[np.ndarray] = []
        counts: dict[str, dict[str, int]] = {}
        for role in ("val_idx", "test_idx"):
            if role not in value:
                raise ValueError(f"missing {role} selectors in {path}")
            counts[role] = {}
            for corpus in BASE:
                if corpus not in value[role]:
                    raise ValueError(f"missing {corpus} selector in {path}:{role}")
                local = np.asarray(value[role][corpus], dtype=np.int64)
                if local.ndim != 1 or len(np.unique(local)) != len(local):
                    raise ValueError(f"invalid {corpus} row selectors in {path}:{role}")
                corpus_rows = sum(stop - start for start, stop, _ in source_intervals[corpus])
                if np.any(local < 0) or np.any(local >= corpus_rows):
                    raise ValueError(f"{corpus} selector out of bounds in {path}:{role}")
                resolved = source_intervals[corpus][0][0] + local
                draw_arrays.append(resolved)
                counts[role][corpus] = int(len(local))
        draw_rows = np.concatenate(draw_arrays)
        if len(np.unique(draw_rows)) != len(draw_rows):
            raise ValueError(f"overlapping or duplicate selectors within prior draw: {draw_name}")
        selector_rows_by_draw[draw_name] = draw_rows
        global_rows.extend(draw_rows.tolist())
        source_records.append({"draw": draw_name, "path": str(path), "sha256": sha(path),
            "counts_by_role_and_corpus": counts,
            "mapped_current_global_rows": int(len(draw_rows)),
            "selector_semantics": "per-corpus local source rows from the frozen MiniLM draw's sorted shard concatenation"})
        per_draw_counts[draw_name] = counts
    combined = np.unique(np.asarray(global_rows, dtype=np.int64))
    overlaps = {}
    names = list(selector_rows_by_draw)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlaps[f"{left}:{right}"] = int(np.intersect1d(
                selector_rows_by_draw[left], selector_rows_by_draw[right], assume_unique=False).size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, combined, allow_pickle=False)
    result = {"schema": "benchmark-minilm-prior-protected-rows-v1", "status": "verified",
        "dataset_id": manifest["dataset_id"],
        "current_source_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "protected_rows": {"path": str(output_path), "dtype": "int64", "shape": [len(combined)],
            "bytes": output_path.stat().st_size, "sha256": sha(output_path)},
        "prior_heldout_registries": source_records,
        "mapped_rows_by_draw": {key: len(value) for key, value in selector_rows_by_draw.items()},
        "unique_current_source_rows": int(len(combined)),
        "cross_draw_overlap_rows": overlaps,
        "shard_lineage": {name: [{"start": start, "stop": stop, "path": str(path)}
            for start, stop, path in intervals] for name, intervals in source_intervals.items()},
        "producer": {"path": "/home/enjalot/code/latent-basemap/experiments/sandbox/minilm_mix_draw.py",
            "sha256": sha(Path("/home/enjalot/code/latent-basemap/experiments/sandbox/minilm_mix_draw.py"))},
        "checks": {"prior_embedding_values_opened": False, "prior_coordinates_or_outcomes_opened": False,
            "social_registers_mapped": False, "base_register_selectors_mapped": True,
            "current_source_embedding_values_opened": False},
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    tmp.replace(receipt_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.manifest, args.output, args.receipt), indent=2))


if __name__ == "__main__":
    main()
