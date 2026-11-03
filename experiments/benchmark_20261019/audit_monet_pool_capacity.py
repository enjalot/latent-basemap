"""Count CLIP-pool rows removed by registered prior MONET roles/identity keys."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _member(sorted_keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    if not len(sorted_keys):
        return np.zeros(len(values), dtype=bool)
    at = np.searchsorted(sorted_keys, values)
    clipped = np.minimum(at, len(sorted_keys) - 1)
    return (at < len(sorted_keys)) & (sorted_keys[clipped] == values)


def audit(output: Path, *, block_rows: int = 1_000_000) -> dict:
    base = Path("/data/latent-basemap/sandbox/hierarchy-20261018")
    metadata = base / "monet-identity-metadata-v1"
    regional = base / "monet-regional-roles-v1"
    transfer = Path("/data/latent-basemap/sandbox/hierarchy-transfer-20261018/training-panels-v1")
    n = 19_344_847
    source_rows = []
    family_keys = [np.load(transfer / "monet-protected-families.u64.npy"),
                   np.load(regional / "query-families.u64.npy")]
    image_keys = [np.load(transfer / "monet-protected-identities.npy"),
                  np.load(regional / "query-identities.npy")]
    for path in [transfer / "monet-protected-rows.u32.npy", regional / "protected-rows.u32.npy"]:
        source_rows.append(np.load(path))
    for folder in sorted(regional.glob("*d-w*")):
        for name in ("development-fullpos.u32.npy", "confirmation-fullpos.u32.npy",
                     "reference-fullpos.u32.npy"):
            path = folder / name
            if path.exists():
                source_rows.append(np.load(path))
    rows = np.unique(np.concatenate(source_rows)).astype(np.uint32, copy=False)
    clusters = np.load(metadata / "cluster.u64.npy", mmap_mode="r", allow_pickle=False)
    prefixes = np.load(metadata / "id-prefix.u16.npy", mmap_mode="r", allow_pickle=False)
    values = np.load(metadata / "id-value.u64.npy", mmap_mode="r", allow_pickle=False)
    family_keys.append(clusters[rows])
    dtype = np.dtype([("prefix", "<u2"), ("value", "<u8")])
    ids = np.empty(len(rows), dtype=dtype)
    ids["prefix"], ids["value"] = prefixes[rows], values[rows]
    image_keys.append(ids)
    fam = np.unique(np.concatenate(family_keys))
    image = np.unique(np.concatenate(image_keys))
    fam.sort(); image.sort()
    blocked = 0
    family_blocked = 0
    image_blocked = 0
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        source = np.arange(start, stop, dtype=np.uint32)
        f = _member(fam, clusters[start:stop])
        k = np.empty(len(source), dtype=dtype)
        k["prefix"], k["value"] = prefixes[start:stop], values[start:stop]
        im = _member(image, k)
        direct = _member(rows, source) | f | im
        blocked += int(direct.sum())
        family_blocked += int(f.sum())
        image_blocked += int(im.sum())
    inputs = [metadata / "summary.json", regional / "contract.json", regional / "summary.json",
              transfer / "summary.json", transfer / "monet-protected-rows.u32.npy", transfer / "monet-protected-families.u64.npy",
              transfer / "monet-protected-identities.npy", regional / "protected-rows.u32.npy",
              regional / "query-families.u64.npy", regional / "query-identities.npy"]
    for folder in sorted(regional.glob("*d-w*")):
        for name in ("development-fullpos.u32.npy", "confirmation-fullpos.u32.npy", "reference-fullpos.u32.npy"):
            path = folder / name
            if path.exists(): inputs.append(path)
    result = {
        "schema": "monet-clip-existing-pool-capacity-audit-v1", "status": "measured_direct_identity_overlap",
        "dataset_id": "monet-clip", "candidate_pool_rows": n,
        "required_distinct_role_rows": 13_008_192,
        "registered_protected_source_rows_unique": len(rows),
        "protected_family_keys_unique": len(fam), "protected_image_identity_keys_unique": len(image),
        "candidate_rows_directly_excluded_by_registered_source_row_or_family_or_image_id": blocked,
        "directly_excluded_rows_are_a_lower_bound_on_final_exclusions": True,
        "candidate_rows_matching_protected_family": family_blocked,
        "candidate_rows_matching_protected_image_identity": image_blocked,
        "remaining_rows_before_exact_vector_closure_and_candidate_component_boundaries": n - blocked,
        "remaining_rows_is_upper_bound_on_final_eligible_candidate_rows": True,
        "possible_role_capacity_at_direct_key_stage_only": bool(n - blocked >= 13_008_192),
        "note": "Direct-key exclusions are a lower bound and remaining candidate rows are an upper bound on final eligibility, not an eligibility certificate: exact-vector aliases and non-candidate transitive bridges remain pending the full-position CLIP digest scan.",
        "input_files": [{"path": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
                         "sha256": sha(p)} for p in inputs],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(audit(a.output), indent=2))


if __name__ == "__main__":
    main()
