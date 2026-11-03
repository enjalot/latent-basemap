"""Card-004 anchor builder (overseer-reviewed): build the sparse anchor for the anchored update by a persistent
GLOBAL-ID join between the S0 draw and the FINAL proportional draw — NOT build_anchor's arange/prefix (invalid:
949,909 of 1.95M common rows change local ID). anchor_ids are FINAL-graph LOCAL indices; targets are the TRAINED
S0 coords at the matched old rows. No Chinese (absent from S0) and no eval rows (already excluded from both draws).
Fixed radius measured from the TRAINED S0 coords. Persists counts/hashes. Usage: build_s0_anchor.py
"""
import json, hashlib, sys
from pathlib import Path
import numpy as np

SB = Path("/data/latent-basemap/sandbox")
S0_SUB = Path("/data/latent-basemap/substrates/jina-ladder-s0")
FINAL_SUB = Path("/data/latent-basemap/substrates/jina-ladder-2m-proportional")
S0_COORDS = SB / "jina-ladder-2m-s0/champion-bs16k/coordinates.npy"
OUT = SB / "jina-ladder-2m-s0/anchor.npz"


def _sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def frame_radius(xy):
    c = xy - np.median(xy, 0); return float(np.percentile(np.linalg.norm(c, axis=1), 90))


def main():
    s0_idx = np.load(S0_SUB / "draw_idx.npy"); s0_sub = np.load(S0_SUB / "subsets.npy", allow_pickle=True).astype(str)
    final_idx = np.load(FINAL_SUB / "draw_idx.npy"); final_sub = np.load(FINAL_SUB / "subsets.npy", allow_pickle=True).astype(str)
    s0_coords = np.asarray(np.load(S0_COORDS), np.float32)
    assert s0_coords.shape[0] == s0_idx.size, f"S0 coords {s0_coords.shape[0]} != draw {s0_idx.size}"

    # persistent global-ID join
    common, s0_local, final_local = np.intersect1d(s0_idx, final_idx, assume_unique=True, return_indices=True)
    # HARD identity assertion for EVERY selected pair
    assert np.array_equal(final_idx[final_local], s0_idx[s0_local]), "global-ID join identity mismatch"
    assert np.array_equal(final_idx[final_local], common)
    # no Chinese / no eval among anchors (Chinese absent from S0 by construction; verify)
    assert (final_sub[final_local] == "ml-cmn_Hani").sum() == 0, "Chinese leaked into anchors"
    assert (s0_sub[s0_local] == "ml-cmn_Hani").sum() == 0

    anchor_ids = final_local.astype(np.int64)                 # FINAL-graph LOCAL indices
    anchor_targets = s0_coords[s0_local].astype(np.float32)   # trained-S0 coords at matched old rows
    assert np.isfinite(anchor_targets).all()
    fixed_radius = frame_radius(s0_coords)                    # from TRAINED S0, per review

    np.savez(OUT, anchor_ids=anchor_ids, anchor_targets=anchor_targets)
    n_cn_final = int((final_sub == "ml-cmn_Hani").sum())
    meta = {"schema": "card004-s0-anchor-2026-09-10", "n_anchor": int(anchor_ids.size),
            "final_draw_rows": int(final_idx.size), "s0_draw_rows": int(s0_idx.size),
            "chinese_in_final_unanchored": n_cn_final, "reordered_common_rows": int((s0_local != final_local).sum()),
            "anchor_ids_are": "FINAL-graph local indices", "targets_from": "trained S0 coords at matched global IDs",
            "fixed_radius_from_trained_S0_p90": round(fixed_radius, 4),
            "anchor_ids_sha": _sha(anchor_ids), "anchor_targets_sha": _sha(anchor_targets),
            "common_global_sha": _sha(common),
            "note": "global-ID join (intersect1d assume_unique); identity asserted per pair; no Chinese/eval anchors; "
                    "Chinese rows in FINAL are UNANCHORED (arriving content). Fixed radius = trained-S0 frame radius."}
    (OUT.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
