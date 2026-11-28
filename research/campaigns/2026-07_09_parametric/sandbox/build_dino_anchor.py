"""Card-005 anchor builder: persistent POOL-POSITION global-ID join between the T0 real draw and the FINAL 2.4M
draw. anchor_ids are FINAL-graph LOCAL indices of the retained (real) old rows; targets are the TRAINED-T0 native
coords at the matched rows. Synthetic (arriving) rows are in FINAL but NOT in T0 -> excluded from the join ->
UNANCHORED (train freely). Identity asserted per pair. Fixed radius = trained-T0 centroid-p90 (native scale). CPU.
NOT build_s0_anchor's prefix assumption. Usage: build_dino_anchor.py
"""
import json, hashlib, sys
from pathlib import Path
import numpy as np

SB = Path("/data/latent-basemap/sandbox")
T0_SUB = Path("/data/latent-basemap/substrates/dino-arrival-t0")
FINAL_SUB = Path("/data/latent-basemap/substrates/dino-arrival-final")
T0_COORDS = SB / "dino-arrival-t0/champion-bs16k/coordinates.npy"
OUT = SB / "dino-arrival-t0/anchor.npz"


def _sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def frame_radius(xy):  # centroid-centered p90 (native scale), matches frame.py convention
    c = xy - xy.mean(0); return float(np.percentile(np.linalg.norm(c, axis=1), 90))


def main():
    t0_idx = np.load(T0_SUB / "draw_idx.npy"); t0_sub = np.load(T0_SUB / "subsets.npy", allow_pickle=True).astype(str)
    final_idx = np.load(FINAL_SUB / "draw_idx.npy"); final_sub = np.load(FINAL_SUB / "subsets.npy", allow_pickle=True).astype(str)
    t0_coords = np.asarray(np.load(T0_COORDS), np.float32)
    assert t0_coords.shape[0] == t0_idx.size, f"T0 coords {t0_coords.shape[0]} != draw {t0_idx.size}"

    # persistent pool-position global-ID join (T0 rows are a subset of FINAL by construction)
    common, t0_local, final_local = np.intersect1d(t0_idx, final_idx, assume_unique=True, return_indices=True)
    assert np.array_equal(final_idx[final_local], t0_idx[t0_local]), "global-ID join identity mismatch"
    assert np.array_equal(final_idx[final_local], common)
    assert common.size == t0_idx.size, f"not all T0 rows found in FINAL ({common.size} != {t0_idx.size})"
    # anchors are REAL only; synthetic (arriving) rows are absent from T0 -> not in common -> unanchored
    assert not np.char.startswith(final_sub[final_local], "synthetic-").any(), "synthetic leaked into anchors"

    anchor_ids = final_local.astype(np.int64)                 # FINAL-graph LOCAL indices
    anchor_targets = t0_coords[t0_local].astype(np.float32)   # trained-T0 native coords at matched real rows
    assert np.isfinite(anchor_targets).all()
    fixed_radius = frame_radius(t0_coords)
    n_synth_final = int(np.char.startswith(final_sub, "synthetic-").sum())

    np.savez(OUT, anchor_ids=anchor_ids, anchor_targets=anchor_targets)
    meta = {"schema": "card005-dino-anchor-2026-09-10", "n_anchor": int(anchor_ids.size),
            "final_rows": int(final_idx.size), "t0_rows": int(t0_idx.size),
            "synthetic_in_final_unanchored": n_synth_final,
            "reordered_common_rows": int((t0_local != final_local).sum()),
            "anchor_ids_are": "FINAL-graph local indices (pool-position global-ID join)",
            "targets_from": "trained T0 native coords at matched pool IDs (NOT fresh-final)",
            "fixed_radius_trained_T0_centroid_p90": round(fixed_radius, 4),
            "anchor_ids_sha": _sha(anchor_ids), "anchor_targets_sha": _sha(anchor_targets), "common_sha": _sha(common),
            "note": "real rows anchored to trained-T0 layout; synthetic rows in FINAL are UNANCHORED (arriving). "
                    "Fixed radius = trained-T0 frame radius (native, no rescale)."}
    (OUT.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
