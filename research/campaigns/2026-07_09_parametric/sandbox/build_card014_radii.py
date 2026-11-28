"""Card014 weakened radii = sqrt(card013 radii) -> kernel d²/(r_i·r_j)^.5. Pure CPU transform of the frozen
card013 radii; NO core/sampler change (the existing Hook C divides by r_i·r_j, so passing sqrt(r) halves the
log-scale effect). CPU canary: r_half^2 == r (exact within fp), shuffled_half is the SAME within-source
permutation of actual_half, all finite+positive. Persists r_actual_half/r_shuffled_half + hashes.
Usage: build_card014_radii.py
"""
import os, sys, json, hashlib
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np

R13 = Path("/data/latent-basemap/sandbox/card013-radii")
SUBD = Path("/data/latent-basemap/substrates/card010-adaptive")
OUT = Path("/data/latent-basemap/sandbox/card014-radii"); OUT.mkdir(parents=True, exist_ok=True)
OC = Path("/data/latent-basemap/sandbox/overseer-codex")
SOURCES = ["laion", "coyo", "commoncatalog-cc-by", "megalith10m", "cc12m"]


def _sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    r_act = np.load(R13 / "r_actual.npy").astype(np.float32)
    r_shuf = np.load(R13 / "r_shuffled.npy").astype(np.float32)
    dsrc = np.load(SUBD / "draw_source.npy", allow_pickle=True).astype(str)
    ha = np.sqrt(r_act).astype(np.float32); hs = np.sqrt(r_shuf).astype(np.float32)
    # CPU canary
    C = {}
    C["finite_positive"] = bool(np.isfinite(ha).all() and (ha > 0).all() and np.isfinite(hs).all() and (hs > 0).all())
    C["sqrt_exact"] = bool(np.allclose(ha.astype(np.float64) ** 2, r_act.astype(np.float64), rtol=1e-5, atol=1e-6)
                           and np.allclose(hs.astype(np.float64) ** 2, r_shuf.astype(np.float64), rtol=1e-5, atol=1e-6))
    # shuffled_half must be the SAME within-source permutation of actual_half: within each source the SORTED
    # multiset of hs equals the sorted multiset of ha (permutation preserves the per-source distribution).
    perm_ok = True
    for s in SOURCES:
        m = dsrc == s
        perm_ok = perm_ok and np.allclose(np.sort(ha[m]), np.sort(hs[m]), rtol=1e-6, atol=1e-7)
    C["shuffled_same_within_source_distribution"] = bool(perm_ok)
    # and hs == sqrt of (a within-source permutation of r_act) i.e. hs is a within-source perm of ha
    C["sqrt_of_permutation_identity"] = bool(np.allclose(np.sort(hs), np.sort(ha), rtol=1e-6, atol=1e-7))
    ok = all(C.values())
    np.save(OUT / "r_actual_half.npy", ha); np.save(OUT / "r_shuffled_half.npy", hs)
    result = {"schema": "card014-radii-2026-09-12", "n": int(ha.shape[0]),
              "transform": "sqrt of frozen card013 r_actual/r_shuffled (half log-scale)",
              "source_r_actual_sha": _sha(r_act), "source_r_shuffled_sha": _sha(r_shuf),
              "r_actual_half_sha": _sha(ha), "r_shuffled_half_sha": _sha(hs),
              "r_half_min": round(float(ha.min()), 6), "r_half_max": round(float(ha.max()), 6),
              "canary": C, "VIABLE": ok}
    (OC / "card014-radii.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
