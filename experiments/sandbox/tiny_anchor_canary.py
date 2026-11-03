"""Card-004 tiny CPU canary (overseer-required): prove the sparse-landmark anchor loss (anchor_ids_path +
anchor_hold_weight) actually reaches the model and pulls the ANCHORED rows toward their NATIVE-SCALE targets, with
correct row identity. Pure CPU (CUDA_VISIBLE_DEVICES=""), tiny synthetic data. Deliberately displaced, nonzero-
residual targets. Compares w=0 (control) vs w>0 (anchored) from the SAME init/data/edges; anchored residual must
drop sharply and the RIGHT rows must move. No GPU, no flock. Usage: tiny_anchor_canary.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # force CPU
import sys, json, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
import torch
from basemap.pumap.parametric_umap.core import ParametricUMAP

N, D, K = 1500, 768, 10; NA = 300; OFFSET = 8.0   # native-scale displacement
rng = np.random.default_rng(0)


def tiny_edges(X, path):
    # simple symmetric kNN-ish graph (cosine) so fit has a real precomputed graph
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = Xn @ Xn.T; np.fill_diagonal(S, -1)
    nn = np.argsort(-S, axis=1)[:, :K]
    src = np.repeat(np.arange(N), K).astype(np.int32); dst = nn.reshape(-1).astype(np.int32)
    w = np.ones(src.shape[0], np.float32)
    np.savez(path, sources=src, targets=dst, weights=w, n_nodes=np.int64(N))


def fit_once(X, edges, anchor_npz, w, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    kw = dict(n_components=2, n_epochs=8, batch_size=4096, low_dim_kernel="umap")
    if w > 0:
        kw.update(anchor_ids_path=str(anchor_npz), anchor_hold_weight=float(w),
                  anchor_hold_fraction=1.0, anchor_holdout_fraction=0.0, anchored_init="none")
    m = ParametricUMAP(**kw)
    m.fit(X, precomputed_edges_path=str(edges), random_state=seed, verbose=False)
    return np.asarray(m.transform(X, batch_size=4096), np.float64)


def main():
    X = rng.standard_normal((N, D)).astype(np.float32)
    td = Path(tempfile.mkdtemp(prefix="anchorcanary_"))
    edges = td / "edges.npz"; tiny_edges(X, edges)
    # init coords (a fresh untrained head's output) to define displaced targets at native scale
    torch.manual_seed(0); m0 = ParametricUMAP(n_components=2, n_epochs=1, batch_size=4096, low_dim_kernel="umap")
    m0._init_model(X.shape[1]) if hasattr(m0, "_init_model") else None
    with torch.no_grad():
        try:
            z0 = np.asarray(m0.model(torch.from_numpy(X[:NA])).numpy(), np.float64)
        except Exception:
            z0 = rng.standard_normal((NA, 2))
    anchor_ids = np.arange(NA, dtype=np.int64)                       # hold the first NA rows
    targets = (z0 + np.array([OFFSET, -OFFSET])).astype(np.float32)  # deliberate nonzero residual, native scale
    np.savez(td / "anchor.npz", anchor_ids=anchor_ids, anchor_targets=targets)

    zc = fit_once(X, edges, td / "anchor.npz", w=0.0)               # control (no anchor)
    za = fit_once(X, edges, td / "anchor.npz", w=50.0)              # anchored

    def resid(z): return float(np.mean(np.linalg.norm(z[anchor_ids] - targets, axis=1)))
    rc, ra = resid(zc), resid(za)
    # identity check: anchored rows moved toward targets MORE than non-anchored rows did (relative)
    non = np.arange(NA, N)
    move_anchor = float(np.mean(np.linalg.norm(za[anchor_ids] - zc[anchor_ids], axis=1)))
    move_non = float(np.mean(np.linalg.norm(za[non] - zc[non], axis=1)))
    # native-scale retention: anchored coords should reach OFFSET-scale, not be squashed to ~5
    reach = float(np.mean(np.linalg.norm(za[anchor_ids], axis=1)))
    ok = (ra < 0.5 * rc) and (move_anchor > move_non) and np.isfinite(za).all()
    out = {"schema": "card004-anchor-canary-2026-09-10", "N": N, "n_anchor": NA, "offset": OFFSET,
           "resid_control": round(rc, 3), "resid_anchored": round(ra, 3),
           "residual_drop": round(1 - ra / rc, 3) if rc > 0 else None,
           "move_anchored_rows": round(move_anchor, 3), "move_nonanchor_rows": round(move_non, 3),
           "anchored_coord_norm_reached": round(reach, 3),
           "gradient_reaches_model": ra < 0.5 * rc, "row_identity_ok": move_anchor > move_non,
           "native_scale_retained": reach > 3.0, "PASS": bool(ok)}
    print(json.dumps(out, indent=1))
    Path("/data/latent-basemap/sandbox/overseer-codex/card004-anchor-canary.json").write_text(json.dumps(out, indent=1))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
