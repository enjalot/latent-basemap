"""Card-002 — common-instrument DINO 2D vs 3D head comparison (Codex overseer 2026-09-10). CPU-only, bounded.
Compares the EXISTING 12M-2D (monet-random-dino-12m-pca768) and 12M-3D (monet-random-dino-12m-pca768-3d) heads on
the E1 common instrument: seal-v2 val queries EXCLUDED from the 12M training draw (both heads share it), ORIGINAL-D
(1536) truth over the seal's 250K reference, each head's saved PCA-768 preprocessing (6M-draw basis), FIXED B=250 &
B=2000 (not own-map budgets). Paired per-query delta (3D−2D) + paired query-bootstrap CI + source cohorts.

CAVEAT stated in the report: the 12M-3D head was trained with grouped+reuse and the 2D head was not, so this is an
OPERATIONAL head comparison, not isolated dimension causality.

Bounded: torch threads≤4, batched projection (≤50K/chunk, never all 250K at once), targets RSS<8GB, no GPU/graph/
full-corpus. Usage: exp_dino_2d3d_common.py [PAIR=12M]  (12M only for now; 6M pair added only if artifacts+cap permit)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

SB = Path("/data/latent-basemap/sandbox"); V2 = Path("/data2/monet/eval-common-v2")
PCA = Path("/data2/monet/random-dino-6m/pca768-model.npz"); K = 15; BUDGETS = (250, 2000); CHUNK = 50_000
PAIRS = {
    "12M": {"fp": "/data2/monet/random-dino-12m/full_pos.npy",
            "heads": {"2D": SB / "monet-random-dino-12m-pca768/champion-bs16k/model.pt",
                      "3D": SB / "monet-random-dino-12m-pca768-3d/champion-bs16k/model.pt"}},
    "6M": {"fp": "/data2/monet/random-dino-6m/full_pos.npy",
           "heads": {"2D": SB / "monet-random-dino-6m-pca768/champion-bs16k/model.pt",
                     "3D": SB / "monet-random-dino-6m-pca768-3d/champion-bs16k/model.pt"}},
}


def _norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def main():
    t0 = time.time()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "4")
    import torch, faiss
    torch.set_num_threads(4); faiss.omp_set_num_threads(4)
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
    from basemap.pumap.parametric_umap.core import ParametricUMAP

    pair = sys.argv[1] if len(sys.argv) > 1 else "12M"
    HEADS = PAIRS[pair]["heads"]; FP = PAIRS[pair]["fp"]
    val_idx = np.load(V2 / "val_idx.npy"); val_hd = np.asarray(np.load(V2 / "val_hd.f16.npy"), np.float32)
    ref_hd = np.asarray(np.load(V2 / "ref_hd.f16.npy"), np.float32); truth = np.load(V2 / "truth_val.npy")
    src = np.load(V2 / "val_source.npy", allow_pickle=True); ref_idx = np.load(V2 / "ref_idx.npy")

    fp = np.load(FP)
    in_draw = np.isin(val_idx, fp); ex = np.where(~in_draw)[0]
    ref_in = int(np.isin(ref_idx, fp).sum())
    print(f"[2d3d {pair}] val {val_idx.size} | in-{pair}-draw {int(in_draw.sum())} | EXCLUDED (scored) {ex.size} | "
          f"ref∩{pair}-train {ref_in}/{ref_idx.size} ({100*ref_in/ref_idx.size:.1f}% retained-ref overlap)", flush=True)
    vex = val_hd[ex]; tex = truth[ex]; sex = src[ex]

    pm = np.load(PCA); mean = pm["mean"].astype(np.float32); comp768 = pm["components"].astype(np.float32)

    def preprocess(X):                              # both 12M heads use PCA-768 via the 6M-draw basis
        return _norm((X - mean) @ comp768)

    def project(model, X):                          # BOUNDED: chunked, never all 250K at once
        out = []
        with torch.no_grad():
            for i in range(0, X.shape[0], CHUNK):
                out.append(model.model(torch.from_numpy(preprocess(X[i:i + CHUNK]))).numpy().astype(np.float32))
        return np.concatenate(out)

    perq = {}                                       # head -> {B -> per-query recall array}
    dims = {}
    for name, head in HEADS.items():
        if not head.exists():
            print(f"[2d3d] {name} head MISSING: {head}", flush=True); return 2
        m = ParametricUMAP.load(str(head), device="cpu"); m.model.eval()
        rc = project(m, ref_hd); vc = project(m, vex); dims[name] = int(rc.shape[1])
        d2 = faiss.IndexFlatL2(rc.shape[1]); d2.add(np.ascontiguousarray(rc))
        _, nn = d2.search(np.ascontiguousarray(vc), max(BUDGETS))
        perq[name] = {}
        for B in BUDGETS:
            perq[name][B] = np.array([len(set(int(x) for x in tex[i]) & set(int(x) for x in nn[i, :B])) / K
                                      for i in range(nn.shape[0])])
        print(f"[2d3d] {name} (dim {dims[name]}) projected+scored @ {time.time()-t0:.0f}s", flush=True)

    sources = np.unique(sex)
    rng = np.random.default_rng(0)
    out = {"schema": "dino-2d3d-common-2026-09-10", "pair": pair, "instrument": "eval-common-v2 (original-D 1536 truth, 250K ref)",
           "n_excluded_scored": int(ex.size), "in_draw": int(in_draw.sum()),
           "retained_ref_overlap_train": {"count": ref_in, "of": int(ref_idx.size), "frac": round(ref_in/ref_idx.size, 4)},
           "dims": dims, "budgets": list(BUDGETS),
           "recipe_caveat": "12M-3D trained with grouped+reuse; 12M-2D did NOT. Operational head comparison, not isolated dimension causality.",
           "per_budget": {}}
    for B in BUDGETS:
        p2, p3 = perq["2D"][B], perq["3D"][B]; d = p3 - p2
        per_src2 = {str(s): float(p2[sex == s].mean()) for s in sources}
        per_src3 = {str(s): float(p3[sex == s].mean()) for s in sources}
        per_srcd = {str(s): round(float(d[sex == s].mean()), 4) for s in sources}
        boots = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(2000)])
        ci = (round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4))
        out["per_budget"][f"B{B}"] = {
            "2D_micro": round(float(p2.mean()), 4), "3D_micro": round(float(p3.mean()), 4),
            "delta_micro_3D_minus_2D": round(float(d.mean()), 4), "delta_paired_ci95": ci,
            "2D_cohort_balanced": round(float(np.mean(list(per_src2.values()))), 4),
            "3D_cohort_balanced": round(float(np.mean(list(per_src3.values()))), 4),
            "delta_cohort_balanced": round(float(np.mean(list(per_srcd.values()))), 4),
            "per_source_delta": per_srcd, "worst_source_delta": min(per_srcd.values()),
            "support": {str(s): int((sex == s).sum()) for s in sources}}
        print(f"[2d3d] B{B}: 2D {p2.mean():.4f} 3D {p3.mean():.4f} Δ {d.mean():+.4f} CI[{ci[0]:+.4f},{ci[1]:+.4f}]", flush=True)

    (SB / f"dino-2d3d-common-{pair}.json").write_text(json.dumps(out, indent=1))
    np.savez(SB / f"dino-2d3d-common-{pair}-perq.npz", src=sex.astype(str),
             **{f"{h}_B{B}": perq[h][B] for h in HEADS for B in BUDGETS})
    out["wall_s"] = round(time.time() - t0, 1); print(f"[2d3d {pair}] DONE {out['wall_s']}s -> {SB/('dino-2d3d-common-'+pair+'.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
