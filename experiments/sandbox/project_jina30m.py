"""Card-003 stage B: project a jina head over ALL 30M jina30m-multilingual-v1 rows, streamed in the manifest's
actual BLOCKS/unit order (NOT filename-inferred), preserving global row IDs + per-shard offsets. GPU forward,
bounded batches, disk-backed float32 coords memmap (never materializes the full corpus on host/GPU). Preprocessing
for jina ladder heads = L2-norm only (jina-768 substrate; no PCA — unlike the DINO heads). DOCUMENT-prompted embeds
are already in the .npy shards. Global row i = position in the BLOCKS-order concatenation (matches seal/draws).
Usage: PROJ_CKPT=<model.pt> PROJ_OUT=<dir> project_jina30m.py
"""
import json, os, sys, time, hashlib
from pathlib import Path
import numpy as np

D = Path("/data/embeddings/jina30m-multilingual-v1/train")
EN = [("en-fineweb-edu", 5_000_000), ("en-redpajama", 5_000_000), ("en-pile", 5_000_000)]
LANGS = ("arb_Arab", "ces_Latn", "cmn_Hani", "deu_Latn", "ell_Grek", "fra_Latn", "hin_Deva", "ind_Latn",
         "ita_Latn", "jpn_Jpan", "kor_Hang", "nld_Latn", "pol_Latn", "por_Latn", "rus_Cyrl", "spa_Latn",
         "swe_Latn", "tha_Thai", "tur_Latn", "vie_Latn")
BLOCKS = EN + [(f"ml-{l}", 750_000) for l in LANGS]
DIM = 768; BATCH = 16384


def _norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def build_layout():
    """(block, gstart, rows, [(shard, local_start, nr)]) in BLOCKS/unit order; verify per-block counts == 30M."""
    import glob
    layout = []; g = 0
    for name, expect in BLOCKS:
        shards = sorted(glob.glob(str(D / f"{name}-*.npy")))   # unit index order (000,001,...) is lexical here
        assert shards, f"no shards for {name}"
        local = 0; sh = []
        for s in shards:
            nr = np.load(s, mmap_mode="r").shape[0]; sh.append((s, local, nr)); local += nr
        assert local == expect, f"{name}: {local} != {expect}"
        layout.append((name, g, local, sh)); g += local
    assert g == 30_000_000, f"total {g} != 30M"
    return layout, g


def main():
    ckpt = Path(os.environ["PROJ_CKPT"]); out = Path(os.environ["PROJ_OUT"]); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    import torch
    m = ParametricUMAP.load(str(ckpt), device="cuda"); m.model.eval()
    ncomp = int(getattr(m, "n_components", 2)); ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16]
    layout, N = build_layout()
    print(f"[proj30m] {ckpt.parent.parent.name} dim {ncomp} ckpt {ckpt_sha} | N {N:,}", flush=True)

    coords = np.lib.format.open_memmap(out / "coords.f32.npy", mode="w+", dtype=np.float32, shape=(N, ncomp))
    offsets = []; t0 = time.time(); bench = None
    with torch.no_grad():
        for name, gstart, rows, shards in layout:
            offsets.append({"block": name, "global_start": int(gstart), "rows": int(rows)})
            for s, ls, nr in shards:
                arr = np.load(s, mmap_mode="r")
                for i in range(0, nr, BATCH):
                    j = min(i + BATCH, nr)
                    x = _norm(np.asarray(arr[i:j], np.float32))
                    z = m.model(torch.from_numpy(x).to("cuda")).cpu().numpy().astype(np.float32)
                    coords[gstart + ls + i:gstart + ls + j] = z
                    if bench is None:                      # benchmark the first batch
                        bench = time.time() - t0
                        print(f"[proj30m] first batch {j-i} rows in {bench:.2f}s (~{(j-i)/bench:.0f} rows/s)", flush=True)
                del arr
            done = gstart + rows; el = time.time() - t0
            print(f"[proj30m] {name} done {done:,}/{N:,} {el:.0f}s (~{done/el/1e6:.2f}M/s)", flush=True)
    coords.flush(); wall = time.time() - t0

    s = coords[:: max(N // 200000, 1)].astype(np.float64)   # sampled finite + reload check
    reload_ok = bool(np.isfinite(np.load(out / "coords.f32.npy", mmap_mode="r")[:1000]).all())
    manifest = {"schema": "jina30m-fullcorpus-proj-2026-09-10", "corpus": str(D), "checkpoint": str(ckpt),
                "checkpoint_sha256_16": ckpt_sha, "dim": ncomp, "n_rows": int(N), "batch": BATCH,
                "row_order": "BLOCKS-order concatenation (EN fineweb-edu,redpajama,pile then 20 fineweb2 langs); "
                             "global row = seal/draw global index; preprocessing = L2-norm (no PCA for jina heads)",
                "block_offsets": offsets, "wall_s": round(wall, 1), "rows_per_s": round(N / wall, 1),
                "finite_frac_sampled": round(float(np.isfinite(s).all(axis=1).mean()), 6), "reload_head1000_finite": reload_ok}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[proj30m] DONE {N:,} rows in {wall:.0f}s -> {out/'coords.f32.npy'} (finite {manifest['finite_frac_sampled']}, reload {reload_ok})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
