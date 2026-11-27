"""Card-005 draw builder: T0 real-only (2M) + FINAL (2.4M = T0 ∪ 400K synthetic) over pool-20m DINOv2-1536, by
source label, EXCLUDING the eval-common-v2 sealed ref∪val (pool-20m row indices). Deterministic seed; fixed
source mixture (proportional to available rows per source). Chunked gather+write (bounded RSS; giant-shard rule).
Persistent pool row IDs saved for the global-ID anchor join. Full 1536, L2-normed. CPU. Usage: build_dino_arrival_draws.py
"""
import json, sys, time
from pathlib import Path
import numpy as np

POOL = Path("/data2/monet/pool-20m"); V2 = Path("/data2/monet/eval-common-v2")
DINO = POOL / "dino1536.f16.npy"; SRC = POOL / "source.npy"; IDCOL = POOL / "id.npy"
OUTROOT = Path("/data/latent-basemap/substrates")
REAL = ["laion", "coyo", "commoncatalog-cc-by", "megalith10m", "cc12m"]
SYN = ["synthetic-z-image", "synthetic-flux-schnell", "synthetic-flux-klein"]
DIM = 1536; SEED = 20260910; CHUNK = 200_000


def _normw(a):  # rows f16 -> f32 -> L2-norm -> f16
    x = np.asarray(a, np.float32); n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1.0
    return (x / n).astype(np.float16)


def gather_write(dino, idx_sorted, out_path):
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(idx_sorted.size, DIM))
    for i in range(0, idx_sorted.size, CHUNK):
        j = min(i + CHUNK, idx_sorted.size)
        out[i:j] = _normw(dino[idx_sorted[i:j]])
        out.flush()
    del out


def draw_group(source, sources, total, excl_arr, rng):
    idx_parts, sub_parts = [], []
    avail = {s: np.setdiff1d(np.where(source == s)[0], excl_arr) for s in sources}
    sizes = np.array([avail[s].size for s in sources], float); w = sizes / sizes.sum()
    tgt = np.floor(w * total).astype(int); tgt[int(np.argmax(w))] += total - tgt.sum()
    for s, t in zip(sources, tgt):
        assert avail[s].size >= t, f"{s}: avail {avail[s].size} < want {t}"
        pk = rng.choice(avail[s], t, replace=False)
        idx_parts.append(pk); sub_parts.append(np.full(t, s))
    return np.concatenate(idx_parts), np.concatenate(sub_parts), dict(zip(sources, tgt.tolist()))


def save_draw(name, idx, sub, dino, ids):
    OUT = OUTROOT / name; OUT.mkdir(parents=True, exist_ok=True)
    order = np.argsort(idx, kind="stable"); idx_s, sub_s = idx[order], sub[order]
    t0 = time.time(); gather_write(dino, idx_s, OUT / "substrate.f16.npy")
    np.save(OUT / "draw_idx.npy", idx_s.astype(np.int64))          # pool-20m row indices (persistent-ID join key)
    np.save(OUT / "pool_ids.npy", ids[idx_s])                       # persistent MONET ids
    np.save(OUT / "subsets.npy", sub_s)
    bc = {s: int((sub_s == s).sum()) for s in np.unique(sub_s)}
    (OUT / "manifest.json").write_text(json.dumps({"schema": "dino-arrival-draw-2026-09-10", "name": name,
        "n": int(idx_s.size), "dim": DIM, "seed": SEED, "by_source": bc, "gather_s": round(time.time() - t0, 1),
        "excluded": "eval-common-v2 ref∪val (pool-20m indices)", "space": "pool-20m DINOv2-1536, L2-normed"}, indent=1))
    return idx_s, sub_s, bc


def main():
    source = np.load(SRC, allow_pickle=True).astype(str); ids = np.load(IDCOL, allow_pickle=True)
    dino = np.load(DINO, mmap_mode="r"); assert dino.shape[1] == DIM
    excl = np.union1d(np.load(V2 / "ref_idx.npy"), np.load(V2 / "val_idx.npy")).astype(np.int64)
    rng = np.random.default_rng(SEED)
    print(f"[draw] excl(seal ref∪val) {excl.size:,}", flush=True)

    t0_idx, t0_sub, t0_tgt = draw_group(source, REAL, 2_000_000, excl, rng)
    tr_idx, tr_sub, tr_tgt = draw_group(source, SYN, 400_000, excl, rng)
    assert len(set(t0_idx.tolist()) & set(tr_idx.tolist())) == 0, "T0/tranche overlap"
    assert len(set(t0_idx.tolist()) & set(excl.tolist())) == 0 and len(set(tr_idx.tolist()) & set(excl.tolist())) == 0, "seal leak"
    final_idx = np.concatenate([t0_idx, tr_idx]); final_sub = np.concatenate([t0_sub, tr_sub])
    assert final_idx.size == 2_400_000 and len(set(final_idx.tolist())) == 2_400_000

    print(f"[draw] T0 real {t0_tgt} = {t0_idx.size:,}; tranche synth {tr_tgt} = {tr_idx.size:,}; final {final_idx.size:,}", flush=True)
    ti, ts, tb = save_draw("dino-arrival-t0", t0_idx, t0_sub, dino, ids)
    fi, fs, fb = save_draw("dino-arrival-final", final_idx, final_sub, dino, ids)
    # assert T0 rows are a subset of FINAL (same pool ids) for the anchor global-ID join later
    assert set(ti.tolist()).issubset(set(fi.tolist())), "T0 not subset of FINAL"
    print(f"[draw] DONE T0 {tb} | FINAL {fb}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
