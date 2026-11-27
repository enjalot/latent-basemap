"""Build a 2M training draw for a jina multilingual ladder arm (owner via overseer 2026-09-08). Draws from the 30M
jina30m-multilingual-v1 corpus EXCLUDING the sealed eval ref∪val (global indices), with a per-cohort weighting mode,
gathers the 768-d vectors, and saves a substrate the trainer consumes.

Modes (DRAW env):
  proportional  — natural corpus proportions (EN 5M/blk, ml 750K/blk → EN ~333K/blk, ml ~50K/blk). The control arm.
  sqrt_block    — √-proportional by BLOCK (23 units); gentle rare-lift (EN ~186K/blk, ml ~72K/blk). [card default 'soft']
  sqrt_lang     — √-proportional by LANGUAGE (English = the 3 EN corpora as one 15M language).
  equal_lang    — hard-equal by language (21 langs; strongest rare-lift, biggest EN haircut).
  equal_block   — hard-equal by block (23).

Output /data/latent-basemap/substrates/jina-ladder-2m-<mode>/: substrate.f16.npy (2M×768, L2=1), subsets.npy
(per-row cohort/block label), draw_idx.npy (global BLOCKS-order indices), manifest.json.
Usage: DRAW=proportional build_jina_ladder_draws.py [TARGET=2000000]
"""
import json, os, sys, time, glob
from pathlib import Path
import numpy as np

D = Path("/data/embeddings/jina30m-multilingual-v1/train")
SEAL = Path("/data2/monet/eval-common-multilingual")
OUTROOT = Path("/data/latent-basemap/substrates")
DIM = 768; SEED = 20260909
EN = [("en-fineweb-edu", 5_000_000), ("en-redpajama", 5_000_000), ("en-pile", 5_000_000)]
LANGS = ("arb_Arab", "ces_Latn", "cmn_Hani", "deu_Latn", "ell_Grek", "fra_Latn", "hin_Deva", "ind_Latn",
         "ita_Latn", "jpn_Jpan", "kor_Hang", "nld_Latn", "pol_Latn", "por_Latn", "rus_Cyrl", "spa_Latn",
         "swe_Latn", "tha_Thai", "tur_Latn", "vie_Latn")
BLOCKS = EN + [(f"ml-{l}", 750_000) for l in LANGS]


def _norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def build_layout():
    layout = []; g = 0
    for name, expect in BLOCKS:
        shards = sorted(glob.glob(str(D / f"{name}-*.npy")))
        local = 0; sh = []
        for s in shards:
            nr = np.load(s, mmap_mode="r").shape[0]; sh.append((s, local, nr)); local += nr
        assert local == expect, f"{name}: {local} != {expect}"
        layout.append((name, g, local, sh)); g += local
    assert g == 30_000_000
    return layout, g


def gather(layout, gidx):
    out = np.empty((gidx.size, DIM), np.float32)
    for cohort, gstart, brows, shards in layout:
        m = (gidx >= gstart) & (gidx < gstart + brows)
        if not m.any():
            continue
        local = gidx[m] - gstart
        for s, sstart, nr in shards:
            mm = (local >= sstart) & (local < sstart + nr)
            if not mm.any():
                continue
            arr = np.load(s, mmap_mode="r")
            out[np.where(m)[0][mm]] = np.asarray(arr[local[mm] - sstart], np.float32)
    return out


def lang_of(block):
    return "en" if block.startswith("en-") else block  # English = the 3 EN corpora


def targets(mode, total):
    names = [n for n, _ in BLOCKS]; rows = np.array([r for _, r in BLOCKS], float)
    if mode == "en40":
        # card-003: 40% English (split equally over the 3 EN registers, remainder to the first) + the remaining
        # 60% split equally over the 20 other languages. Scales with total (2M -> EN 800K/langs 60K each;
        # 6M -> EN 2.4M/langs 180K each). Explicit 40% mode, NOT a sqrt formula.
        n_en_langs = sum(1 for n, _ in BLOCKS if n.startswith("en-"))       # 3
        n_ml = sum(1 for n, _ in BLOCKS if n.startswith("ml-"))             # 20
        en_total = int(round(0.40 * total)); ml_each = (total - en_total) // n_ml
        en_each = en_total // n_en_langs
        tgt = {}; ei = 0; assigned = 0
        for n, _ in BLOCKS:
            if n.startswith("en-"):
                tgt[n] = en_each; ei += 1
            else:
                tgt[n] = ml_each
            assigned += tgt[n]
        # push the rounding remainder onto the first EN register (documented)
        first_en = next(n for n, _ in BLOCKS if n.startswith("en-"))
        tgt[first_en] += total - assigned
        assert sum(tgt.values()) == total, f"en40 sums to {sum(tgt.values())}"
        return tgt
    if mode == "proportional":
        w = rows
    elif mode == "sqrt_block":
        w = np.sqrt(rows)
    elif mode == "equal_block":
        w = np.ones(len(rows))
    elif mode in ("sqrt_lang", "equal_lang"):
        langs = [lang_of(n) for n in names]
        lrows = {}
        for l, r in zip(langs, rows):
            lrows[l] = lrows.get(l, 0) + r
        lw = {l: (np.sqrt(v) if mode == "sqrt_lang" else 1.0) for l, v in lrows.items()}
        # split each language's weight across its constituent blocks proportional to block rows
        w = np.array([lw[lang_of(n)] * (r / lrows[lang_of(n)]) for n, r in zip(names, rows)])
    else:
        raise SystemExit(f"unknown DRAW mode {mode}")
    w = w / w.sum()
    tgt = np.floor(w * total).astype(int)
    # distribute the rounding remainder to the largest-weight blocks
    rem = total - tgt.sum()
    for i in np.argsort(-w)[:rem]:
        tgt[i] += 1
    return dict(zip(names, tgt.tolist()))


def main():
    mode = os.environ.get("DRAW", "proportional")
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    size = f"{total // 1_000_000}m"
    OUT = OUTROOT / f"jina-ladder-{size}-{mode}"; OUT.mkdir(parents=True, exist_ok=True)
    layout, N = build_layout()
    excl = np.concatenate([np.load(SEAL / "ref_idx.npy"), np.load(SEAL / "val_idx.npy")])
    excl_by_cohort = {}
    for cohort, gstart, brows, _ in layout:
        e = excl[(excl >= gstart) & (excl < gstart + brows)] - gstart
        excl_by_cohort[cohort] = set(e.tolist())
    tgt = targets(mode, total)
    print(f"[draw {mode}] targets: {tgt}", flush=True)
    rng = np.random.default_rng(SEED)

    draw_idx, subsets = [], []
    for cohort, gstart, brows, _ in layout:
        want = tgt[cohort]; ex = excl_by_cohort[cohort]
        avail = np.setdiff1d(np.arange(brows), np.fromiter(ex, int, len(ex)), assume_unique=False)
        assert avail.size >= want, f"{cohort}: avail {avail.size} < want {want}"
        pick = np.sort(rng.choice(avail, want, replace=False)) + gstart
        draw_idx.append(pick); subsets += [cohort] * want
    draw_idx = np.concatenate(draw_idx); subsets = np.array(subsets)
    assert len(set(draw_idx.tolist()) & set(excl.tolist())) == 0, "draw leaked eval rows"
    print(f"[draw {mode}] {draw_idx.size:,} rows, no eval leakage — gathering", flush=True)

    t0 = time.time(); sub = _norm(gather(layout, draw_idx))
    np.save(OUT / "substrate.f16.npy", sub.astype(np.float16))
    np.save(OUT / "subsets.npy", subsets); np.save(OUT / "draw_idx.npy", draw_idx.astype(np.int64))
    bc = {c: int((subsets == c).sum()) for c in np.unique(subsets)}
    (OUT / "manifest.json").write_text(json.dumps({
        "schema": "jina-ladder-draw-2026-09-09", "mode": mode, "total": int(draw_idx.size), "dim": DIM,
        "corpus": str(D), "excluded": "eval-common-multilingual ref∪val (global BLOCKS-order idx)",
        "by_cohort": bc, "seed": SEED,
        "note": "2M training draw for a jina multilingual ladder arm; substrate L2-normed f16; subsets=block/cohort label"},
        indent=1))
    print(f"[draw {mode}] DONE {draw_idx.size:,} rows in {time.time()-t0:.0f}s -> {OUT} | by cohort {bc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
