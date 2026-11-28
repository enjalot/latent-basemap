"""Seal the MULTILINGUAL eval-common for the jina scale ladder (owner via overseer 2026-09-08; the E1 day-one
mandate: evaluator BEFORE any arm). Corpus = jina30m-multilingual-v1 (30M rows, 768-d jina-v5-nano, DOCUMENT-prompted),
laid out as 23 blocks: EN {fineweb-edu,redpajama,pile} 5M each + 20 fineweb2 languages 750K each.

Cohort key = LANGUAGE/register (the 23 blocks). This is the point of the ladder: per-LANGUAGE reception cohorts,
each powered to resolve a 0.01 gate (≥1000 val queries — the B1 powered-cohort rule).

Design (documented so the owner/peer can veto on wake):
  * BALANCED reference (equal per cohort, ~250K total) — coverage-fair: every language has equal candidate
    representation so rare-language queries have same-language neighbours to be received by. (A proportional
    reference would under-represent rare langs — the very thing the ladder studies.)
  * PER-COHORT val = 1200 (≥1000), disjoint from ref. Both arms score identical held-out queries.
  * TRUTH = exact jina-768 k15 among the reference (ORIGINAL 768-d, no PCA — arms may compress inputs, truth
    stays full-rank). faiss IndexFlatIP (jina is cosine/IP).
  * Arms must EXCLUDE ref+val from their 2M training draws (self-exclusion); this seal writes the global indices
    to exclude. Global index = row position in the BLOCKS-order concatenation of the 30M corpus.

Output /data2/monet/eval-common-multilingual/: ref_idx/ref_cohort/ref_hd, val_idx/val_cohort/val_hd, truth_val,
manifest.json. Usage: eval_seal_multilingual.py [PER_VAL=1200] [REF_TOTAL=250000]
"""
import json, sys, time, glob
from pathlib import Path
import numpy as np

D = Path("/data/embeddings/jina30m-multilingual-v1/train")
OUT = Path("/data2/monet/eval-common-multilingual")
DIM = 768; K_TRUTH = 15; SEED = 4242
# BLOCKS order MUST match embed_jina30m_cpu.py (defines the global row layout).
EN = [("en-fineweb-edu", 5_000_000), ("en-redpajama", 5_000_000), ("en-pile", 5_000_000)]
LANGS = ("arb_Arab", "ces_Latn", "cmn_Hani", "deu_Latn", "ell_Grek", "fra_Latn", "hin_Deva", "ind_Latn",
         "ita_Latn", "jpn_Jpan", "kor_Hang", "nld_Latn", "pol_Latn", "por_Latn", "rus_Cyrl", "spa_Latn",
         "swe_Latn", "tha_Thai", "tur_Latn", "vie_Latn")
BLOCKS = EN + [(f"ml-{l}", 750_000) for l in LANGS]


def _norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def build_layout():
    """Per-block: global_start + ordered shard files with local offsets (from actual shapes). Verifies counts."""
    layout = []  # (cohort, global_start, block_rows, [(shard_path, shard_start_local, nrows)])
    g = 0
    for name, expect in BLOCKS:
        shards = sorted(glob.glob(str(D / f"{name}-*.npy")))
        assert shards, f"no shards for {name}"
        local = 0; sh = []
        for s in shards:
            nr = np.load(s, mmap_mode="r").shape[0]
            sh.append((s, local, nr)); local += nr
        assert local == expect, f"{name}: {local} rows != expected {expect}"
        layout.append((name, g, local, sh)); g += local
    assert g == 30_000_000, f"total {g} != 30M"
    return layout, g


def gather(layout, gidx):
    """Gather 768-d vectors for sorted global indices gidx by mapping to (shard, local_row)."""
    out = np.empty((gidx.size, DIM), np.float32)
    # cohort global spans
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
            rows = local[mm] - sstart
            # place back into out at the right positions
            pos = np.where(m)[0][mm]
            out[pos] = np.asarray(arr[rows], np.float32)
    return out


def main():
    per_val = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    ref_total = int(sys.argv[2]) if len(sys.argv) > 2 else 250_000
    OUT.mkdir(parents=True, exist_ok=True)
    import faiss
    layout, N = build_layout()
    ncoh = len(layout); ref_per = ref_total // ncoh
    print(f"[ml-seal] {ncoh} cohorts, N={N:,}, ref_per={ref_per}, val_per={per_val}", flush=True)
    rng = np.random.default_rng(SEED)

    ref_idx, ref_coh, val_idx, val_coh = [], [], [], []
    for cohort, gstart, brows, _ in layout:
        need = ref_per + per_val
        assert brows >= need, f"{cohort}: {brows} < {need}"
        pick = rng.choice(brows, need, replace=False)
        r = np.sort(pick[:ref_per]) + gstart; v = np.sort(pick[ref_per:]) + gstart
        ref_idx.append(r); ref_coh += [cohort] * r.size
        val_idx.append(v); val_coh += [cohort] * v.size
    ref_idx = np.concatenate(ref_idx); val_idx = np.concatenate(val_idx)
    ref_coh = np.array(ref_coh); val_coh = np.array(val_coh)
    assert len(set(ref_idx.tolist()) & set(val_idx.tolist())) == 0
    print(f"[ml-seal] ref {ref_idx.size:,} val {val_idx.size:,} — gathering vectors", flush=True)

    t0 = time.time()
    ref_hd = _norm(gather(layout, ref_idx)); val_hd = _norm(gather(layout, val_idx))
    print(f"[ml-seal] gathered in {time.time()-t0:.0f}s | faiss truth", flush=True)
    hdx = faiss.IndexFlatIP(DIM); hdx.add(np.ascontiguousarray(ref_hd))
    _, truth_val = hdx.search(np.ascontiguousarray(val_hd), K_TRUTH)  # jina-768 exact k15 among the balanced ref

    np.save(OUT / "ref_idx.npy", ref_idx); np.save(OUT / "ref_cohort.npy", ref_coh)
    np.save(OUT / "ref_hd.f16.npy", ref_hd.astype(np.float16))
    np.save(OUT / "val_idx.npy", val_idx); np.save(OUT / "val_cohort.npy", val_coh)
    np.save(OUT / "val_hd.f16.npy", val_hd.astype(np.float16)); np.save(OUT / "truth_val.npy", truth_val.astype(np.int32))
    vc = {c: int((val_coh == c).sum()) for c in np.unique(val_coh)}
    (OUT / "manifest.json").write_text(json.dumps({
        "schema": "eval-common-multilingual-sealed-2026-09-09", "corpus": str(D), "dim": DIM, "k_truth": K_TRUTH,
        "cohort_key": "language/register (23 blocks: 3 EN + 20 fineweb2 langs)",
        "reference": {"kind": "BALANCED (equal per cohort)", "per_cohort": ref_per, "total": int(ref_idx.size),
                      "why": "coverage-fair: rare languages get equal candidate representation"},
        "val": {"per_cohort_target": per_val, "total": int(val_idx.size), "by_cohort": vc,
                "min_cohort": int(min(vc.values())), "note": "≥1000/cohort resolves the 0.01 worst-cohort gate"},
        "truth": "exact jina-768 (ORIGINAL, no PCA) k15 among the balanced reference; faiss IP",
        "arm_exclusion": "arms must exclude ref_idx ∪ val_idx from their 2M training draws (global indices, BLOCKS-order)",
        "global_index": "row position in the BLOCKS-order concatenation of jina30m-multilingual-v1 (EN then 20 langs)",
        "seed": SEED, "prereg": "guides/plan-jina-multilingual-ladder.md — coverage aim, not aggregate (E1 predicts flat aggregate)"},
        indent=1))
    print(f"[ml-seal] DONE ref {ref_idx.size:,} val {val_idx.size:,} ({len(vc)} cohorts, min {min(vc.values())}) -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
