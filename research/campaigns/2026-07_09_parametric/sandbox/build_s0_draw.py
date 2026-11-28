"""Card-004 stage 1: build the S0 initial draw from the FINAL proportional 2M draw — REMOVE all Chinese
(ml-cmn_Hani) rows, replace them with deterministic additions from the other 19 non-English languages (~evenly),
EN unchanged, all replacements OUTSIDE the final draw ∪ seal ref/val. S0 contains NO Chinese training examples
(so no Chinese graph endpoints either). CPU. Saves substrate + subsets + draw_idx + manifest with runtime
exclusion assertions. Usage: build_s0_draw.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_jina_ladder_draws as B   # reuse build_layout + gather + _norm (same global-index convention)

SEAL = Path("/data2/monet/eval-common-multilingual")
FINAL = Path("/data/latent-basemap/substrates/jina-ladder-2m-proportional")
OUT = Path("/data/latent-basemap/substrates/jina-ladder-s0")
SEED = 20260910


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    layout, N = B.build_layout()
    gstart = {name: gs for name, gs, _, _ in layout}; brows = {name: r for name, _, r, _ in layout}
    final_idx = np.load(FINAL / "draw_idx.npy"); final_sub = np.load(FINAL / "subsets.npy", allow_pickle=True).astype(str)
    ref = np.load(SEAL / "ref_idx.npy"); val = np.load(SEAL / "val_idx.npy")

    keep = final_idx[final_sub != "ml-cmn_Hani"]; keep_sub = final_sub[final_sub != "ml-cmn_Hani"]
    n_cn = int((final_sub == "ml-cmn_Hani").sum())
    print(f"[s0] final {final_idx.size:,} | Chinese removed {n_cn} | keep {keep.size:,} (EN kept {int(np.char.startswith(keep_sub,'en-').sum()):,})", flush=True)

    # exclusion for replacements: final draw ∪ seal ref ∪ seal val
    excl = set(final_idx.tolist()) | set(ref.tolist()) | set(val.tolist())
    ml_langs = [n for n, _ in B.BLOCKS if n.startswith("ml-") and n != "ml-cmn_Hani"]  # 19
    per = n_cn // len(ml_langs); rem = n_cn - per * len(ml_langs)
    rng = np.random.default_rng(SEED)
    add_idx = []; add_sub = []
    for i, lang in enumerate(ml_langs):
        want = per + (1 if i < rem else 0)
        gs, br = gstart[lang], brows[lang]
        blk_excl = np.fromiter((e for e in excl if gs <= e < gs + br), np.int64)
        avail = np.setdiff1d(np.arange(gs, gs + br), blk_excl)
        assert avail.size >= want, f"{lang}: avail {avail.size} < want {want}"
        pick = np.sort(rng.choice(avail, want, replace=False))
        add_idx.append(pick); add_sub += [lang] * want
    add_idx = np.concatenate(add_idx); add_sub = np.array(add_sub)
    assert add_idx.size == n_cn, f"replacements {add_idx.size} != removed {n_cn}"
    assert len(set(add_idx.tolist()) & excl) == 0, "replacement leaked into final draw / seal"

    s0_idx = np.concatenate([keep, add_idx]); s0_sub = np.concatenate([keep_sub, add_sub])
    order = np.argsort(s0_idx, kind="stable"); s0_idx = s0_idx[order]; s0_sub = s0_sub[order]
    # hard assertions
    assert s0_idx.size == 2_000_000, f"S0 size {s0_idx.size} != 2M"
    assert (s0_sub == "ml-cmn_Hani").sum() == 0, "S0 CONTAINS CHINESE — abort"
    assert len(set(s0_idx.tolist())) == s0_idx.size, "S0 has duplicate ids"
    assert np.char.startswith(s0_sub, "en-").sum() == 1_000_000, f"EN not 1M: {int(np.char.startswith(s0_sub,'en-').sum())}"
    assert len(set(add_idx.tolist()) & set(final_idx.tolist())) == 0

    t0 = time.time(); sub = B._norm(B.gather(layout, s0_idx))
    np.save(OUT / "substrate.f16.npy", sub.astype(np.float16))
    np.save(OUT / "subsets.npy", s0_sub); np.save(OUT / "draw_idx.npy", s0_idx.astype(np.int64))
    bc = {c: int((s0_sub == c).sum()) for c in np.unique(s0_sub)}
    (OUT / "manifest.json").write_text(json.dumps({
        "schema": "jina-s0-draw-2026-09-10", "total": int(s0_idx.size), "dim": B.DIM, "seed": SEED,
        "derived_from": str(FINAL), "chinese_removed": n_cn, "replacements_from_19_nonEN_langs": int(add_idx.size),
        "per_lang_replacement": per, "en_rows": int(np.char.startswith(s0_sub, "en-").sum()),
        "excluded": "final proportional draw ∪ seal ref ∪ seal val (assertions passed: no Chinese, no leak, 2M, EN=1M)",
        "by_cohort": bc, "note": "S0 = no-Chinese control draw for card-004 anchored-arrival; graph built on this has no Chinese endpoints"},
        indent=1))
    print(f"[s0] DONE {s0_idx.size:,} rows in {time.time()-t0:.0f}s -> {OUT} | Chinese 0, EN {bc.get('en-fineweb-edu',0)+bc.get('en-pile',0)+bc.get('en-redpajama',0)}, +{per}/lang×19", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
