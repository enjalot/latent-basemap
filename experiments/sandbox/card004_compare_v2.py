"""Card-004 compare v2 (overseer result-review fixes). CPU, threads<=4, no GPU/retrain. Corrects v1:
- Movement uses ONE explicit FIXED canonical full-S0 centroid p90 radius (17.475848658125386, mean-center) everywhere,
  evaluated on the SAME 195K anchor-holdout rows for BOTH arms (p95/p99); all-retained kept as secondary.
  (Reconciles to the overseer's independent card004-movement-audit.json.)
- Persists per-query recall arrays + query global IDs + cohorts for ALL 4 heads (v1 did not).
- Adds Chinese fresh-gap recovery and cross-language neighbor recovery; paired Vietnamese B2000 CI (anchored-frozen
  and anchored-unanchored). Emits an overall gate boolean. Does NOT relax the prereg gate.
Note: the 195K anchor-holdout rows are GRAPH-TRAINING rows (held out of the anchor hold-loss), NOT wholly-unseen eval.
"""
import os, sys, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_jina_pair as EP
import frame as F

SB = Path("/data/latent-basemap/sandbox"); SEAL = Path("/data2/monet/eval-common-multilingual")
S0D = SB / "jina-ladder-2m-s0"; UPD = S0D / "updates"; FINAL = Path("/data/latent-basemap/substrates/jina-ladder-2m-proportional")
S0SUB = Path("/data/latent-basemap/substrates/jina-ladder-s0"); CN = "ml-cmn_Hani"; VI = "ml-vie_Latn"
FIXED_RADIUS = 17.475848658125386                      # canonical full-S0 centroid (MEAN) p90 radius — used everywhere
HEADS = {"frozen_s0": S0D / "champion-bs16k/model.pt", "anchored": UPD / "model-anchored.pt",
         "unanchored": UPD / "model-unanchored.pt", "fresh_final": SB / "jina-ladder-2m-proportional/champion-bs16k/model.pt"}


def main():
    ref_hd = np.asarray(np.load(SEAL / "ref_hd.f16.npy"), np.float32); val_hd = np.asarray(np.load(SEAL / "val_hd.f16.npy"), np.float32)
    truth = np.load(SEAL / "truth_val.npy"); coh = np.load(SEAL / "val_cohort.npy", allow_pickle=True).astype(str)
    val_idx = np.load(SEAL / "val_idx.npy"); ref_coh = np.load(SEAL / "ref_cohort.npy", allow_pickle=True).astype(str)
    cohs = sorted(set(coh.tolist())); old_cohs = [c for c in cohs if c != CN]; rng = np.random.default_rng(0)

    pq = {name: EP.per_query(ck, ref_hd, val_hd, truth) for name, ck in HEADS.items() if ck.exists()}
    # persist per-query arrays + IDs + cohorts (all heads, both budgets)
    np.savez(SB / "overseer-codex/card004-perq.npz", val_idx=val_idx, val_cohort=coh,
             **{f"{h}_B{B}": pq[h][B] for h in pq for B in EP.BUDGETS})

    def cm(a, c): return float(a[coh == c].mean())
    rep = {h: {f"B{B}": {c: round(cm(pq[h][B], c), 4) for c in cohs} for B in EP.BUDGETS} for h in pq}

    # Chinese fresh-gap recovery + gains vs frozen
    gains = {}
    for B in EP.BUDGETS:
        fz, an, un, fr = (cm(pq[k][B], CN) for k in ("frozen_s0", "anchored", "unanchored", "fresh_final"))
        gap = fr - fz
        gains[f"B{B}"] = {"frozen": round(fz, 4), "anchored": round(an, 4), "unanchored": round(un, 4), "fresh_final": round(fr, 4),
                          "anchored_gain_vs_frozen": round(an - fz, 4),
                          "anchored_frac_of_fresh_gap_recovered": round((an - fz) / gap, 3) if abs(gap) > 1e-9 else None,
                          "unanchored_gain_vs_frozen": round(un - fz, 4)}
    # paired CIs: Chinese B250 (anchored-frozen); Vietnamese B2000 (anchored-frozen and anchored-unanchored)
    def paired_ci(armA, armB, B, cohort):
        d = pq[armA][B][coh == cohort] - pq[armB][B][coh == cohort]
        bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(2000)])
        return round(float(d.mean()), 4), (round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4))
    cis = {"chinese_B250_anchored_minus_frozen": paired_ci("anchored", "frozen_s0", 250, CN),
           "vietnamese_B2000_anchored_minus_frozen": paired_ci("anchored", "frozen_s0", 2000, VI),
           "vietnamese_B2000_anchored_minus_unanchored": paired_ci("anchored", "unanchored", 2000, VI)}

    # reception gates vs frozen S0 (do NOT relax)
    gate = {}
    for arm in ("anchored", "unanchored"):
        g = {}
        for B in EP.BUDGETS:
            old_d = {c: cm(pq[arm][B], c) - cm(pq["frozen_s0"][B], c) for c in old_cohs}
            g[f"B{B}_old_agg"] = round(float(np.mean(list(old_d.values()))), 4)
            g[f"B{B}_old_worst"] = round(float(min(old_d.values())), 4)
            g[f"B{B}_old_worst_cohort"] = min(old_d, key=old_d.get)
        cn_gain = cm(pq[arm][250], CN) - cm(pq["frozen_s0"][250], CN)
        g["chinese_B250_gain"] = round(cn_gain, 4)
        g["gate_new_language"] = bool(cn_gain >= 0.03 and (paired_ci(arm, "frozen_s0", 250, CN)[1][0] > 0))
        g["gate_old_stable"] = bool(all(g[f"B{B}_old_agg"] >= -0.005 and g[f"B{B}_old_worst"] >= -0.01 for B in EP.BUDGETS))
        gate[arm] = g

    # cross-language neighbor recovery for Chinese queries (fraction of CROSS-lang true NN recovered in the B250 disc)
    import faiss; faiss.omp_set_num_threads(4)
    cnq = np.where(coh == CN)[0]
    xlang = {}
    for arm in ("frozen_s0", "anchored"):
        import torch; from basemap.pumap.parametric_umap.core import ParametricUMAP
        m = ParametricUMAP.load(str(HEADS[arm]), device="cpu"); m.model.eval()
        def proj(X):
            o = []
            with torch.no_grad():
                for i in range(0, X.shape[0], 50000):
                    o.append(m.model(torch.from_numpy(EP._norm(X[i:i + 50000]))).numpy().astype(np.float32))
            return np.concatenate(o)
        rc = proj(ref_hd); vc = proj(val_hd[cnq]); d2 = faiss.IndexFlatL2(rc.shape[1]); d2.add(np.ascontiguousarray(rc))
        _, nn = d2.search(np.ascontiguousarray(vc), 250)
        rec_x = []
        for j, qi in enumerate(cnq):
            tset = set(int(x) for x in truth[qi]); cross = [t for t in tset if ref_coh[t] != CN]
            if cross:
                disc = set(int(x) for x in nn[j]); rec_x.append(sum(t in disc for t in cross) / len(cross))
        xlang[arm] = round(float(np.mean(rec_x)), 4)

    # movement: fixed radius, 195K anchor-holdout rows, BOTH arms
    s0_coords = np.asarray(np.load(S0D / "champion-bs16k/coordinates.npy"), np.float64)
    s0_idx = np.load(S0SUB / "draw_idx.npy"); final_idx = np.load(FINAL / "draw_idx.npy")
    common, s0_local, final_local = np.intersect1d(s0_idx, final_idx, assume_unique=True, return_indices=True)
    hold_final = np.load(UPD / "anchor_holdout_ids-anchored.npy")     # FINAL-local anchor holdout ids
    hold_mask = np.isin(final_local, hold_final)
    mv = {"fixed_S0_centroid_p90_radius": FIXED_RADIUS, "holdout_n": int(hold_mask.sum())}
    for arm in ("anchored", "unanchored"):
        upd = np.asarray(np.load(UPD / f"coords-{arm}.npy"), np.float64)
        s0o, updo = s0_coords[s0_local], upd[final_local]
        al, _ = F.rigid_align(updo, s0o)                              # rotation+translation only
        disp = np.linalg.norm(al - s0o, axis=1) / FIXED_RADIUS        # normalized by the FIXED canonical radius
        def stat(mask): d = disp[mask]; return {"n": int(mask.sum()), "mean": round(float(d.mean()), 6), "p95": round(float(np.percentile(d, 95)), 6), "p99": round(float(np.percentile(d, 99)), 6)}
        mv[arm] = {"anchor_holdout": stat(hold_mask), "all_retained": stat(np.ones(disp.shape[0], bool))}
        mv[arm]["gate_movement_holdout"] = bool(mv[arm]["anchor_holdout"]["mean"] <= 0.01 and mv[arm]["anchor_holdout"]["p99"] <= 0.05)

    overall = bool(gate["anchored"]["gate_new_language"] and gate["anchored"]["gate_old_stable"] and mv["anchored"]["gate_movement_holdout"])
    out = {"schema": "card004-compare-v2-2026-09-10", "reception_per_cohort": rep, "chinese_gains": gains,
           "paired_cis": cis, "reception_gates": gate, "chinese_crosslang_neighbor_recovery_B250": xlang,
           "movement_fixed_radius": mv, "OVERALL_PREREG_GATE_PASS": overall,
           "note": "movement on fixed full-S0 centroid p90 radius 17.4758..., anchor-holdout rows (graph-training rows, "
                   "NOT unseen eval), both arms; reconciles to card004-movement-audit.json. Gate NOT relaxed. Single seed."}
    (SB / "overseer-codex/card004-compare-v2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"overall_pass": overall, "chinese_gains": gains, "vietnamese_ci": cis, "gates": gate,
                      "movement_holdout": {a: mv[a]["anchor_holdout"] for a in ("anchored", "unanchored")},
                      "crosslang": xlang}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
