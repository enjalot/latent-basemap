"""Card-004 4-way comparison + movement (CPU, off-flock). Reception (multilingual seal, jina-768 truth, B250/B2000,
per-cohort incl. held-out Chinese=ml-cmn_Hani) for {frozen S0, anchored, unanchored, fresh-final}; paired Chinese
gain vs frozen + old-cohort retention. Movement of OLD rows (anchor set) S0->update via frame.py rigid gauge,
normalized by the FIXED trained-S0 p90-radius (measured pre-update, not recomputed). Emits the review JSON + arrays.
Usage: card004_compare.py
"""
import os, sys, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # CPU, off-flock
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_jina_pair as EP
import frame as F

SB = Path("/data/latent-basemap/sandbox"); SEAL = Path("/data2/monet/eval-common-multilingual")
S0D = SB / "jina-ladder-2m-s0"; FINAL = Path("/data/latent-basemap/substrates/jina-ladder-2m-proportional")
S0SUB = Path("/data/latent-basemap/substrates/jina-ladder-s0")
UPD = SB / "jina-ladder-2m-s0/updates"
HEADS = {"frozen_s0": S0D / "champion-bs16k/model.pt", "anchored": UPD / "model-anchored.pt",
         "unanchored": UPD / "model-unanchored.pt", "fresh_final": SB / "jina-ladder-2m-proportional/champion-bs16k/model.pt"}
CN = "ml-cmn_Hani"


def main():
    ref_hd = np.asarray(np.load(SEAL / "ref_hd.f16.npy"), np.float32)
    val_hd = np.asarray(np.load(SEAL / "val_hd.f16.npy"), np.float32)
    truth = np.load(SEAL / "truth_val.npy"); coh = np.load(SEAL / "val_cohort.npy", allow_pickle=True).astype(str)
    cohs = sorted(set(coh.tolist())); old_cohs = [c for c in cohs if c != CN]

    pq = {}
    for name, ck in HEADS.items():
        if not ck.exists():
            print(f"[cmp] MISSING {name}: {ck}"); continue
        pq[name] = EP.per_query(ck, ref_hd, val_hd, truth)
    rng = np.random.default_rng(0)

    def cohort_mean(a, c): return float(a[coh == c].mean())
    rep = {}
    for name in pq:
        rep[name] = {f"B{B}": {c: round(cohort_mean(pq[name][B], c), 4) for c in cohs} for B in EP.BUDGETS}
    # gains/retention vs frozen S0
    gates = {}
    if "frozen_s0" in pq:
        for arm in ("anchored", "unanchored"):
            if arm not in pq:
                continue
            g = {}
            for B in EP.BUDGETS:
                d = pq[arm][B] - pq["frozen_s0"][B]
                dcn = d[coh == CN]; boots = np.array([dcn[rng.integers(0, dcn.size, dcn.size)].mean() for _ in range(2000)])
                ci = (round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4))
                old_d = {c: round(float(d[coh == c].mean()), 4) for c in old_cohs}
                g[f"B{B}"] = {"chinese_gain": round(float(dcn.mean()), 4), "chinese_gain_ci95": ci,
                              "old_agg_delta": round(float(np.mean(list(old_d.values()))), 4),
                              "old_worst_delta": round(float(min(old_d.values())), 4)}
            # gates: Chinese B250 gain>=0.03 CI>0; old agg loss<=0.005 & worst<=0.01 both budgets
            g["gate_new_language"] = (g["B250"]["chinese_gain"] >= 0.03 and g["B250"]["chinese_gain_ci95"][0] > 0)
            g["gate_old_stable"] = all(g[f"B{B}"]["old_agg_delta"] >= -0.005 and g[f"B{B}"]["old_worst_delta"] >= -0.01 for B in EP.BUDGETS)
            gates[arm] = g

    # movement on OLD rows (anchor set) S0->update, fixed trained-S0 p90-radius
    s0_coords = np.asarray(np.load(S0D / "champion-bs16k/coordinates.npy"), np.float64)
    s0_idx = np.load(S0SUB / "draw_idx.npy"); final_idx = np.load(FINAL / "draw_idx.npy")
    common, s0_local, final_local = np.intersect1d(s0_idx, final_idx, assume_unique=True, return_indices=True)
    fixed_radius = F.frame_radius(s0_coords)
    mv = {"fixed_S0_p90_radius": round(fixed_radius, 4)}
    for arm in ("anchored", "unanchored"):
        cp = UPD / f"coords-{arm}.npy"
        if not cp.exists():
            continue
        upd = np.asarray(np.load(cp), np.float64)               # FINAL-order coords
        s0_old = s0_coords[s0_local]; upd_old = upd[final_local]  # matched old rows
        upd_al, info = F.churn(upd_old, s0_old, align=True) if hasattr(F, "churn") else (None, {})
        disp = upd_al if isinstance(upd_al, np.ndarray) else np.linalg.norm(F.rigid_align(upd_old, s0_old)[0] - s0_old, axis=1) / max(fixed_radius, 1e-9)
        e = {"mean": round(float(disp.mean()), 5), "p95": round(float(np.percentile(disp, 95)), 5),
             "p99": round(float(np.percentile(disp, 99)), 5), "learned_scale": info.get("learned_scale")}
        # active vs holdout
        for split in ("active", "holdout"):
            ids = UPD / f"anchor_{split}_ids-{arm}.npy"
            if ids.exists():
                sel = np.load(ids)  # FINAL-local anchor indices
                mask = np.isin(final_local, sel)
                if mask.any():
                    e[f"{split}_mean"] = round(float(disp[mask].mean()), 5)
        e["gate_movement"] = (e["mean"] <= 0.01 and e["p99"] <= 0.05)
        mv[arm] = e

    out = {"schema": "card004-compare-2026-09-10", "reception_per_cohort": rep, "gains_vs_frozen": gates,
           "movement": mv, "prereg": "overseer-codex/card004-prereg.md",
           "note": "Chinese=ml-cmn_Hani held-out (S0 never trained on Chinese). Movement rigid-aligned, normalized by "
                   "FIXED trained-S0 p90-radius (not recomputed). Single seed; query bootstrap != seed uncertainty."}
    (SB / "overseer-codex/card004-compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"gains": gates, "movement": {k: v for k, v in mv.items() if k != "fixed_S0_p90_radius"}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
