"""Card008 finishing-LR scorer (CPU, off-flock) — the runner's per-card report.
Heads: 70K IN snapshot (early frontier), 140K IN (full frontier), and the 3 finishing arms
(const1e4 / cosine / constavg), each branched from the 70K snapshot for +70K updates.
Metrics on the fixed original instrument:
  - arrival: eval_jina_pair.per_query on eval-common-v2 (DINO-1536 truth), synthetic-arriving
    B250/B2000 (equal-cohort) + old-real retention.
  - unseen movement: card006 confirmation bank projected through each head, rigid rotation+
    translation fit on ACTIVE anchors (the card006 IN bank rows = active anchors with T0 coords),
    applied to the confirmation rows; displacement / fixed R0 33.6717; mean/p95/p99, frac>.05.
Promotion (card criteria, reported as booleans; NO gate decided by trainer):
  vs the matched constant control (const1e4): B250 >= +.01 (paired CI>0) with B2000/old guards, OR
  unseen p99 falls >=25% without losing >.005 arrival at either budget or worsening old-quality.
  Also compares each arm against the 70K/140K frontier. Usage: score_card008.py
"""
import os, sys, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
import torch, frame as F
import eval_jina_pair as EP
from basemap.pumap.parametric_umap.core import ParametricUMAP

SB = Path("/data/latent-basemap/sandbox"); OC = SB / "overseer-codex"
SEAL = Path("/data2/monet/eval-common-v2"); R0 = 33.6717
ARRIVING = ["synthetic-flux-klein", "synthetic-flux-schnell", "synthetic-z-image"]
OLD = ["laion", "coyo", "commoncatalog-cc-by", "megalith10m", "cc12m"]
HEADS = {"snapshot70k": SB / "dino-arrival-t0/replay-updates/snapshots-in/model-step70000.pt",
         "in140k": SB / "dino-arrival-t0/replay-updates/model-in.pt",
         "const1e4": SB / "dino-arrival-t0/card008/model-const1e4.pt",
         "cosine": SB / "dino-arrival-t0/card008/model-cosine.pt",
         "constavg": SB / "dino-arrival-t0/card008/model-constavg.pt"}


def _norm(a):
    a = np.asarray(a, np.float32); return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)


def project(model, X):
    o = []
    with torch.no_grad():
        for i in range(0, X.shape[0], 50000):
            o.append(model.model(torch.from_numpy(_norm(X[i:i + 50000]))).float().numpy().astype(np.float32))
    return np.concatenate(o)


def main():
    ref_hd = np.asarray(np.load(SEAL / "ref_hd.f16.npy"), np.float32)
    val_hd = np.asarray(np.load(SEAL / "val_hd.f16.npy"), np.float32)
    truth = np.load(SEAL / "truth_val.npy"); grp = np.load(SEAL / "val_source.npy", allow_pickle=True).astype(str)
    inb = np.load(OC / "card006_in_bank.npz"); anc_X = np.asarray(inb["replay_X"], np.float32); anc_tgt = np.asarray(inb["replay_targets"], np.float64)
    cfb = np.load(OC / "card006_confirm_bank.npz"); cf_X = np.asarray(cfb["replay_X"], np.float32); cf_tgt = np.asarray(cfb["replay_targets"], np.float64)
    cf_src = cfb["source"].astype(str)

    heads = {h: ParametricUMAP.load(str(p), device="cpu") for h, p in HEADS.items() if p.exists()}
    for m in heads.values(): m.model.eval()

    def m_(pq, B, cohort): return float(pq[B][np.isin(grp, cohort)].mean())
    rep = {}
    for h, mo in heads.items():
        pq = EP.per_query(str(HEADS[h]), ref_hd, val_hd, truth)
        # rigid fit on ACTIVE anchors (IN bank), apply to confirmation
        hc_anchor = project(mo, anc_X)
        _, info = F.rigid_align(np.asarray(hc_anchor, np.float64), anc_tgt)
        R, t = np.asarray(info["R"], np.float64), np.asarray(info["t"], np.float64)
        cc = np.asarray(project(mo, cf_X), np.float64) @ R.T + t
        disp = np.linalg.norm(cc - cf_tgt, axis=1) / R0
        per_src = {s: round(float(np.percentile(disp[cf_src == s], 99)), 5) for s in sorted(set(cf_src.tolist()))}
        rep[h] = {
            "arrival_B250": round(float(np.mean([m_(pq, 250, [c]) for c in ARRIVING])), 5),
            "arrival_B2000": round(float(np.mean([m_(pq, 2000, [c]) for c in ARRIVING])), 5),
            "old_B250": round(float(np.mean([m_(pq, 250, [c]) for c in OLD])), 5),
            "old_B2000": round(float(np.mean([m_(pq, 2000, [c]) for c in OLD])), 5),
            "unseen_mean": round(float(disp.mean()), 6), "unseen_p95": round(float(np.percentile(disp, 95)), 6),
            "unseen_p99": round(float(np.percentile(disp, 99)), 6), "unseen_frac_gt_.05": round(float((disp > 0.05).mean()), 5),
            "unseen_p99_by_source": per_src, "_arr_perq250": pq[250], "_disp": disp}

    # promotion vs the matched constant control (const1e4)
    rng = np.random.default_rng(0); ctl = "const1e4"; prom = {}
    if ctl in rep:
        aq = np.concatenate([rep[ctl]["_arr_perq250"][np.isin(grp, [c])] for c in ARRIVING])  # control arriving perq
        for h in ("cosine", "constavg"):
            if h not in rep: continue
            hq = np.concatenate([rep[h]["_arr_perq250"][np.isin(grp, [c])] for c in ARRIVING])
            d = hq - aq; bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(2000)])
            b250_gain = float(d.mean()); ci_lo = float(np.percentile(bs, 2.5))
            p99_drop = (rep[ctl]["unseen_p99"] - rep[h]["unseen_p99"]) / max(rep[ctl]["unseen_p99"], 1e-9)
            arr_loss250 = rep[ctl]["arrival_B250"] - rep[h]["arrival_B250"]
            arr_loss2000 = rep[ctl]["arrival_B2000"] - rep[h]["arrival_B2000"]
            prom[h] = {"B250_gain_vs_const": round(b250_gain, 5), "B250_gain_ci_lo": round(ci_lo, 5),
                       "path_a_B250_ge.01_ci>0": bool(b250_gain >= 0.01 and ci_lo > 0),
                       "unseen_p99_drop_frac_vs_const": round(float(p99_drop), 4),
                       "path_b_p99_drop_ge25pct_no_arr_loss>.005": bool(p99_drop >= 0.25 and arr_loss250 <= 0.005 and arr_loss2000 <= 0.005),
                       "promote": bool((b250_gain >= 0.01 and ci_lo > 0) or (p99_drop >= 0.25 and arr_loss250 <= 0.005 and arr_loss2000 <= 0.005))}

    out = {"schema": "card008-score-2026-09-11", "R0": R0, "heads_scored": list(rep),
           "per_head": {h: {k: v for k, v in rep[h].items() if not k.startswith("_")} for h in rep},
           "promotion_vs_const1e4": prom,
           "frontier_note": {"70k_arrival_B250": rep.get("snapshot70k", {}).get("arrival_B250"),
                             "70k_unseen_p99": rep.get("snapshot70k", {}).get("unseen_p99"),
                             "140k_arrival_B250": rep.get("in140k", {}).get("arrival_B250"),
                             "140k_unseen_p99": rep.get("in140k", {}).get("unseen_p99")},
           "note": "single seed/update; query bootstrap != seed uncertainty; movement on fixed R0 33.6717, "
                   "rigid fit on active anchors; NO gate decided by trainer. Absolute deployment limits unchanged."}
    np.savez(OC / "card008-score-perq.npz", val_group=grp, **{f"{h}_arr250": rep[h]["_arr_perq250"] for h in rep},
             **{f"{h}_disp": rep[h]["_disp"] for h in rep})
    (OC / "card008-score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"per_head": out["per_head"], "promotion": prom}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
