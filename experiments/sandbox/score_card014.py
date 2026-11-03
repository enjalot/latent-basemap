"""Card014 scorer (per card014-weakened-scale.md). Reuses the FROZEN card013 evaluation invariants (250K
eval-common-v2 ref, val queries, truth, encoder radius + fixed decile membership, baseline + actual_full
per-query arrays + continuity/severe) and projects ONLY the two new half-strength arms. Tradeoff gate (ALL):
  - actual_half radius-corr gain vs BASELINE >= .05 with source-stratified paired CI>0; actual_half vs
    shuffled_half paired corr CI>0;
  - original-panel continuity loss vs baseline <= .005; severe-false-join nonincrease within .005;
  - equal9 recall loss <= .005 at B250/B2000; each source loss <= .01 both;
  - PROSPECTIVE sparse-query guard: on encoder-radius deciles 8-10, aggregate B250/B2000 loss <= .005 AND
    no single one of those deciles loses > .01.
Also reports direct actual_half vs actual_full (scale/continuity/recall, paired). CPU. Usage: score_card014.py
"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from _paths import ensure_paths; ensure_paths()
from score_card009 import BUDGETS, sha, write_json, project, recall, ParametricUMAP
from score_card011 import ranks, reliability, severe_false_joins
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

SB = Path("/data/latent-basemap/sandbox"); OC = SB / "overseer-codex"; OUT = OC / "card014-scoring"
T14 = SB / "card014-train"; C13S = OC / "card013-scoring"; SEAL = Path("/data2/monet/eval-common-v2")
OLD = ["laion", "coyo", "commoncatalog-cc-by", "megalith10m", "cc12m"]; NEW = ["actual_half", "shuffled_half"]
SEED = 13013; BOOT = 2000


def _norm(a):
    a = np.asarray(a, np.float32); return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)


def strat_ci(enc, m_a, m_b, groups, seed):
    rng = np.random.default_rng(seed); by = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    d = np.empty(BOOT)
    for i in range(BOOT):
        ix = np.concatenate([rng.choice(v, v.size, replace=True) for v in by.values()])
        d[i] = spearmanr(enc[ix], m_a[ix]).statistic - spearmanr(enc[ix], m_b[ix]).statistic
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], float(d.mean())


def main():
    import faiss
    t0 = time.time(); OUT.mkdir(exist_ok=True)
    # pre-scoring validation of the two new arms
    C = {}
    for a in NEW:
        m = json.loads((T14 / f"manifest-{a}.json").read_text())
        C[f"{a}_60k"] = m["executed_steps"] == 60000
        C[f"{a}_lr"] = abs(m["lr_used_min"] - .001) < 1e-12 and abs(m["lr_used_max"] - .001) < 1e-12
        C[f"{a}_init"] = m["shared_init_sha256"] == "589895f037d406ae"
        C[f"{a}_pinned"] = m["loaded_modules"]["at_pinned"]
        for snap in (20000, 40000, 60000): C[f"{a}_snap{snap}"] = (T14 / a / f"model-step{snap}.pt").exists()
    write_json(OUT / "prescoring-validation.json", {"PASS": all(C.values()), "checks": C})
    assert all(C.values()), f"card014 prescoring FAIL: {[k for k,v in C.items() if not v]}"

    z13 = np.load(C13S / "per-query.npz", allow_pickle=True)
    r13 = json.loads((OC / "card013-score.json").read_text())     # v2 closeout (has continuity/severe/heads)
    enc = z13["enc_radius"]; groups = z13["val_source"].astype(str); nq = enc.shape[0]
    val = _norm(np.asarray(np.load(SEAL / "val_hd.f16.npy"), np.float32))
    truth = np.load(SEAL / "truth_val.npy"); ref_ids = np.load(SEAL / "ref_idx.npy"); val_ids = np.load(SEAL / "val_idx.npy")
    # reuse card013 baseline + actual_full arrays
    mapr = {"baseline": z13["baseline_map_radius"], "actual_full": z13["actual_radii_map_radius"]}
    recB = {"baseline": {b: z13[f"baseline_B{b}"] for b in BUDGETS}, "actual_full": {b: z13[f"actual_radii_B{b}"] for b in BUDGETS}}
    # rebuild the SAME card013 panel + encoder ranks/kmeans (deterministic seed) for consistent continuity
    rng = np.random.default_rng(SEED)
    panel = np.sort(np.concatenate([rng.choice(np.flatnonzero(groups == g), 200, replace=False) for g in np.unique(groups)]))
    H = val[panel]; hi, hr = ranks(cdist(H, H, "cosine"))
    km = faiss.Kmeans(H.shape[1], 16, niter=20, nredo=1, seed=SEED, verbose=False); km.train(H); _, li = km.index.search(H, 1); labels = li[:, 0]
    # baseline/actual_full continuity + severe from card013 result
    cont = {"baseline": r13["continuity"]["baseline"], "actual_full": r13["continuity"]["actual_radii"]}
    sev = {"baseline": r13["severe_frac"]["baseline"], "actual_full": r13["severe_frac"]["actual_radii"]}

    # project the two new half arms
    for a in NEW:
        model = ParametricUMAP.load(str(T14 / f"model-{a}.pt"), device="cpu").model.eval()
        for p in model.parameters(): p.requires_grad_(False)
        ref_xy = project(model, np.load(SEAL / "ref_hd.f16.npy", mmap_mode="r"), True)
        val_xy = project(model, np.load(SEAL / "val_hd.f16.npy", mmap_mode="r"), True)
        pq = recall(ref_xy, val_xy, truth); recB[a] = {b: pq[b] for b in BUDGETS}
        d2d, _ = cKDTree(np.asarray(ref_xy, np.float64)).query(np.asarray(val_xy, np.float64), k=15, workers=6)
        mapr[a] = np.sqrt((d2d ** 2).mean(axis=1))
        rel = reliability(np.asarray(val_xy[panel], np.float64), hi, hr, labels, km.centroids)
        sfj = severe_false_joins(H, np.asarray(val_xy[panel], np.float64))
        cont[a] = rel["continuity"]; sev[a] = sfj["severe_frac_of_map15"]; del model

    corr = {a: float(spearmanr(enc, mapr[a]).statistic) for a in ("baseline", "actual_full", "actual_half", "shuffled_half")}
    gain = corr["actual_half"] - corr["baseline"]
    ci_ab, _ = strat_ci(enc, mapr["actual_half"], mapr["baseline"], groups, SEED)
    ci_as, _ = strat_ci(enc, mapr["actual_half"], mapr["shuffled_half"], groups, SEED + 1)
    # recall guards (actual_half vs baseline)
    def eq9(a, b): return float(np.mean([recB[a][b][groups == g].mean() for g in np.unique(groups)]))
    b250_loss = eq9("baseline", 250) - eq9("actual_half", 250); b2000_loss = eq9("baseline", 2000) - eq9("actual_half", 2000)
    cohort_loss = {str(b): {g: float(recB["baseline"][b][groups == g].mean() - recB["actual_half"][b][groups == g].mean()) for g in np.unique(groups)} for b in (250, 2000)}
    cohort_ok = all(v <= .01 for d in cohort_loss.values() for v in d.values())
    # PROSPECTIVE sparse-query guard: encoder-radius deciles 8,9,10
    edges = np.percentile(enc, np.arange(0, 101, 10)); dec = np.clip(np.digitize(enc, edges[1:-1]), 0, 9)
    hi_mask = np.isin(dec, [7, 8, 9])   # deciles 8,9,10 (0-indexed 7,8,9)
    dec_agg_ok = True; dec_single_ok = True
    dec_detail = {}
    for b in (250, 2000):
        agg = float(recB["baseline"][b][hi_mask].mean() - recB["actual_half"][b][hi_mask].mean())
        dec_agg_ok = dec_agg_ok and agg <= .005
        per = {d: float(recB["baseline"][b][dec == d].mean() - recB["actual_half"][b][dec == d].mean()) for d in (7, 8, 9)}
        dec_single_ok = dec_single_ok and all(v <= .01 for v in per.values())
        dec_detail[str(b)] = {"deciles8_10_agg_loss": round(agg, 5), "per_decile_loss": {str(d + 1): round(v, 5) for d, v in per.items()}}
    cont_decl = cont["baseline"] - cont["actual_half"]; sev_incr = sev["actual_half"] - sev["baseline"]
    gate = {"corr_gain_vs_baseline_ge_005": bool(gain >= .05), "corr_gain_stratified_ci_positive": bool(ci_ab[0] > 0),
            "corr_vs_shuffled_stratified_ci_positive": bool(ci_as[0] > 0),
            "continuity_loss_le_005": bool(cont_decl <= .005), "severe_join_within_005": bool(sev_incr <= .005),
            "equal9_B250_le_005": bool(b250_loss <= .005), "equal9_B2000_le_005": bool(b2000_loss <= .005),
            "no_cohort_loss_gt_01": bool(cohort_ok),
            "sparse_deciles8_10_agg_le_005": bool(dec_agg_ok), "sparse_deciles8_10_no_single_gt_01": bool(dec_single_ok)}
    np.savez(OUT / "per-query.npz", enc_radius=enc, val_source=groups, val_ids=val_ids, ref_ids=ref_ids,
             **{f"{a}_map_radius": mapr[a] for a in mapr}, **{f"{a}_B{b}": recB[a][b] for a in recB for b in BUDGETS})
    report = {"schema": "card014-score-2026-09-12", "status": "SCORED",
              "primary": "half-strength local-scale kernel d2/(r_i*r_j)^.5; radius-corr tradeoff screen vs card013 baseline",
              "radius_spearman": corr, "corr_gain_actual_half_vs_baseline": gain, "corr_gain_stratified_ci95": ci_ab,
              "corr_actual_half_vs_shuffled_half_ci95": ci_as, "continuity": cont, "continuity_decline_actual_half": cont_decl,
              "severe_frac": sev, "severe_frac_increase_actual_half": sev_incr,
              "equal9_B250_loss": b250_loss, "equal9_B2000_loss": b2000_loss, "worst_cohort_loss": max(v for d in cohort_loss.values() for v in d.values()),
              "sparse_query_deciles8_10": dec_detail,
              "direct_actual_half_vs_actual_full": {"corr_half": corr["actual_half"], "corr_full": corr["actual_full"],
                  "continuity_half": cont["actual_half"], "continuity_full": cont["actual_full"],
                  "B250_equal9_half": eq9("actual_half", 250), "B250_equal9_full": eq9("actual_full", 250)},
              "gate": gate, "GATE_PASS": bool(all(gate.values())), "prescoring_validation": C,
              "note": "Prospective tradeoff screen; single-seed development. Card013's failed .10 gain gate is IMMUTABLE and NOT reinterpreted. A pass is a candidate for further confirmation, not deployment. Reserved fresh confirmation NOT used until Codex selects a candidate.",
              "uncertainty": f"{BOOT} source-stratified paired bootstrap, seed {SEED}.", "cpu_wall_s": time.time() - t0}
    write_json(OUT / "result.json", report); write_json(OC / "card014-score.json", report)
    print(json.dumps({"radius_spearman": corr, "gain_vs_baseline": round(gain, 4), "ci": ci_ab,
                      "gate": gate, "GATE_PASS": all(gate.values())}, indent=1), flush=True)


if __name__ == "__main__":
    main()
