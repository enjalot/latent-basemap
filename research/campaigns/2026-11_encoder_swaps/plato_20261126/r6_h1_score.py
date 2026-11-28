"""Plato round 6, H1 (CPU part): score every arm on the identical 83,100 held-out rows that have an
original caption, decide rules H1 and H2, measure mixed-trained's cost on Florence captions, break
everything down by source and by original-caption length, and draw the 40 seeded reading examples.

Reads only r6_h1_gpu.py's outputs (plato-20261126-r6/h1/) and the frozen 19.3M map (read-only).
Scoring is round 3 V1's (Map19.score: room of a landing point = room of its nearest map row; six-room
= the room or its five nearest rooms by centre distance; distance in radii of the image's room) and
round 4 Q2's votes (r4_q2.vote_rank on the 50 nearest rows).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r6_common as R  # noqa: E402
from experiments.plato_20261126.r3_map19 import Map19, summarize  # noqa: E402
from experiments.plato_20261126.r3_v1 import load_pairs  # noqa: E402
from experiments.plato_20261126.r3_v2 import load_stripped_captions  # noqa: E402
from experiments.plato_20261126.r4_q2 import vote_rank  # noqa: E402
from experiments.plato_20261126.r6_h1_gpu import load_original  # noqa: E402
from experiments.plato_20261126.plato_metrics import bootstrap_mean_ci, paired_bootstrap_diff_ci  # noqa: E402

TAG = "r6_h1_score"
OUT = R.R6_ROOT / "h1"
EXPECTED = {
    "r6.h1.levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
    "r6.h1.six_room_n_neighbors": 5,
    "r6.h1.random_image_seed": 99173,
    "r6.h1.vote_k": 50,
    "r6.h1.vote_tops": [1, 3],
    "r6.h1.retrieve_k": 15,
    "r6.h1.length_bins_words": [[1, 4], [5, 10], [11, 25], [26, 1000000]],
    "r6.h1.n_boot": 1000,
    "r6.h1.seeds": [42, 43, 44],
    "r6.h1.rule_h1.line_pct": 60.0,
    "r6.h1.rule_h1.eligible_arms": ["florence-plain", "florence-aug", "orig-trained", "mixed-trained"],
    "r6.h1.rule_h2.line_pts": 5.0,
    "r6.h1.rule_h2.candidates": ["orig-trained", "mixed-trained"],
    "r6.h1.rule_h2.comparators": ["florence-plain", "florence-aug"],
    "r6.h1.rule_h2.ci_seed": 11,
    "r6.h1.mixed_cost.line_pts": 1.0,
    "r6.h1.examples.n": 40,
    "r6.h1.examples.seed": 20261126,
    "r3.v1.oracle_max_abs_pos_diff": 1e-3,
}
MEAS = ["e150_room", "e150_six", "l2_room", "l2_six"]
SEEDED = ["florence-plain", "florence-aug", "orig-trained", "mixed-trained"]


def main() -> int:
    t0 = time.monotonic()
    settings, sha = R.load_r6_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r6"]["h1"]
    seeds = [int(s) for s in cfg["seeds"]]
    n_boot = int(cfg["n_boot"])
    R.check_all(TAG)
    g = json.loads((OUT / "h1_gpu.json").read_text())
    if not g.get("complete") or g["settings_sha256"] != sha:
        raise RuntimeError("HARD STOP: GPU part incomplete or written under another freeze")
    sr = np.load(OUT / "scored_rows.npz")
    te_o, te_pos = sr["te_o"], sr["te_pos"]
    dino, cap, pool_rows, tr, va, te = load_pairs(settings)
    del dino, cap
    assert np.array_equal(te[te_pos], te_o)
    assert len(np.intersect1d(te_o, np.concatenate([tr, va]))) == 0
    n = len(te_o)
    orig, has, source = load_original(len(pool_rows))
    flo = load_stripped_captions()
    M = Map19(cfg["levels"], n_six=int(cfg["six_room_n_neighbors"]), threads=R.CPU_THREADS)
    true_rows = M.map_positions(pool_rows[te_o])
    rows_all_te = M.map_positions(pool_rows[te])
    P = np.load(OUT / "placed.npz")
    keys = [k[:-5] for k in P.files if k.endswith("__pos")]
    out = {"n_scored": n, "checks": dict(g["checks"]), "train": g["train"], "stalls": g["stalls"],
           "n_pairs": g["n_pairs"], "ridge_alpha": {"orig": g["ridge_orig_alpha"], "mixed": g["ridge_mixed_alpha"]},
           "place": {}, "votes": {}, "restricted": {}, "groups": {}, "centroid_cos": {}}
    # ---------------- oracle check
    d_or = np.abs(P["oracle|image__pos"] - M.raw[true_rows]).max(1)
    out["checks"]["oracle_max_abs_pos_diff"] = float(d_or.max())
    if float(d_or.max()) > float(settings["r3"]["v1"]["oracle_max_abs_pos_diff"]):
        raise RuntimeError(f"HARD STOP: oracle re-placement does not reproduce the map ({d_or.max():.3e})")
    # ---------------- placed arms (map's rule)
    perq = {}
    for k in keys:
        pos = P[f"{k}__pos"]
        nr = M.nearest_rows(pos, k=1)
        perq[k] = M.score(nr, pos, true_rows)
        c = P[f"{k}__cos1"].astype(np.float64)
        out["centroid_cos"][k] = {"median": float(np.median(c)), "p05": float(np.quantile(c, 0.05))}
        if k == "oracle|image":
            oracle_nr = nr
    out["checks"]["oracle_share_exact_row"] = float((oracle_nr[:, 0] == true_rows).mean())
    perm = np.random.default_rng(int(cfg["random_image_seed"])).permutation(n)
    perq["ctrl-random-image|any"] = M.score(oracle_nr[perm], P["oracle|image__pos"][perm], true_rows)
    oc = P["oracle|image__cos1"]
    for k in out["centroid_cos"]:
        out["centroid_cos"][k]["share_below_image_p05"] = float((P[f"{k}__cos1"] < np.quantile(oc, 0.05)).mean())
    for k, pq in perq.items():
        out["place"][k] = summarize(pq, n_boot)
    R.log(TAG, f"placed arms scored ({time.monotonic() - t0:.0f}s)")
    # ---------------- votes on the full 19.3M gallery (round 4 Q2)
    Gz = np.load(OUT / "gallery_top50.npz")
    tops = [int(x) for x in cfg["vote_tops"]]
    vperq = {}
    for k in [f[:-5] for f in Gz.files if f.endswith("__idx")]:
        gi = Gz[f"{k}__idx"].astype(np.int64); gs = Gz[f"{k}__sim"].astype(np.float32)
        d = {}
        for lv in M.labels:
            rank = vote_rank(M.labels[lv][gi], gs, max(tops))
            truth = M.labels[lv][true_rows]
            for t in tops:
                d[f"{lv}_top{t}"] = (rank[:, :t] == truth[:, None]).any(1).astype(np.float32)
        vperq[k] = d
    for lv in M.labels:  # control: the three largest rooms by mass
        big = np.argsort(-M.rooms[lv]["count"], kind="stable")[:max(tops)]
        truth = M.labels[lv][true_rows]
        vperq.setdefault("ctrl-largest-rooms|any", {})
        for t in tops:
            vperq["ctrl-largest-rooms|any"][f"{lv}_top{t}"] = np.isin(truth, big[:t]).astype(np.float32)
    for k, d in vperq.items():
        out["votes"][k] = {m: {"mean": float(100 * v.mean())} for m, v in d.items()}
    R.log(TAG, f"votes scored ({time.monotonic() - t0:.0f}s)")
    # ---------------- restricted gallery (100K held-out images): retrieval arms and SigLIP 2
    Rz = np.load(OUT / "restricted_top50.npz")
    kr = int(cfg["retrieve_k"])
    rperq = {}
    for k in [f[:-5] for f in Rz.files if f.endswith("__idx")]:
        ii = Rz[f"{k}__idx"].astype(np.int64); ss = Rz[f"{k}__sim"].astype(np.float32)
        rows = rows_all_te[ii]
        d = M.score(rows[:, :kr], M.raw[rows[:, 0]], true_rows, k_room=kr)
        for lv in M.labels:
            rank = vote_rank(M.labels[lv][rows], ss, 3)
            d[f"{lv}_top3"] = (rank[:, :3] == M.labels[lv][true_rows][:, None]).any(1).astype(np.float32)
        d["own_image_top1"] = (ii[:, 0] == te_pos).astype(np.float32)
        rperq[k] = d
    for k, d in rperq.items():
        out["restricted"][k] = summarize({m: v for m, v in d.items() if not m.endswith(("_top3", "own_image_top1"))}, n_boot)
        for m in [m for m in d if m.endswith(("_top3", "own_image_top1"))]:  # shares in % (summarize only knows _room/_six)
            out["restricted"][k][m] = bootstrap_mean_ci(100.0 * d[m].astype(np.float64), n_boot=n_boot, seed=7)
    R.log(TAG, f"restricted scored ({time.monotonic() - t0:.0f}s)")
    # ---------------- groups: by source and by original-caption length
    words = np.array([len(orig[i].split()) for i in te_o])
    src = np.array([str(source[i]) for i in te_o])
    groups = {f"source={s}": src == s for s in sorted(set(src))}
    for lo, hi in cfg["length_bins_words"]:
        groups[f"words={lo}-{hi}"] = (words >= lo) & (words <= hi)
    out["group_n"] = {gname: int(m.sum()) for gname, m in groups.items()}
    assert sum(v for k, v in out["group_n"].items() if k.startswith("words=")) == n
    out["words"] = {"median": float(np.median(words)), "p10": float(np.quantile(words, 0.1)), "p90": float(np.quantile(words, 0.9))}
    for fam, store in (("place", perq), ("votes", vperq), ("restricted", rperq)):
        out["groups"][fam] = {}
        for k, d in store.items():
            out["groups"][fam][k] = {gname: {m: float(100 * v[msk].mean()) for m, v in d.items()
                                             if m.endswith(("_room", "_six", "_top1", "_top3"))} for gname, msk in groups.items()}
            for gname, msk in groups.items():
                for m, v in d.items():
                    if m.endswith("dist_radii"):
                        out["groups"][fam][k][gname][m + "_median"] = float(np.median(v[msk]))
    # ---------------- rules
    line = float(cfg["rule_h1"]["line_pct"])
    e6 = lambda k: out["place"][k]["e150_six"]["mean"]  # noqa: E731
    arm_seeds = {a: {s: e6(f"{a}-s{s}|orig") for s in seeds} for a in SEEDED}
    h1_arms = {a: {"per_seed": {str(s): v for s, v in arm_seeds[a].items()}, "worst": min(arm_seeds[a].values()),
                   "meets": bool(min(arm_seeds[a].values()) >= line)} for a in cfg["rule_h1"]["eligible_arms"]}
    best_arm = max(h1_arms, key=lambda a: h1_arms[a]["worst"])
    out["rule_h1"] = {"line_pct": line, "arms": h1_arms, "best_arm": best_arm, "best_worst_seed": h1_arms[best_arm]["worst"],
                      "met": bool(h1_arms[best_arm]["meets"]),
                      "baseline_florence_trained_meets": {a: h1_arms[a]["meets"] for a in ("florence-plain", "florence-aug")},
                      "controls_meet": {k: bool(e6(k) >= line) for k in ("ctrl-shuffled-orig|orig", "ctrl-shuffled-r3|orig", "ctrl-random-image|any")},
                      "ridge_orig_meets": bool(e6("ridge-orig|orig") >= line),
                      "reading": cfg["rule_h1"]["reading"]}
    # H2: candidate worst seed vs the better florence-trained translator's best seed
    lp = float(cfg["rule_h2"]["line_pts"])
    comp_best = {a: max(arm_seeds[a], key=arm_seeds[a].get) for a in cfg["rule_h2"]["comparators"]}
    comp_arm = max(comp_best, key=lambda a: arm_seeds[a][comp_best[a]])
    comp_key = f"{comp_arm}-s{comp_best[comp_arm]}|orig"
    cb = perq[comp_key]["e150_six"].astype(np.float64) * 100

    def h2_test(key):
        a = perq[key]["e150_six"].astype(np.float64) * 100
        ci = paired_bootstrap_diff_ci(a, cb, n_boot=n_boot, seed=int(cfg["rule_h2"]["ci_seed"]))
        diff = float(a.mean() - cb.mean())
        return {"key": key, "diff_pts": diff, "ci": ci, "meets": bool(diff >= lp and float(ci["ci_low"]) > 0)}

    h2 = {}
    for a in cfg["rule_h2"]["candidates"]:
        worst = min(arm_seeds[a], key=arm_seeds[a].get)
        h2[a] = h2_test(f"{a}-s{worst}|orig")
        h2[a]["per_seed_vs_comparator"] = {str(s): h2_test(f"{a}-s{s}|orig") for s in seeds}
    out["rule_h2"] = {"line_pts": lp, "comparator": comp_key, "candidates": h2,
                      "met": bool(any(v["meets"] for v in h2.values())),
                      "controls_meet": {}, "ridge_orig_meets": None, "reading": cfg["rule_h2"]["reading"]}
    for c in ("ctrl-shuffled-orig|orig", "ctrl-random-image|any"):
        out["rule_h2"]["controls_meet"][c] = h2_test(c)
    out["rule_h2"]["ridge_orig_meets"] = h2_test("ridge-orig|orig")
    # Mixed cost on Florence captions
    cl = float(cfg["mixed_cost"]["line_pts"])
    mix_f = {s: e6(f"mixed-trained-s{s}|florence") for s in seeds}
    pla_f = {s: e6(f"florence-plain-s{s}|florence") for s in seeds}
    mean_diff = float(np.mean(list(mix_f.values())) - np.mean(list(pla_f.values())))
    worst_diff = float(min(mix_f.values()) - max(pla_f.values()))
    per_seed = {}
    for s in seeds:
        a = perq[f"mixed-trained-s{s}|florence"]["e150_six"].astype(np.float64) * 100
        b = perq[f"florence-plain-s{s}|florence"]["e150_six"].astype(np.float64) * 100
        per_seed[str(s)] = {"diff_pts": float(a.mean() - b.mean()), "ci": paired_bootstrap_diff_ci(a, b, n_boot=n_boot, seed=11)}
    out["mixed_cost"] = {"line_pts": cl, "mixed": mix_f, "plain": pla_f, "seed_mean_diff_pts": mean_diff,
                         "worst_mixed_minus_best_plain_pts": worst_diff, "per_seed_same_seed": per_seed,
                         "is_cost_seed_mean": bool(mean_diff < -cl), "is_cost_worst": bool(worst_diff < -cl)}
    # ---------------- 40 seeded examples
    ex_idx = np.sort(np.random.default_rng(int(cfg["examples"]["seed"])).choice(n, int(cfg["examples"]["n"]), replace=False))
    cols = {"plain_on_orig": "florence-plain-s42|orig", "orig_on_orig": "orig-trained-s42|orig", "plain_on_florence": "florence-plain-s42|florence"}
    out["examples"] = [{"pos": int(j), "row": int(te_o[j]), "source": src[j], "words": int(words[j]),
                        "orig": orig[int(te_o[j])], "florence": flo[int(te_o[j])],
                        **{c: bool(perq[k]["e150_six"][j] > 0.5) for c, k in cols.items()}} for j in ex_idx]
    out["examples_columns"] = cols
    out["complete"] = True
    out["score_wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(OUT / "h1_results.json", out, settings, sha)
    R.save_npz(OUT / "h1_perq.npz", **{f"place::{a}::{m}": v for a, d in perq.items() for m, v in d.items() if m.endswith(("_room", "_six", "radii"))},
               **{f"votes::{a}::{m}": v for a, d in vperq.items() for m, v in d.items()},
               words=words, source=src.astype("U32"))
    R.log(TAG, f"H1 met {out['rule_h1']['met']} (best {best_arm} worst seed {out['rule_h1']['best_worst_seed']:.2f}); "
               f"H2 met {out['rule_h2']['met']}; done {out['score_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
