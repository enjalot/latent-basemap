"""Plato round 5, K1: nearest captions as the route from text to the image map (decision test).

caption-knn: for a held-out caption (or prefix, or room name), its k nearest captions in Qwen3's own
space among a pool of captions whose images are on the frozen 19.3M map (no translator); rooms are
voted by the summed cosine weights of those captions' images' rooms (round 4 Q2's vote rule);
the top-voted room is the landing room. Pools: the 100K fit pairs; every pair outside the 100K
held-out set. k = 15, 50.
Compared on the same held-out rows with round 3's translate-place / translate-retrieve (per-query
arrays, read) and round 4's top-three vote lists (recomputed from round 4's saved 50 nearest rows,
checked against round 4's per-query hits). Combination: caption-knn and translator rooms alternated,
capped at three. Controls: shuffled caption-to-image pairing; the three largest rooms.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402
from experiments.plato_20261126.r3_v1 import load_pairs  # noqa: E402
from experiments.plato_20261126.r3_v2 import load_world_names  # noqa: E402
from experiments.plato_20261126.r3_map19 import Map19  # noqa: E402
from experiments.plato_20261126.r4_q2 import vote_rank  # noqa: E402
from experiments.plato_20261126.plato_metrics import bootstrap_mean_ci, faiss_exact_topk, l2_normalize  # noqa: E402

R.repatch_imported()
TAG = "r5_k1"
OUT = R.R5_ROOT / "k1"
V1, V2, Q2 = R.R3_ROOT / "v1", R.R3_ROOT / "v2", R.R4_ROOT / "q2"
EXPECTED = {
    "r5.k1.ks": [15, 50],
    "r5.k1.primary": {"pool": "fit", "k": 15},
    "r5.k1.levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
    "r5.k1.tops": [1, 3],
    "r5.k1.rule_margin_points": 2.0,
    "r5.k1.lines": {"v1_e150_six": 80.0, "v1_l2_six": 50.0, "q2_e150_top3": 85.0, "q2_l2_top3": 65.0},
    "r5.k1.shuffle_seed": 8128,
    "r3.v1.six_room_n_neighbors": 5,
    "r4.q2.vote_k": 50,
    "r2.t1.seeds": [42, 43, 44],
    "stats.query_n_boot": 1000,
}
KINDS = ("full", "w5", "w10", "names")


def alternate(a: np.ndarray, b: np.ndarray, cap: int = 3) -> np.ndarray:
    out = np.full((len(a), cap), -1, np.int64)
    for i in range(len(a)):
        seen = []
        for x in (v for pair in zip(a[i], b[i]) for v in pair):
            if x >= 0 and x not in seen:
                seen.append(int(x))
                if len(seen) == cap:
                    break
        out[i, :len(seen)] = seen
    return out


def score_rank(rank: np.ndarray, truth: np.ndarray, six: np.ndarray) -> dict[str, np.ndarray]:
    return {"top1": (rank[:, 0] == truth).astype(np.float32), "top3": (rank[:, :3] == truth[:, None]).any(1).astype(np.float32),
            "six": (six[truth] == rank[:, :1]).any(1).astype(np.float32),
            "list_in_six": np.array([np.isin(r[r >= 0], s).any() for r, s in zip(rank[:, :3], six[truth])], np.float32)}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r5_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r5"]["k1"]
    n_boot = int(settings["stats"]["query_n_boot"])
    seeds = [int(s) for s in settings["r2"]["t1"]["seeds"]]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    _, cap, pool_rows, tr, va, te = load_pairs(settings)
    M = Map19(cfg["levels"], n_six=int(settings["r3"]["v1"]["six_room_n_neighbors"]))
    assert len(np.unique(pool_rows)) == len(pool_rows), "a map image appears twice among the 250K captioned images"
    img_pos = M.map_positions(pool_rows)  # every captioned image's row on the map
    true_rows = img_pos[te]
    outside = np.setdiff1d(np.arange(len(cap)), te)
    pools = {"fit": np.sort(tr), "outside": outside}
    for nm, pidx in pools.items():
        assert len(np.intersect1d(pidx, te)) == 0, f"pool {nm} contains held-out pairs"
        assert len(np.intersect1d(pool_rows[pidx], pool_rows[te])) == 0, f"pool {nm} contains a held-out image"
    E = np.load(V2 / "qwen3_trunc_test.npz")
    names, wl2, _ = load_world_names(M.n)
    k2 = len(names)
    plural = {}
    for lv in M.labels:
        ct = np.zeros((k2, M.rooms[lv]["k"]), np.int64)
        np.add.at(ct, (wl2, M.labels[lv]), 1)
        plural[lv] = ct.argmax(1)
    texts = {"full": cap[te], "w5": l2_normalize(E["w5"].astype(np.float32)), "w10": l2_normalize(E["w10"].astype(np.float32)),
             "names": l2_normalize(E["names"].astype(np.float32))}
    truth = {kind: {lv: (plural[lv] if kind == "names" else M.labels[lv][true_rows]) for lv in M.labels} for kind in KINDS}
    kmax = max(int(k) for k in cfg["ks"])
    res = {"n_heldout": int(len(te)), "pools": {k: int(len(v)) for k, v in pools.items()}, "arms": {}, "checks": {}}
    perq: dict[str, dict[str, np.ndarray]] = {}
    ranks: dict[str, dict[str, np.ndarray]] = {}
    rng = np.random.default_rng(int(cfg["shuffle_seed"]))
    shuf = {nm: pidx[rng.permutation(len(pidx))] for nm, pidx in pools.items()}  # image of a pool caption -> another pool caption's image
    with R.gpu_lease("r5-k1", "round 5 K1: caption-to-caption nearest neighbours (100K x 150K)", vram_gb=8):
        nbr = {}
        for nm, pidx in pools.items():
            P = np.ascontiguousarray(cap[pidx], np.float32)
            for kind in KINDS:
                s, i = faiss_exact_topk(np.ascontiguousarray(texts[kind], np.float32), P, k=kmax, use_gpu=True)
                nbr[(nm, kind)] = (s, i)
        # round 4's translator lists, recomputed from its saved 50 nearest rows
        g = np.load(Q2 / "gallery_top50.npz")
        sizes = g["sizes"]; off = np.concatenate([[0], np.cumsum(sizes)])
        spec = []
        for s in seeds:
            spec += [(f"plain-s{s}", "full"), (f"plain-s{s}", "names"), (f"aug-s{s}", "full"), (f"aug-s{s}", "w5"), (f"aug-s{s}", "w10"), (f"aug-s{s}", "names")]
        spec += [("ctrl-shuffled", "full"), ("ridge", "full")]
        assert len(spec) == len(sizes)
        tr_rank = {}
        for j, key in enumerate(spec):
            sl = slice(off[j], off[j + 1])
            tr_rank[key] = {lv: vote_rank(M.labels[lv][g["rows"][sl]], g["sims"][sl].astype(np.float32), 3) for lv in M.labels}
    q2p = np.load(Q2 / "q2_perq.npz")
    for s in seeds:
        for lv in M.labels:
            h = (tr_rank[(f"plain-s{s}", "full")][lv][:, :3] == truth["full"][lv][:, None]).any(1)
            d = float(np.abs(h.astype(np.float32) - q2p[f"plain-s{s}|full__{lv}_votes_top3"]).max())
            res["checks"][f"q2_votes_top3_plain-s{s}_{lv}_max_abs_diff"] = d
            if d > 0:
                raise RuntimeError(f"recomputed round-4 vote lists do not reproduce q2_perq (plain-s{s}, {lv})")
    # caption-knn arms
    for nm, pidx in pools.items():
        for k in cfg["ks"]:
            k = int(k)
            for ctrl in (False, True):
                if ctrl and not (nm == cfg["primary"]["pool"] and k == int(cfg["primary"]["k"])):
                    continue
                arm = f"{'ctrl-shuffled-pairs-' if ctrl else ''}caption-knn-{nm}-k{k}"
                imgs = img_pos[(shuf[nm] if ctrl else pidx)]
                for kind in KINDS:
                    s_, i_ = nbr[(nm, kind)]
                    rec, rk = {}, {}
                    for lv in M.labels:
                        lab = M.labels[lv][imgs[i_[:, :k]]]
                        rk[lv] = vote_rank(lab, s_[:, :k], 3)
                        for mname, v in score_rank(rk[lv], truth[kind][lv], M.rooms[lv]["six"]).items():
                            rec[f"{lv}_{mname}"] = v
                    perq[f"{arm}|{kind}"] = rec; ranks[f"{arm}|{kind}"] = rk
                    res["arms"][f"{arm}|{kind}"] = {m: bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) for m, v in rec.items()}
                    R.log(TAG, f"{arm}|{kind}: " + ", ".join(f"{lv} six {100 * rec[f'{lv}_six'].mean():.2f} top3 {100 * rec[f'{lv}_top3'].mean():.2f}" for lv in M.labels))
    # translator lists (round 4 votes) and combination, per seed
    prim = f"caption-knn-{cfg['primary']['pool']}-k{int(cfg['primary']['k'])}"
    for s in seeds:
        for kind, tkey in (("full", f"plain-s{s}"), ("w5", f"aug-s{s}"), ("w10", f"aug-s{s}"), ("names", f"plain-s{s}")):
            for arm, rkf in ((f"translator-votes-{tkey}", lambda lv: tr_rank[(tkey, kind)][lv]),
                             (f"combo-{prim}+{tkey}", lambda lv: alternate(ranks[f"{prim}|{kind}"][lv], tr_rank[(tkey, kind)][lv]))):
                rec = {}
                for lv in M.labels:
                    for mname, v in score_rank(rkf(lv), truth[kind][lv], M.rooms[lv]["six"]).items():
                        rec[f"{lv}_{mname}"] = v
                perq[f"{arm}|{kind}"] = rec
                res["arms"][f"{arm}|{kind}"] = {m: bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) for m, v in rec.items()}
    # mass control: three largest rooms
    for kind in ("full", "names"):
        rec = {}
        for lv in M.labels:
            big = np.argsort(-M.rooms[lv]["count"], kind="stable")[:3]
            rk = np.tile(big, (len(truth[kind][lv]), 1))
            for mname, v in score_rank(rk, truth[kind][lv], M.rooms[lv]["six"]).items():
                rec[f"{lv}_{mname}"] = v
        perq[f"ctrl-largest-rooms|{kind}"] = rec
        res["arms"][f"ctrl-largest-rooms|{kind}"] = {m: bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) for m, v in rec.items()}
    # round 3's place / retrieve, per query (read)
    v1p = np.load(V1 / "v1_perq.npz")
    v2l = np.load(V2 / "v2_lengths_perq.npz"); v2n = np.load(V2 / "v2_names_perq.npz")
    ref = {}
    for s in seeds:
        ref[f"translate-place-s{s}|full"] = {f"{lv}_{m}": v1p[f"translate-place-s{s}__{lv}_{'six' if m == 'six' else 'room'}"] for lv in M.labels for m in ("six", "top1")}
        ref[f"translate-retrieve-s{s}|full"] = {f"{lv}_{m}": v1p[f"translate-retrieve-s{s}__{lv}_{'six' if m == 'six' else 'room'}"] for lv in M.labels for m in ("six", "top1")}
        for w in ("w5", "w10"):
            ref[f"translate-place-aug-s{s}|{w}"] = {f"{lv}_{m}": v2l[f"aug-s{s}-{w}__{lv}_{'six' if m == 'six' else 'room'}"] for lv in M.labels for m in ("six", "top1")}
        ref[f"translate-place-aug-s{s}|names"] = {f"{lv}_{m}": v2n[f"aug-s{s}__{lv}_{'six' if m == 'six' else 'room'}"] for lv in M.labels for m in ("six", "top1")}
        ref[f"translate-place-s{s}|names"] = {f"{lv}_{m}": v2n[f"base-s{s}__{lv}_{'six' if m == 'six' else 'room'}"] for lv in M.labels for m in ("six", "top1")}
    for key, rec in ref.items():
        res["arms"][key] = {m: bootstrap_mean_ci(100.0 * np.asarray(v, np.float64), n_boot=n_boot, seed=7) for m, v in rec.items()}
    # V1 reproduction check of the read arrays (round 3's tables)
    v1r = json.loads((V1 / "v1_results.json").read_text())
    res["checks"]["translate-place-s42_e150_six_vs_v1_results"] = [float(100 * ref["translate-place-s42|full"]["e150_six"].mean()),
                                                                   v1r["arms"]["translate-place-s42"]["e150_six"]["mean"] if "arms" in v1r and "translate-place-s42" in v1r["arms"] else None]

    # rule K1 (primary variant, full captions, every translate-place seed)
    margin = float(cfg["rule_margin_points"])

    def versus(cand_key, base_key):
        out = {}
        for lv in M.labels:
            dlt = 100.0 * (np.asarray(perq.get(cand_key, ref.get(cand_key))[f"{lv}_six"], np.float64) - np.asarray(ref[base_key][f"{lv}_six"], np.float64))
            ci = bootstrap_mean_ci(dlt, n_boot=n_boot, seed=11)
            out[lv] = {"diff": ci["mean"], "lo": ci["ci_low"] if "ci_low" in ci else ci.get("lo"), "hi": ci["ci_high"] if "ci_high" in ci else ci.get("hi"), "raw": ci}
            out[lv]["meets"] = bool(out[lv]["diff"] >= margin and out[lv]["lo"] is not None and out[lv]["lo"] > 0)
        out["meets"] = bool(all(out[lv]["meets"] for lv in M.labels))
        return out

    rule = {"primary": prim, "per_seed": {s: versus(f"{prim}|full", f"translate-place-s{s}|full") for s in seeds}}
    rule["met"] = bool(all(v["meets"] for v in rule["per_seed"].values()))
    rule["control_shuffled"] = {s: versus(f"ctrl-shuffled-pairs-{prim}|full", f"translate-place-s{s}|full") for s in seeds}
    rule["control_shuffled_fails"] = bool(all(not v["meets"] for v in rule["control_shuffled"].values()))
    rule["baseline_translate_retrieve"] = {s: versus(f"translate-retrieve-s{s}|full", f"translate-place-s{s}|full") for s in seeds}
    rule["baseline_translate_retrieve_fails"] = bool(not all(v["meets"] for v in rule["baseline_translate_retrieve"].values()))
    rule["other_variants"] = {f"caption-knn-{nm}-k{int(k)}": {s: versus(f"caption-knn-{nm}-k{int(k)}|full", f"translate-place-s{s}|full") for s in seeds}
                              for nm in pools for k in cfg["ks"]}
    res["rule_k1"] = rule
    # lines
    L = cfg["lines"]
    lines = {}
    for key, a in res["arms"].items():
        if not key.endswith("|full"):
            continue
        g_ = lambda m: a[m]["mean"] if m in a else None
        lines[key] = {"e150_six": g_("e150_six"), "l2_six": g_("l2_six"), "e150_top3": g_("e150_top3"), "l2_top3": g_("l2_top3"),
                      "e150_list_in_six": g_("e150_list_in_six"), "l2_list_in_six": g_("l2_list_in_six"),
                      "v1_met": bool(g_("e150_six") is not None and g_("e150_six") >= L["v1_e150_six"] and g_("l2_six") >= L["v1_l2_six"]),
                      "q2_met": bool(g_("e150_top3") is not None and g_("e150_top3") >= L["q2_e150_top3"] and g_("l2_top3") >= L["q2_l2_top3"])}
    singles = {k: v for k, v in lines.items() if not k.startswith(("ctrl-", "combo-"))}
    top_single = max(singles, key=lambda k: (singles[k]["e150_six"] or -1))
    res["lines"] = {"per_arm": lines, "highest_single_by_e150_six": top_single,
                    "combo_worst_seed": {m: min(lines[f"combo-{prim}+plain-s{s}|full"][m] for s in seeds) for m in ("e150_six", "l2_six", "e150_top3", "l2_top3", "e150_list_in_six", "l2_list_in_six")}}
    cw = res["lines"]["combo_worst_seed"]
    res["lines"]["combo_q2_met_worst_seed"] = bool(cw["e150_top3"] >= L["q2_e150_top3"] and cw["l2_top3"] >= L["q2_l2_top3"])
    res["lines"]["combo_v1_met_worst_seed_first_room"] = bool(cw["e150_six"] >= L["v1_e150_six"] and cw["l2_six"] >= L["v1_l2_six"])
    res["lines"]["combo_v1_met_worst_seed_list_in_six"] = bool(cw["e150_list_in_six"] >= L["v1_e150_six"] and cw["l2_list_in_six"] >= L["v1_l2_six"])
    R.save_npz(OUT / "k1_perq.npz", **{f"{a}__{m}": v for a, d in perq.items() for m, v in d.items()})
    res["wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(OUT / "k1_results.json", res, settings, sha)
    R.log(TAG, json.dumps({"met": rule["met"], "per_seed": {s: {lv: round(v[lv]["diff"], 2) for lv in M.labels} for s, v in rule["per_seed"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
