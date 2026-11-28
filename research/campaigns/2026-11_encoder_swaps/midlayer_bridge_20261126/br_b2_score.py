"""B2: vision mid-layer / pre-head alignment (DINOv2-base, SigLIP 2, CLIP) on 50K MONET images.
Decision test (rule B2) + measurements (full layer grid, diagonal depth match, per-layer reference
overlaps against DINOv2-final and SigLIP 2-final, cone statistic).

Every (layer, pooling) is a space centred on the fit split and L2-normalised. For each pair, every
combination of A-layer x B-layer is docked with Procrustes in both directions on the val and the
test pool; the rule's layer pair is chosen on val (min over directions of A@400), the final pair
excluded. Output: OUT/results/b2.json, b2_perq.npz.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_core as K  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_rules as R  # noqa: E402
from experiments.midlayer_bridge_20261126.br_b1_score import Space, dock_dir, mknn_pair, single_pca  # noqa: E402

TAG = "b2_score"
VIS = C.OUT_ROOT / "cache" / "vision"
EXPECTED = {
    "b2.pairs": [["dinov2", "siglip2"], ["dinov2", "clip"], ["clip", "siglip2"]],
    "b2.rule_pairs": [["dinov2", "siglip2"], ["dinov2", "clip"]],
    "b2.final_layer": {"dinov2": "12/cls", "siglip2": "final/mean", "clip": "final/cls"},
    "b2.ks": [15, 100, 400], "b2.mknn_k": 15, "b2.mknn_pct_k": 100, "b2.n_boot": 1000,
    "b2.rule.min_gain_pts": 10.0, "b2.rule.guard_ratio_min": 0.75,
    "b1.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], "b1.rank": 256, "b1.whitened_eps": 1e-3,
}
DIAG = {("dinov2", "siglip2"): [("3", "7"), ("6", "13"), ("9", "19"), ("12", "27")],
        ("dinov2", "clip"): [("3", "3"), ("6", "6"), ("9", "9"), ("12", "12")],
        ("clip", "siglip2"): [("3", "7"), ("6", "13"), ("9", "19"), ("12", "27")]}


def main() -> int:
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    b2 = settings["b2"]
    b1 = settings["b1"]
    ext = C.read_result(C.OUT_ROOT / "results" / "extract_vision.json", sha)
    keys = {m: ext["done"][m]["keys"] for m in ("dinov2", "siglip2", "clip")}
    spz = np.load(C.OUT_ROOT / "data" / "splits.npz")
    nb = int(b2["n_boot"])
    fin = b2["final_layer"]
    res: dict = {"keys": keys, "diag": {f"{a}~{b}": v for (a, b), v in DIAG.items()}, "seeds": {}}
    perq: dict[str, np.ndarray] = {}
    res_p = C.OUT_ROOT / "results" / "b2.json"
    raw = {m: {k: np.load(VIS / m / f"{k.replace('/', '_')}.f16.npy").astype(np.float32) for k in keys[m]} for m in keys}
    t_start = time.monotonic()
    with C.gpu_lease("br-b2-score", "midlayer bridge B2 scoring: vision layer grid Procrustes + kNN", forecast_h=0.5, vram_gb=16):
        torch.backends.cuda.matmul.allow_tf32 = False
        for s in settings["splits"]["seeds"]:
            C.check_all(TAG)
            sp = {"fit": spz[f"monet_{s}_fit"], "val": spz[f"monet_{s}_val"], "test": spz[f"monet_{s}_test"]}
            assert len(np.intersect1d(sp["fit"], sp["test"])) == 0 and len(np.intersect1d(sp["fit"], sp["val"])) == 0
            S = {m: {k: Space(f"{m}/{k}", raw[m][k], sp) for k in keys[m]} for m in keys}
            sR = res["seeds"].setdefault(str(s), {"spaces": {}, "pairs": {}})
            refD, refS = S["dinov2"][fin["dinov2"]], S["siglip2"][fin["siglip2"]]
            for m in S:
                for k, Sp in S[m].items():
                    sR["spaces"][f"{m}/{k}"] = {"cone": Sp.cone, "dim": Sp.dim,
                                                "ref_dinov2_final": K.mknn(Sp.U["test"], refD.U["test"], int(b2["mknn_pct_k"]))["calibrated"],
                                                "ref_siglip2_final": K.mknn(Sp.U["test"], refS.U["test"], int(b2["mknn_pct_k"]))["calibrated"]}
            for a, b in b2["pairs"]:
                pn = f"{a}~{b}"
                t0 = time.monotonic()
                grid = {}
                for ka in keys[a]:
                    for kb in keys[b]:
                        e = {}
                        for pool in ("val", "test"):
                            e[pool] = {}
                            for dn, (SA, SB) in {"ab": (S[a][ka], S[b][kb]), "ba": (S[b][kb], S[a][ka])}.items():
                                o, q = dock_dir(SA, SB, pool, b2["ks"], b1["ridge_alphas"], b1["whitened_eps"], b1["rank"], nb, s,
                                                maps=("procrustes",))
                                e[pool][dn] = {kk: v["mean"] for kk, v in o["procrustes"].items()}
                                if pool == "test":
                                    perq[f"s{s}/{pn}/{ka}|{kb}/{dn}/A400"] = q["procrustes"][400]
                            e[pool]["min_A400"] = min(e[pool]["ab"]["A400"], e[pool]["ba"]["A400"])
                        e["mknn_test"] = mknn_pair(S[a][ka], S[b][kb], "test", int(b2["mknn_k"]), int(b2["mknn_pct_k"]))
                        grid[f"{ka}|{kb}"] = e
                cands = [c for c in grid if c != f"{fin[a]}|{fin[b]}"]
                sel = max(cands, key=lambda c: grid[c]["val"]["min_A400"])
                ka, kb = sel.split("|")
                detail = {}
                for name, (xa, xb) in {"selected": (ka, kb), "final": (fin[a], fin[b])}.items():
                    detail[name] = {"pair": f"{xa}|{xb}", "dirs": {}}
                    for dn, (SA, SB) in {"ab": (S[a][xa], S[b][xb]), "ba": (S[b][xb], S[a][xa])}.items():
                        o, q = dock_dir(SA, SB, "test", b2["ks"], b1["ridge_alphas"], b1["whitened_eps"], b1["rank"], nb, s)
                        o["rank256_delta_A400_pts"] = 100 * float(q["rank"][400].mean() - q["procrustes"][400].mean())
                        o["single_pca256_target"] = single_pca(SB, "test", b2["ks"], b1["rank"])
                        detail[name]["dirs"][dn] = o
                        perq[f"s{s}/{pn}/{name}/{dn}/A400"] = q["procrustes"][400]
                    if name == "selected":
                        perm = np.random.default_rng(s + 7).permutation(len(sp["test"]))
                        for dn, (SA, SB) in {"ab": (S[a][xa], S[b][xb]), "ba": (S[b][xb], S[a][xa])}.items():
                            mp = K.c_procrustes(SA.fitted(), SB.fitted())
                            Ush = SA.U["test"][torch.as_tensor(perm, device="cuda")]
                            perq[f"s{s}/{pn}/shuffled/{dn}/A400"] = K.dock_scores(K.apply_map(Ush, mp), SB.U["test"], [400], nn_truth=SB.truth("test", 400))[400]
                        detail["shuffled_mknn"] = mknn_pair(S[a][xa], S[b][xb], "test", 15, 100, perm=perm)
                sR["pairs"][pn] = {"grid": grid, "selected": sel, "detail": detail}
                for m in S:
                    for Sp in S[m].values():
                        Sp._fitted.clear()
                torch.cuda.empty_cache()
                C.log(TAG, f"seed {s} {pn}: selected {sel} (val min A400 {grid[sel]['val']['min_A400']:.4f}; final {grid[f'{fin[a]}|{fin[b]}']['val']['min_A400']:.4f}) {time.monotonic() - t0:.0f}s")
                C.write_result(res_p, res, sha)
            del S
            torch.cuda.empty_cache()
    # ---------------- rule B2 (worst seed decides)
    seeds = [str(s) for s in settings["splits"]["seeds"]]
    family = {"dinov2": "dinov2", "siglip2": "siglip2", "clip": "clip"}
    refs = {"dinov2": "ref_dinov2_final", "siglip2": "ref_siglip2_final"}
    per_pair, ctrls = {}, {}
    for a, b in b2["rule_pairs"]:
        pn = f"{a}~{b}"
        per_pair[pn], ctrls[pn] = {}, {"shuffled": {}, "final_as_candidate": {}}
        for s in seeds:
            sR = res["seeds"][s]
            ka, kb = sR["pairs"][pn]["selected"].split("|")
            guards = {}
            for m, k in ((a, ka), (b, kb)):
                for rm, rkey in refs.items():
                    if rm == family[m]:
                        continue
                    guards[f"{m}:{k} vs {rm}-final"] = (sR["spaces"][f"{m}/{k}"][rkey], sR["spaces"][f"{m}/{fin[m]}"][rkey])
            sel = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/selected/{d}/A400"]} for d in ("ab", "ba")}}
            fnl = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/final/{d}/A400"]} for d in ("ab", "ba")}}
            per_pair[pn][s] = R.b2_seed(sel, fnl, guards, b2["rule"], nb, int(s))
            shuf = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/shuffled/{d}/A400"]} for d in ("ab", "ba")}}
            ctrls[pn]["shuffled"][s] = R.b2_seed(shuf, fnl, guards, b2["rule"], nb, int(s))["ok"]
            ctrls[pn]["final_as_candidate"][s] = R.b2_seed(fnl, fnl, {g: (v[1], v[1]) for g, v in guards.items()}, b2["rule"], nb, int(s))["ok"]
    res["rule"] = {"per_pair_seed": per_pair, "outcome": R.b2_rule(per_pair),
                   "controls": {pn: {k: {"fails_every_seed": not any(v.values()), "per_seed_ok": v} for k, v in c.items()} for pn, c in ctrls.items()}}
    res["wall_s"] = round(time.monotonic() - t_start, 1)
    np.savez(C.assert_writable(C.OUT_ROOT / "results" / "b2_perq.npz"), **perq)
    C.write_result(res_p, res, sha)
    C.log(TAG, "rule", json.dumps(res["rule"]["outcome"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
