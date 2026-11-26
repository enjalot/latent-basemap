"""B3b: the unified VLM's middle residual stream (Qwen2.5-VL-3B-Instruct), run last (A2).
Extraction (images with "Describe this image.", captions alone; layers 25/45/65/85% depth) and
scoring in one lease. Decision rule B3b (A2): the val-selected zero-translation arm (per-modality
fit-split centring only, nothing learned) must beat baseline-p5-linear on the same test pool by
>= 5.0 pts opposite-modality share at 15 (paired CI above zero) AND reach at least its symmetric
R@10, on caption_original, every split seed. Procrustes arms (fit split) are measurements.
Output: OUT/results/b3b.json, b3b_perq.npz; states in OUT/cache/vlm/.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_core as K  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_models as M  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_rules as R  # noqa: E402
from experiments.midlayer_bridge_20261126.br_b1_score import Space  # noqa: E402
from experiments.midlayer_bridge_20261126.br_b3a_score import amb, summ  # noqa: E402

TAG = "b3b"
CACHE = C.OUT_ROOT / "cache" / "vlm"
EXPECTED = {
    "b3.b3b.vlm_fracs": [0.25, 0.45, 0.65, 0.85], "b3.b3b.image_prompt": "Describe this image.",
    "b3.b3b.image_poolings": ["vis_mean", "last"], "b3.b3b.text_poolings": ["mean", "last"],
    "b3.b3b.min_pixels": 100352, "b3.b3b.max_pixels": 153664,
    "b3.b3b.rule.min_opp_gain_pts": 5.0, "b3.b3b.rule.min_recall10_ratio": 1.0,
    "b3.b3b.rule.absolute_reported": {"opp15": 0.15, "recall10": 0.10},
    "b3.k_opp": 15, "b3.recall_ks": [1, 10, 50], "b3.n_boot": 1000, "b3.captions": ["original", "florence"],
}
IMG_BS, TXT_BS, TXT_TOKENS = 48, 256, 12288


def extract(settings, mon, layers, res, sha, res_p):
    from experiments.midlayer_bridge_20261126 import br_vlm as VL
    n = len(mon)
    vx = VL.VLMExtractor(settings)
    get = M.decode_thumbs(mon["pairs_row"].to_numpy())
    jobs = [("images", None)] + [(f"cap_{c}", c) for c in settings["b3"]["captions"]]
    for name, cap in jobs:
        if name in res.get("extracted", {}):
            C.log(TAG, f"{name}: cached")
            continue
        C.check_all(TAG)
        t0 = time.monotonic()
        last = t0
        outs, paths = {}, {}
        if name == "images":
            batches = [list(range(a, min(n, a + IMG_BS))) for a in range(0, n, IMG_BS)]
            with ThreadPoolExecutor(8) as pool:
                fut = pool.submit(get, batches[0])
                for bi, b in enumerate(batches):
                    imgs = fut.result()
                    if bi + 1 < len(batches):
                        fut = pool.submit(get, batches[bi + 1])
                    feats = vx.images(imgs, layers)
                    if not outs:
                        for k, v in feats.items():
                            paths[k] = CACHE / f"{name}_{k.replace('/', '_')}.f16.npy"
                            outs[k] = M.open_out(paths[k], n, v.shape[1])
                    for k, v in feats.items():
                        if not np.isfinite(v.astype(np.float16)).all():
                            raise RuntimeError(f"HARD STOP: fp16 overflow in {name} {k}")
                        outs[k][b[0]:b[-1] + 1] = v.astype(np.float16)
                    if time.monotonic() - last > 60:
                        C.log(TAG, f"{name}: {b[-1] + 1:,}/{n:,} ({(b[-1] + 1) / (time.monotonic() - t0):.0f}/s)")
                        last = time.monotonic()
        else:
            col = "caption_original" if cap == "original" else "caption_florence_stripped"
            texts = mon[col].tolist()
            lens = np.array([len(x) for x in vx.tok([vx._text_template(t)[0] for t in texts])["input_ids"]])
            order = np.argsort(-lens, kind="stable")
            batches, a = [], 0
            while a < n:  # token-budget batches (a fixed batch of long captions overflowed the per-process cap)
                bs = max(1, min(TXT_BS, TXT_TOKENS // int(lens[order[a]])))
                batches.append(order[a:a + bs])
                a += bs
            res.setdefault("text_batching", {})[name] = {"max_tokens": int(lens.max()), "median_tokens": float(np.median(lens)), "batches": len(batches), "token_budget": TXT_TOKENS}
            done_n = 0
            for idx in batches:
                feats = vx.texts([texts[i] for i in idx], layers)
                if not outs:
                    for k, v in feats.items():
                        paths[k] = CACHE / f"{name}_{k.replace('/', '_')}.f16.npy"
                        outs[k] = M.open_out(paths[k], n, v.shape[1])
                for k, v in feats.items():
                    if not np.isfinite(v.astype(np.float16)).all():
                        raise RuntimeError(f"HARD STOP: fp16 overflow in {name} {k}")
                    outs[k][idx] = v.astype(np.float16)
                done_n += len(idx)
                if time.monotonic() - last > 60:
                    C.log(TAG, f"{name}: {done_n:,}/{n:,} ({done_n / (time.monotonic() - t0):.0f}/s)")
                    last = time.monotonic()
        for k in outs:
            M.close_out(outs[k], paths[k])
        res.setdefault("extracted", {})[name] = {"seconds": round(time.monotonic() - t0, 1), "keys": sorted(paths)}
        C.write_result(res_p, res, sha)
        C.log(TAG, f"{name}: done in {time.monotonic() - t0:.0f}s")
    res["vlm_info"] = vx.info
    vx.close()


def main() -> int:
    import pandas as pd
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    b3 = settings["b3"]
    bb = b3["b3b"]
    kopp, rks, nb = int(b3["k_opp"]), b3["recall_ks"], int(b3["n_boot"])
    b3a = C.read_result(C.OUT_ROOT / "results" / "b3a.json", sha)  # B3b runs after B3a (A2)
    base_pq = np.load(C.OUT_ROOT / "results" / "b3_perq.npz")
    mon = pd.read_parquet(C.OUT_ROOT / "data" / "monet_pairs_50k.parquet")
    spz = np.load(C.OUT_ROOT / "data" / "splits.npz")
    L = int(settings["models"]["qwen25vl"]["n_layers"])
    layers = [M.layer_index(f, L) for f in bb["vlm_fracs"]]
    res_p = C.OUT_ROOT / "results" / "b3b.json"
    res = C.read_result(res_p) if res_p.exists() else {}
    res.pop("settings_sha256", None)
    res["layers"] = layers
    perq: dict[str, np.ndarray] = {}
    t_start = time.monotonic()
    with C.gpu_lease("br-b3b", "midlayer bridge B3b: Qwen2.5-VL-3B image/caption states + zero-translation scoring", forecast_h=0.6, vram_gb=20):
        torch.backends.cuda.matmul.allow_tf32 = False
        extract(settings, mon, layers, res, sha, res_p)
        ld = lambda name, k: np.load(CACHE / f"{name}_{k.replace('/', '_')}.f16.npy").astype(np.float32)  # noqa: E731
        res["seeds"] = {}
        for s in settings["splits"]["seeds"]:
            C.check_all(TAG)
            sp = {"fit": spz[f"monet_{s}_fit"], "val": spz[f"monet_{s}_val"], "test": spz[f"monet_{s}_test"]}
            assert len(np.intersect1d(sp["fit"], sp["test"])) == 0
            sR = res["seeds"].setdefault(str(s), {})
            SI = {f"{l}/{p}": Space(f"img:{l}/{p}", ld("images", f"{l}/{p}"), sp) for l in layers for p in bb["image_poolings"]}
            for cap in b3["captions"]:
                cR = sR.setdefault(cap, {"zero": {}, "procrustes": {}, "cone": {}})
                bv = b3a["seeds"][str(s)][cap]["val"]["baseline-p5-linear"]
                for l in layers:
                    ST = {p: Space(f"txt:{l}/{p}", ld(f"cap_{cap}", f"{l}/{p}"), sp) for p in bb["text_poolings"]}
                    for ip in bb["image_poolings"]:
                        Si = SI[f"{l}/{ip}"]
                        for tp, St in ST.items():
                            arm = f"L{l}|{ip}|{tp}"
                            rv = amb(Si.U["val"], St.U["val"], kopp, rks)
                            o, r10 = float(rv["opp"].mean()), float(rv["r10"].mean())
                            rt = amb(Si.U["test"], St.U["test"], kopp, rks)
                            cR["zero"][arm] = {"val_opp": o, "val_r10": r10, "score": R.b3_selection_score(o, r10, bv["opp"], bv["r10"], 5.0, 1.0),
                                               "test": {k: float(np.mean(v)) for k, v in rt.items()},
                                               "matched_cos_minus_random": float((Si.U["test"] * St.U["test"]).sum(1).mean() - (Si.U["test"] * St.U["test"].roll(1, 0)).sum(1).mean())}
                            for k, v in rt.items():
                                perq[f"s{s}/{cap}/zero/{arm}/{k}"] = v
                            mp = K.c_procrustes(St.fitted(), Si.fitted())
                            rp = amb(Si.U["test"], K.apply_map(St.U["test"], mp), kopp, rks)
                            cR["procrustes"][arm] = {k: float(np.mean(v)) for k, v in rp.items()}
                            cR["cone"][arm] = {"image": Si.cone, "text": St.cone}
                        for St in ST.values():
                            St._fitted.clear()
                    del ST
                sel = max(cR["zero"], key=lambda a: cR["zero"][a]["score"])
                cR["selected_zero"] = sel
                arm_pq = {k: perq[f"s{s}/{cap}/zero/{sel}/{k}"] for k in ("opp", "r10")}
                base = {k: base_pq[f"s{s}/{cap}/baseline-p5-linear/{k}"] for k in ("opp", "r10")}
                cR["selected_summary"] = summ({k: perq[f"s{s}/{cap}/zero/{sel}/{k}"] for k in ("opp", "r1", "r10", "r50", "opp_img_q", "opp_txt_q")}, nb, s)
                # shuffled pairs control on the selected arm
                ls, ip, tp = sel.split("|")
                l_ = ls[1:]
                Si = SI[f"{l_}/{ip}"]
                St = Space("sel_txt", ld(f"cap_{cap}", f"{l_}/{tp}"), sp)
                perm = torch.as_tensor(np.random.default_rng(s + 7).permutation(len(sp["test"])), device="cuda")
                rs = amb(Si.U["test"], St.U["test"][perm], kopp, rks)
                cR["ctrl_shuffled"] = {k: float(np.mean(v)) for k, v in rs.items()}
                cR["rule_seed"] = R.b3_seed(arm_pq, base, bb["rule"]["min_opp_gain_pts"], bb["rule"]["min_recall10_ratio"], nb, int(s))
                cR["ctrl_shuffled_ok"] = R.b3_seed({"opp": rs["opp"], "r10": rs["r10"]}, base, bb["rule"]["min_opp_gain_pts"], bb["rule"]["min_recall10_ratio"], nb, int(s))["ok"]
                cR["baseline_as_candidate_ok"] = R.b3_seed(base, base, bb["rule"]["min_opp_gain_pts"], bb["rule"]["min_recall10_ratio"], nb, int(s))["ok"]
                ab = bb["rule"]["absolute_reported"]
                cR["absolute_thresholds"] = {"opp15_line": ab["opp15"], "recall10_line": ab["recall10"],
                                             "opp15": float(arm_pq["opp"].mean()), "r10": float(arm_pq["r10"].mean()),
                                             "meets": bool(arm_pq["opp"].mean() >= ab["opp15"] and arm_pq["r10"].mean() >= ab["recall10"])}
                # full-pool check (50K + 50K) for the selected zero arm; fit-split means only
                allp = {"all": np.arange(len(mon)), "fit": sp["fit"]}
                Sa = Space("img_all", ld("images", f"{l_}/{ip}"), {"fit": sp["fit"], "test": allp["all"]})
                Sb = Space("txt_all", ld(f"cap_{cap}", f"{l_}/{tp}"), {"fit": sp["fit"], "test": allp["all"]})
                rf = amb(Sa.U["test"], Sb.U["test"], kopp, [10])
                cR["full_pool_100k"] = {"opp": float(rf["opp"].mean()), "r10": float(rf["r10"].mean()), "n_pairs": int(len(mon))}
                del Sa, Sb, St
                torch.cuda.empty_cache()
                C.log(TAG, f"seed {s} {cap}: selected {sel} opp {arm_pq['opp'].mean():.4f} r10 {arm_pq['r10'].mean():.4f} "
                           f"(baseline {base['opp'].mean():.4f} / {base['r10'].mean():.4f}); ok {cR['rule_seed']['ok']}")
                C.write_result(res_p, res, sha)
            del SI
            torch.cuda.empty_cache()
    out = {}
    for cap in b3["captions"]:
        per = {s: res["seeds"][s][cap]["rule_seed"] for s in res["seeds"]}
        out[cap] = {"outcome": R.b3_rule(per), "ctrl_shuffled_fails_every_seed": not any(res["seeds"][s][cap]["ctrl_shuffled_ok"] for s in res["seeds"]),
                    "baseline_as_candidate_fails_every_seed": not any(res["seeds"][s][cap]["baseline_as_candidate_ok"] for s in res["seeds"]),
                    "decides": cap == b3["rule_caption"]}
    res["rule"] = out
    res["wall_s"] = round(time.monotonic() - t_start, 1)
    np.savez(C.assert_writable(C.OUT_ROOT / "results" / "b3b_perq.npz"), **perq)
    C.write_result(res_p, res, sha)
    C.log(TAG, "rule", json.dumps({c: v["outcome"] for c, v in out.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
