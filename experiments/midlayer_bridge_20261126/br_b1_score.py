"""B1: text 2x2 factorial (layer depth x pooling) on cached hidden states. Decision test (rule B1)
plus measurements (the two-by-two at 2,000 rows, A1; cone statistic, A4; reference overlaps).

Every space: fit-split mean of the raw pooled states subtracted, then L2 (frozen primary). Doshi
residual: ridge W from layer l-1 to l fitted on fit rows (lambda on val R^2), residual then
centred + L2 like any space. Every map is fitted on fit rows only (Fitted objects are built from
fit rows; split disjointness asserted per seed). Test pools: 10K chunks / 2K entities; A1 pools:
2K chunk subsample (val2k for peak selection, test2k for the table) and the 2K entity pools.
Output: OUT/results/b1.json (+ b1_perq.npz with the per-query arrays the rule used).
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
from experiments.midlayer_bridge_20261126 import br_models as M  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_rules as R  # noqa: E402

TAG = "b1_score"
import contextlib, os  # noqa: E402
DEV = os.environ.get("BR_DEVICE", "cuda")
DRY = os.environ.get("BR_DRY") == "1"  # CPU dry run on tiny pools: no lease, writes results/dry_*
TEXT = C.OUT_ROOT / "cache" / "text"
EXPECTED = {
    "b1.depth_fracs": [0.15, 0.35, 0.5, 0.75, 1.0], "b1.doshi_fracs": [0.35, 0.5],
    "b1.cross_family_pairs": [["qwen25", "smollm2"], ["qwen25", "olmo2"], ["smollm2", "olmo2"]],
    "b1.within_family_pairs": [["qwen25", "qwen3emb"]],
    "b1.final_baselines": [["jina", "nomic"], ["jina", "qwen3emb_final"], ["nomic", "qwen3emb_final"]],
    "b1.ks_chunk": [15, 100, 400], "b1.ks_entity": [15, 100], "b1.mknn_k": 15, "b1.mknn_pct_k_chunk": 100, "b1.mknn_pct_k_entity": 20,
    "b1.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], "b1.rank": 256, "b1.n_boot": 1000, "b1.whitened_eps": 1e-3,
    "b1.rule.min_gain_vs_final_pts": 5.0, "b1.rule.max_rank256_loss_pts": 2.0, "b1.rule.guard_ratio_min": 0.70, "b1.rule.min_pairs": 2,
    "b1.guard.k": 15, "b1.a1.pool_n": 2000, "b1.a1.ks": [15, 100], "b1.a1.mknn_pct_k": 20, "b1.a1.pooling_gap_pts": 10.0,
    "b1.controls.length_noise": 0.01, "b1.controls.length_seeds": [11, 12],
}
MODELS = ("qwen25", "smollm2", "olmo2", "qwen3emb")


def vname(kind: str, f: float) -> str:
    return f"{'f' if kind == 'raw' else 'doshi'}{f:.2f}"


class Space:
    """Centred-L2 rows of one representation for one split seed, on the GPU."""

    def __init__(self, name: str, raw: np.ndarray, sp: dict[str, np.ndarray]):
        self.name = name
        X = torch.as_tensor(np.ascontiguousarray(raw), dtype=torch.float32, device=DEV)
        fit = torch.as_tensor(sp["fit"], device=DEV)
        self.mu = K.fit_center(X[fit])
        self.U = {k: K.center_l2(X[torch.as_tensor(v, device=DEV)], self.mu) for k, v in sp.items()}
        tst = X[torch.as_tensor(sp["test"], device=DEV)]
        self.cone = {"raw_test": K.cone_stat(K.l2n(tst)), "centred_test": K.cone_stat(self.U["test"]),
                     "raw_fit": K.cone_stat(K.l2n(X[fit])), "centred_fit": K.cone_stat(self.U["fit"])}
        del X
        self._fitted: dict[str, K.Fitted] = {}
        self._truth: dict[tuple[str, int], torch.Tensor] = {}
        self.dim = int(raw.shape[1])

    def fitted(self, sub: str = "fit") -> K.Fitted:
        if sub not in self._fitted:
            self._fitted[sub] = K.Fitted(self.U[sub])
        return self._fitted[sub]

    def truth(self, pool: str, k: int) -> torch.Tensor:
        key = (pool, k)
        for (p, kk), v in self._truth.items():
            if p == pool and kk >= k:
                return v[:, :k]
        self._truth[key] = K.knn(self.U[pool], self.U[pool], k, self_pool=True)
        return self._truth[key]


def summarize(pq: np.ndarray, n_boot: int, seed: int, boot: bool = True) -> dict[str, float]:
    if boot:
        return K.boot_ci(pq, n_boot, seed)
    return {"mean": float(np.mean(pq)), "n": int(len(pq))}


def dock_dir(SA: Space, SB: Space, pool: str, ks: list[int], alphas, eps, rank, n_boot, seed, fit_sub="fit", maps=("procrustes", "ridge", "whitened", "rank")):
    """SA -> SB docking on `pool` rows; returns summaries and per-query arrays."""
    FA, FB = SA.fitted(fit_sub), SB.fitted(fit_sub)
    kmax = max(ks)
    tr = SB.truth(pool, kmax)
    out, pq = {}, {}
    for m in maps:
        if m == "procrustes":
            mp = K.c_procrustes(FA, FB)
        elif m == "ridge":
            mp = K.c_ridge(FA, FB, SA.U["val"], SB.U["val"], alphas)
        elif m == "whitened":
            mp = K.c_whitened(FA, FB, eps)
        elif m == "rank":
            mp = K.c_rank_procrustes(FA, FB, rank)
        else:
            raise ValueError(m)
        sc = K.dock_scores(K.apply_map(SA.U[pool], mp), SB.U[pool], ks, nn_truth=tr)
        out[m] = {f"A{k}": summarize(sc[k], n_boot, seed + k, boot=(m in ("procrustes", "rank"))) for k in ks}
        if m == "ridge":
            out[m]["alpha"] = mp["alpha"]
        pq[m] = sc
    return out, pq


def single_pca(SB: Space, pool: str, ks, rank) -> dict:
    tr = SB.truth(pool, max(ks))
    sc = K.dock_scores(K.apply_map(SB.U[pool], K.c_single_pca(SB.fitted(), rank)), SB.U[pool], ks, nn_truth=tr)
    return {f"A{k}": float(sc[k].mean()) for k in ks}


def mknn_pair(SA: Space, SB: Space, pool: str, k15: int, kpct: int, perm: np.ndarray | None = None) -> dict:
    UA, UB = SA.U[pool], SB.U[pool]
    if perm is not None:
        UB = UB[torch.as_tensor(perm, device=DEV)]
    a = K.mknn(UA, UB, k15)
    b = K.mknn(UA, UB, kpct)
    return {"mknn15_raw": a["raw"], "mknn15_cal": a["calibrated"], f"mknn_pct_k{kpct}_raw": b["raw"], "mknn_pct_cal": b["calibrated"], "pct_k": kpct}


def main() -> int:
    import pandas as pd
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    b1 = settings["b1"]
    th = b1["rule"]
    ext = C.read_result(C.OUT_ROOT / "results" / "extract_text.json", sha)
    skipped = ext.get("skipped", {})
    models = [m for m in MODELS if m not in skipped]
    D = C.OUT_ROOT / "data"
    spz = np.load(D / "splits.npz")
    fw = pd.read_parquet(D / "fw120_50k.parquet")
    pairs_np = np.load(D / "fw120_pairs.npz")
    sib: dict[int, list[int]] = {}
    for a, b in zip(pairs_np["a"].tolist(), pairs_np["b"].tolist()):
        sib.setdefault(a, []).append(b)
        sib.setdefault(b, []).append(a)
    alphas, eps, rank, nb = b1["ridge_alphas"], float(b1["whitened_eps"]), int(b1["rank"]), int(b1["n_boot"])
    # length features (control); token length with Qwen2.5's tokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(M.snapshot(settings["models"]["qwen25"]["repo"], settings["models"]["qwen25"]["revision"]), local_files_only=True)
    texts = fw["chunk_text"].tolist()
    tlen = np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]], np.float64)
    clen = np.array([len(t) for t in texts], np.float64)
    mwl = np.array([np.mean([len(w) for w in t.split()]) if t.split() else 0.0 for t in texts])
    jina = np.load(settings["data"]["fw120"]["saved"]["jina"], mmap_mode="r")[:50000].astype(np.float32)
    nomic = np.load(settings["data"]["fw120"]["saved"]["nomic"], mmap_mode="r")[:50000].astype(np.float32)
    layers = {m: M.text_layers(settings, int(settings["models"][m]["n_layers"])) for m in models}

    def raw(m, ds, pool, l):
        return np.load(TEXT / m / f"{ds}_{pool}_L{l}.f16.npy").astype(np.float32)

    def variants(m):
        L = int(settings["models"][m]["n_layers"])
        out = {vname("raw", f): ("raw", M.layer_index(f, L)) for f in b1["depth_fracs"]}
        for f in b1["doshi_fracs"]:
            l = M.layer_index(f, L)
            out[vname("doshi", f)] = ("doshi", l)
        return out

    res: dict = {"models": models, "skipped": skipped, "layers": layers, "seeds": {}, "notes": []}
    perq: dict[str, np.ndarray] = {}
    res_p = C.OUT_ROOT / "results" / "b1.json"
    t_start = time.monotonic()
    lease = contextlib.nullcontext() if DRY else C.gpu_lease("br-b1-score", "midlayer bridge B1 scoring: fits + exact kNN on cached text states", forecast_h=1.0, vram_gb=16)
    if DRY:
        res_p = C.OUT_ROOT / "results" / "dry_b1.json"
        models = [m for m in models if (TEXT / m / "fw_mean_L4.f16.npy").exists() or (TEXT / m / "fw_mean_L2.f16.npy").exists()]
        res["models"] = models
    with lease:
        torch.backends.cuda.matmul.allow_tf32 = False
        for s in (settings["splits"]["seeds"][:1] if DRY else settings["splits"]["seeds"]):
            C.check_all(TAG)
            sR = res["seeds"].setdefault(str(s), {"spaces": {}, "pairs": {}, "baselines": {}, "a1": {}, "controls": {}, "guard": {}})
            sp_fw = {"fit": spz[f"fw_{s}_fit"], "val": spz[f"fw_{s}_val"], "test": spz[f"fw_{s}_test"],
                     "val2k": spz[f"fw_{s}_val2k"], "test2k": spz[f"fw_{s}_test2k"]}
            sp_w = {"fit": spz[f"wiki_{s}_fit"], "val": spz[f"wiki_{s}_val"], "test": spz[f"wiki_{s}_test"]}
            if DRY:
                sp_fw = {"fit": sp_fw["fit"][:3000], "val": sp_fw["val"][:1000], "test": sp_fw["test"][:2500], "val2k": sp_fw["val2k"][:500], "test2k": sp_fw["test2k"][:500]}
                sp_fw["test2k"] = np.intersect1d(sp_fw["test2k"], sp_fw["test"])
                sp_w = {k: v[: {"fit": 2000, "val": 500, "test": 500}[k]] for k, v in sp_w.items()}
            for spx in (sp_fw, sp_w):
                assert len(np.intersect1d(spx["fit"], spx["test"])) == 0 and len(np.intersect1d(spx["fit"], spx["val"])) == 0
            guard_FG = K.FitGuard(sp_fw["fit"])
            guard_FG.check_disjoint(sp_fw["test"], "test")
            guard_FG.check_disjoint(sp_fw["val"], "val")
            fit6k = np.sort(np.random.default_rng(s + 3000).choice(len(sp_fw["fit"]), 6000 if not DRY else 600, replace=False))
            sp_fw["fit6k"] = sp_fw["fit"][fit6k]  # A1 sensitivity: chunk maps fitted on 6K rows like the entities
            # guard rows in test-pool positions
            tpos = {int(r): j for j, r in enumerate(sp_fw["test"].tolist())}
            g_rows = spz[f"fw_{s}_guard"]
            if DRY:
                g_rows = np.array([r for r in g_rows if int(r) in tpos and any(x in tpos for x in sib.get(int(r), []))])
            g_pos = np.array([tpos[int(r)] for r in g_rows])
            g_sibs = [[tpos[x] for x in sib.get(int(r), []) if x in tpos] for r in g_rows]
            assert all(len(x) > 0 for x in g_sibs)

            def guard_of(S: Space) -> float:
                return float(K.same_doc_recall(S.U["test"], g_pos, g_sibs, int(b1["guard"]["k"])).mean())

            # ---------------- references and baselines (chunk pool)
            base_sp = {"jina": Space("jina", jina, sp_fw), "nomic": Space("nomic", nomic, sp_fw)}
            if "qwen3emb" in models:
                base_sp["qwen3emb_final"] = Space("qwen3emb_final", np.load(TEXT / "qwen3emb" / "fw_embed.f32.npy"), sp_fw)
            g_jina = guard_of(base_sp["jina"])
            sR["guard"]["jina"] = g_jina
            for k_, S in base_sp.items():
                sR["spaces"][f"{k_}/chunk_final"] = {"cone": S.cone, "guard": guard_of(S), "guard_ratio": guard_of(S) / g_jina,
                                                     "ref_jina": K.mknn(S.U["test"], base_sp["jina"].U["test"], 100)["calibrated"],
                                                     "ref_qwen3emb": (K.mknn(S.U["test"], base_sp["qwen3emb_final"].U["test"], 100)["calibrated"] if "qwen3emb_final" in base_sp else None)}
            base_pq = []
            for a, b in b1["final_baselines"]:
                if a not in base_sp or b not in base_sp:
                    continue
                pn = f"{a}~{b}"
                ent = {"mknn": mknn_pair(base_sp[a], base_sp[b], "test", 15, 100), "dirs": {}}
                for dn, (SA, SB) in {"ab": (base_sp[a], base_sp[b]), "ba": (base_sp[b], base_sp[a])}.items():
                    o, q = dock_dir(SA, SB, "test", b1["ks_chunk"], alphas, eps, rank, nb, s)
                    o["rank256_delta_A400_pts"] = 100 * float(q["rank"][400].mean() - q["procrustes"][400].mean())
                    ent["dirs"][dn] = o
                    base_pq.append(q["procrustes"][400])
                    perq[f"s{s}/base/{pn}/{dn}/A400"] = q["procrustes"][400]
                sR["baselines"][pn] = ent
            C.log(TAG, f"seed {s}: baselines done; jina guard {g_jina:.4f}")
            # ---------------- length-only control spaces
            LA = K.length_features(clen, tlen, mwl, sp_fw["fit"], float(b1["controls"]["length_noise"]), b1["controls"]["length_seeds"][0])
            LB = K.length_features(clen, tlen, mwl, sp_fw["fit"], float(b1["controls"]["length_noise"]), b1["controls"]["length_seeds"][1])
            SLA, SLB = Space("ctrl-length-a", LA, sp_fw), Space("ctrl-length-b", LB, sp_fw)
            len_ctrl = {"guard_ratio": {"ctrl-length-a": guard_of(SLA) / g_jina, "ctrl-length-b": guard_of(SLB) / g_jina}, "dirs": {}}
            for dn, (SA, SB) in {"ab": (SLA, SLB), "ba": (SLB, SLA)}.items():
                o, q = dock_dir(SA, SB, "test", b1["ks_chunk"], alphas, eps, 8, nb, s, maps=("procrustes", "rank"))
                len_ctrl["dirs"][dn] = {"A400": q["procrustes"][400], "A400_r256": q["rank"][400]}
                perq[f"s{s}/len/{dn}/A400"] = q["procrustes"][400]
                perq[f"s{s}/len/{dn}/A400_r256"] = q["rank"][400]
            sR["controls"]["length_only"] = {"guard_ratio": len_ctrl["guard_ratio"],
                                             "A400_pts": {d: 100 * float(v["A400"].mean()) for d, v in len_ctrl["dirs"].items()},
                                             "ref_jina": K.mknn(SLA.U["test"], base_sp["jina"].U["test"], 100)["calibrated"],
                                             "note": "rank clause computed at rank 8 (the control has 16 dimensions)"}
            del SLA, SLB
            # ---------------- model spaces, grouped by (dataset/pooling, variant)
            groups = [("wiki", "last", "entity_last", sp_w), ("fw", "last", "chunk_last", sp_fw), ("fw", "mean", "chunk_mean", sp_fw)]
            for ds, pool, pname, spx in groups:
                vlist = list(variants(models[0]).keys())
                if DRY:
                    vlist = ["f0.50", "doshi0.50", "f1.00"]
                for v in vlist:
                    C.check_all(TAG)
                    t0 = time.monotonic()
                    S: dict[str, Space] = {}
                    for m in models:
                        kind, l = variants(m)[v]
                        H = raw(m, ds, pool, l)
                        if kind == "doshi":
                            Hp = raw(m, ds, pool, l - 1)
                            Ht = torch.as_tensor(H, device=DEV)
                            Hpt = torch.as_tensor(Hp, device=DEV)
                            fi = torch.as_tensor(spx["fit"], device=DEV)
                            va = torch.as_tensor(spx["val"], device=DEV)
                            dm = K.fit_doshi(Hpt[fi], Ht[fi], Hpt[va], Ht[va], b1["doshi_alphas"])
                            H = K.apply_doshi(Hpt, Ht, dm).cpu().numpy()
                            sR["spaces"].setdefault(f"{m}/{pname}/{v}", {})["doshi"] = {"alpha": dm["alpha"], "val_r2": dm["val_r2"]}
                            del Ht, Hpt
                        S[m] = Space(f"{m}/{pname}/{v}", H, spx)
                        ent = sR["spaces"].setdefault(f"{m}/{pname}/{v}", {})
                        ent.update({"layer": l, "kind": kind, "cone": S[m].cone})
                        if ds == "fw":
                            gv = guard_of(S[m])
                            ent.update({"guard": gv, "guard_ratio": gv / g_jina,
                                        "ref_jina": K.mknn(S[m].U["test"], base_sp["jina"].U["test"], 100)["calibrated"],
                                        "ref_qwen3emb": (K.mknn(S[m].U["test"], base_sp["qwen3emb_final"].U["test"], 100)["calibrated"] if "qwen3emb_final" in base_sp else None)})
                    ks = b1["ks_entity"] if ds == "wiki" else b1["ks_chunk"]
                    kpct = int(b1["mknn_pct_k_entity"] if ds == "wiki" else b1["mknn_pct_k_chunk"])
                    plist = [tuple(p) for p in b1["cross_family_pairs"] + b1["within_family_pairs"] if p[0] in S and p[1] in S]
                    for a, b in plist:
                        pn = f"{a}~{b}"
                        ent = {"mknn": mknn_pair(S[a], S[b], "test", 15, kpct), "dirs": {}}
                        for dn, (SA, SB) in {"ab": (S[a], S[b]), "ba": (S[b], S[a])}.items():
                            o, q = dock_dir(SA, SB, "test", ks, alphas, eps, rank, nb, s)
                            kk = max(ks)
                            o[f"rank256_delta_A{kk}_pts"] = 100 * float(q["rank"][kk].mean() - q["procrustes"][kk].mean())
                            o["single_pca256_target"] = single_pca(SB, "test", ks, rank)
                            ent["dirs"][dn] = o
                            if pname == "chunk_mean":
                                perq[f"s{s}/{pn}/{v}/{dn}/A400"] = q["procrustes"][400]
                                perq[f"s{s}/{pn}/{v}/{dn}/A400_r256"] = q["rank"][400]
                                if v in ("f0.50", "f1.00"):
                                    perm = np.random.default_rng(s + 7).permutation(len(spx["test"]))
                                    FA, FB = SA.fitted(), SB.fitted()
                                    mp, mr = K.c_procrustes(FA, FB), K.c_rank_procrustes(FA, FB, rank)
                                    Ush = SA.U["test"][torch.as_tensor(perm, device=DEV)]
                                    tr = SB.truth("test", 400)
                                    perq[f"s{s}/{pn}/{v}/{dn}/shuf_A400"] = K.dock_scores(K.apply_map(Ush, mp), SB.U["test"], [400], nn_truth=tr)[400]
                                    perq[f"s{s}/{pn}/{v}/{dn}/shuf_A400_r256"] = K.dock_scores(K.apply_map(Ush, mr), SB.U["test"], [400], nn_truth=tr)[400]
                        if pname == "chunk_mean" and v in ("f0.50", "f1.00"):
                            ent["mknn_shuffled"] = mknn_pair(S[a], S[b], "test", 15, kpct, perm=np.random.default_rng(s + 7).permutation(len(spx["test"])))
                        # A1: the two-by-two at 2,000 rows (raw variants only)
                        if v.startswith("f"):
                            a1 = {}
                            pools = ("val", "test") if ds == "wiki" else ("val2k", "test2k")
                            for pl in pools:
                                a1[pl] = {"mknn": mknn_pair(S[a], S[b], pl, 15, int(b1["a1"]["mknn_pct_k"])), "dirs": {}}
                                for dn, (SA, SB) in {"ab": (S[a], S[b]), "ba": (S[b], S[a])}.items():
                                    o, q = dock_dir(SA, SB, pl, b1["a1"]["ks"], alphas, eps, rank, nb, s, maps=("procrustes", "rank"))
                                    o["rank256_delta_A100_pts"] = 100 * float(q["rank"][100].mean() - q["procrustes"][100].mean())
                                    a1[pl]["dirs"][dn] = o
                                    if pl in ("test", "test2k"):
                                        perq[f"s{s}/a1/{pn}/{pname}/{v}/{dn}/A100"] = q["procrustes"][100]
                                    if ds == "fw" and pl == "test2k":
                                        o6, q6 = dock_dir(SA, SB, pl, b1["a1"]["ks"], alphas, eps, rank, nb, s, fit_sub="fit6k", maps=("procrustes",))
                                        a1[pl]["dirs"][dn]["fit6k_procrustes"] = o6["procrustes"]
                            sR["a1"].setdefault(pn, {}).setdefault(pname, {})[v] = a1
                        sR["pairs"].setdefault(pn, {}).setdefault(pname, {})[v] = ent
                    for m in S:
                        S[m]._fitted.clear()
                    del S
                    torch.cuda.empty_cache()
                    C.log(TAG, f"seed {s} {pname} {v}: {time.monotonic() - t0:.0f}s")
                    C.write_result(res_p, res, sha)
            del base_sp
            torch.cuda.empty_cache()
        # ---------------- rule B1 (worst seed decides; clauses reported separately, A3)
        seeds = [str(s) for s in (settings["splits"]["seeds"][:1] if DRY else settings["splits"]["seeds"])]
        rule_pairs = {}
        for a, b in b1["cross_family_pairs"]:
            if a not in models or b not in models:
                continue
            pn = f"{a}~{b}"
            per_v = {}
            for v in [x for x in (["f0.50", "doshi0.50"] if DRY else variants(a)) if x != "f1.00"]:
                per_v[v] = {}
                for s in seeds:
                    cand = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/{v}/{d}/A400"], "A400_r256": perq[f"s{s}/{pn}/{v}/{d}/A400_r256"]} for d in ("ab", "ba")},
                            "guard_ratio": {m: res["seeds"][s]["spaces"][f"{m}/chunk_mean/{v}"]["guard_ratio"] for m in (a, b)}}
                    fin = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/f1.00/{d}/A400"]} for d in ("ab", "ba")}}
                    bases = [perq[k] for k in perq if k.startswith(f"s{s}/base/") and k.endswith("/A400")]
                    per_v[v][s] = R.b1_layer_clauses(cand, fin, bases, th, nb, int(s))
            pr = R.b1_pair(per_v)
            pr["detail"] = per_v
            # controls: shuffled pairing (at f0.50 and at the final layer) and the length-only pair
            ctrl = {}
            for v in ("f0.50", "f1.00"):
                ctrl[f"shuffled_{v}"] = {}
                for s in seeds:
                    cand = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/{v}/{d}/shuf_A400"], "A400_r256": perq[f"s{s}/{pn}/{v}/{d}/shuf_A400_r256"]} for d in ("ab", "ba")},
                            "guard_ratio": {m: res["seeds"][s]["spaces"][f"{m}/chunk_mean/{v}"]["guard_ratio"] for m in (a, b)}}
                    fin = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/f1.00/{d}/A400"]} for d in ("ab", "ba")}}
                    bases = [perq[k] for k in perq if k.startswith(f"s{s}/base/") and k.endswith("/A400")]
                    ctrl[f"shuffled_{v}"][s] = R.b1_layer_clauses(cand, fin, bases, th, nb, int(s))
            ctrl["baseline_final_as_candidate"] = {}
            for s in seeds:
                fin = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/f1.00/{d}/A400"], "A400_r256": perq[f"s{s}/{pn}/f1.00/{d}/A400_r256"]} for d in ("ab", "ba")},
                       "guard_ratio": {m: res["seeds"][s]["spaces"][f"{m}/chunk_mean/f1.00"]["guard_ratio"] for m in (a, b)}}
                bases = [perq[k] for k in perq if k.startswith(f"s{s}/base/") and k.endswith("/A400")]
                ctrl["baseline_final_as_candidate"][s] = R.b1_layer_clauses(fin, fin, bases, th, nb, int(s))
            pr["controls"] = {k: {"fails_rule_every_seed": all(not r["ok"] for r in v.values()),
                                  "clauses": {s: {c: r[c]["ok"] for c in ("alignment", "rank256", "guard")} for s, r in v.items()}} for k, v in ctrl.items()}
            rule_pairs[pn] = pr
        res["rule"] = {"pairs": {k: {kk: vv for kk, vv in v.items() if kk != "detail"} for k, v in rule_pairs.items()},
                       "detail": {k: v["detail"] for k, v in rule_pairs.items()},
                       "outcome": R.b1_rule(rule_pairs, int(th["min_pairs"]))}
        # length-only control evaluated against every cross-family pair's final layer and the baselines
        lc = {}
        for pn in rule_pairs:
            lc[pn] = {}
            for s in seeds:
                cand = {"dirs": {d: {"A400": perq[f"s{s}/len/{d}/A400"], "A400_r256": perq[f"s{s}/len/{d}/A400_r256"]} for d in ("ab", "ba")},
                        "guard_ratio": res["seeds"][s]["controls"]["length_only"]["guard_ratio"]}
                fin = {"dirs": {d: {"A400": perq[f"s{s}/{pn}/f1.00/{d}/A400"]} for d in ("ab", "ba")}}
                bases = [perq[k] for k in perq if k.startswith(f"s{s}/base/") and k.endswith("/A400")]
                r = R.b1_layer_clauses(cand, fin, bases, th, nb, int(s))
                lc[pn][s] = {c: r[c]["ok"] for c in ("alignment", "rank256", "guard")} | {"ok": r["ok"]}
            rule_pairs[pn]["controls"]["length_only"] = {"fails_rule_every_seed": all(not x["ok"] for x in lc[pn].values()),
                                                         "clauses": {s: {c: x[c] for c in ("alignment", "rank256", "guard")} for s, x in lc[pn].items()}}
        res["rule"]["pairs"] = {k: {kk: vv for kk, vv in v.items() if kk != "detail"} for k, v in rule_pairs.items()}
    res["wall_s"] = round(time.monotonic() - t_start, 1)
    np.savez(C.assert_writable(C.OUT_ROOT / "results" / ("dry_b1_perq.npz" if DRY else "b1_perq.npz")), **perq)
    C.write_result(res_p, res, sha)
    C.log(TAG, "rule", json.dumps(res["rule"]["outcome"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
