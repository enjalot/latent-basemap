"""E1: dual-substrate fused image map (DINOv2 + SigLIP 2), decision test (rule E1 with amendment A2).

Map rows: random-2m minus E0's 10,000 visual query rows minus the 100,000 held-out pair images (all of
which are random-2m rows). x_dino = L2(PCA768(DINOv2) - mu), x_siglip = L2(SigLIP2 - mu) (means over
the map rows, frozen convention); x(w) = concat(sqrt(w) x_dino, sqrt(1-w) x_siglip). Maps: round 1's
quick recipe at K_fine = 65,536. Scores: 3D map score on DINOv2 and SigLIP 2 exact truth (raw space
primary, centered secondary) for the 10,000 visual queries; zero-translator text landing (SigLIP 2
text, centered by its fit-split mean, top 15 of the map's SigLIP slices, place_rows_ms10) of the
83,100 held-out rows with caption_original, and of their Florence captions; same-map baselines (round
6's mixed-trained translator on the w=1 map; SigLIP 2 retrieval among the held-out images with the hit
image's place on each map); controls (shuffled fusion; a random image's place).

  python -m experiments.embedding_push_20261126.e1_fused [--stage maps|pca|all]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "e1"
OUT = C.EP_ROOT / "e1"
MAPS = OUT / "maps"
EXPECTED = {
    "e1.k_fine": 65536, "e1.k_coarse": 2048, "e1.w_three_seeds": [0.0, 0.5, 1.0], "e1.w_seed42_only": [0.25, 0.75],
    "e1.candidate_w": [0.25, 0.5, 0.75], "e1.rule.min_b100_ratio": 0.85, "e1.rule.flag_b15_ratio": 0.75,
    "e1.rule.min_six150_orig_pct": 70.0, "e1.fusion_worth.text_within_pts": 2.0, "e1.pca.dim": 768, "e1.pca.fit_rows": 500000,
    "e1.controls.shuffled_fusion_w": 0.5, "e1.controls.shuffled_fusion_seed": 8128, "e1.controls.random_text_seed": 8129,
    "e1.text.expected_rows": 83100, "common.map_seeds": [42, 43, 44], "common.ks": [15, 100, 400], "common.room_ks": [150, 2000],
    "common.truth_k": 400, "common.n_boot": 1000, "map_builder.emeans_epochs": 5, "map_builder.fine_seed_offset": 1000,
    "map_builder.chain_K": 15, "map_builder.chain_rfrac": 0.45,
}
DD, DS = 768, 1152


class Data:
    def __init__(self, S):
        from experiments.local_surgery_20261123.common import apply_frozen_pca, load_pca_model
        a = S["assets"]
        sp = np.load(C.EP_ROOT / "e0" / "e1_split.npz")
        self.ref, self.q, self.te_r2m = sp["ref"], sp["query"], sp["te_r2m"]
        assert len(np.intersect1d(self.ref, self.q)) == 0 and len(np.intersect1d(self.ref, self.te_r2m)) == 0
        assert (self.te_r2m >= 0).all(), "a held-out pair image is not a random-2m row"
        cen = np.load(C.EP_ROOT / "e0" / "centering.npz")
        self.mu_d, self.mu_s = cen["mu_dino"], cen["mu_siglip"]
        self.mu_to, self.mu_tf = cen["mu_txt_orig"], cen["mu_txt_florence"]
        pm, pc = load_pca_model()
        dino = np.load(a["random2m_dino"], mmap_mode="r"); sig = np.load(a["random2m_siglip"], mmap_mode="r")

        def gd(idx):
            out = np.empty((len(idx), DD), np.float32)
            for s in range(0, len(idx), 200000):
                out[s:s + 200000], _ = apply_frozen_pca(np.asarray(dino[idx[s:s + 200000]], np.float32), pm, pc)
            return out

        def gs(idx):
            out = np.empty((len(idx), DS), np.float32)
            for s in range(0, len(idx), 200000):
                out[s:s + 200000] = l2_normalize(np.asarray(sig[idx[s:s + 200000]], np.float32))
            return out
        t0 = time.monotonic()
        self.raw = {"dino": {"ref": gd(self.ref), "q": gd(self.q), "img": gd(self.te_r2m)},
                    "siglip": {"ref": gs(self.ref), "q": gs(self.q), "img": gs(self.te_r2m)}}
        C.log(TAG, f"vectors loaded in {time.monotonic() - t0:.0f}s")
        self.c = {}
        for e, mu in (("dino", self.mu_d), ("siglip", self.mu_s)):
            self.c[e] = {r: K.center_unit(v, mu) for r, v in self.raw[e].items()}

    def fused(self, w: float, role: str, shuffled_perm: np.ndarray | None = None) -> np.ndarray:
        xs = self.c["siglip"][role]
        if shuffled_perm is not None:
            xs = xs[shuffled_perm]
        return K.fuse(self.c["dino"][role], xs, w)


def text_inputs(S, D: Data):
    """caption_original and Florence SigLIP 2 text vectors for the scored rows (round 6 order)."""
    a = S["assets"]
    r6s = np.load(f"{a['r6_h1']}/scored_rows.npz"); r6t = np.load(f"{a['r6_h1']}/siglip_orig_txt.npz")
    te_pos = r6s["te_pos"]
    assert np.array_equal(r6s["te_o"], r6t["te_o"]) and len(te_pos) == int(S["e1"]["text"]["expected_rows"])
    t_orig = l2_normalize(r6t["v"].astype(np.float32))
    t_flo = l2_normalize(np.load(f"{a['r1_cache']}/monet250k_siglip2_stripped_test100k_txt.f16.npy").astype(np.float32))[te_pos]
    img_r1 = l2_normalize(np.load(f"{a['r1_cache']}/monet250k_siglip2_stripped_test100k_img.f16.npy").astype(np.float32))
    return {"te_pos": te_pos, "te_o": r6s["te_o"], "orig_raw": t_orig, "florence_raw": t_flo,
            "orig": K.center_unit(t_orig, D.mu_to), "florence": K.center_unit(t_flo, D.mu_tf), "img_r1_raw": img_r1}


def strata(S, te_o):
    import pyarrow.parquet as pq
    cfg = S["e1"]["text"]
    src = np.array(pq.read_table(S["assets"]["captions_parquet"], columns=["source"]).column("source").to_pylist(), dtype=object)[te_o]
    cap = pq.read_table(S["assets"]["captions_parquet"], columns=["caption_original"]).column("caption_original").to_pylist()
    wc = np.array([len((cap[i] or "").split()) for i in te_o])
    g = {f"source:{k}": np.isin(src, v) for k, v in cfg["source_groups"].items()}
    for lo, hi in cfg["word_bins"]:
        g[f"words:{lo}-{hi if hi < 1000 else 'inf'}"] = (wc >= lo) & (wc <= hi)
    return g


def retrieve_top1(T, G) -> np.ndarray:
    from experiments.plato_20261126.plato_metrics import faiss_exact_topk
    _, i = faiss_exact_topk(np.ascontiguousarray(T, np.float32), np.ascontiguousarray(G, np.float32), k=1, use_gpu=True)
    return i[:, 0].astype(np.int64)


def translator_vectors(S, te_o, mu_d) -> dict[str, np.ndarray]:
    from experiments.plato_20261126 import r2_t1_translators as T
    from experiments.plato_20261126 import r3_trans as RT
    from experiments.plato_20261126 import plato_settings as ps
    s6, _ = ps.load_frozen_settings(Path(S["assets"]["r6_settings"]))
    cfg1 = s6["r2"]["t1"]
    qo = np.load(f"{S['assets']['r6_h1']}/qwen3_orig.npz")
    pos = {int(r): j for j, r in enumerate(qo["idx"])}
    X = l2_normalize(qo["v"][[pos[int(r)] for r in te_o]].astype(np.float32))
    out = {}
    for s in (42, 43, 44):
        m = RT.load_translator(Path(S["assets"]["r6_h1"]) / "ckpt" / f"mixed_cos_s{s}.pt", cfg1, 1024, 768)[0]
        out[f"mixed-trained-s{s}"] = K.center_unit(T.dock_np(m, X), mu_d)
        del m
    return out


def score_map(name, M, D: Data, Tx, truths, S, n_boot, extra_slice=None, vec=None) -> dict:
    """All three axes for one map. `vec(role)` gives the map-space vectors (fused or PCA)."""
    ks = [int(k) for k in S["common"]["ks"]]
    Cf, Wf = np.ascontiguousarray(M["c_fine"], np.float32), np.asarray(M["w_fine"], np.float64)
    rec = {"k_fine": int(len(Cf)), "truth": {}}
    for tname, nn in truths.items():
        rec["truth"][tname] = K.summ(K.map_score(M["pos_q"], M["pos_ref"], nn, ks), n_boot)
    memb = K.membership(vec("ref"), Cf)
    mass = np.bincount(memb, minlength=len(Cf)).astype(np.float64)
    rooms = {int(k): K.Rooms(Wf, mass, int(k), M["pos_ref"].astype(np.float64)) for k in S["common"]["room_ks"]}
    rec["rooms"] = {str(k): {"empty": int(r.n_empty), "radius_median": float(np.nanmedian(r.radius))} for k, r in rooms.items()}
    pos_img = K.place(vec("img"), Cf, Wf)
    pos_img_s = pos_img[Tx["te_pos"]]
    hits = {}
    # slices for zero-translator text: the map's SigLIP slice (fused) or a member-mean table (PCA arm)
    sl = extra_slice if extra_slice is not None else (K.slice_unit(Cf, DD, DD + DS) if np.abs(Cf[:, DD:]).sum() > 0 else None)
    flat = {}
    if sl is not None:
        for tt in ("orig", "florence"):
            I15, S15 = K.top15(Tx[tt], sl)
            hits[f"zero-translator|{tt}"] = (K.place_I15(I15, Tx[tt], sl, Wf), None)
            _, Si = K.top15(D.c["siglip"]["img"][Tx["te_pos"][:1000]], sl)
            flat[tt] = {"text_gap_median": float(np.median(S15[:1000, 0] - S15[:1000, 14])), "image_gap_median": float(np.median(Si[:, 0] - Si[:, 14])),
                        "text_cos1_median": float(np.median(S15[:1000, 0])), "image_cos1_median": float(np.median(Si[:, 0]))}
        rec["flatness"] = flat
    # retrieve-then-highlight (SigLIP 2 raw top-1 among the 100,000 held-out images, round 6's gallery)
    for tt in ("orig", "florence"):
        j = Tx[f"retrieve_top1_{tt}"]
        hits[f"retrieve|{tt}"] = (pos_img[j], None)
    rng = np.random.default_rng(int(S["e1"]["controls"]["random_text_seed"]))
    hits["ctrl-random-image|orig"] = (pos_img_s[rng.permutation(len(pos_img_s))], None)
    if Tx.get("translator") is not None and name.startswith("w1.0_"):
        slD = K.slice_unit(Cf, 0, DD)
        for tn, V in Tx["translator"].items():
            hits[f"{tn}|orig"] = (K.place(V, slD, Wf), None)
    rec["landing"] = {}
    perq = {}
    for hk, (pt, _) in hits.items():
        rec["landing"][hk] = {}
        for k, r in rooms.items():
            h = K.landing_hits(pt, pos_img_s, r)
            rec["landing"][hk][str(k)] = K.landing_summary(h, n_boot)
            perq[f"{hk}|{k}"] = h["six"].astype(np.uint8)
            if k == 150 and hk in ("zero-translator|orig", "retrieve|orig") or hk.startswith("mixed-trained") and k == 150:
                rec["landing"][hk]["strata_150"] = K.strata_summary(h, Tx["strata"])
    C.save_npz(OUT / "perq" / f"{name}.npz", **{k.replace("|", "__"): v for k, v in perq.items()})
    return rec


def run(S, sha, stage: str) -> int:
    cfg = S["e1"]
    n_boot = int(S["common"]["n_boot"])
    seeds = [int(s) for s in S["common"]["map_seeds"]]
    p = OUT / "e1_results.json"
    out = json.loads(p.read_text()) if p.exists() else {"maps": {}}
    if out.get("settings_sha256") not in (None, sha):
        raise C.SettingsMismatchError(f"e1_results.json ran under {out.get('settings_sha256')}")
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    D = Data(S)
    Tx = text_inputs(S, D)
    Tx["strata"] = strata(S, Tx["te_o"])
    ks = [int(k) for k in S["common"]["ks"]]
    tk = int(S["common"]["truth_k"])
    with C.gpu_lease("ep-e1", "E1 fused DINOv2+SigLIP2 maps (2M, K=65,536), truth, landing", vram_gb=22,
                     job_timeout_s=3 * 2.0 * 3600):
        truths = {"dino_raw": K.exact_truth(D.raw["dino"]["q"], D.raw["dino"]["ref"], tk),
                  "siglip_raw": K.exact_truth(D.raw["siglip"]["q"], D.raw["siglip"]["ref"], tk),
                  "dino_centered": K.exact_truth(D.c["dino"]["q"], D.c["dino"]["ref"], tk),
                  "siglip_centered": K.exact_truth(D.c["siglip"]["q"], D.c["siglip"]["ref"], tk)}
        for t_ in list(D.raw):
            D.raw[t_].pop("ref")
        Tx["retrieve_top1_orig"] = retrieve_top1(Tx["orig_raw"], Tx["img_r1_raw"])
        Tx["retrieve_top1_florence"] = retrieve_top1(Tx["florence_raw"], Tx["img_r1_raw"])
        r6r = np.load(f"{S['assets']['r6_h1']}/restricted_top50.npz")
        out["retrieve_check"] = {"top1_equal_round6_share_orig": float((r6r["siglip|orig__idx"][:, 0] == Tx["retrieve_top1_orig"]).mean()),
                                 "top1_own_image_orig": float((Tx["retrieve_top1_orig"] == Tx["te_pos"]).mean()),
                                 "top1_own_image_florence": float((Tx["retrieve_top1_florence"] == Tx["te_pos"]).mean())}
        C.log(TAG, "retrieve check", json.dumps(out["retrieve_check"]))
        Tx["translator"] = translator_vectors(S, Tx["te_o"], D.mu_d)
        mb = dict(S["map_builder"])

        def do_map(w, seed, name, perm=None):
            if name in out["maps"]:
                return out["maps"][name]
            C.check_all(TAG); C.heartbeat()
            t0 = time.monotonic()
            Xr = D.fused(w, "ref", perm)
            M = K.build_map(Xr, Xr[:int(S["common"]["anchor_n"])], D.fused(w, "q"), MAPS / name, seed, mb, int(cfg["k_fine"]), int(cfg["k_coarse"]), TAG)
            rec = score_map(name, M, D, Tx, truths, S, n_boot, vec=lambda role: Xr if role == "ref" else D.fused(w, role))
            rec.update({"w": w, "seed": seed, "wall_s": round(time.monotonic() - t0, 1), "shuffled": perm is not None})
            out["maps"][name] = rec
            C.write_result(p, out, S, sha)
            tr = rec["truth"]
            C.log(TAG, f"{name}: dino B15/B100 {tr['dino_raw']['k15']['mean']:.2f}/{tr['dino_raw']['k100']['mean']:.2f} siglip "
                       f"{tr['siglip_raw']['k15']['mean']:.2f}/{tr['siglip_raw']['k100']['mean']:.2f} "
                       f"orig six150 {rec['landing'].get('zero-translator|orig', {}).get('150', {}).get('six', {}).get('mean', float('nan')):.2f} "
                       f"({rec['wall_s']:.0f}s)")
            del Xr
            return rec

        names = {}
        for w in (0.0, 1.0, 0.5):
            for s in seeds:
                names[(w, s)] = f"w{w}_s{s}"
                do_map(w, s, names[(w, s)])
        for w in (0.25, 0.75):
            names[(w, 42)] = f"w{w}_s42"
            do_map(w, 42, names[(w, 42)])
        # balance point on seed 42
        nat = {e: max(out["maps"][f"w{w0}_s{s}"]["truth"][f"{e}_raw"]["k100"]["mean"] for s in seeds) for e, w0 in (("dino", 1.0), ("siglip", 0.0))}
        bal = {}
        for w in cfg["candidate_w"]:
            r = out["maps"][f"w{w}_s42"]["truth"]
            bal[str(w)] = min(r["dino_raw"]["k100"]["mean"] / nat["dino"], r["siglip_raw"]["k100"]["mean"] / nat["siglip"])
        best = max(bal.values())
        w_star = 0.5 if bal["0.5"] == best else float(max(bal, key=bal.get))
        out["balance"] = {"min_ratio_by_w_seed42": bal, "w_star": w_star}
        C.write_result(p, out, S, sha)
        C.log(TAG, "balance", json.dumps(out["balance"]))
        if w_star != 0.5:
            for s in (43, 44):
                do_map(w_star, s, f"w{w_star}_s{s}")
        # control: shuffled fusion
        perm = np.random.default_rng(int(cfg["controls"]["shuffled_fusion_seed"])).permutation(len(D.ref))
        do_map(float(cfg["controls"]["shuffled_fusion_w"]), 42, "ctrl-shuffled-fusion_s42", perm)
        # storage-matched PCA-768 arm at w*
        if stage in ("all", "pca"):
            pz = OUT / f"pca768_w{w_star}.npz"
            Xr = D.fused(w_star, "ref")
            if not pz.exists():
                import torch
                sel = np.sort(np.random.default_rng(int(cfg["pca"]["seed"])).choice(len(Xr), int(cfg["pca"]["fit_rows"]), replace=False))
                Xt = torch.from_numpy(Xr[sel]).cuda().double()
                mu = Xt.mean(0)
                cov = (Xt - mu).T @ (Xt - mu) / len(sel)
                ev, evec = torch.linalg.eigh(cov)
                comps = evec[:, -int(cfg["pca"]["dim"]):].flip(1).float().cpu().numpy()
                C.save_npz(pz, mean=mu.float().cpu().numpy(), comps=comps, explained=float(ev[-int(cfg["pca"]["dim"]):].sum() / ev.sum()))
                del Xt, cov
            z = np.load(pz)
            proj = lambda X: l2_normalize((np.asarray(X, np.float32) - z["mean"]) @ z["comps"])  # noqa: E731
            Pr = proj(Xr)
            out["pca"] = {"w_star": w_star, "explained_variance_share": float(z["explained"])}
            for s in seeds:
                name = f"pca768_w{w_star}_s{s}"
                if name in out["maps"]:
                    continue
                C.check_all(TAG); C.heartbeat()
                t0 = time.monotonic()
                M = K.build_map(Pr, Pr[:int(S["common"]["anchor_n"])], proj(D.fused(w_star, "q")), MAPS / name, s, mb, int(cfg["k_fine"]), int(cfg["k_coarse"]), TAG)
                Cf = np.ascontiguousarray(M["c_fine"], np.float32)
                memb = K.membership(Pr, Cf)
                import torch
                At = torch.zeros((len(Cf), DS), dtype=torch.float64, device="cuda")
                for a0 in range(0, len(Pr), 262144):
                    At.index_add_(0, torch.from_numpy(memb[a0:a0 + 262144]).cuda(), torch.from_numpy(D.c["siglip"]["ref"][a0:a0 + 262144]).cuda().double())
                sl = l2_normalize(At.float().cpu().numpy()); del At
                rec = score_map(name, M, D, Tx, truths, S, n_boot, extra_slice=sl, vec=lambda role: Pr if role == "ref" else proj(D.fused(w_star, role)))
                rec.update({"w": w_star, "seed": s, "pca": True, "wall_s": round(time.monotonic() - t0, 1)})
                out["maps"][name] = rec
                C.write_result(p, out, S, sha)
                C.log(TAG, f"{name}: dino B100 {rec['truth']['dino_raw']['k100']['mean']:.2f} siglip B100 {rec['truth']['siglip_raw']['k100']['mean']:.2f}")
    out["complete"] = True
    C.write_result(p, out, S, sha)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    e0 = C.read_result(C.EP_ROOT / "e0" / "e0_audit.json", sha)
    if not e0.get("complete") or not e0["gate"]["e1"]:
        raise RuntimeError(f"HARD STOP: E0 gate for E1 not passed: {e0.get('missed_clauses')}")
    C.check_all(TAG)
    return run(S, sha, a.stage)


if __name__ == "__main__":
    raise SystemExit(main())
