"""B3a: cross-modal alignment between separate mid-layer backbones (decision test, rule B3a) plus
the baseline and the two reference bars (A2), on the same pool and split, for both caption types.

Pool: the 10K test images + their 10K test captions (ambient pool of 20K); selection on the 10K +
10K val pool; every fit on the 30K fit pairs. Arms (captions mapped into the image space):
  baseline-p5-linear   saved Qwen3-Embedding captions -> saved DINOv2 PCA-768 images, ridge (val lambda)
  ref-translator       round 2's translator recipe refitted here (cos loss), same vectors as the baseline
  ref-siglip2-raw / -centred  native SigLIP 2 image and text vectors (saved), raw / per-modality fit-centred
  b3a                  Qwen2.5-1.5B caption mean-pool at f in {0.35, 0.5, 0.75} -> DINOv2-base or SigLIP 2
                       intermediate / pre-head image layer, Procrustes or ridge; chosen on val
  ctrl-shuffled-pairs  the selected b3a arm with the test captions permuted
Output: OUT/results/b3a.json, b3_perq.npz (per-query arrays reused by B3b).
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_core as K  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_models as M  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_rules as R  # noqa: E402
from experiments.midlayer_bridge_20261126.br_b1_score import Space  # noqa: E402

TAG = "b3a_score"
EXPECTED = {
    "b3.k_opp": 15, "b3.recall_ks": [1, 10, 50], "b3.n_boot": 1000, "b3.captions": ["original", "florence"], "b3.rule_caption": "original",
    "b3.b3a.text_fracs": [0.35, 0.5, 0.75], "b3.b3a.maps": ["procrustes", "ridge"],
    "b3.b3a.rule.min_opp_gain_pts": 5.0, "b3.b3a.rule.min_recall10_ratio": 2.0,
    "b3.ref_translator.budget_key": "100000", "b3.ref_translator.loss": "cos",
    "b1.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
}


# ------------------------------------------------------------------ round 2's translator (recipe copied; constants from the freeze)
class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(w), nn.Linear(w, w), nn.Linear(w, w)

    def forward(self, h):
        return h + self.fc2(F.gelu(self.fc1(self.ln(h))))


class Translator(nn.Module):
    def __init__(self, d_in, d_out, width, n_blocks, ridge):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        W = ridge["W"].double()
        b = ridge["my"].double() - ridge["mx"].double() @ W
        with torch.no_grad():
            self.lin.weight.copy_(W.T.float())
            self.lin.bias.copy_(b.float())
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(width)
        self.out = nn.Linear(width, d_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h)
        return F.normalize(self.lin(x) + self.out(self.ln_out(h)), dim=1)


class ValProbe:
    def __init__(self, Yv, k):
        self.k, self.Y = k, Yv.float()
        self.truth = K.knn(self.Y, self.Y, k, self_pool=True)

    @torch.no_grad()
    def score(self, P):
        pred = K.knn(P.float(), self.Y, self.k, self_pool=True)
        return float(K.overlap_per_query(pred, self.truth, self.k).mean())


def train_translator(Xtr, Ytr, Xv, Yv, ridge, cfg, seed):
    torch.manual_seed(seed)
    model = Translator(Xtr.shape[1], Ytr.shape[1], int(cfg["width"]), int(cfg["n_blocks"]), ridge).cuda()
    probe = ValProbe(Yv, int(cfg["val_k"]))
    n, bs = Xtr.shape[0], int(cfg["batch_size"])
    max_steps = int(min(int(cfg["max_steps"]), int(cfg["max_epochs"]["100000"]) * max(1, n // bs)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    def val():
        model.eval()
        with torch.no_grad():
            P = torch.cat([model(Xv[a:a + 8192]) for a in range(0, Xv.shape[0], 8192)])
        model.train()
        return probe.score(P)

    m0 = val()
    best, best_step, bad, step = m0, 0, 0, 0
    best_state = copy.deepcopy(model.state_dict())
    Yn = F.normalize(Ytr.float(), dim=1)
    stop = False
    while not stop:
        perm = torch.randperm(n, device="cuda", generator=gen)
        for a in range(0, n - bs + 1, bs):
            idx = perm[a:a + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(Xtr[idx].float()).float()
                L = (1.0 - (p * Yn[idx]).sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            step += 1
            if step % int(cfg["eval_every"]) == 0 or step >= max_steps:
                mv = val()
                if not math.isfinite(float(L)):
                    raise RuntimeError("non-finite translator loss")
                if mv > best:
                    best, best_step, bad = mv, step, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
                if bad >= int(cfg["patience_evals"]) or step >= max_steps:
                    stop = True
                    break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"val0": m0, "val_best": best, "best_step": best_step, "steps": step, "max_steps": max_steps}


def amb(I, Tx, kopp, rks):
    r = K.ambient_and_recall(I, Tx, kopp, rks)
    out = {"opp": r["opp"], **{f"r{k}": K.symmetric_recall(r, k) for k in rks}}
    out["opp_img_q"] = r["opp"][: I.shape[0]]
    out["opp_txt_q"] = r["opp"][I.shape[0]:]
    return out


def summ(a, nb, seed):
    return {k: (K.boot_ci(v, nb, seed + i) if k in ("opp", "r10") else {"mean": float(np.mean(v))}) for i, (k, v) in enumerate(a.items())}


def main() -> int:
    import pandas as pd
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    b3 = settings["b3"]
    cfgT = b3["ref_translator"]["constants"]
    alphas = settings["b1"]["ridge_alphas"]
    kopp, rks, nb = int(b3["k_opp"]), b3["recall_ks"], int(b3["n_boot"])
    mon = pd.read_parquet(C.OUT_ROOT / "data" / "monet_pairs_50k.parquet")
    prow = mon["pairs_row"].to_numpy()
    spz = np.load(C.OUT_ROOT / "data" / "splits.npz")
    sv = settings["data"]["monet"]["saved"]
    # saved vectors aligned to the 50K pool
    dino_pca = np.load(sv["dino_pca768"], mmap_mode="r")[prow].astype(np.float32)
    q_flo = np.load(sv["qwen3_florence"], mmap_mode="r")[prow].astype(np.float32)
    zq = np.load(sv["qwen3_original"])
    qpos = {int(r): j for j, r in enumerate(zq["idx"].tolist())}
    q_orig = zq["v"][[qpos[int(r)] for r in prow]].astype(np.float32)
    sp1 = np.load(settings["data"]["monet"]["r1_split"])
    tpos = {int(r): j for j, r in enumerate(sp1["test_idx"].tolist())}
    trow = [tpos[int(r)] for r in prow]
    sg_img = np.load(sv["siglip2_img_test100k"], mmap_mode="r")[trow].astype(np.float32)
    sg_flo = np.load(sv["siglip2_txt_florence_test100k"], mmap_mode="r")[trow].astype(np.float32)
    zs = np.load(sv["siglip2_txt_original"])
    sc = np.load(settings["data"]["monet"]["r6_scored_rows"])
    assert np.array_equal(zs["te_o"], sc["te_o"])
    spos = {int(r): j for j, r in enumerate(zs["te_o"].tolist())}
    sg_orig = zs["v"][[spos[int(r)] for r in prow]].astype(np.float32)
    texts_q3 = {"original": q_orig, "florence": q_flo}
    texts_sg = {"original": sg_orig, "florence": sg_flo}
    # mid-layer inputs
    L25 = int(settings["models"]["qwen25"]["n_layers"])
    tl = [M.layer_index(f, L25) for f in b3["b3a"]["text_fracs"]]
    TXT = C.OUT_ROOT / "cache" / "text" / "qwen25"
    VIS = C.OUT_ROOT / "cache" / "vision"
    img_c = [(m, k) for m, ks in b3["b3a"]["image_candidates"].items() for k in ks]
    img_raw = {f"{m}:{k}": np.load(VIS / m / f"{k.replace('/', '_')}.f16.npy").astype(np.float32) for m, k in img_c}
    res: dict = {"text_layers": tl, "seeds": {}}
    perq: dict[str, np.ndarray] = {}
    res_p = C.OUT_ROOT / "results" / "b3a.json"
    t_start = time.monotonic()
    with C.gpu_lease("br-b3a-score", "midlayer bridge B3a: cross-modal ridge/Procrustes grid, translator reference, SigLIP 2 reference",
                     forecast_h=0.6, vram_gb=16):
        torch.backends.cuda.matmul.allow_tf32 = False
        for s in settings["splits"]["seeds"]:
            C.check_all(TAG)
            sp = {"fit": spz[f"monet_{s}_fit"], "val": spz[f"monet_{s}_val"], "test": spz[f"monet_{s}_test"]}
            assert len(np.intersect1d(sp["fit"], sp["test"])) == 0 and len(np.intersect1d(sp["fit"], sp["val"])) == 0
            sR = res["seeds"].setdefault(str(s), {})
            Sdino = Space("dino_pca768", dino_pca, sp)
            Simg = {k: Space(k, v, sp) for k, v in img_raw.items()}
            Ssg_img = Space("siglip2_img", sg_img, sp)
            for cap in b3["captions"]:
                t0 = time.monotonic()
                cR = sR.setdefault(cap, {"arms": {}, "val": {}})
                Sq3 = Space(f"qwen3_{cap}", texts_q3[cap], sp)
                # ---- baseline-p5-linear
                rid = K.c_ridge(Sq3.fitted(), Sdino.fitted(), Sq3.U["val"], Sdino.U["val"], alphas)
                base = {pl: amb(Sdino.U[pl], K.apply_map(Sq3.U[pl], rid), kopp, rks) for pl in ("val", "test")}
                cR["arms"]["baseline-p5-linear"] = {**summ(base["test"], nb, s), "alpha": rid["alpha"]}
                cR["val"]["baseline-p5-linear"] = {k: float(np.mean(v)) for k, v in base["val"].items()}
                for k, v in base["test"].items():
                    perq[f"s{s}/{cap}/baseline-p5-linear/{k}"] = v
                # ---- ref-translator (round 2 recipe refitted)
                model, meta = train_translator(Sq3.U["fit"], Sdino.U["fit"], Sq3.U["val"], Sdino.U["val"], rid, cfgT, int(s))
                with torch.no_grad():
                    Pt = torch.cat([model(Sq3.U["test"][a:a + 8192]) for a in range(0, Sq3.U["test"].shape[0], 8192)])
                tr = amb(Sdino.U["test"], Pt, kopp, rks)
                cR["arms"]["ref-translator"] = {**summ(tr, nb, s), "train": meta}
                for k, v in tr.items():
                    perq[f"s{s}/{cap}/ref-translator/{k}"] = v
                del model
                # ---- ref-siglip2 raw and centred
                raw_i = K.l2n(torch.as_tensor(sg_img[sp["test"]], device="cuda"))
                raw_t = K.l2n(torch.as_tensor(texts_sg[cap][sp["test"]], device="cuda"))
                for nm, (I, Tt) in {"ref-siglip2-raw": (raw_i, raw_t), "ref-siglip2-centred": (Ssg_img.U["test"], Space("sg_t", texts_sg[cap], sp).U["test"])}.items():
                    r = amb(I, Tt, kopp, rks)
                    cR["arms"][nm] = summ(r, nb, s)
                    for k, v in r.items():
                        perq[f"s{s}/{cap}/{nm}/{k}"] = v
                # ---- b3a grid, selected on val
                b_opp, b_r10 = cR["val"]["baseline-p5-linear"]["opp"], cR["val"]["baseline-p5-linear"]["r10"]
                grid = {}
                for l in tl:
                    St = Space(f"qwen25:{cap}:L{l}", np.load(TXT / f"cap_{cap}_mean_L{l}.f16.npy").astype(np.float32), sp)
                    for ik, Si in Simg.items():
                        for mname in b3["b3a"]["maps"]:
                            mp = K.c_procrustes(St.fitted(), Si.fitted()) if mname == "procrustes" else K.c_ridge(St.fitted(), Si.fitted(), St.U["val"], Si.U["val"], alphas)
                            rv = amb(Si.U["val"], K.apply_map(St.U["val"], mp), kopp, rks)
                            o, r10 = float(rv["opp"].mean()), float(rv["r10"].mean())
                            grid[f"L{l}|{ik}|{mname}"] = {"val_opp": o, "val_r10": r10,
                                                          "score": R.b3_selection_score(o, r10, b_opp, b_r10, 5.0, 2.0)}
                    St._fitted.clear()
                sel = max(grid, key=lambda g: grid[g]["score"])
                ls, ik, mname = sel.split("|")
                St = Space("sel", np.load(TXT / f"cap_{cap}_mean_{ls}.f16.npy").astype(np.float32), sp)
                Si = Simg[ik]
                mp = K.c_procrustes(St.fitted(), Si.fitted()) if mname == "procrustes" else K.c_ridge(St.fitted(), Si.fitted(), St.U["val"], Si.U["val"], alphas)
                ra = amb(Si.U["test"], K.apply_map(St.U["test"], mp), kopp, rks)
                cR["arms"]["b3a-selected"] = {**summ(ra, nb, s), "selected": sel}
                for k, v in ra.items():
                    perq[f"s{s}/{cap}/b3a-selected/{k}"] = v
                perm = torch.as_tensor(np.random.default_rng(s + 7).permutation(len(sp["test"])), device="cuda")
                rs = amb(Si.U["test"], K.apply_map(St.U["test"][perm], mp), kopp, rks)
                cR["arms"]["ctrl-shuffled-pairs"] = summ(rs, nb, s)
                for k, v in rs.items():
                    perq[f"s{s}/{cap}/ctrl-shuffled-pairs/{k}"] = v
                cR["grid"] = grid
                cR["cone"] = {"qwen3_text": Sq3.cone, "dino_pca768": Sdino.cone, "selected_text": St.cone, "selected_image": Si.cone}
                C.log(TAG, f"seed {s} {cap}: base opp {cR['arms']['baseline-p5-linear']['opp']['mean']:.4f} r10 {cR['arms']['baseline-p5-linear']['r10']['mean']:.4f}; "
                           f"translator opp {cR['arms']['ref-translator']['opp']['mean']:.4f}; selected {sel} opp {cR['arms']['b3a-selected']['opp']['mean']:.4f} "
                           f"r10 {cR['arms']['b3a-selected']['r10']['mean']:.4f} ({time.monotonic() - t0:.0f}s)")
                C.write_result(res_p, res, sha)
                del Sq3, St
                torch.cuda.empty_cache()
            del Simg, Sdino, Ssg_img
            torch.cuda.empty_cache()
    # ---------------- rule B3a on caption_original (worst seed decides) + controls
    rr = b3["b3a"]["rule"]
    out = {}
    for cap in b3["captions"]:
        per, ctl, bas = {}, {}, {}
        for s in res["seeds"]:
            g = lambda arm: {"opp": perq[f"s{s}/{cap}/{arm}/opp"], "r10": perq[f"s{s}/{cap}/{arm}/r10"]}  # noqa: E731
            per[s] = R.b3_seed(g("b3a-selected"), g("baseline-p5-linear"), rr["min_opp_gain_pts"], rr["min_recall10_ratio"], nb, int(s))
            ctl[s] = R.b3_seed(g("ctrl-shuffled-pairs"), g("baseline-p5-linear"), rr["min_opp_gain_pts"], rr["min_recall10_ratio"], nb, int(s))["ok"]
            bas[s] = R.b3_seed(g("baseline-p5-linear"), g("baseline-p5-linear"), rr["min_opp_gain_pts"], rr["min_recall10_ratio"], nb, int(s))["ok"]
        out[cap] = {"per_seed": per, "outcome": R.b3_rule(per), "ctrl_shuffled_fails_every_seed": not any(ctl.values()),
                    "baseline_as_candidate_fails_every_seed": not any(bas.values()), "decides": cap == b3["rule_caption"]}
    res["rule"] = out
    res["wall_s"] = round(time.monotonic() - t_start, 1)
    np.savez(C.assert_writable(C.OUT_ROOT / "results" / "b3_perq.npz"), **perq)
    C.write_result(res_p, res, sha)
    C.log(TAG, "rule", json.dumps({c: v["outcome"] for c, v in out.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
