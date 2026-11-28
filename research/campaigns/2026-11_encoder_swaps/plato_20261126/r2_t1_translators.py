"""Plato round 2, T1: trained translators between encoders (decision test, rules T1 and T2).

Phases (one process, results checkpointed per arm so a rerun resumes):
  loss    - four losses on qwen3_to_jina and siglip2_to_dino at 100K pairs, choose one by
            validation, freeze it into the round-2 settings (programmatic amendment, diff printed)
  budgets - every pair x {25K, 100K, full}: whitened-procrustes, ridge-rescaled, translator x3
            seeds, controls (shuffled-pair translator, random rotation); exact-search scores
  map     - full-budget translators placed on round 1's frozen maps (stage 2)

Data roles (asserted): translators and closed forms fit only on the pairs pool; scores that use
docked reference rows use the 100,000 gallery-only rows; queries (4,096) and validation (16,384)
are disjoint from both.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402
from experiments.plato_20261126.plato_metrics import (  # noqa: E402
    apply_ridge_rescaled,
    apply_whitened_procrustes,
    bootstrap_mean_ci,
    faiss_exact_topk,
    fit_ridge_rescaled,
    fit_whitened_procrustes,
    l2_normalize,
    mknn_per_query,
    paired_bootstrap_diff_ci,
)

TAG = "r2_t1"
OUT = C.R2_ROOT / "t1"
PERQ = OUT / "perq"
CKPT = OUT / "ckpt"

EXPECTED = {
    "r2.t1.gallery_only_n": 100000,
    "r2.t1.budgets": ["25000", "100000", "full"],
    "r2.t1.rule_budget": "100000",
    "r2.t1.loss_choice_pairs": ["qwen3_to_jina", "siglip2_to_dino"],
    "r2.t1.losses": ["cos", "nce", "cos+nce", "centroid"],
    "r2.t1.centroid_taus": [0.01, 0.02, 0.05],
    "r2.t1.nce_tau": 0.05,
    "r2.t1.width": 2048,
    "r2.t1.n_blocks": 3,
    "r2.t1.lr": 0.0002,
    "r2.t1.batch_size": 1024,
    "r2.t1.max_steps": 12000,
    "r2.t1.eval_every": 250,
    "r2.t1.patience_evals": 8,
    "r2.t1.val_k": 15,
    "r2.t1.seeds": [42, 43, 44],
    "r2.t1.ks": [15, 100, 400],
    "r2.t1.rule_t1_min_gain_pts": 3.0,
    "r2.t1.rule_t1_max_own400_loss_pts": 1.0,
    "r2.t1.rule_t2_min_gain_pts": 3.0,
    "stats.query_n_boot": 1000,
    "p1.primary_anchor_n": 25000,
}


# ------------------------------------------------------------------------------------------
# Closed forms from moments (identical estimators to round 1's fit_ridge_rescaled and
# fit_whitened_procrustes, computed blockwise so the full 1.75M-row pool needs no float64 copy).
# ------------------------------------------------------------------------------------------
def moments(X: np.ndarray, Y: np.ndarray, block: int = 131072) -> dict[str, Any]:
    """Centred second moments in float64 on the GPU (exact two-pass: means first, then
    centred cross-products), blockwise so no full float64 copy is ever made."""
    n = len(X)
    dev = "cuda"
    mx = torch.zeros(X.shape[1], dtype=torch.float64, device=dev)
    my = torch.zeros(Y.shape[1], dtype=torch.float64, device=dev)
    for a in range(0, n, block):
        mx += torch.from_numpy(np.ascontiguousarray(X[a:a + block], np.float32)).to(dev, torch.float64).sum(0)
        my += torch.from_numpy(np.ascontiguousarray(Y[a:a + block], np.float32)).to(dev, torch.float64).sum(0)
    mx /= n; my /= n
    Sxx = torch.zeros((X.shape[1], X.shape[1]), dtype=torch.float64, device=dev)
    Sxy = torch.zeros((X.shape[1], Y.shape[1]), dtype=torch.float64, device=dev)
    Syy = torch.zeros((Y.shape[1], Y.shape[1]), dtype=torch.float64, device=dev)
    for a in range(0, n, block):
        xc = torch.from_numpy(np.ascontiguousarray(X[a:a + block], np.float32)).to(dev, torch.float64) - mx
        yc = torch.from_numpy(np.ascontiguousarray(Y[a:a + block], np.float32)).to(dev, torch.float64) - my
        Sxx += xc.T @ xc; Sxy += xc.T @ yc; Syy += yc.T @ yc
    out = {"n": n, "mx": mx.cpu().numpy(), "my": my.cpu().numpy(), "Sxx": Sxx.cpu().numpy(),
           "Sxy": Sxy.cpu().numpy(), "Syy": Syy.cpu().numpy()}
    del mx, my, Sxx, Sxy, Syy
    return out


def ridge_from_moments(M: dict[str, Any], Xv: np.ndarray, Yv: np.ndarray, alphas: list[float]) -> dict[str, Any]:
    mx, my = M["mx"], M["my"]
    tgt_norm = math.sqrt(max(float(np.trace(M["Syy"])), 0.0))
    evals, evecs = np.linalg.eigh(M["Sxx"]); evals = np.maximum(evals, 0.0)
    Qt = evecs.T @ M["Sxy"]
    Xvc = np.asarray(Xv, np.float64) - mx
    Yvu = l2_normalize(np.asarray(Yv, np.float64))
    best = None
    by = {}
    for a in alphas:
        W = evecs @ ((1.0 / (evals + float(a)))[:, None] * Qt)
        pn = math.sqrt(max(float(np.trace(W.T @ M["Sxx"] @ W)), 0.0))
        s = tgt_norm / max(pn, 1e-12)
        pv = l2_normalize((Xvc @ W) * s + my)
        mc = float(np.mean(np.sum(pv * Yvu, axis=1)))
        by[str(float(a))] = mc
        if best is None or mc > best[0]:
            best = (mc, float(a), W, s)
    mc, a, W, s = best
    return {"method": "ridge_rescaled", "mu_src": mx.astype(np.float32), "mu_tgt": my.astype(np.float32),
            "W": W.astype(np.float32), "scale": float(s), "best_alpha": a, "best_val_cos": mc,
            "val_cos_by_alpha": by, "dim_src": int(len(mx)), "dim_tgt": int(len(my))}


def whitened_from_moments(M: dict[str, Any], eps: float) -> dict[str, Any]:
    denom = max(M["n"] - 1, 1)
    Cx, Cy = M["Sxx"] / denom, M["Syy"] / denom
    lx, Vx = np.linalg.eigh(Cx); lx = np.maximum(lx, 0.0)
    Wx = (Vx * (1.0 / np.sqrt(lx + eps))[None, :]) @ Vx.T
    ly, Vy = np.linalg.eigh(Cy); ly = np.maximum(ly, 0.0)
    Wyi = (Vy * (1.0 / np.sqrt(ly + eps))[None, :]) @ Vy.T
    Wys = (Vy * np.sqrt(ly + eps)[None, :]) @ Vy.T
    U, S, Vt = np.linalg.svd(Wx @ M["Sxy"] @ Wyi, full_matrices=False)
    W_eff = Wx @ (U @ Vt) @ Wys
    pn = math.sqrt(max(float(np.trace(W_eff.T @ M["Sxx"] @ W_eff)), 0.0))
    tn = math.sqrt(max(float(np.trace(M["Syy"])), 0.0))
    return {"method": "whitened_procrustes", "mu_src": M["mx"].astype(np.float32), "mu_tgt": M["my"].astype(np.float32),
            "W_eff": W_eff.astype(np.float32), "scale": float(tn / max(pn, 1e-12)), "eps": float(eps),
            "dim_src": int(len(M["mx"])), "dim_tgt": int(len(M["my"]))}


def random_rot_model(M: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ds, dt = len(M["mx"]), len(M["my"])
    if ds >= dt:
        Q, _ = np.linalg.qr(rng.standard_normal((ds, dt))); R = Q[:, :dt]
    else:
        Q, _ = np.linalg.qr(rng.standard_normal((dt, ds))); R = Q[:, :ds].T
    return {"method": "whitened_procrustes", "mu_src": M["mx"].astype(np.float32), "mu_tgt": M["my"].astype(np.float32),
            "W_eff": R.astype(np.float32), "scale": 1.0, "dim_src": ds, "dim_tgt": dt}


def self_test_closed_forms(X: np.ndarray, Y: np.ndarray, Xv: np.ndarray, Yv: np.ndarray, alphas, eps) -> dict[str, float]:
    """Hard stop unless the moment-based fits reproduce round 1's fit functions."""
    M = moments(X, Y)
    r_new = ridge_from_moments(M, Xv, Yv, alphas)
    r_old = fit_ridge_rescaled(X, Y, Xv, Yv, alphas=tuple(alphas))
    w_new = whitened_from_moments(M, eps)
    w_old = fit_whitened_procrustes(X, Y, eps=eps)
    q = Xv[:2048]
    d_r = float(np.abs(apply_ridge_rescaled(q, r_new) - apply_ridge_rescaled(q, r_old)).max())
    d_w = float(np.abs(apply_whitened_procrustes(q, w_new) - apply_whitened_procrustes(q, w_old)).max())
    if r_new["best_alpha"] != r_old["best_alpha"] or d_r > 1e-4 or d_w > 1e-4:
        raise RuntimeError(f"HARD STOP: moment closed forms differ from round 1 (ridge {d_r}, alpha "
                           f"{r_new['best_alpha']} vs {r_old['best_alpha']}, whitened {d_w})")
    return {"ridge_max_abs_diff": d_r, "whitened_max_abs_diff": d_w, "alpha": r_new["best_alpha"]}


# ------------------------------------------------------------------------------------------
# Translator: ridge linear path + zero-initialised residual MLP, output renormalised.
# ------------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.ln = nn.LayerNorm(w)
        self.fc1 = nn.Linear(w, w)
        self.fc2 = nn.Linear(w, w)

    def forward(self, h):
        return h + self.fc2(F.gelu(self.fc1(self.ln(h))))


class Translator(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int, n_blocks: int, ridge: dict[str, Any]):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        Ws = np.asarray(ridge["W"], np.float64) * float(ridge["scale"])
        b = np.asarray(ridge["mu_tgt"], np.float64) - np.asarray(ridge["mu_src"], np.float64) @ Ws
        with torch.no_grad():
            self.lin.weight.copy_(torch.from_numpy(Ws.T.astype(np.float32)))
            self.lin.bias.copy_(torch.from_numpy(b.astype(np.float32)))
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


@torch.no_grad()
def dock_np(model: nn.Module, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    model.eval()
    out = np.empty((len(X), model.out.out_features), np.float32)
    for a in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[a:a + bs], np.float32)).cuda()
        out[a:a + bs] = model(xb).float().cpu().numpy()
    return out


class ValProbe:
    """val_nn15: docked validation rows searched among the target's native validation vectors,
    overlap with the target's own top-15 among validation rows (self and partner excluded)."""

    def __init__(self, Yv: np.ndarray, k: int):
        self.k = k
        self.Y = torch.from_numpy(np.ascontiguousarray(Yv, np.float32)).cuda()
        n = len(Yv)
        self.n = n
        self.truth = torch.empty((n, k), dtype=torch.long, device="cuda")
        for a in range(0, n, 4096):
            s = self.Y[a:a + 4096] @ self.Y.T
            s[torch.arange(s.shape[0]), torch.arange(a, a + s.shape[0])] = -1e9
            self.truth[a:a + 4096] = torch.topk(s, k, dim=1).indices

    @torch.no_grad()
    def score(self, P: torch.Tensor) -> float:
        tot = 0.0
        for a in range(0, self.n, 4096):
            s = P[a:a + 4096].float() @ self.Y.T
            s[torch.arange(s.shape[0]), torch.arange(a, a + s.shape[0])] = -1e9
            pred = torch.topk(s, self.k, dim=1).indices
            tr = self.truth[a:a + 4096]
            tot += float((pred[:, :, None] == tr[:, None, :]).any(-1).float().sum())
        return tot / (self.n * self.k)


def train_translator(Xtr, Ytr, Xv, probe: ValProbe, ridge, loss: str, seed: int, cfg: dict, budget: str,
                     cent: torch.Tensor | None = None, tau_c: float | None = None) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in, d_out = Xtr.shape[1], Ytr.shape[1]
    model = Translator(d_in, d_out, int(cfg["width"]), int(cfg["n_blocks"]), ridge).cuda()
    Xg = torch.from_numpy(np.ascontiguousarray(Xtr, np.float16)).cuda()
    Yg = torch.from_numpy(np.ascontiguousarray(Ytr, np.float16)).cuda()
    Xvg = torch.from_numpy(np.ascontiguousarray(Xv, np.float32)).cuda()
    C.gpu_free_guard(f"translator {loss} s{seed} after staging")
    n = len(Xg)
    bs = int(cfg["batch_size"])
    spe = max(1, n // bs)
    max_steps = int(min(int(cfg["max_steps"]), int(cfg["max_epochs"][budget]) * spe))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
    tau_n = float(cfg["nce_tau"])
    w_cos, w_nce = (float(v) for v in cfg["cos_nce_weights"])

    def _val() -> float:
        model.eval()
        with torch.no_grad():
            P = torch.cat([model(Xvg[a:a + 8192]) for a in range(0, len(Xvg), 8192)])
        model.train()
        return probe.score(P)

    m0 = _val()
    best, best_step, bad = m0, 0, 0
    best_state = copy.deepcopy(model.state_dict())
    hist = [[0, m0]]
    step = 0
    t0 = time.monotonic()
    model.train()
    stop = False
    while not stop:
        perm = torch.randperm(n, device="cuda", generator=gen)
        for a in range(0, n - bs + 1, bs):
            idx = perm[a:a + bs]
            xb = Xg[idx].float(); yb = F.normalize(Yg[idx].float(), dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(xb)
                p = p.float()
                if loss == "cos":
                    L = (1.0 - (p * yb).sum(1)).mean()
                elif loss == "nce":
                    L = F.cross_entropy(p @ yb.T / tau_n, torch.arange(len(p), device="cuda"))
                elif loss == "cos+nce":
                    L = w_cos * (1.0 - (p * yb).sum(1)).mean() + w_nce * F.cross_entropy(p @ yb.T / tau_n, torch.arange(len(p), device="cuda"))
                elif loss == "centroid":
                    lp = F.log_softmax((p @ cent.T).float() / tau_c, dim=1)
                    with torch.no_grad():
                        q = F.softmax((yb @ cent.T).float() / tau_c, dim=1)
                    L = -(q * lp).sum(1).mean()
                else:
                    raise ValueError(loss)
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            step += 1
            if step % int(cfg["eval_every"]) == 0 or step >= max_steps:
                m = _val()
                hist.append([step, m])
                if m > best:
                    best, best_step, bad = m, step, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
                if not math.isfinite(float(L)):
                    raise RuntimeError(f"non-finite loss at step {step}")
                if bad >= int(cfg["patience_evals"]) or step >= max_steps:
                    stop = True
                    break
    model.load_state_dict(best_state)
    del Xg, Yg, Xvg
    meta = {"loss": loss, "seed": seed, "budget": budget, "n_pairs": int(n), "steps": step, "max_steps": max_steps,
            "best_step": best_step, "val0": m0, "val_best": best, "val_gain": best - m0, "tau_c": tau_c,
            "history": hist, "train_s": round(time.monotonic() - t0, 1),
            "stopped": "patience" if bad >= int(cfg["patience_evals"]) else "max_steps"}
    C.log(TAG, f"    trained {loss} s{seed} n={n}: val {m0:.4f} -> {best:.4f} @ {best_step}/{step} ({meta['train_s']}s)")
    return model, meta


# ------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------
class PairCtx:
    def __init__(self, name, src, tgt, kind, E, man, nn_t, nn_s, tmap, settings):
        self.name, self.src, self.tgt, self.kind = name, src, tgt, kind
        self.E, self.man = E, man
        self.Xs, self.Ys = E[src], E[tgt]
        g = man["gallery_only"]
        self.Xg, self.Yg = self.Xs["ref"][g], self.Ys["ref"][g]
        self.nn_t, self.nn_s = nn_t, nn_s
        self.tmap = tmap
        self.ks = list(settings["r2"]["t1"]["ks"])
        kmax = max(self.ks)
        # arriving encoder's own top-400 among gallery-only rows (distortion truth)
        _, self.nn_s_gal = faiss_exact_topk(self.Xs["query"], self.Xg, k=kmax, use_gpu=True)
        cf = np.ascontiguousarray(tmap["c_fine"], np.float32)
        self.cf = cf
        s, _ = faiss_exact_topk(self.Yg, cf, k=1, use_gpu=True)
        self.cos_native_gal = s[:, 0].astype(np.float32)


def score_dock(ctx: PairCtx, q_dock: np.ndarray, g_dock: np.ndarray) -> dict[str, np.ndarray]:
    kmax = max(ctx.ks)
    _, pa = faiss_exact_topk(q_dock, ctx.Ys["ref"], k=kmax, use_gpu=True)
    _, pd = faiss_exact_topk(q_dock, g_dock, k=kmax, use_gpu=True)
    s, _ = faiss_exact_topk(g_dock, ctx.cf, k=1, use_gpu=True)
    out = {}
    for k in ctx.ks:
        out[f"A{k}"] = mknn_per_query(pa, ctx.nn_t, k).astype(np.float32)
        out[f"B{k}"] = mknn_per_query(pa, ctx.nn_s, k).astype(np.float32)
        out[f"D{k}"] = mknn_per_query(pd, ctx.nn_s_gal, k).astype(np.float32)
    out["cos_dock_gal"] = s[:, 0].astype(np.float32)
    return out


def summarize(pq: dict[str, np.ndarray], ctx: PairCtx, n_boot: int) -> dict[str, Any]:
    out = {}
    for key in sorted(k for k in pq if k[0] in "ABD" and k[1:].isdigit()):
        out[key] = bootstrap_mean_ci(pq[key], n_boot=n_boot, seed=42 + int(key[1:]))
    nat, dk = ctx.cos_native_gal, pq["cos_dock_gal"]
    gap = nat - dk
    p50 = float(np.median(nat))
    out["centroid_cos"] = {
        "native_median": p50, "docked_median": float(np.median(dk)), "gap_median": float(np.median(gap)),
        "gap_mean": float(gap.mean()), "native_p05": float(np.quantile(nat, 0.05)),
        "docked_below_native_p50_minus_0.033": float((dk < p50 - 0.033).mean()),
        "docked_below_native_p05": float((dk < np.quantile(nat, 0.05)).mean()),
    }
    return out


def perq_path(pair: str, budget: str, arm: str) -> Path:
    return PERQ / f"{pair}__{budget}__{arm}.npz"


def save_perq(path: Path, pq: dict[str, np.ndarray], meta: dict | None = None) -> None:
    C.assert_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **pq, meta=json.dumps(meta or {}))


def load_perq(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))


# ------------------------------------------------------------------------------------------
def build_ctx(settings, name, src, tgt, kind, E, mans) -> PairCtx:
    return PairCtx(name, src, tgt, kind, E, mans[kind], C.load_native_nn(kind, tgt), C.load_native_nn(kind, src),
                   C.load_target_map(settings, tgt), settings)


def train_pairs(ctx: PairCtx, budget: str, shuffled: bool, settings) -> tuple[np.ndarray, np.ndarray]:
    pos = C.budget_positions(ctx.man, budget)
    X = ctx.Xs["ref"][pos]
    Y = ctx.Ys["ref"][pos]
    if shuffled:
        Y = Y[np.random.default_rng(int(settings["r2"]["t1"]["shuffle_seed"])).permutation(len(Y))]
    return X, Y


def run_closed_forms(ctx: PairCtx, budget: str, settings, n_boot: int, cache: dict) -> dict[str, Any]:
    cfg = settings["r2"]["t1"]
    res = {}
    need = [a for a in ("whitened-procrustes", "ridge-rescaled", "ctrl-random-rot") if not perq_path(ctx.name, budget, a).exists()]
    key = (ctx.name, budget, False)
    if need or key not in cache:
        X, Y = train_pairs(ctx, budget, False, settings)
        M = moments(X, Y)
        del X, Y
        ridge = ridge_from_moments(M, ctx.Xs["val"], ctx.Ys["val"], list(cfg["ridge_alphas"]))
        cache[key] = ridge
        models = {"whitened-procrustes": whitened_from_moments(M, float(cfg["whitened_eps"])), "ridge-rescaled": ridge,
                  "ctrl-random-rot": random_rot_model(M, int(cfg["random_rot_seed"]))}
        for arm in need:
            m = models[arm]
            fn = apply_ridge_rescaled if m["method"] == "ridge_rescaled" else apply_whitened_procrustes
            pq = score_dock(ctx, fn(ctx.Xs["query"], m), fn(ctx.Xg, m))
            save_perq(perq_path(ctx.name, budget, arm), pq, {"best_alpha": m.get("best_alpha")})
    for arm in ("whitened-procrustes", "ridge-rescaled", "ctrl-random-rot"):
        pq, meta = load_perq(perq_path(ctx.name, budget, arm))
        res[arm] = {"summary": summarize(pq, ctx, n_boot), "meta": meta}
    return res


def get_ridge(ctx, budget, shuffled, settings, cache):
    key = (ctx.name, budget, shuffled)
    if key not in cache:
        X, Y = train_pairs(ctx, budget, shuffled, settings)
        M = moments(X, Y)
        cache[key] = ridge_from_moments(M, ctx.Xs["val"], ctx.Ys["val"], list(settings["r2"]["t1"]["ridge_alphas"]))
    return cache[key]


def run_translator(ctx: PairCtx, budget: str, loss: str, seed: int, settings, probes, cache, *, shuffled=False,
                   tau_c=None, arm_name=None, save_ckpt=False) -> dict[str, Any]:
    cfg = settings["r2"]["t1"]
    arm = arm_name or f"translator-{loss}" + (f"-tau{tau_c}" if tau_c is not None else "") + f"-s{seed}"
    path = perq_path(ctx.name, budget, arm)
    if path.exists():
        pq, meta = load_perq(path)
        return {"pq": pq, "meta": meta}
    ridge = get_ridge(ctx, budget, shuffled, settings, cache)
    X, Y = train_pairs(ctx, budget, shuffled, settings)
    cent = None
    if loss == "centroid":
        cent = torch.from_numpy(ctx.cf).cuda().to(torch.bfloat16)
    model, meta = train_translator(X, Y, ctx.Xs["val"], probes[(ctx.kind, ctx.tgt)], ridge, loss, seed, cfg, budget,
                                   cent=cent, tau_c=tau_c)
    del X, Y
    # step-0 equality with ridge (checked on validation rows, fp32)
    meta["shuffled_pairs"] = bool(shuffled)
    meta["ridge_alpha"] = ridge["best_alpha"]
    pq = score_dock(ctx, dock_np(model, ctx.Xs["query"]), dock_np(model, ctx.Xg))
    save_perq(path, pq, meta)
    if save_ckpt:
        p = CKPT / f"{ctx.name}__{budget}__{arm}.pt"
        C.assert_writable(p); p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.half() for k, v in model.state_dict().items()}, p)
    del model
    torch.cuda.empty_cache()
    return {"pq": pq, "meta": meta}


def check_step0_equals_ridge(ctx, settings, cache) -> float:
    cfg = settings["r2"]["t1"]
    ridge = get_ridge(ctx, "25000", False, settings, cache)
    m = Translator(ctx.Xs["val"].shape[1], ctx.Ys["val"].shape[1], int(cfg["width"]), int(cfg["n_blocks"]), ridge).cuda()
    d = float(np.abs(dock_np(m, ctx.Xs["val"][:4096]) - apply_ridge_rescaled(ctx.Xs["val"][:4096], ridge)).max())
    if d > 1e-4:
        raise RuntimeError(f"HARD STOP: translator at step 0 differs from ridge by {d}")
    return d


# ------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "loss", "budgets", "map"], default="all")
    a = ap.parse_args()
    torch.set_num_threads(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = C.load_r2_settings()
    C.assert_constants(settings, EXPECTED, TAG)
    C.redirect_round1_leases()
    cfg = settings["r2"]["t1"]
    n_boot = int(settings["stats"]["query_n_boot"])
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    mans = {k: C.build_or_load_t1_manifest(k, settings) for k in ("fw", "m2")}
    C.log(TAG, "loading FineWeb encoders ...")
    E = C.load_fw_encoders(settings, ("qwen3", "jina", "nomic"))
    C.log(TAG, "loading MONET 2M encoders ...")
    E.update(C.load_m2_encoders(settings))
    C.log(TAG, f"loaded; {time.monotonic() - t_start:.0f}s")
    pairs = {p[0]: p for p in cfg["pairs"]}
    cache: dict = {}
    selftest = {}

    with C.gpu_lease("r2-t1-translators", "round 2 T1 translators (training + exact search + map placement)", vram_gb=24):
        probes = {}
        for kind, enc in {(p[3], p[2]) for p in cfg["pairs"]}:
            probes[(kind, enc)] = ValProbe(E[enc]["val"], int(cfg["val_k"]))
        ctxs = {}

        def ctx_of(name):
            if name not in ctxs:
                _, src, tgt, kind = pairs[name]
                ctxs[name] = build_ctx(settings, name, src, tgt, kind, E, mans)
            return ctxs[name]

        # self-tests: moment closed forms == round 1's fits; translator step 0 == ridge
        for name in cfg["loss_choice_pairs"]:
            c = ctx_of(name)
            pos = C.budget_positions(c.man, "25000")
            selftest[name] = self_test_closed_forms(c.Xs["ref"][pos], c.Ys["ref"][pos], c.Xs["val"], c.Ys["val"],
                                                    list(cfg["ridge_alphas"]), float(cfg["whitened_eps"]))
            selftest[name]["step0_minus_ridge_max_abs"] = check_step0_equals_ridge(c, settings, cache)
        C.log(TAG, f"self-tests passed: {selftest}")

        # ---------------- loss choice ----------------
        lc_path = OUT / "t1_loss_choice.json"
        if a.phase in ("all", "loss") and not lc_path.exists():
            b = cfg["loss_choice_budget"]
            lc = {"pairs": {}, "selftest": selftest}
            for name in cfg["loss_choice_pairs"]:
                c = ctx_of(name)
                runs = {}
                for loss in ("cos", "nce", "cos+nce"):
                    runs[loss] = [run_translator(c, b, loss, s, settings, probes, cache)["meta"] for s in cfg["seeds"]]
                taus = {}
                for tau in cfg["centroid_taus"]:
                    taus[str(tau)] = run_translator(c, b, "centroid", int(cfg["centroid_tau_seed"]), settings, probes, cache,
                                                    tau_c=float(tau))["meta"]
                tau_best = max(cfg["centroid_taus"], key=lambda t: taus[str(t)]["val_best"])
                runs["centroid"] = [taus[str(tau_best)]] + [
                    run_translator(c, b, "centroid", s, settings, probes, cache, tau_c=float(tau_best))["meta"]
                    for s in cfg["seeds"] if s != int(cfg["centroid_tau_seed"])]
                lc["pairs"][name] = {"runs": runs, "centroid_tau_scan": taus, "centroid_tau_chosen": tau_best,
                                     "seed_mean_val_gain": {l: float(np.mean([r["val_gain"] for r in rs])) for l, rs in runs.items()},
                                     "seed_spread_val_gain": {l: [float(min(r["val_gain"] for r in rs)), float(max(r["val_gain"] for r in rs))] for l, rs in runs.items()}}
            score = {l: float(np.mean([lc["pairs"][p]["seed_mean_val_gain"][l] for p in cfg["loss_choice_pairs"]])) for l in cfg["losses"]}
            chosen = max(cfg["losses"], key=lambda l: score[l])
            lc["mean_val_gain_over_pairs"] = score
            lc["chosen_loss"] = chosen
            C.write_result(lc_path, lc, settings, sha)
            C.log(TAG, f"loss choice: {score} -> {chosen}")
        lc = json.loads(lc_path.read_text())
        chosen = lc["chosen_loss"]
        if settings["r2"]["t1"].get("chosen_loss") != chosen:
            sets = [f"r2.t1.chosen_loss={json.dumps(chosen)}"]
            doc = copy.deepcopy(settings)
            doc["r2"]["t1"]["chosen_loss"] = chosen
            doc["r2"]["t1"]["chosen_loss_source"] = f"t1/t1_loss_choice.json (written under {lc['settings_sha256']})"
            C.write_r2_settings(doc, reason="T1 loss chosen by validation on qwen3_to_jina and siglip2_to_dino at 100K; frozen for all later T1/T2/T5 runs")
            settings, sha = C.load_r2_settings()
            C.assert_constants(settings, {**EXPECTED, "r2.t1.chosen_loss": chosen}, TAG)
            cfg = settings["r2"]["t1"]
        if a.phase == "loss":
            return 0

        # ---------------- budgets ----------------
        tau_for = {}
        res_path = OUT / "t1_budgets.json"
        if a.phase in ("all", "budgets"):
            out = {"chosen_loss": chosen, "pairs": {}, "selftest": selftest}
            for name in pairs:
                c = ctx_of(name)
                pr = {"src": c.src, "tgt": c.tgt, "kind": c.kind, "n_pairs_pool": int(len(c.man["pairs_order"])),
                      "n_gallery_only": int(len(c.man["gallery_only"])), "budgets": {}}
                if chosen == "centroid":
                    if name in lc["pairs"]:
                        tau_for[name] = float(lc["pairs"][name]["centroid_tau_chosen"])
                    else:
                        scan = {t: run_translator(c, cfg["rule_budget"], "centroid", int(cfg["centroid_tau_seed"]), settings, probes, cache, tau_c=float(t))["meta"]["val_best"] for t in cfg["centroid_taus"]}
                        tau_for[name] = float(max(scan, key=scan.get))
                    pr["centroid_tau"] = tau_for[name]
                tau = tau_for.get(name)
                for b in cfg["budgets"]:
                    C.check_wall(); C.check_disk(); C.check_kernel_journal()
                    C.log(TAG, f"{name} budget {b}")
                    br = run_closed_forms(c, b, settings, n_boot, cache)
                    seeds_pq, metas = [], []
                    for s in cfg["seeds"]:
                        r = run_translator(c, b, chosen, s, settings, probes, cache, tau_c=tau,
                                           save_ckpt=(b == "full"))
                        seeds_pq.append(r["pq"]); metas.append(r["meta"])
                    mean_pq = {k: np.mean([p[k] for p in seeds_pq], axis=0) for k in seeds_pq[0]}
                    br["translator"] = {"summary": summarize(mean_pq, c, n_boot), "seed_means": {
                        k: [float(p[k].mean()) for p in seeds_pq] for k in seeds_pq[0] if k[0] in "ABD"},
                        "seed_centroid_gap_median": [float(np.median(c.cos_native_gal - p["cos_dock_gal"])) for p in seeds_pq],
                        "train_meta": [{k: v for k, v in m.items() if k != "history"} for m in metas]}
                    if b in cfg["control_budgets"]:
                        r = run_translator(c, b, chosen, int(cfg["control_seed"]), settings, probes, cache, shuffled=True,
                                           tau_c=tau, arm_name=f"ctrl-shuffled-translator-s{cfg['control_seed']}")
                        br["ctrl-shuffled-translator"] = {"summary": summarize(r["pq"], c, n_boot),
                                                          "train_meta": {k: v for k, v in r["meta"].items() if k != "history"}}
                    pr["budgets"][b] = br
                    C.log(TAG, f"  A400: wp {br['whitened-procrustes']['summary']['A400']['mean']:.4f} ridge {br['ridge-rescaled']['summary']['A400']['mean']:.4f} "
                               f"tr {br['translator']['summary']['A400']['mean']:.4f}")
                # rules (computed here from per-query arrays; tables only format them)
                pr["rules"] = rules_for_pair(c, settings, chosen)
                out["pairs"][name] = pr
                C.write_result(res_path, out, settings, sha)  # incremental
            out["complete"] = True
            C.write_result(res_path, out, settings, sha)

        # ---------------- map stage ----------------
        if a.phase in ("all", "map"):
            run_map_stage(settings, sha, E, mans, pairs, ctx_of, chosen, n_boot)
    C.ledger({"step": "t1_process", "accounting": "step", "wall_h": round((time.monotonic() - t_start) / 3600, 4)})
    return 0


def _seed_arrays(pair, budget, chosen, seeds, key, tau=None):
    arrs = []
    for s in seeds:
        arm = f"translator-{chosen}" + (f"-tau{tau}" if tau is not None else "") + f"-s{s}"
        pq, _ = load_perq(perq_path(pair, budget, arm))
        arrs.append(pq[key])
    return arrs


def rules_for_pair(c: PairCtx, settings, chosen) -> dict[str, Any]:
    cfg = settings["r2"]["t1"]
    n_boot = int(settings["stats"]["query_n_boot"])
    rb = cfg["rule_budget"]
    thr1, thrB, thr2 = float(cfg["rule_t1_min_gain_pts"]), float(cfg["rule_t1_max_own400_loss_pts"]), float(cfg["rule_t2_min_gain_pts"])
    lc = json.loads((OUT / "t1_loss_choice.json").read_text())
    tau = None
    if chosen == "centroid":
        tau = float(lc["pairs"][c.name]["centroid_tau_chosen"]) if c.name in lc["pairs"] else None
        if tau is None:
            # tau chosen for this pair by the budget phase scan (recorded in its arm names)
            cands = sorted(PERQ.glob(f"{c.name}__{rb}__translator-centroid-tau*-s{cfg['seeds'][1]}.npz"))
            tau = float(cands[0].name.split("-tau")[1].split("-s")[0])

    def arm_arr(budget, arm, key):
        if arm == "translator":
            return np.mean(_seed_arrays(c.name, budget, chosen, cfg["seeds"], key, tau), axis=0)
        if arm == "ctrl-shuffled-translator":
            return load_perq(perq_path(c.name, budget, f"ctrl-shuffled-translator-s{cfg['control_seed']}"))[0][key]
        return load_perq(perq_path(c.name, budget, arm))[0][key]

    def t1_test(arm):
        A = arm_arr(rb, arm, "A400"); Aw = arm_arr(rb, "whitened-procrustes", "A400")
        B = arm_arr(rb, arm, "B400"); Bw = arm_arr(rb, "whitened-procrustes", "B400")
        dA = paired_bootstrap_diff_ci(100 * A, 100 * Aw, n_boot=n_boot, seed=4001)
        dB = paired_bootstrap_diff_ci(100 * B, 100 * Bw, n_boot=n_boot, seed=4002)
        row = {"gain_A400_pts": dA, "change_B400_pts": dB}
        ok = dA["diff_mean"] >= thr1 and dA["ci_low"] > 0 and dB["diff_mean"] >= -thrB
        if arm == "translator":
            sA = [100 * (x.mean() - Aw.mean()) for x in _seed_arrays(c.name, rb, chosen, cfg["seeds"], "A400", tau)]
            sB = [100 * (x.mean() - Bw.mean()) for x in _seed_arrays(c.name, rb, chosen, cfg["seeds"], "B400", tau)]
            row["seed_gain_A400_pts"] = sA; row["seed_change_B400_pts"] = sB
            ok = ok and min(sA) >= thr1 and min(sB) >= -thrB
        row["meets"] = bool(ok)
        return row

    def t2_test(arm):
        A_full = arm_arr("full", arm, "A400"); A_rb = arm_arr(rb, arm, "A400")
        d = paired_bootstrap_diff_ci(100 * A_full, 100 * A_rb, n_boot=n_boot, seed=4003)
        row = {"gain_full_vs_100k_A400_pts": d}
        ok = d["diff_mean"] >= thr2 and d["ci_low"] > 0
        if arm == "translator":
            sf = _seed_arrays(c.name, "full", chosen, cfg["seeds"], "A400", tau)
            s1 = _seed_arrays(c.name, rb, chosen, cfg["seeds"], "A400", tau)
            row["seed_gain_pts"] = [100 * (f.mean() - g.mean()) for f, g in zip(sf, s1)]
            ok = ok and min(row["seed_gain_pts"]) >= thr2
        row["meets"] = bool(ok)
        return row

    return {
        "T1": {"translator": t1_test("translator"),
               "baseline_ridge_rescaled (translator step 0)": t1_test("ridge-rescaled"),
               "ctrl-shuffled-translator": t1_test("ctrl-shuffled-translator"),
               "ctrl-random-rot": t1_test("ctrl-random-rot")},
        "T2": {"translator": t2_test("translator"), "ridge-rescaled": t2_test("ridge-rescaled"),
               "whitened-procrustes": t2_test("whitened-procrustes"),
               "ctrl-shuffled-translator": t2_test("ctrl-shuffled-translator")},
        "centroid_tau": tau,
    }


def run_map_stage(settings, sha, E, mans, pairs, ctx_of, chosen, n_boot):
    from experiments.plato_20261126.p1_docking import (
        apply_umeyama_3d, fit_umeyama_3d, place_vectors_on_frozen_map, score_3d_queries)
    cfg = settings["r2"]["t1"]
    r1s2 = json.loads((C.R1_ROOT / "p1" / "p1_stage2.json").read_text())
    path = OUT / "t1_map.json"
    out = {"chosen_loss": chosen, "pairs": {}}
    ks = list(cfg["ks"])
    bud = json.loads((OUT / "t1_budgets.json").read_text())
    for name, (_, src, tgt, kind) in pairs.items():
        C.check_wall(); C.check_kernel_journal()
        c = ctx_of(name)
        tm = c.tmap
        nn_t, nn_s = c.nn_t, c.nn_s
        rows = {}
        rows["native_A_map (round 2 rescored)"] = score_3d_queries(tm["pos_q"], tm["pos_ref"], nn_t, nn_s, ks=ks, n_boot=n_boot, seed=42)
        tau = bud["pairs"][name].get("centroid_tau")
        seed_sc = []
        for s in cfg["seeds"]:
            arm = f"translator-{chosen}" + (f"-tau{tau}" if tau is not None else "") + f"-s{s}"
            sd = torch.load(CKPT / f"{name}__full__{arm}.pt")
            ridge = {"W": np.zeros((c.Xs["query"].shape[1], c.Ys["query"].shape[1]), np.float32), "scale": 1.0,
                     "mu_src": np.zeros(c.Xs["query"].shape[1], np.float32), "mu_tgt": np.zeros(c.Ys["query"].shape[1], np.float32)}
            m = Translator(c.Xs["query"].shape[1], c.Ys["query"].shape[1], int(cfg["width"]), int(cfg["n_blocks"]), ridge).cuda()
            m.load_state_dict({k: v.float() for k, v in sd.items()})
            qd = dock_np(m, c.Xs["query"])
            pos, _, _ = place_vectors_on_frozen_map(qd, tm["c_fine"], tm["w_fine"], use_gpu=True)
            seed_sc.append(score_3d_queries(pos, tm["pos_ref"], nn_t, nn_s, ks=ks, n_boot=n_boot, seed=s))
            del m
        agg = copy.deepcopy(seed_sc[0])
        for tr in ("A_truth", "B_truth"):
            for kk in agg[tr]:
                vals = [float(r[tr][kk]["mean"]) for r in seed_sc]
                agg[tr][kk] = {"mean": float(np.mean(vals)), "seed_min": float(min(vals)), "seed_max": float(max(vals)),
                               "seed0_ci": [seed_sc[0][tr][kk]["ci_low"], seed_sc[0][tr][kk]["ci_high"]]}
        rows["translator-full (round 2)"] = agg
        r1p = r1s2["pairs"].get(name)
        if r1p is not None:
            for k_r1 in ("native_A_map", "whitened-procrustes", "native-B-procrustes3d"):
                rows[f"{k_r1} (round 1, p1_stage2.json)"] = r1p["methods"][k_r1]
        else:
            # round 1 had no stage-2 rows for this pair: round 1's recipes computed here
            pos25 = np.arange(int(settings["p1"]["primary_anchor_n"]))
            Xa, Ya = E[src]["anchor_100k"][pos25], E[tgt]["anchor_100k"][pos25]
            wp = fit_whitened_procrustes(Xa, Ya, eps=float(cfg["whitened_eps"]))
            pos, _, _ = place_vectors_on_frozen_map(apply_whitened_procrustes(E[src]["query"], wp), tm["c_fine"], tm["w_fine"], use_gpu=True)
            rows["whitened-procrustes 25K anchors (round 1 recipe, computed in round 2)"] = score_3d_queries(pos, tm["pos_ref"], nn_t, nn_s, ks=ks, n_boot=n_boot, seed=42)
            src_maps = {"jina": ["p1/frozen_jina1m_map"], "clip": [f"p1/native_clip_map_s{s}" for s in (42, 43, 44)],
                        "siglip2": [f"p1/native_siglip2_map_s{s}" for s in (42, 43, 44)]}[src]
            nat = []
            for sm in src_maps:
                d = C.R1_ROOT / sm
                bm = {f: np.load(d / f"{f}.f32.npy") for f in ("pos_anc", "pos_ref", "pos_q")}
                um = fit_umeyama_3d(bm["pos_anc"][pos25], tm["pos_anc"][pos25])
                nat.append(score_3d_queries(apply_umeyama_3d(bm["pos_q"], um), apply_umeyama_3d(bm["pos_ref"], um), nn_t, nn_s, ks=ks, n_boot=n_boot, seed=42))
            agg = copy.deepcopy(nat[0])
            for tr in ("A_truth", "B_truth"):
                for kk in agg[tr]:
                    vals = [float(r[tr][kk]["mean"]) for r in nat]
                    agg[tr][kk]["mean"] = float(np.mean(vals)); agg[tr][kk]["seed_min"] = float(min(vals)); agg[tr][kk]["seed_max"] = float(max(vals))
            agg["n_maps"] = len(nat)
            rows["native-B-procrustes3d (round 1 recipe, computed in round 2)"] = agg
        out["pairs"][name] = rows
        C.log(TAG, f"map {name}: translator A15 {rows['translator-full (round 2)']['A_truth']['k15']['mean']:.4f} native {rows['native_A_map (round 2 rescored)']['A_truth']['k15']['mean']:.4f}")
        C.write_result(path, out, settings, sha)
    out["complete"] = True
    C.write_result(path, out, settings, sha)


if __name__ == "__main__":
    raise SystemExit(main())
