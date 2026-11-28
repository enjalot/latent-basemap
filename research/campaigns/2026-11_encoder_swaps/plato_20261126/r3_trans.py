"""Round 3: caption -> DINOv2 translators with round 2's T5 recipe, persisted to disk.

`train_translator_r3` is round 2's `train_translator` loop (same model, optimiser, schedule,
evaluation, patience and best-checkpoint rule) with one addition used only by V2's augmented
arm: `x_aug`, a (n, P, d) array of precomputed prefix embeddings; each training row is replaced
with probability `aug_prob` by one of its P prefixes, drawn uniformly. With `x_aug=None` the loop
is round 2's exactly (checked by `assert_same_as_round2`).
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.plato_20261126 import r3_common as R
from experiments.plato_20261126 import r2_t1_translators as T

TAG = "r3_trans"


def train_translator_r3(Xtr, Ytr, Xv, probe, ridge, loss: str, seed: int, cfg: dict, budget: str,
                        x_aug: np.ndarray | None = None, aug_prob: float = 0.0,
                        max_steps_override: int | None = None, max_epochs_override: int | None = None):
    if x_aug is None:
        assert max_steps_override is None and max_epochs_override is None
        return T.train_translator(Xtr, Ytr, Xv, probe, ridge, loss, seed, cfg, budget)
    assert loss == "cos", "augmented arm uses the frozen cos loss only"
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in, d_out = Xtr.shape[1], Ytr.shape[1]
    model = T.Translator(d_in, d_out, int(cfg["width"]), int(cfg["n_blocks"]), ridge).cuda()
    Xg = torch.from_numpy(np.ascontiguousarray(Xtr, np.float16)).cuda()
    Ag = torch.from_numpy(np.ascontiguousarray(x_aug, np.float16)).cuda()
    Yg = torch.from_numpy(np.ascontiguousarray(Ytr, np.float16)).cuda()
    Xvg = torch.from_numpy(np.ascontiguousarray(Xv, np.float32)).cuda()
    R.gpu_free_guard(f"aug translator s{seed} after staging")
    n = len(Xg)
    P = Ag.shape[1]
    bs = int(cfg["batch_size"])
    spe = max(1, n // bs)
    max_steps = int(min(int(cfg["max_steps"]), int(cfg["max_epochs"][budget]) * spe))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
    gen_aug = torch.Generator(device="cuda"); gen_aug.manual_seed(seed + 7919)

    def _val() -> float:
        model.eval()
        with torch.no_grad():
            Pv = torch.cat([model(Xvg[a:a + 8192]) for a in range(0, len(Xvg), 8192)])
        model.train()
        return probe.score(Pv)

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
            use = torch.rand(len(idx), device="cuda", generator=gen_aug) < float(aug_prob)
            j = torch.randint(0, P, (len(idx),), device="cuda", generator=gen_aug)
            xb = torch.where(use[:, None], Ag[idx, j], Xg[idx]).float()
            yb = F.normalize(Yg[idx].float(), dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(xb).float()
                L = (1.0 - (p * yb).sum(1)).mean()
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
    del Xg, Yg, Xvg, Ag
    meta = {"loss": loss, "seed": seed, "budget": budget, "n_pairs": int(n), "steps": step, "max_steps": max_steps,
            "best_step": best_step, "val0": m0, "val_best": best, "val_gain": best - m0, "history": hist,
            "train_s": round(time.monotonic() - t0, 1), "aug_prob": float(aug_prob), "aug_prefixes": int(P),
            "stopped": "patience" if bad >= int(cfg["patience_evals"]) else "max_steps"}
    R.log(TAG, f"    trained aug-{loss} s{seed} n={n}: val {m0:.4f} -> {best:.4f} @ {best_step}/{step} ({meta['train_s']}s)")
    return model, meta


def train_with_stall_rule(train_fn, seed: int) -> tuple[Any, dict, list[dict]]:
    """Run `train_fn(seed)`; if the best checkpoint is step 0 (a stall), record it and rerun once
    with seed + 1000. Returns (model, meta, stall_records)."""
    stalls = []
    m, meta = train_fn(seed)
    if int(meta["best_step"]) == 0:
        stalls.append({"seed": seed, "val0": meta["val0"], "steps": meta["steps"],
                       "cause": "best checkpoint is the ridge start (step 0): no evaluation after training improved the validation probe; rerun once with seed + 1000"})
        R.log(TAG, f"STALL seed {seed}: rerunning once with seed {seed + 1000}")
        del m
        m, meta = train_fn(seed + 1000)
        meta["rerun_of_stalled_seed"] = seed
        if int(meta["best_step"]) == 0:
            stalls.append({"seed": seed + 1000, "cause": "rerun also stalled; kept as is (ridge-equivalent)"})
    return m, meta, stalls


def save_translator(path: Path, model, ridge: dict, meta: dict) -> None:
    R.assert_writable(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "ridge": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ridge.items()},
                "meta": {k: v for k, v in meta.items() if k != "history"}, "history": meta.get("history")}, path)


def load_translator(path: Path, cfg: dict, d_in: int, d_out: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ridge = {k: (np.asarray(v, np.float32) if isinstance(v, list) else v) for k, v in ck["ridge"].items()}
    m = T.Translator(d_in, d_out, int(cfg["width"]), int(cfg["n_blocks"]), ridge)
    m.load_state_dict(ck["state_dict"])
    return m.cuda().eval(), ck["meta"]
