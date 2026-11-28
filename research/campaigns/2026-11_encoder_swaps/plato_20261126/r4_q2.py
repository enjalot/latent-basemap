"""Plato round 4, Q2: a short list of destinations (decision test, rule Q2) on the frozen 19.3M map.

For every translated text vector (round 3's translators, loaded, not retrained):
  votes   rooms ranked by the summed cosine weights of the text vector's 50 nearest map rows
          (exact, all 19,334,153 rows) -- the pre-registered primary method for rule Q2
  dist    rooms ranked by distance from the landing point (the map's own placement) to room centers
  union   top-n of votes  U  top-n of dist (list length up to 2n; mean length reported)
Hit rates for the top 1, 3, 5 rooms at both room levels, for full captions (V1's plain and V2's
augmented translators), 5- and 10-word prefixes (augmented), room names (both translators).
Controls: shuffled-pair translator (full captions); the three largest rooms by mass. Baseline: ridge.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r4_common as R  # noqa: E402  (patches earlier writers first)
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126 import r3_trans as RT  # noqa: E402
from experiments.plato_20261126.r3_v1 import load_pairs  # noqa: E402
from experiments.plato_20261126.r3_v2 import load_world_names  # noqa: E402
from experiments.plato_20261126.r3_map19 import Map19, gallery_topk  # noqa: E402
from experiments.plato_20261126.plato_metrics import apply_ridge_rescaled, bootstrap_mean_ci, l2_normalize  # noqa: E402

TAG = "r4_q2"
OUT = R.R4_ROOT / "q2"
V1 = R.R3_ROOT / "v1"
V2 = R.R3_ROOT / "v2"
EXPECTED = {
    "r4.q2.vote_k": 50,
    "r4.q2.tops": [1, 3, 5],
    "r4.q2.levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
    "r4.q2.primary_method": "votes",
    "r4.q2.prefix_words": [5, 10],
    "r4.q2.rule_q2_top3_e150_min": 0.85,
    "r4.q2.rule_q2_top3_l2_min": 0.65,
    "r3.v1.room_levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
    "r3.v1.six_room_n_neighbors": 5,
    "r2.t1.seeds": [42, 43, 44],
    "r2.t1.control_seed": 42,
    "stats.query_n_boot": 1000,
}


def vote_rank(lab: np.ndarray, w: np.ndarray, n_top: int) -> np.ndarray:
    """Per query: rooms ranked by summed weight over its neighbor list (n, k) -> (n, n_top), -1 padded."""
    o = np.argsort(lab, axis=1, kind="stable")
    ls = np.take_along_axis(lab, o, 1); ws = np.take_along_axis(w.astype(np.float64), o, 1)
    cs = np.cumsum(ws, axis=1)
    # segment total stored at each segment's last element: cs[end] - cs[previous segment's end]
    end = np.ones_like(ls, bool); end[:, :-1] = ls[:, 1:] != ls[:, :-1]
    k = ls.shape[1]
    eidx = np.where(end, np.arange(k)[None, :], -1)
    ff = np.maximum.accumulate(eidx, axis=1)
    prev = np.full_like(ff, -1); prev[:, 1:] = ff[:, :-1]
    base = np.where(prev >= 0, np.take_along_axis(cs, np.maximum(prev, 0), 1), 0.0)
    tot = np.where(end, cs - base, -np.inf)
    top = np.argsort(-tot, axis=1, kind="stable")[:, :n_top]
    rooms = np.take_along_axis(ls, top, 1)
    valid = np.isfinite(np.take_along_axis(tot, top, 1))
    return np.where(valid, rooms, -1)


def dist_rank(pos: np.ndarray, centers: np.ndarray, n_top: int) -> np.ndarray:
    out = np.empty((len(pos), n_top), np.int64)
    C = torch.from_numpy(np.asarray(centers, np.float64)).cuda()
    for a in range(0, len(pos), 65536):
        P = torch.from_numpy(np.asarray(pos[a:a + 65536], np.float64)).cuda()
        d = torch.cdist(P, C)
        out[a:a + len(P)] = torch.topk(d, n_top, dim=1, largest=False).indices.cpu().numpy()
    return out


def hits(rank: np.ndarray, truth: np.ndarray, tops) -> dict[str, np.ndarray]:
    return {f"top{n}": (rank[:, :n] == truth[:, None]).any(1).astype(np.float32) for n in tops}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r4_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r4"]["q2"]
    cfg1 = settings["r2"]["t1"]
    n_boot = int(settings["stats"]["query_n_boot"])
    tops = [int(t) for t in cfg["tops"]]; nmax = max(tops)
    seeds = [int(s) for s in cfg1["seeds"]]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    dino, cap, pool_rows, tr, va, te = load_pairs(settings)
    M = Map19(settings["r3"]["v1"]["room_levels"], n_six=int(settings["r3"]["v1"]["six_room_n_neighbors"]))
    true_rows = M.map_positions(pool_rows[te])
    E = np.load(V2 / "qwen3_trunc_test.npz")
    names, wl2, wcnt = load_world_names(M.n)
    k2 = len(names)
    plural = {}
    for lv in M.labels:
        ct = np.zeros((k2, M.rooms[lv]["k"]), np.int64)
        np.add.at(ct, (wl2, M.labels[lv]), 1)
        plural[lv] = ct.argmax(1)
    texts = {"full": cap[te], "w5": l2_normalize(E["w5"].astype(np.float32)), "w10": l2_normalize(E["w10"].astype(np.float32)),
             "names": l2_normalize(E["names"].astype(np.float32))}
    assert len(texts["names"]) == k2
    out = {"n_heldout": int(len(te)), "n_names": k2, "arms": {}, "checks": {}}
    with R.gpu_lease("r4-q2", "round 4 Q2: translate, 50-NN over 19.3M rows, placement, room ranking", vram_gb=20):
        base = {s: RT.load_translator(V1 / "ckpt" / f"cap2dino_cos_s{s}.pt", cfg1, 1024, 768) for s in seeds}
        aug = {s: RT.load_translator(V2 / "ckpt" / f"cap2dino_cos_aug_s{s}.pt", cfg1, 1024, 768) for s in seeds}
        ctrl = RT.load_translator(V1 / "ckpt" / "cap2dino_cos_shuffled_s42.pt", cfg1, 1024, 768)[0]
        Q, spec = [], []  # spec: (arm, text kind)
        for s in seeds:
            D = T.dock_np(base[s][0], texts["full"])
            saved = np.load(V1 / f"docked_test_s{s}.npz")["v"].astype(np.float32)
            out["checks"][f"plain-s{s}_vs_v1_saved_max_abs"] = float(np.abs(D - saved).max())
            if out["checks"][f"plain-s{s}_vs_v1_saved_max_abs"] > 2e-3:
                raise RuntimeError(f"re-docked V1 translator s{s} does not reproduce V1's saved vectors")
            Q.append(D); spec.append((f"plain-s{s}", "full"))
            Q.append(T.dock_np(base[s][0], texts["names"])); spec.append((f"plain-s{s}", "names"))
            for k in ("full", "w5", "w10", "names"):
                Q.append(T.dock_np(aug[s][0], texts[k])); spec.append((f"aug-s{s}", k))
        Q.append(T.dock_np(ctrl, texts["full"])); spec.append(("ctrl-shuffled", "full"))
        ridge = torch.load(V1 / "ckpt" / "cap2dino_cos_s42.pt", map_location="cpu", weights_only=False)["ridge"]
        ridge = {k: (np.asarray(v, np.float32) if isinstance(v, list) else v) for k, v in ridge.items()}
        Q.append(l2_normalize(apply_ridge_rescaled(texts["full"], ridge).astype(np.float32))); spec.append(("ridge", "full"))
        del base, aug, ctrl
        torch.cuda.empty_cache()
        sizes = [len(q) for q in Q]
        Qall = np.concatenate(Q).astype(np.float32)
        del Q
        R.log(TAG, f"{len(Qall):,} text vectors; gallery 50-NN")
        sims, rows50 = gallery_topk(Qall, k=int(cfg["vote_k"]))
        R.save_npz(OUT / "gallery_top50.npz", sims=sims.astype(np.float16), rows=rows50.astype(np.int32), sizes=np.asarray(sizes))
        R.check_all(TAG)
        R.log(TAG, "placement")
        pos, _, _ = M.place(Qall)
        ranks = {}
        for lv in M.labels:
            vr = np.concatenate([vote_rank(M.labels[lv][rows50[a:a + 200000]], sims[a:a + 200000], nmax) for a in range(0, len(Qall), 200000)])
            dr = dist_rank(pos, M.rooms[lv]["center"], nmax)
            ranks[lv] = (vr, dr)
    # scoring (CPU)
    perq = {}
    off = np.cumsum([0] + sizes)
    for i, (arm, kind) in enumerate(spec):
        sl = slice(off[i], off[i + 1])
        key = f"{arm}|{kind}"
        rec = {}
        for lv in M.labels:
            truth = M.labels[lv][true_rows] if kind != "names" else plural[lv]
            vr, dr = ranks[lv][0][sl], ranks[lv][1][sl]
            for n in tops:
                hv = (vr[:, :n] == truth[:, None]).any(1); hd = (dr[:, :n] == truth[:, None]).any(1)
                rec[f"{lv}_votes_top{n}"] = hv.astype(np.float32)
                rec[f"{lv}_dist_top{n}"] = hd.astype(np.float32)
                rec[f"{lv}_union_top{n}"] = (hv | hd).astype(np.float32)
                ulen = np.array([len(set(a[:n]) | set(b[:n])) for a, b in zip(vr[:2000], dr[:2000])])
                rec[f"{lv}_union_top{n}_len_first2000"] = ulen.astype(np.float32)
        perq[key] = rec
        out["arms"][key] = {k: (bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) if "_len_" not in k else {"mean": float(v.mean())})
                            for k, v in rec.items()}
        R.log(TAG, f"{key}: " + ", ".join(f"{lv} votes top3 {100 * rec[f'{lv}_votes_top3'].mean():.2f}" for lv in M.labels))
    # mass control: the n largest rooms
    for kind in ("full", "names"):
        rec = {}
        for lv in M.labels:
            truth = M.labels[lv][true_rows] if kind != "names" else plural[lv]
            big = np.argsort(-M.rooms[lv]["count"], kind="stable")
            for n in tops:
                rec[f"{lv}_mass_top{n}"] = np.isin(truth, big[:n]).astype(np.float32)
        out["arms"][f"ctrl-largest-rooms|{kind}"] = {k: bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) for k, v in rec.items()}
    out["room_counts"] = {lv: int(M.rooms[lv]["k"]) for lv in M.labels}
    # rule Q2 (primary method: votes; full captions; both translators; every seed)
    lo150, lol2 = 100 * float(cfg["rule_q2_top3_e150_min"]), 100 * float(cfg["rule_q2_top3_l2_min"])

    def meets(key, method="votes"):
        a = out["arms"][key]
        e, l = a[f"e150_{method}_top3"]["mean"], a[f"l2_{method}_top3"]["mean"]
        return {"e150_top3": e, "l2_top3": l, "meets": bool(e >= lo150 and l >= lol2)}

    per = {f"{t}-s{s}": meets(f"{t}-s{s}|full") for t in ("plain", "aug") for s in seeds}
    mass = out["arms"]["ctrl-largest-rooms|full"]
    out["rule_q2"] = {
        "per_seed": per, "met": bool(all(v["meets"] for v in per.values())),
        "met_plain_only": bool(all(per[f"plain-s{s}"]["meets"] for s in seeds)),
        "met_aug_only": bool(all(per[f"aug-s{s}"]["meets"] for s in seeds)),
        "control_shuffled": meets("ctrl-shuffled|full"), "control_shuffled_fails": not meets("ctrl-shuffled|full")["meets"],
        "control_mass": {"e150_top3": mass["e150_mass_top3"]["mean"], "l2_top3": mass["l2_mass_top3"]["mean"],
                         "meets": bool(mass["e150_mass_top3"]["mean"] >= lo150 and mass["l2_mass_top3"]["mean"] >= lol2)},
        "baseline_ridge": meets("ridge|full"),
        "secondary_dist": {f"{t}-s{s}": meets(f"{t}-s{s}|full", "dist") for t in ("plain", "aug") for s in seeds},
        "secondary_union_note": "union lists are longer than three; reported against the lines without a rule",
        "prefixes_vs_lines": {f"aug-s{s}|{k}": meets(f"aug-s{s}|{k}") for s in seeds for k in ("w5", "w10")},
        "names_vs_lines": {f"{t}-s{s}|names": meets(f"{t}-s{s}|names") for t in ("plain", "aug") for s in seeds},
    }
    out["rule_q2"]["control_mass_fails"] = not out["rule_q2"]["control_mass"]["meets"]
    R.save_npz(OUT / "q2_perq.npz", **{f"{a}__{k}": v for a, d in perq.items() for k, v in d.items() if "_len_" not in k})
    out["wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(OUT / "q2_results.json", out, settings, sha)
    R.ledger({"step": "q2_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    R.log(TAG, json.dumps({"met": out["rule_q2"]["met"], "per": per}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
