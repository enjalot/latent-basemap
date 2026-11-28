"""Plato round 2, T3 (one atlas for two encoders; rule A1) and T4 (text room ceiling; measurement).

T3: for each pair and K, candidates own-A, own-B (round 1's e-means fits, read-only), joint-w
(e-means on rows [sqrt(w) a, sqrt(1-w) b]), controls (joint-0.5 labels shuffled across rows, i.e.
a random partition with the same room sizes; own-B scored for A). Each candidate is scored for
each encoder E: in-room and six-room shares of E's true 15 nearest, as excess over the mass the
window covers; regret = 1 - excess / excess(own-E seed 42). AMI to own-E over the seed ceiling.
T4: round 1's room rule (AMI ratio and excess six-room containment) at K in {16384, 32768, 65536}
for Jina<->Qwen3 on 1.54M, via round 1's `run_rooms_for_pair` with a blockwise (identical)
six-room window so K = 65,536 does not need a K x K dense matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402
from experiments.plato_20261126 import p2_scale_horizon as P2  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "r2_rooms"
OUT = C.R2_ROOT / "t3"
OUT4 = C.R2_ROOT / "t4"
R1_ROOMS = C.R1_ROOT / "p2" / "rooms"

EXPECTED = {
    "r2.t3.room_ks": [150, 512, 1800, 8192],
    "r2.t3.weights": [0.3, 0.5, 0.7],
    "r2.t3.triangle_ks": [512, 1800],
    "r2.t3.joint_seed": 42,
    "r2.t3.own_seeds": [42, 43],
    "r2.t3.emeans_epochs": 10,
    "r2.t3.n_queries": 4096,
    "r2.t3.nn_k": 15,
    "r2.t3.window": 6,
    "r2.t3.rule_a1_max_six_regret": 0.10,
    "r2.t3.rule_a1_max_in_regret": 0.20,
    "r2.t4.room_ks": [16384, 32768, 65536],
    "r2.t4.seeds": [42, 43],
    "r2.t4.rule_ami_ratio_min": 0.70,
    "r2.t4.rule_excess_contain6_min": 0.75,
    "p2.room_seeds": [42, 43],
    "p2.emeans_epochs": 10,
    "p2.rule_ami_ratio_min": 0.70,
    "p2.rule_excess_contain6_min": 0.75,
    "p2.n_queries": 4096,
}

# ------------------------------------------------------------------------------------------
# Joint e-means worker (round 1's worker logic; rows are weighted concatenations).
# ------------------------------------------------------------------------------------------
_JOINT_WORKER = r'''
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from faiss.contrib.e_means import Emeans

spec = json.loads(Path(sys.argv[1]).read_text())
k, seed, epochs = int(spec["k"]), int(spec["seed"]), int(spec["epochs"])
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, float(spec["cap_gib"]) * 1024**3 / total))
torch.backends.cuda.matmul.allow_tf32 = False

def load_source(vs):
    if vs["mode"] == "npy":
        arr = np.load(vs["path"], mmap_mode="r")
        rs = vs.get("row_slice")
        s0, s1 = (int(rs[0]), int(rs[1])) if rs else (0, int(arr.shape[0]))
        mean = comps = None
        if vs.get("pca_path"):
            z = np.load(vs["pca_path"]); mean = np.ascontiguousarray(z["mean"], np.float32); comps = np.ascontiguousarray(z["components"], np.float32)
        def read_block(a, b):
            return np.asarray(arr[s0 + a: s0 + b], np.float32)
        def gather(rows):
            rows = np.asarray(rows, np.int64) + s0; o = np.argsort(rows)
            buf = np.empty((len(rows), int(arr.shape[1])), np.float32); buf[o] = np.asarray(arr[rows[o]], np.float32); return buf
        return s1 - s0, read_block, gather, mean, comps
    items, starts = [], [0]
    for it in vs["items"]:
        arr = np.load(it["path"], mmap_mode="r"); items.append((arr, int(it["n_rows"]))); starts.append(starts[-1] + int(it["n_rows"]))
    d = int(items[0][0].shape[1])
    def read_block(a, b):
        parts = []
        for (arr, _), s0, s1 in zip(items, starts[:-1], starts[1:]):
            lo, hi = max(a, s0), min(b, s1)
            if lo < hi: parts.append(np.asarray(arr[lo - s0: hi - s0], np.float32))
        return np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    def gather(rows):
        rows = np.asarray(rows, np.int64); out = np.empty((len(rows), d), np.float32)
        for (arr, _), s0, s1 in zip(items, starts[:-1], starts[1:]):
            m = (rows >= s0) & (rows < s1)
            if not m.any(): continue
            loc = rows[m] - s0; o = np.argsort(loc); tmp = np.empty((len(loc), d), np.float32); tmp[o] = np.asarray(arr[loc[o]], np.float32); out[m] = tmp
        return out
    return starts[-1], read_block, gather, None, None

srcs = []
for vs, w in zip(spec["vec_specs"], spec["weights"]):
    n_i, rb, ga, mean, comps = load_source(vs)
    mt = torch.from_numpy(mean).cuda() if mean is not None else None
    ct = torch.from_numpy(comps).cuda() if comps is not None else None
    srcs.append((n_i, rb, ga, mt, ct, float(w)))
n = srcs[0][0]
assert all(s[0] == n for s in srcs)

def post(x, mt, ct):
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()
    if mt is not None:
        t = (t - mt) @ ct
    return torch.nn.functional.normalize(t, dim=1, eps=1e-12)

def joint_rows(a, b=None, rows=None):
    parts = []
    for (_, rb, ga, mt, ct, w) in srcs:
        raw = rb(a, b) if rows is None else ga(rows)
        parts.append(post(raw, mt, ct) * (w ** 0.5))
    return torch.cat(parts, dim=1)

D = sum((s[4].shape[1] if s[4] is not None else int(srcs[i][1](0, 1).shape[1])) for i, s in enumerate(srcs))
em = Emeans(D, k, nepochs=epochs, seed=seed, spherical=True)
mode = spec["mode"]
print(f"[joint-worker] n={n} D={D} k={k} seed={seed} weights={spec['weights']} mode={mode}", flush=True)
B = 262144
if mode == "in_memory_gpu":
    Xt = torch.empty((n, D), dtype=torch.float32, device="cuda")
    for a in range(0, n, B):
        Xt[a:min(n, a + B)] = joint_rows(a, min(n, a + B))
    C, _ = em.train(Xt)
else:
    rng = np.random.default_rng(seed)
    init_idx = np.sort(rng.choice(n, k, replace=False))
    start = torch.cat([joint_rows(0, rows=init_idx[a:a + 65536]) for a in range(0, k, 65536)], 0)
    em.begin(n, start); del start
    BLOCK = 65536; nblk = (n + BLOCK - 1) // BLOCK
    rs = np.random.default_rng(seed + 7)
    Bb = int(em.recipe["batch_size"]); P = 1 << 18
    for e, nrows in enumerate(em.recipe["epoch_rows"]):
        print(f"[joint-worker] epoch {e} rows={nrows} t={time.time():.0f}", flush=True)
        fed = inb = 0; buf = []
        for j in rng.permutation(nblk):
            a = int(j) * BLOCK
            x = joint_rows(a, min(n, a + BLOCK))
            x = x[torch.from_numpy(rs.permutation(len(x))).cuda()]
            buf.append(x)
            while buf and fed < nrows:
                cur = torch.cat(buf) if len(buf) > 1 else buf[0]; buf = []
                take = min(Bb - inb, nrows - fed, len(cur), P)
                piece, rest = cur[:take], cur[take:]
                r = em.accumulate(piece); inb += take; fed += take
                if inb == Bb or fed == nrows:
                    em.update(r); inb = 0
                if len(rest): buf = [rest]
            if fed >= nrows: break
        em.end_epoch()
    C = em.finalize()
torch.cuda.synchronize()
Cn = torch.nn.functional.normalize(C.float(), dim=1)
labels = np.empty(n, np.int32)
for a in range(0, n, B):
    xb = Xt[a:min(n, a + B)] if mode == "in_memory_gpu" else joint_rows(a, min(n, a + B))
    for s in range(0, len(xb), 4096):
        labels[a + s: a + s + min(4096, len(xb) - s)] = torch.argmax(xb[s:s + 4096] @ Cn.T, dim=1).int().cpu().numpy()
Cnp = Cn.cpu().numpy().astype(np.float32)
assert np.isfinite(Cnp).all() and len(Cnp) == k
np.save(spec["out_centroids"] + ".tmp.npy", Cnp); Path(spec["out_centroids"] + ".tmp.npy").rename(spec["out_centroids"])
np.save(spec["out_labels"] + ".tmp.npy", labels); Path(spec["out_labels"] + ".tmp.npy").rename(spec["out_labels"])
print(f"[joint-worker] done peak_gib={torch.cuda.max_memory_allocated()/1024**3:.2f}", flush=True)
'''


def fit_joint(srcs: list[P2.VectorSource], weights: list[float], k: int, seed: int, tag: str, mode: str,
              epochs: int) -> tuple[np.ndarray, np.ndarray]:
    d = OUT / "joint"
    cp, lp = d / f"{tag}_k{k}_s{seed}.centroids.npy", d / f"{tag}_k{k}_s{seed}.labels.i32.npy"
    if cp.exists() and lp.exists():
        return np.load(cp), np.load(lp)
    C.assert_writable(cp); d.mkdir(parents=True, exist_ok=True)
    spec = {"k": k, "seed": seed, "epochs": epochs, "weights": weights, "mode": mode, "cap_gib": C.GPU_CAP_GIB,
            "vec_specs": [s.emeans_spec for s in srcs], "out_centroids": str(cp), "out_labels": str(lp)}
    sp = d / f"{tag}_k{k}_s{seed}.spec.json"
    sp.write_text(json.dumps(spec))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.monotonic()
    subprocess.run([str(P2.PY_EMEANS), "-c", _JOINT_WORKER, str(sp)], check=True, env=env)
    sp.unlink(missing_ok=True)
    C.log(TAG, f"joint {tag} K={k}: {time.monotonic() - t0:.1f}s")
    return np.load(cp), np.load(lp)


# ------------------------------------------------------------------------------------------
# Scoring helpers
# ------------------------------------------------------------------------------------------
def room_windows(centroids: np.ndarray, win: int) -> np.ndarray:
    """Each room plus its win-1 nearest rooms by centroid cosine (self first), exact on GPU.
    Same definition as round 1's compute_six_room_containment window."""
    ca = torch.from_numpy(np.ascontiguousarray(l2_normalize(centroids), np.float32)).cuda()
    k = len(ca)
    w = min(win, k)
    out = np.empty((k, w), np.int64)
    for a in range(0, k, 4096):
        s = ca[a:a + 4096] @ ca.T
        s[torch.arange(s.shape[0]), torch.arange(a, a + s.shape[0])] = float("inf")
        out[a:a + 4096] = torch.topk(s, w, dim=1, sorted=True).indices.cpu().numpy()
    del ca
    return out


def six_room_containment_blockwise(centroids_a, labels_a, query_idx, nn_a_k15, nn_b_k15, *, n_rooms_window=6,
                                   n_boot=1000, seed=42) -> dict[str, Any]:
    """Drop-in equal of round 1's compute_six_room_containment without the K x K dense matrix."""
    room_win = room_windows(centroids_a, n_rooms_window)
    return _contain_from_windows(room_win, labels_a, query_idx, nn_a_k15, nn_b_k15, n_boot=n_boot, seed=seed)


def _contain_from_windows(room_win, labels_a, query_idx, nn_a_k15, nn_b_k15, *, n_boot=1000, seed=42):
    labels_a = np.asarray(labels_a, np.int32)
    k_rooms = room_win.shape[0]
    room_mass = np.bincount(labels_a, minlength=k_rooms).astype(np.float64) / max(len(labels_a), 1)
    q_idx = np.asarray(query_idx, np.int64)
    q_win = room_win[labels_a[q_idx]]
    mass_per_q = room_mass[q_win].sum(axis=1)
    nb_rooms = labels_a[np.asarray(nn_b_k15, np.int64)]
    na_rooms = labels_a[np.asarray(nn_a_k15, np.int64)]
    cross_per_q = (nb_rooms[:, :, None] == q_win[:, None, :]).any(axis=2).mean(axis=1).astype(np.float64)
    native_per_q = (na_rooms[:, :, None] == q_win[:, None, :]).any(axis=2).mean(axis=1).astype(np.float64)
    cross_mean, native_mean, mass_mean = float(cross_per_q.mean()), float(native_per_q.mean()), float(mass_per_q.mean())
    denom = native_mean - mass_mean
    excess = float((cross_mean - mass_mean) / denom) if denom > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    n_q = len(q_idx)
    bi = rng.integers(0, n_q, size=(n_boot, n_q))
    b_cross, b_native, b_mass = cross_per_q[bi].mean(1), native_per_q[bi].mean(1), mass_per_q[bi].mean(1)
    b_ex = (b_cross - b_mass) / np.maximum(b_native - b_mass, 1e-12)
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"n_rooms_window": int(room_win.shape[1]), "n_queries": int(n_q),
            "cross_contain_6": cross_mean, "cross_contain_6_ci": pct(b_cross),
            "native_A_contain_6": native_mean, "native_A_contain_6_ci": pct(b_native),
            "mass_share_6": mass_mean, "mass_share_6_ci": pct(b_mass),
            "excess_contain_6": excess, "excess_contain_6_ci": pct(b_ex)}


def excess_scores(labels: np.ndarray, room_win: np.ndarray, q_idx: np.ndarray, nn15: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Share of E's true 15 nearest in the query's room (in-room) and in its six-room window,
    each minus the mass of rows that room / window holds (excess over chance), with bootstrap CIs."""
    labels = np.asarray(labels, np.int64)
    k = room_win.shape[0]
    mass = np.bincount(labels, minlength=k).astype(np.float64) / len(labels)
    qr = labels[q_idx]
    nr = labels[np.asarray(nn15, np.int64)]
    in_q = (nr == qr[:, None]).mean(1)
    in_m = mass[qr]
    win = room_win[qr]
    six_q = (nr[:, :, None] == win[:, None, :]).any(2).mean(1)
    six_m = mass[win].sum(1)
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, len(q_idx), size=(n_boot, len(q_idx)))
    out = {}
    for nm, v, m in (("in", in_q, in_m), ("six", six_q, six_m)):
        ex = v - m
        out[nm] = {"share": float(v.mean()), "mass": float(m.mean()), "excess": float(ex.mean()),
                   "excess_ci": [float(np.percentile(ex[bi].mean(1), 2.5)), float(np.percentile(ex[bi].mean(1), 97.5))],
                   "_perq_excess": ex}
    return out


def size_stats(labels: np.ndarray, k: int) -> dict[str, Any]:
    c = np.bincount(np.asarray(labels, np.int64), minlength=k).astype(np.float64)
    s = np.sort(c)[::-1]
    return {"n_rooms_nonempty": int((c > 0).sum()), "mean": float(c.mean()), "largest": int(s[0]),
            "largest_share": float(s[0] / c.sum()), "p99": float(np.percentile(c, 99)), "median": float(np.median(c)),
            "cv": float(c.std() / max(c.mean(), 1e-12)), "top1pct_rooms_row_share": float(s[: max(1, k // 100)].sum() / c.sum())}


# ------------------------------------------------------------------------------------------
def _sources(pair_id: str):
    specs = {s.pair_id: s for s in P2.build_pair_specs(C.R1_ROOT)}
    sa, sb, _ = specs[pair_id].build_sources(C.R1_ROOT)
    return sa, sb


def _tri_sources():
    sd, sc = _sources("monet2m_dino_clip")
    _, ss = _sources("monet2m_clip_siglip2")
    return {"dino": sd, "clip": sc, "siglip2": ss}


def own_centroids(src: P2.VectorSource, k: int, seed: int) -> np.ndarray:
    p = R1_ROOMS / f"{src.tag}_k{k}_s{seed}.npy"
    if not p.exists():
        raise FileNotFoundError(f"round 1 room fit missing (no refit in round 2): {p}")
    c = np.load(p)
    assert c.shape == (k, src.dim)
    return c.astype(np.float32)


def ami_over_ceiling(lab: np.ndarray, own42: np.ndarray, ceiling: float, seed: int) -> dict[str, Any]:
    r = P2.compute_ari_ami(lab, own42, seed=seed)
    return {"ami_to_own": r["ami"], "ami_method": r["ami_emi_method"], "ratio_to_seed_ceiling": float(r["ami"] / max(ceiling, 1e-12))}


def _ami_job(args):
    from threadpoolctl import threadpool_limits
    lab, ref, seed = args
    with threadpool_limits(1):
        return P2.compute_ari_ami(lab, ref, seed=seed)


def own_labels(src: P2.VectorSource, c: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Exact nearest-centroid labels of round 1's own fits, cached under round 2's directory."""
    p = OUT / "own_labels" / f"{src.tag}_k{k}_s{seed}.labels.i32.npy"
    if p.exists():
        lab = np.load(p)
        assert len(lab) == src.n_rows
        return lab
    lab = P2.assign_centroids_gpu(src, c)
    C.assert_writable(p); p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, lab)
    return lab


def parallel_ami(jobs: dict) -> dict:
    """AMI jobs (round 1's compute_ari_ami) in up to 10 single-threaded forked workers."""
    import concurrent.futures as cf
    import multiprocessing as mp
    keys = list(jobs)
    with cf.ProcessPoolExecutor(max_workers=min(10, max(1, len(keys))), mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(_ami_job, [jobs[k] for k in keys]))
    return dict(zip(keys, res))


def score_candidates(enc_names, srcs, nn15, q_idx, cands, own, ceil, n_boot, k) -> dict[str, Any]:
    """cands: name -> (labels, room_win). own: enc -> (labels42, win42, labels43, win43)."""
    res = {}
    jobs = {(cn, e): (lab, own[e][0], 7 + k) for cn, (lab, _) in cands.items() for e in enc_names
            if not cn.startswith("ctrl-random") and not cn.endswith("-s43") and cn != f"own-{e}"}
    jobs.update({("__ceil__", e): (own[e][0], own[e][2], 1) for e in enc_names if ceil.get(e) is None})
    amis = parallel_ami(jobs)
    for e in enc_names:
        if ceil.get(e) is None:
            ceil[e] = amis[("__ceil__", e)]["ami"]
    base = {e: excess_scores(own[e][0], own[e][1], q_idx, nn15[e], n_boot, 11) for e in enc_names}
    for cname, (lab, win) in cands.items():
        row = {"sizes": size_stats(lab, len(win))}
        for e in enc_names:
            sc = excess_scores(lab, win, q_idx, nn15[e], n_boot, 11)
            rg = {}
            for nm in ("in", "six"):
                bex = base[e][nm]["excess"]
                rg[nm] = float(1.0 - sc[nm]["excess"] / bex) if bex > 1e-12 else None
                # bootstrap of the regret ratio (paired over queries)
                rng = np.random.default_rng(123)
                bi = rng.integers(0, len(q_idx), size=(n_boot, len(q_idx)))
                rr = 1.0 - sc[nm]["_perq_excess"][bi].mean(1) / np.maximum(base[e][nm]["_perq_excess"][bi].mean(1), 1e-12)
                rg[nm + "_ci"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
            for nm in ("in", "six"):
                sc[nm].pop("_perq_excess")
            row[e] = {"scores": sc, "regret_in": rg["in"], "regret_in_ci": rg["in_ci"], "regret_six": rg["six"],
                      "regret_six_ci": rg["six_ci"]}
            if (cname, e) in amis:
                r = amis[(cname, e)]
                row[e]["ami"] = {"ami_to_own": r["ami"], "ami_method": r["ami_emi_method"], "ratio_to_seed_ceiling": float(r["ami"] / max(ceil[e], 1e-12))}
        res[cname] = row
    for e in enc_names:
        for nm in ("in", "six"):
            base[e][nm].pop("_perq_excess")
    return {"own_baseline": base, "candidates": res}


def a1_decision(per_k: dict[str, Any], encs: list[str], weights, thr_six, thr_in) -> dict[str, Any]:
    out = {"per_K": {}, "largest_K": None}
    for K, blk in sorted(per_k.items(), key=lambda kv: int(kv[0])):
        cands = blk["candidates"]
        passing = []
        for w in weights:
            cn = f"joint-w{w}"
            ok = all(cands[cn][e]["regret_six"] is not None and cands[cn][e]["regret_six"] <= thr_six
                     and cands[cn][e]["regret_in"] <= thr_in for e in encs)
            if ok:
                passing.append(w)
        ctrl = {}
        for cn in [c for c in cands if c.startswith("ctrl") or c.startswith("own-")]:
            ctrl[cn] = bool(all(cands[cn][e]["regret_six"] is not None and cands[cn][e]["regret_six"] <= thr_six
                                and cands[cn][e]["regret_in"] <= thr_in for e in encs))
        out["per_K"][K] = {"passing_w": passing, "meets": bool(passing), "other_candidates_meet": ctrl}
        if passing:
            out["largest_K"] = int(K)
    return out


def run_t3(settings, sha, n_boot):
    cfg = settings["r2"]["t3"]
    path = OUT / "t3_rooms.json"
    out = json.loads(path.read_text()) if path.exists() else {"pairs": {}}
    if out.get("settings_sha256") not in (None, sha):
        out = {"pairs": {}}  # never merge across hashes
    for pid, ea, eb in cfg["pairs"]:
        if pid in out["pairs"] and out["pairs"][pid].get("complete"):
            continue
        C.check_wall(); C.check_disk(); C.check_kernel_journal()
        sa, sb = _sources(pid)
        n = sa.n_rows
        rng = np.random.default_rng(int(cfg["query_seed"]))
        q_idx = np.sort(rng.choice(n, size=int(cfg["n_queries"]), replace=False)).astype(np.int64)
        full = np.arange(n, dtype=np.int64)
        nn15 = {ea: P2.exact_topk_streamed_gpu(sa, full, q_idx, k=int(cfg["nn_k"]), exclude_self=True),
                eb: P2.exact_topk_streamed_gpu(sb, full, q_idx, k=int(cfg["nn_k"]), exclude_self=True)}
        per_k = {}
        for K in cfg["room_ks"]:
            own, ceil, cands = {}, {}, {}
            for e, s in ((ea, sa), (eb, sb)):
                c42, c43 = own_centroids(s, K, 42), own_centroids(s, K, 43)
                l42, l43 = own_labels(s, c42, K, 42), own_labels(s, c43, K, 43)
                w42, w43 = room_windows(c42, int(cfg["window"])), room_windows(c43, int(cfg["window"]))
                own[e] = (l42, w42, l43, w43)
                ceil[e] = None
            cands[f"own-{ea}"] = (own[ea][0], own[ea][1])
            cands[f"own-{eb}"] = (own[eb][0], own[eb][1])
            cands[f"own-{ea}-s43"] = (own[ea][2], own[ea][3])
            cands[f"own-{eb}-s43"] = (own[eb][2], own[eb][3])
            for w in cfg["weights"]:
                cj, lj = fit_joint([sa, sb], [float(w), 1.0 - float(w)], K, int(cfg["joint_seed"]), f"{pid}_w{w}",
                                   "in_memory_gpu", int(cfg["emeans_epochs"]))
                cands[f"joint-w{w}"] = (lj, room_windows(cj, int(cfg["window"])))
            lj5, wj5 = cands["joint-w0.5"]
            perm = np.random.default_rng(int(cfg["random_partition_seed"]) + K).permutation(n)
            cands["ctrl-random-same-sizes"] = (lj5[perm], wj5)
            blk = score_candidates([ea, eb], {ea: sa, eb: sb}, nn15, q_idx, cands, own, ceil, n_boot, K)
            blk["seed_ceiling_ami"] = ceil
            blk["mean_room_size"] = n / K
            per_k[str(K)] = blk
            C.log(TAG, f"{pid} K={K}: " + ", ".join(
                f"{cn}: {ea} six {blk['candidates'][cn][ea]['regret_six']:.3f} in {blk['candidates'][cn][ea]['regret_in']:.3f} / "
                f"{eb} six {blk['candidates'][cn][eb]['regret_six']:.3f} in {blk['candidates'][cn][eb]['regret_in']:.3f}"
                for cn in blk["candidates"] if cn.startswith("joint") or cn.startswith("ctrl")))
        dec = a1_decision(per_k, [ea, eb], cfg["weights"], float(cfg["rule_a1_max_six_regret"]), float(cfg["rule_a1_max_in_regret"]))
        out["pairs"][pid] = {"enc_a": ea, "enc_b": eb, "N": int(n), "per_K": per_k, "decision_A1": dec, "complete": True}
        C.write_result(path, out, settings, sha)
    # triangle
    if "triangle" not in out or not out["triangle"].get("complete"):
        srcs = _tri_sources()
        encs = list(cfg["triangle_encoders"])
        n = srcs[encs[0]].n_rows
        rng = np.random.default_rng(int(cfg["query_seed"]))
        q_idx = np.sort(rng.choice(n, size=int(cfg["n_queries"]), replace=False)).astype(np.int64)
        full = np.arange(n, dtype=np.int64)
        nn15 = {e: P2.exact_topk_streamed_gpu(srcs[e], full, q_idx, k=int(cfg["nn_k"]), exclude_self=True) for e in encs}
        per_k = {}
        for K in cfg["triangle_ks"]:
            own, ceil = {}, {}
            for e in encs:
                c42, c43 = own_centroids(srcs[e], K, 42), own_centroids(srcs[e], K, 43)
                l42, l43 = own_labels(srcs[e], c42, K, 42), own_labels(srcs[e], c43, K, 43)
                own[e] = (l42, room_windows(c42, 6), l43, room_windows(c43, 6))
                ceil[e] = None
            cj, lj = fit_joint([srcs[e] for e in encs], [1.0 / 3] * 3, K, int(cfg["joint_seed"]), "monet2m_triangle_eq",
                               "in_memory_gpu", int(cfg["emeans_epochs"]))
            wj = room_windows(cj, 6)
            perm = np.random.default_rng(int(cfg["random_partition_seed"]) + K).permutation(n)
            cands = {"joint-equal": (lj, wj), "ctrl-random-same-sizes": (lj[perm], wj)}
            for e in encs:
                cands[f"own-{e}"] = (own[e][0], own[e][1])
            blk = score_candidates(encs, srcs, nn15, q_idx, cands, own, ceil, n_boot, K)
            jc = blk["candidates"]["joint-equal"]
            blk["a1_thresholds_applied_to_all_three"] = bool(all(
                jc[e]["regret_six"] <= float(cfg["rule_a1_max_six_regret"]) and jc[e]["regret_in"] <= float(cfg["rule_a1_max_in_regret"]) for e in encs))
            blk["seed_ceiling_ami"] = ceil
            per_k[str(K)] = blk
            C.log(TAG, f"triangle K={K}: " + ", ".join(f"{e} six {jc[e]['regret_six']:.3f} in {jc[e]['regret_in']:.3f}" for e in encs))
        out["triangle"] = {"encoders": encs, "N": int(n), "per_K": per_k, "complete": True}
        C.write_result(path, out, settings, sha)
    return out


def run_t3_confirm(settings, sha, n_boot):
    cfg = settings["r2"]["t3"]
    t3 = json.loads((OUT / "t3_rooms.json").read_text())
    pid = cfg["confirm19m_pair"]
    blk = t3["pairs"][pid]
    dec = blk["decision_A1"]
    if dec["largest_K"] is not None:
        K = int(dec["largest_K"])
        ws = dec["per_K"][str(K)]["passing_w"]
        cands = blk["per_K"][str(K)]["candidates"]
        w = min(ws, key=lambda w: max(cands[f"joint-w{w}"][e]["regret_six"] for e in (blk["enc_a"], blk["enc_b"])))
        why = "largest passing K, smallest max six-room regret among passing w"
    else:
        K = 150
        cands = blk["per_K"]["150"]["candidates"]
        w = min(cfg["weights"], key=lambda w: max(cands[f"joint-w{w}"][e]["regret_six"] for e in (blk["enc_a"], blk["enc_b"])))
        why = "no K passed at 2M: K=150 and the w with the smallest max six-room regret"
    specs = {s.pair_id: s for s in P2.build_pair_specs(C.R1_ROOT)}
    sa, sb, _ = specs["monet19m_dino_clip"].build_sources(C.R1_ROOT)
    n = sa.n_rows
    rng = np.random.default_rng(int(cfg["query_seed"]))
    q_idx = np.sort(rng.choice(n, size=int(cfg["n_queries"]), replace=False)).astype(np.int64)
    full = np.arange(n, dtype=np.int64)
    C.log(TAG, f"19.3M confirm K={K} w={w} ({why}); exact top-15 ...")
    nn15 = {"dino": P2.exact_topk_streamed_gpu(sa, full, q_idx, k=15, exclude_self=True),
            "clip": P2.exact_topk_streamed_gpu(sb, full, q_idx, k=15, exclude_self=True)}
    own, ceil = {}, {}
    for e, s in (("dino", sa), ("clip", sb)):
        c42, c43 = own_centroids(s, K, 42), own_centroids(s, K, 43)
        l42, l43 = own_labels(s, c42, K, 42), own_labels(s, c43, K, 43)
        own[e] = (l42, room_windows(c42, 6), l43, room_windows(c43, 6))
        ceil[e] = None
    cj, lj = fit_joint([sa, sb], [float(w), 1.0 - float(w)], K, int(cfg["joint_seed"]), f"monet19m_dino_clip_w{w}",
                       "streamed_blocks", int(cfg["emeans_epochs"]))
    perm = np.random.default_rng(int(cfg["random_partition_seed"]) + K).permutation(n)
    wj = room_windows(cj, 6)
    cands = {f"joint-w{w}": (lj, wj), "own-dino": (own["dino"][0], own["dino"][1]), "own-clip": (own["clip"][0], own["clip"][1]),
             "ctrl-random-same-sizes": (lj[perm], wj)}
    res = score_candidates(["dino", "clip"], {"dino": sa, "clip": sb}, nn15, q_idx, cands, own, ceil, n_boot, K)
    res["seed_ceiling_ami"] = ceil
    jc = res["candidates"][f"joint-w{w}"]
    res["a1_thresholds_met"] = bool(all(jc[e]["regret_six"] <= float(cfg["rule_a1_max_six_regret"]) and jc[e]["regret_in"] <= float(cfg["rule_a1_max_in_regret"]) for e in ("dino", "clip")))
    payload = {"pair": "monet19m_dino_clip", "N": int(n), "K": K, "w": w, "why": why, "emeans_path": "streamed_blocks (as round 1's 19.3M own fits)", **res}
    C.write_result(OUT / "t3_confirm19m.json", payload, settings, sha)
    C.log(TAG, f"19.3M confirm: dino six {jc['dino']['regret_six']:.3f} in {jc['dino']['regret_in']:.3f}; clip six {jc['clip']['regret_six']:.3f} in {jc['clip']['regret_in']:.3f}")


def run_t4(settings, sha):
    cfg = settings["r2"]["t4"]
    # sanity: blockwise containment equals round 1's dense function at K=8192 before patching it in
    specs = {s.pair_id: s for s in P2.build_pair_specs(C.R1_ROOT)}
    spec = specs[cfg["pair"]]
    sa, sb, _ = spec.build_sources(C.R1_ROOT)
    n = sa.n_rows
    rng = np.random.default_rng(42)
    q_idx = np.sort(rng.choice(n, size=4096, replace=False)).astype(np.int64)
    full = np.arange(n, dtype=np.int64)
    nn_a = P2.exact_topk_streamed_gpu(sa, full, q_idx, k=15, exclude_self=True)
    nn_b = P2.exact_topk_streamed_gpu(sb, full, q_idx, k=15, exclude_self=True)
    c = own_centroids(sa, 8192, 42)
    lab = P2.assign_centroids_gpu(sa, c)
    ref = P2.compute_six_room_containment(c, lab, q_idx, nn_a, nn_b, seed=42)
    new = six_room_containment_blockwise(c, lab, q_idx, nn_a, nn_b, seed=42)
    diff = max(abs(ref[k] - new[k]) for k in ("cross_contain_6", "native_A_contain_6", "mass_share_6", "excess_contain_6"))
    if diff > 1e-9:
        raise RuntimeError(f"HARD STOP: blockwise six-room containment differs from round 1's by {diff}")
    r1_row = [r for r in json.loads((C.R1_ROOT / "p2" / "p2_rooms.json").read_text())["pairs"][cfg["pair"]]["rooms"] if int(r["K"]) == 8192][0] \
        if isinstance(json.loads((C.R1_ROOT / "p2" / "p2_rooms.json").read_text()).get("pairs"), dict) else None
    P2.compute_six_room_containment = six_room_containment_blockwise
    P2.MACRO_ATLAS_AMI_RATIO_MIN = float(cfg["rule_ami_ratio_min"])
    P2.MACRO_ATLAS_EXCESS_CONTAIN_MIN = float(cfg["rule_excess_contain6_min"])
    assert P2.ROOM_SEEDS == list(cfg["seeds"])
    OUT4.mkdir(parents=True, exist_ok=True)
    res = P2.run_rooms_for_pair(spec, sa, sb, OUT4 / "rooms", list(cfg["room_ks"]))
    for row in res["rooms"]:
        row["mean_room_size"] = n / int(row["K"])
    res["blockwise_containment_check_K8192"] = {"max_abs_diff_vs_round1_function": diff, "round1_function": ref["excess_contain_6"]}
    res["round1_K8192_row_excess"] = (r1_row or {}).get("containment_6_B_in_A", {}).get("excess_contain_6") if r1_row else None
    C.write_result(OUT4 / "t4_rooms.json", res, settings, sha)
    C.log(TAG, f"T4 decision: {res['decision_macro_atlas']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["t3", "t3confirm", "t4"], required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = C.load_r2_settings()
    C.assert_constants(settings, EXPECTED, TAG)
    C.redirect_round1_leases()
    n_boot = int(settings["stats"]["query_n_boot"])
    t0 = time.monotonic()
    with C.gpu_lease(f"r2-{a.section}", f"round 2 {a.section} room fits and scoring", vram_gb=24):
        if a.section == "t3":
            run_t3(settings, sha, n_boot)
        elif a.section == "t3confirm":
            run_t3_confirm(settings, sha, n_boot)
        else:
            run_t4(settings, sha)
    C.ledger({"step": f"{a.section}_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
