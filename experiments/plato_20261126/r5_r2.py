"""Plato round 5, R2: can a `keep-fine` outcome be predicted from cheap numbers? (measurement)

For every directed pair tried in rounds 3 to 5 (text and vision), on the rows the swap ran on:
  nbr15      raw neighbour agreement at 15: mean over the queries of |top15_A ∩ top15_B| / 15
  nbr1pct    the same at 1% of the reference pool (k = n_ref / 100)
  ami_ratio  round 1 P2's ratio at K = 32,768: mean cross-encoder AMI (2x2 seeds) of e-means
             partitions over the mean same-encoder AMI of two seeds (seed ceiling)
  cka        linear CKA of the two encoders' vectors on 100,000 reference rows
Beside them the `keep-fine` outcome (worst A seed): ratios at 15/100, rows kept at 150 rooms, pass.
All three numbers are symmetric in A and B; a pair that passes one way and misses the other cannot
be separated by any of them, and the table says so.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126 import p2_scale_horizon as P2  # noqa: E402
from experiments.plato_20261126.p1_docking import _plato_gpu_emeans  # noqa: E402
from experiments.plato_20261126.plato_metrics import faiss_exact_topk, l2_normalize, mknn_per_query  # noqa: E402
from experiments.plato_20261126.r5_r1 import Data  # noqa: E402

R.repatch_imported()
TAG = "r5_r2"
OUT = R.R5_ROOT / "r2"
EXPECTED = {
    "r5.r2.neighbor_k": 15,
    "r5.r2.neighbor_frac_pool": 0.01,
    "r5.r2.ami_k": 32768,
    "r5.r2.ami_seeds": [42, 43],
    "r5.r2.emeans_epochs": 5,
    "r5.r2.cka_n": 100000,
    "r5.r2.cka_seed": 0,
}
# undirected pairs on their row sets; directed outcomes attached below
PAIRS = [
    ("fw1m", "jina", "qwen3"), ("fw1m", "jina", "nomic"), ("fwall", "jina", "qwen3"),
    ("fw120", "minilm", "bge"), ("fw120", "minilm", "nomic"), ("fw120", "minilm", "jina"),
    ("m2", "siglip2", "clip"), ("m2", "dino", "siglip2"), ("m2", "dino", "clip"),
]
DIRECTED = {  # name -> (row set, A = map encoder, B = arriving encoder, source of the outcome)
    "qwen3_onto_jina": ("fw1m", "jina", "qwen3", "r5 R1 b"), "nomic_onto_jina": ("fw1m", "jina", "nomic", "r5 R1 b"),
    "jina_onto_qwen3": ("fw1m", "qwen3", "jina", "r5 R1 a"), "jina_onto_nomic": ("fw1m", "nomic", "jina", "r5 R1 a"),
    "qwen3_onto_jina_all": ("fwall", "jina", "qwen3", "r5 R1 c"),
    "bge_onto_minilm": ("fw120", "minilm", "bge", "r5 R1 d"), "minilm_onto_bge": ("fw120", "bge", "minilm", "r5 R1 d"),
    "nomic_onto_minilm": ("fw120", "minilm", "nomic", "r5 R1 d"), "jina_onto_minilm": ("fw120", "minilm", "jina", "r5 R1 d"),
    "minilm_onto_nomic": ("fw120", "nomic", "minilm", "r5 R1 d"), "minilm_onto_jina": ("fw120", "jina", "minilm", "r5 R1 d"),
    "clip_onto_siglip2": ("m2", "siglip2", "clip", "r3 U3 / r4 L1"), "siglip2_onto_dino": ("m2", "dino", "siglip2", "r3 U3 / r4 L1"),
    "clip_onto_dino": ("m2", "dino", "clip", "r3 U3 / r4 L1"),
}


class M2Data:
    kind = "m2"

    def __init__(self, settings):
        self.E = C2.load_m2_encoders(settings)

    def enc(self, e):
        return {"ref": self.E[e]["ref"], "query": self.E[e]["query"]}

    def truth(self, e, k):
        return C2.load_native_nn("m2", e)


def _ami_job(args):
    from threadpoolctl import threadpool_limits
    a, b, seed = args
    with threadpool_limits(1):
        return P2.compute_ari_ami(a, b, seed=seed)


def labels(X, K, seed, ep):
    C = l2_normalize(_plato_gpu_emeans(X, K, seed=seed, epochs=ep, tag=f"r2-k{K}-s{seed}"))
    _, i = faiss_exact_topk(X, C, k=1, use_gpu=True)
    return i[:, 0].astype(np.int32)


def linear_cka(X, Y):
    X = torch.from_numpy(np.asarray(X, np.float64)).cuda(); Y = torch.from_numpy(np.asarray(Y, np.float64)).cuda()
    X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True)
    xy = torch.linalg.matrix_norm(X.T @ Y) ** 2
    xx = torch.linalg.matrix_norm(X.T @ X); yy = torch.linalg.matrix_norm(Y.T @ Y)
    return float(xy / (xx * yy))


def overlap(a, b):
    return float(np.mean([len(np.intersect1d(x, y, assume_unique=True)) / len(x) for x, y in zip(a, b)]))


def outcomes(settings):
    r1 = json.loads((R.R5_ROOT / "r1" / "r1_results.json").read_text())
    R.load_settings_by_sha(r1["settings_sha256"])
    u3 = json.loads((R.R3_ROOT / "u3" / "u3_results.json").read_text())
    out = {}
    for name, (kind, A, B, src) in DIRECTED.items():
        if src.startswith("r5"):
            rr = r1["rules"].get(name)
            if rr is None:
                out[name] = None
                continue
            w = rr["worst"]
            out[name] = {"ratio15": w["ratio15"], "ratio100": w["ratio100"], "room_kept150": w["room_kept150"], "move_median": w["move_median"],
                         "meets": rr["meets"], "source": src, "a_seeds": sorted(rr["per_seed"])}
        else:
            t = u3["rules"][name]["arms"]["transfer"]["per_seed"]["transfer"]
            out[name] = {"ratio15": t["ratio15"], "ratio100": t["ratio100"], "room_kept150": t["room_kept150"], "move_median": t["move_median"],
                         "meets": bool(t["meets"]), "source": src + " (one A map, round 1's)", "a_seeds": ["round 1 map"]}
    return out


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r5_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r5"]["r2"]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "r2_results.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc", "table", "separation", "outcomes"):
        res.pop(kk, None)
    res.setdefault("pairs", {})
    t0 = time.monotonic()
    K, ep = int(cfg["ami_k"]), int(cfg["emeans_epochs"])
    with R.gpu_lease("r5-r2", "round 5 R2: neighbour agreement, e-means partitions, CKA", vram_gb=16):
        cur = None
        for kind, A, B in PAIRS:
            key = f"{kind}:{A}|{B}"
            if key in res["pairs"]:
                continue
            R.check_all(TAG); R.heartbeat("r5-r2")
            if cur is None or cur.kind != kind:
                cur = None
                cur = M2Data(settings) if kind == "m2" else Data(kind, settings)
            if kind != "m2":
                cur.drop((A, B))
            EA, EB = cur.enc(A), cur.enc(B)
            n = len(EA["ref"])
            assert len(EB["ref"]) == n
            k15 = int(cfg["neighbor_k"]); kp = int(round(float(cfg["neighbor_frac_pool"]) * n))
            tA, tB = cur.truth(A, 400), cur.truth(B, 400)
            nbr15 = float(mknn_per_query(tA, tB, k15).mean())
            _, bigA = faiss_exact_topk(EA["query"], EA["ref"], k=kp, use_gpu=True, batch_size=256)
            _, bigB = faiss_exact_topk(EB["query"], EB["ref"], k=kp, use_gpu=True, batch_size=256)
            assert np.array_equal(bigA[:, :15], tA[:, :15]) or float(mknn_per_query(bigA, tA, 15).mean()) > 0.99, "top-k disagrees with saved truth"
            nbrp = overlap(bigA, bigB)
            del bigA, bigB
            lab = {(e, s): labels(cur.enc(e)["ref"], K, int(s), ep) for e in (A, B) for s in cfg["ami_seeds"]}
            s1, s2 = [int(s) for s in cfg["ami_seeds"]]
            jobs = {"sameA": (lab[(A, s1)], lab[(A, s2)], 1), "sameB": (lab[(B, s1)], lab[(B, s2)], 2)}
            for sa in (s1, s2):
                for sb in (s1, s2):
                    jobs[f"cross{sa}{sb}"] = (lab[(A, sa)], lab[(B, sb)], 7 + sa * 10 + sb)
            import concurrent.futures as cf
            import multiprocessing as mp
            with cf.ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as ex:
                am = dict(zip(jobs, ex.map(_ami_job, list(jobs.values()))))
            same = 0.5 * (am["sameA"]["ami"] + am["sameB"]["ami"])
            cross = float(np.mean([am[k]["ami"] for k in am if k.startswith("cross")]))
            rng = np.random.default_rng(int(cfg["cka_seed"]))
            sel = np.sort(rng.choice(n, size=min(int(cfg["cka_n"]), n), replace=False))
            cka = linear_cka(EA["ref"][sel], EB["ref"][sel])
            res["pairs"][key] = {"kind": kind, "A": A, "B": B, "n_ref": n, "n_query": int(len(tA)), "k_pool": kp,
                                 "nbr15": nbr15, "nbr1pct": nbrp, "ami_cross": cross, "ami_same_A": am["sameA"]["ami"],
                                 "ami_same_B": am["sameB"]["ami"], "ami_ratio": float(cross / max(same, 1e-12)),
                                 "ami_methods": sorted({v["ami_emi_method"] for v in am.values()}), "cka": cka}
            R.log(TAG, key, json.dumps(res["pairs"][key]))
            R.write_result(p, res, settings, sha)
            del lab
    oc = outcomes(settings)
    table = []
    for name, (kind, A, B, src) in DIRECTED.items():
        key = next((k for k in res["pairs"] if res["pairs"][k]["kind"] == kind and {res["pairs"][k]["A"], res["pairs"][k]["B"]} == {A, B}), None)
        if key is None or oc[name] is None:
            continue
        pr = res["pairs"][key]
        table.append({"name": name, "kind": kind, "A": A, "B": B, **{m: pr[m] for m in ("nbr15", "nbr1pct", "ami_ratio", "cka")}, "outcome": oc[name]})
    sep = {}
    for m in ("nbr15", "nbr1pct", "ami_ratio", "cka"):
        P = [r[m] for r in table if r["outcome"]["meets"]]; M = [r[m] for r in table if not r["outcome"]["meets"]]
        if P and M:
            g_hi = min(P) - max(M)  # passes above misses
            g_lo = min(M) - max(P)  # passes below misses
            sep[m] = {"n_pass": len(P), "n_miss": len(M), "min_pass": min(P), "max_pass": max(P), "min_miss": min(M), "max_miss": max(M),
                      "separates": bool(g_hi > 0 or g_lo > 0), "direction": "passes higher" if g_hi > 0 else ("passes lower" if g_lo > 0 else "overlap"),
                      "gap": float(max(g_hi, g_lo))}
        else:
            sep[m] = {"n_pass": len(P), "n_miss": len(M), "separates": None, "note": "needs at least one pass and one miss"}
    asym = [f"{r['A']}|{r['B']}@{r['kind']}" for r in table for s in table
            if r["kind"] == s["kind"] and r["A"] == s["B"] and r["B"] == s["A"] and r["outcome"]["meets"] and not s["outcome"]["meets"]]
    res["outcomes"] = oc
    res["table"] = table
    res["separation"] = sep
    res["asymmetric_pairs"] = sorted(set(asym))
    res["wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(p, res, settings, sha)
    R.log(TAG, json.dumps(sep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
