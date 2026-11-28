"""Plato round 5, R1: replication of `keep-fine` (decision test; rule = round 3's U3, unchanged).

Configurations (plan R1):
  a  other direction: Jina onto the Qwen3 map and onto the Nomic map (round 1's native maps)
  b  map seed: Qwen3 and Nomic onto Jina maps of seeds 42 (round 1's frozen map), 43, 44
  c  more rows: Qwen3 onto a Jina map of every aligned FineWeb-500 row except the query rows
  d  new pair, new chunk length: 2M FineWeb-Edu 120-token rows; MiniLM, bge-small, Nomic, Jina
  e  twice in a row: Jina -> Qwen3 -> Nomic by two successive keep-fine swaps
Every configuration runs on frozen maps A of seeds 42, 43, 44 (worst seed decides; the plan's seed-42
reading is printed beside it). Arms and scores are round 3's / round 4's code, imported:
r3_u3.transfer_centroids, r3_u3.map_score, r3_u3.Rooms, r4_l1.place, r4_l1.chain.

  python r5_r1.py --configs a b ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402  (patches earlier writers first)
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126.r3_u3 import Rooms, map_score, summ, transfer_centroids  # noqa: E402
from experiments.plato_20261126 import r4_l1  # noqa: E402
from experiments.plato_20261126.p1_docking import _plato_gpu_emeans, _plato_cuml_umap, apply_umeyama_3d, fit_umeyama_3d  # noqa: E402
from experiments.plato_20261126.plato_metrics import faiss_exact_topk, l2_normalize  # noqa: E402

R.repatch_imported()
TAG = "r5_r1"
OUT = R.R5_ROOT / "r1"
MAPS = R.R5_ROOT / "maps"
FW120 = R.R5_ROOT / "fw120"
EXPECTED = {
    "r5.r1.ks": [15, 100, 400],
    "r5.r1.room_ks": [150, 2000],
    "r5.r1.native_seeds": [42, 43, 44],
    "r5.r1.a_map_seeds": [42, 43, 44],
    "r5.r1.shuffle_seed": 8128,
    "r5.r1.rule_min_ratio": 0.90,
    "r5.r1.rule_min_room_kept_150": 0.80,
    "r5.r1.rule_max_median_move_radii": 1.0,
    "r5.r1.rule_d_min_pairs": 5,
    "r5.r1.truth_k": 400,
    "r5.r1.map_builder.k_coarse": 2048,
    "r5.r1.map_builder.k_fine": 32768,
    "r5.r1.map_builder.emeans_epochs": 5,
    "r5.r1.map_builder.fine_seed_offset": 1000,
    "r5.r1.map_builder.chain_rfrac": 0.45,
    "r5.r1.map_builder.chain_K": 15,
    "r3.u3.shuffle_seed": 8128,
    "r4.l1.umap": {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "init": "spectral"},
    "p1.primary_anchor_n": 25000,
    "stats.query_n_boot": 1000,
}
_ROOMS: dict = {}
MAP_FILES = ("c_coarse", "w_coarse", "c_fine", "w_fine", "pos_ref", "pos_anc", "pos_q")


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
class Data:
    """One row set (fw1m, fwall or fw120): per encoder ref / query / anchor vectors, exact truth."""

    def __init__(self, kind: str, settings: dict):
        self.kind, self.settings = kind, settings
        self._E: dict[str, dict[str, np.ndarray]] = {}
        self._nn: dict[str, np.ndarray] = {}
        if kind == "fwall":
            sp = np.load(R.R1_ROOT / "p0" / "splits_fw500.npz")
            from experiments.plato_20261126.p0_audit import list_fw500_aligned_shards
            n_all = int(list_fw500_aligned_shards(settings)[-1]["end"])
            self.ref_idx = np.setdiff1d(np.arange(n_all, dtype=np.int64), sp["query"])
            self.query_idx = np.asarray(sp["query"], np.int64)
            self.anchor_pos = np.searchsorted(self.ref_idx, np.asarray(sp["anchor_25k"], np.int64))
            assert np.array_equal(self.ref_idx[self.anchor_pos], np.asarray(sp["anchor_25k"], np.int64))
            assert len(np.intersect1d(self.ref_idx, self.query_idx)) == 0, "map rows and query rows overlap"
        elif kind == "fw1m":
            sp = np.load(R.R1_ROOT / "p0" / "splits_fw500.npz")
            for a, b in (("ref", "query"), ("anchor_100k", "query"), ("anchor_100k", "ref")):
                assert len(np.intersect1d(sp[a], sp[b])) == 0, f"round 1 roles {a}/{b} overlap"
        elif kind == "fw120":
            z = np.load(FW120 / "selection.npz")
            for a, b in (("ref", "query"), ("anchor", "query"), ("anchor", "ref")):
                assert len(np.intersect1d(z[a], z[b])) == 0, f"fw120 roles {a}/{b} overlap"
            emb = json.loads((FW120 / "embed_results.json").read_text())
            if not emb["minilm_alignment_proof"]["passed"]:
                raise RuntimeError("HARD STOP: fw120 MiniLM alignment proof missing or failed")
            self.embed_info = emb

    def enc(self, e: str) -> dict[str, np.ndarray]:
        if e in self._E:
            return self._E[e]
        if self.kind == "fw1m":
            d = C2.load_fw_encoders(self.settings, (e,))[e]
            out = {"ref": d["ref"], "query": d["query"], "anchor": d["anchor_100k"]}
        elif self.kind == "fwall":
            from experiments.plato_20261126.p0_audit import gather_fw500_vectors, list_fw500_aligned_shards
            sh = list_fw500_aligned_shards(self.settings)
            ref = gather_fw500_vectors(sh, self.ref_idx, e)
            out = {"ref": ref, "query": gather_fw500_vectors(sh, self.query_idx, e), "anchor": ref[self.anchor_pos]}
        else:
            if e != "minilm" and e in self.embed_info.get("skipped", {}):
                raise RuntimeError(f"{e} was skipped at embedding time: {self.embed_info['skipped'][e]}")
            out = {}
            for r in ("ref", "query", "anchor"):
                p = FW120 / f"{e}_{r}.f16.npy"
                if not p.exists():
                    raise FileNotFoundError(f"fw120 embeddings missing: {p}")
                out[r] = l2_normalize(np.load(p).astype(np.float32))
        self._E[e] = out
        return out

    def drop(self, keep: tuple[str, ...]) -> None:
        for e in list(self._E):
            if e not in keep:
                del self._E[e]

    def truth(self, e: str, k: int) -> np.ndarray:
        if e in self._nn:
            return self._nn[e]
        if self.kind == "fw1m":
            nn = C2.load_native_nn("fw", e)
        else:
            p = OUT / "truth" / f"{self.kind}_{e}_top{k}.i32.npy"
            if p.exists():
                nn = np.load(p)
            else:
                E = self.enc(e)
                _, nn = faiss_exact_topk(E["query"], E["ref"], k=k, use_gpu=True)
                nn = nn.astype(np.int32)
                R.save_npy(p, nn)
        self._nn[e] = nn
        return nn


# ---------------------------------------------------------------------------------------------
# Maps (round 1's builder; chain through r4_l1.chain)
# ---------------------------------------------------------------------------------------------
def build_map(X_ref, X_anc, X_q, d: Path, seed: int, cfg: dict) -> dict[str, np.ndarray]:
    if all((d / f"{f}.npy").exists() for f in MAP_FILES):
        return {f: np.load(d / f"{f}.npy") for f in MAP_FILES}
    R.assert_writable(d); d.mkdir(parents=True, exist_ok=True)
    n = len(X_ref)
    k_c = min(int(cfg["k_coarse"]), max(64, n // 64))
    k_f = min(int(cfg["k_fine"]), max(k_c * 2, n // 16))
    t0 = time.monotonic()
    c_coarse = l2_normalize(_plato_gpu_emeans(X_ref, k_c, seed=seed, epochs=int(cfg["emeans_epochs"]), tag=f"{d.name}-cc"))
    c_fine = l2_normalize(_plato_gpu_emeans(X_ref, k_f, seed=seed + int(cfg["fine_seed_offset"]), epochs=int(cfg["emeans_epochs"]), tag=f"{d.name}-cf"))
    np.save(d / "c_coarse.npy", c_coarse)
    w_coarse = _plato_cuml_umap(d / "c_coarse.npy", d / "w_coarse.npy", seed=seed, n_neighbors=15, tag=d.name).astype(np.float64)
    w_fine = r4_l1.chain(c_fine, c_coarse, w_coarse, int(cfg["chain_K"]), float(cfg["chain_rfrac"]))
    out = {"c_coarse": c_coarse, "w_coarse": w_coarse, "c_fine": c_fine, "w_fine": w_fine,
           "pos_ref": r4_l1.place(X_ref, c_fine, w_fine), "pos_anc": r4_l1.place(X_anc, c_fine, w_fine), "pos_q": r4_l1.place(X_q, c_fine, w_fine)}
    for f, v in out.items():
        np.save(d / f"{f}.npy", v)
    R.log(TAG, f"built map {d.name} (n={n:,}, k_c={k_c}, k_f={k_f}) in {time.monotonic() - t0:.0f}s")
    return out


def round1_map(spec: str) -> dict[str, np.ndarray]:
    d = R.R1_ROOT / "p1" / spec
    out = {f: np.load(d / f"{f}.npy") for f in ("c_coarse", "w_coarse", "c_fine", "w_fine")}
    out.update({"pos_ref": np.load(d / "pos_ref.f32.npy"), "pos_q": np.load(d / "pos_q.f32.npy"), "pos_anc": np.load(d / "pos_anc.f32.npy")})
    return out


def get_map(D: Data, enc: str, seed: int, cfg: dict) -> dict[str, np.ndarray]:
    if D.kind == "fw1m":
        if enc == "jina" and seed == 42:
            return round1_map("frozen_jina1m_map")
        if enc in ("qwen3", "nomic"):
            return round1_map(f"native_{enc}_map_s{seed}")
        E = D.enc(enc)
        return build_map(E["ref"], E["anchor"], E["query"], MAPS / f"fw1m_{enc}_s{seed}", seed, cfg)
    E = D.enc(enc)
    return build_map(E["ref"], E["anchor"], E["query"], MAPS / f"{D.kind}_{enc}_s{seed}", seed, cfg)


# ---------------------------------------------------------------------------------------------
# One directed pair on one row set
# ---------------------------------------------------------------------------------------------
def run_pair(name, A, B, D: Data, settings, sha, out, n_boot, chain_to=None):
    cfg = settings["r5"]["r1"]
    mb = cfg["map_builder"]
    ks = [int(k) for k in cfg["ks"]]
    seeds = [int(s) for s in cfg["a_map_seeds"]]
    nseeds = [int(s) for s in cfg["native_seeds"]]
    anc_n = int(settings["p1"]["primary_anchor_n"])
    t0 = time.monotonic()
    EA, EB = D.enc(A), D.enc(B)
    XA, XB, QB = EA["ref"], EB["ref"], EB["query"]
    nnA, nnB = D.truth(A, int(cfg["truth_k"])), D.truth(B, int(cfg["truth_k"]))
    n_ref = len(XA)
    assert len(XB) == n_ref and len(QB) == len(nnB) == len(nnA)
    res = {"pair": name, "A": A, "B": B, "data": D.kind, "n_ref": n_ref, "n_query": int(len(QB)), "arms": {}, "per_seed": {}}
    natB = {s: get_map(D, B, s, mb) for s in nseeds}

    def record(arm, qpos, rpos, rooms=None, posA=None, extra=None):
        pqB = map_score(qpos, rpos, nnB, ks); pqA = map_score(qpos, rpos, nnA, ks)
        rec = {"B_truth": summ(pqB, n_boot), "A_truth": summ(pqA, n_boot), **(extra or {})}
        if rooms is not None:
            rec["stability"] = {str(K): r.stability(posA, rpos) for K, r in rooms.items()}
        res["arms"][arm] = rec
        R.log(TAG, f"{name} {arm}: B15 {100 * pqB['k15'].mean():.2f} B100 {100 * pqB['k100'].mean():.2f} A15 {100 * pqA['k15'].mean():.2f}"
              + (f" kept150 {rec['stability']['150']['room_kept']:.3f} move {rec['stability']['150']['move_median_radii']:.2f}" if rooms else ""))
        out[name] = res
        R.write_result(OUT / "r1_results.json", out, settings, sha)
        return pqB

    for s in nseeds:
        record(f"native-s{s}", natB[s]["pos_q"], natB[s]["pos_ref"])
    for i, sA in enumerate(seeds):
        R.check_all(TAG)
        R.heartbeat("r5-r1")
        tmap = get_map(D, A, sA, mb)
        Cf = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
        Wf = np.asarray(tmap["w_fine"], np.float64)
        assert len(tmap["pos_ref"]) == n_ref and len(tmap["pos_q"]) == len(QB)
        posA = tmap["pos_ref"].astype(np.float64)
        k = len(Cf)
        ck = (D.kind, A, sA)
        if ck not in _ROOMS:  # membership and rooms depend only on map A and A's vectors: computed once per map
            _, m1 = faiss_exact_topk(XA, Cf, k=1, use_gpu=True)
            memb_ = m1[:, 0].astype(np.int64)
            _ROOMS[ck] = (memb_, {K: Rooms(Wf, np.bincount(memb_, minlength=k).astype(np.float64), int(K), posA) for K in cfg["room_ks"]})
        memb, rooms = _ROOMS[ck]
        res["per_seed"][str(sA)] = {"k_fine": k, "rooms": {str(K): {"empty_rooms": r.n_empty, "radius_median": float(np.nanmedian(r.radius))} for K, r in rooms.items()}}
        record(f"A-map-s{sA}", tmap["pos_q"], tmap["pos_ref"].astype(np.float32), rooms, posA)
        for s in nseeds:
            um = fit_umeyama_3d(natB[s]["pos_anc"][:anc_n], tmap["pos_anc"][:anc_n])
            record(f"native-aligned-s{s}@A{sA}", apply_umeyama_3d(natB[s]["pos_q"], um), apply_umeyama_3d(natB[s]["pos_ref"], um), rooms, posA)
        Cb, keep, cnt = transfer_centroids(memb, XB, k)
        Wk = Wf[keep]
        pr, pq_ = r4_l1.place(XB, Cb, Wk), r4_l1.place(QB, Cb, Wk)
        res["per_seed"][str(sA)]["keep_fine_info"] = {"centroids_kept": int(len(keep)), "centroids_empty": int(k - len(keep)), "members_median": float(np.median(cnt[keep]))}
        record(f"keep-fine@A{sA}", pq_, pr, rooms, posA)
        if i == 0:
            perm = np.random.default_rng(int(cfg["shuffle_seed"])).permutation(n_ref)
            Cs, keep_s, _ = transfer_centroids(memb[perm], XB, k)
            assert np.array_equal(keep_s, keep)
            record(f"ctrl-keep-fine@A{sA}", r4_l1.place(QB, Cs, Wk), r4_l1.place(XB, Cs, Wk), rooms, posA)
            del Cs
        if chain_to is not None:  # config e: second swap B -> C from the map as it stands after the first
            Cn_enc = D.enc(chain_to)
            XC, QC = Cn_enc["ref"], Cn_enc["query"]
            nnC = D.truth(chain_to, int(cfg["truth_k"]))
            _, m2 = faiss_exact_topk(XB, Cb, k=1, use_gpu=True)
            memb2 = m2[:, 0].astype(np.int64)
            Cc2, keep2, cnt2 = transfer_centroids(memb2, XC, len(Cb))
            W2 = Wk[keep2]
            pr2, pq2 = r4_l1.place(XC, Cc2, W2), r4_l1.place(QC, Cc2, W2)
            rooms_mid = {K: Rooms(Wk, np.bincount(memb2, minlength=len(Cb)).astype(np.float64), int(K), pr.astype(np.float64)) for K in cfg["room_ks"]}
            ch = res.setdefault("chain", {"C": chain_to, "arms": {}})
            pC = map_score(pq2, pr2, nnC, ks)
            ch["arms"][f"twice@A{sA}"] = {
                "C_truth": summ(pC, n_boot), "stability_vs_A": {str(K): r.stability(posA, pr2) for K, r in rooms.items()},
                "stability_vs_mid": {str(K): r.stability(pr.astype(np.float64), pr2) for K, r in rooms_mid.items()},
                "membership_changed_share": float((memb2 != memb).mean()),
                "centroids_kept": int(len(keep2)), "centroids_kept_step1": int(len(keep))}
            R.log(TAG, f"{name}->{chain_to} twice@A{sA}: C15 {100 * pC['k15'].mean():.2f} C100 {100 * pC['k100'].mean():.2f} "
                  f"kept150 vs A {ch['arms'][f'twice@A{sA}']['stability_vs_A']['150']['room_kept']:.3f}")
            out[name] = res
            R.write_result(OUT / "r1_results.json", out, settings, sha)
        del Cb
    res["wall_s"] = round(time.monotonic() - t0, 1)
    out[name] = res
    R.write_result(OUT / "r1_results.json", out, settings, sha)


def rules(out, settings) -> dict:
    cfg = settings["r5"]["r1"]
    seeds, nseeds = cfg["a_map_seeds"], cfg["native_seeds"]
    rr = {}
    for name, res in out.items():
        if not isinstance(res, dict) or "arms" not in res or "wall_s" not in res:
            continue
        arms = res["arms"]
        nat = {k: max(arms[f"native-s{s}"]["B_truth"][k]["mean"] for s in nseeds) for k in ("k15", "k100", "k400")}

        def line(a):
            r15 = arms[a]["B_truth"]["k15"]["mean"] / nat["k15"]; r100 = arms[a]["B_truth"]["k100"]["mean"] / nat["k100"]
            st = arms[a]["stability"]["150"]
            q = r15 >= cfg["rule_min_ratio"] and r100 >= cfg["rule_min_ratio"]
            s = st["room_kept"] >= cfg["rule_min_room_kept_150"] and st["move_median_radii"] < cfg["rule_max_median_move_radii"]
            return {"ratio15": r15, "ratio100": r100, "ratio400": arms[a]["B_truth"]["k400"]["mean"] / nat["k400"],
                    "room_kept150": st["room_kept"], "room_kept2000": arms[a]["stability"]["2000"]["room_kept"],
                    "move_median": st["move_median_radii"], "quality": bool(q), "stability": bool(s), "meets": bool(q and s),
                    "clauses": {"ratio15": bool(r15 >= cfg["rule_min_ratio"]), "ratio100": bool(r100 >= cfg["rule_min_ratio"]),
                                "room_kept": bool(st["room_kept"] >= cfg["rule_min_room_kept_150"]),
                                "move": bool(st["move_median_radii"] < cfg["rule_max_median_move_radii"])}}

        per = {str(s): line(f"keep-fine@A{s}") for s in seeds if f"keep-fine@A{s}" in arms}
        worst = {"ratio15": min(p["ratio15"] for p in per.values()), "ratio100": min(p["ratio100"] for p in per.values()),
                 "room_kept150": min(p["room_kept150"] for p in per.values()), "move_median": max(p["move_median"] for p in per.values())}
        ctrl_key = next(a for a in arms if a.startswith("ctrl-keep-fine@A"))
        ctrl = line(ctrl_key)
        nal = {a: line(a) for a in arms if a.startswith("native-aligned-")}
        amap = {a: line(a) for a in arms if a.startswith("A-map-s")}
        rec = {"native_denominator": nat, "per_seed": per, "worst": worst,
               "meets": bool(len(per) == len(seeds) and all(p["meets"] for p in per.values())),
               "meets_seed42_only": bool(per.get("42", {}).get("meets", False)),
               "missed_clauses": sorted({c for p in per.values() for c, ok in p["clauses"].items() if not ok}),
               "control": ctrl, "control_fails": not ctrl["meets"], "control_fails_quality": not ctrl["quality"],
               "native_aligned_fails_stability": bool(all(not v["stability"] for v in nal.values())),
               "native_aligned_fails": bool(all(not v["meets"] for v in nal.values())),
               "a_map_fails": bool(all(not v["meets"] for v in amap.values())), "a_map": amap}
        if "chain" in res:
            C = res["chain"]["C"]
            natC = {k: max(out[f"{C}_onto_{res['A']}"]["arms"][f"native-s{s}"]["B_truth"][k]["mean"] for s in nseeds) for k in ("k15", "k100")} \
                if f"{C}_onto_{res['A']}" in out else None
            if natC:
                ch = {}
                for a, v in res["chain"]["arms"].items():
                    st = v["stability_vs_A"]["150"]
                    r15 = v["C_truth"]["k15"]["mean"] / natC["k15"]; r100 = v["C_truth"]["k100"]["mean"] / natC["k100"]
                    ch[a] = {"ratio15": r15, "ratio100": r100, "room_kept150_vs_A": st["room_kept"], "move_median_vs_A": st["move_median_radii"],
                             "room_kept150_vs_mid": v["stability_vs_mid"]["150"]["room_kept"],
                             "membership_changed_share": v["membership_changed_share"],
                             "meets_lines": bool(r15 >= cfg["rule_min_ratio"] and r100 >= cfg["rule_min_ratio"]
                                                 and st["room_kept"] >= cfg["rule_min_room_kept_150"] and st["move_median_radii"] < cfg["rule_max_median_move_radii"])}
                rec["chain"] = {"C": C, "native_C_denominator": natC, "arms": ch, "meets_lines_all_seeds": bool(all(v["meets_lines"] for v in ch.values()))}
        rr[name] = rec
    return rr


CONFIG_PAIRS = {
    "a": [("jina_onto_qwen3", "qwen3", "jina", "fw1m", None), ("jina_onto_nomic", "nomic", "jina", "fw1m", None)],
    "b": [("qwen3_onto_jina", "jina", "qwen3", "fw1m", None), ("nomic_onto_jina", "jina", "nomic", "fw1m", None)],
    "c": [("qwen3_onto_jina_all", "jina", "qwen3", "fwall", None)],
    "d": [("bge_onto_minilm", "minilm", "bge", "fw120", None), ("minilm_onto_bge", "bge", "minilm", "fw120", None),
          ("nomic_onto_minilm", "minilm", "nomic", "fw120", None), ("jina_onto_minilm", "minilm", "jina", "fw120", None),
          ("minilm_onto_nomic", "nomic", "minilm", "fw120", None), ("minilm_onto_jina", "jina", "minilm", "fw120", None)],
    "e": [("qwen3_onto_jina_then_nomic", "jina", "qwen3", "fw1m", "nomic")],
}


def summary_rule(rr: dict, settings: dict) -> dict:
    cfg = settings["r5"]["r1"]
    cfgs = {k: [p[0] for p in v] for k, v in CONFIG_PAIRS.items()}
    have = lambda names: [n for n in names if n in rr]
    abc = have(cfgs["a"] + cfgs["b"] + cfgs["c"])
    d = have(cfgs["d"])
    complete = len(abc) == len(cfgs["a"] + cfgs["b"] + cfgs["c"]) and len(d) == len(cfgs["d"])
    abc_ok = all(rr[n]["meets"] for n in abc)
    d_pass = sum(rr[n]["meets"] for n in d)
    return {"complete": complete, "abc_all_meet": bool(abc_ok and len(abc) == len(cfgs["a"] + cfgs["b"] + cfgs["c"])),
            "abc_missed": [n for n in abc if not rr[n]["meets"]], "d_passes": int(d_pass), "d_tested": len(d),
            "d_missed": [n for n in d if not rr[n]["meets"]], "d_min_pairs": int(cfg["rule_d_min_pairs"]),
            "met": bool(complete and abc_ok and d_pass >= int(cfg["rule_d_min_pairs"])),
            "met_seed42_reading": bool(complete and all(rr[n]["meets_seed42_only"] for n in abc)
                                       and sum(rr[n]["meets_seed42_only"] for n in d) >= int(cfg["rule_d_min_pairs"])),
            "controls_all_fail": bool(all(rr[n]["control_fails"] for n in rr if n in abc + d)),
            "native_aligned_all_fail_stability": bool(all(rr[n]["native_aligned_fails_stability"] for n in rr if n in abc + d))}


def builder_reproduction(D: Data, settings, out):
    """Round 1's Jina 1M map (seed 42) rebuilt with this round's builder; scores side by side."""
    if "builder_check" in out:
        return
    cfg = settings["r5"]["r1"]
    E = D.enc("jina")
    m = build_map(E["ref"], E["anchor"], E["query"], MAPS / "fw1m_jina_s42_rebuild", 42, cfg["map_builder"])
    r1m = round1_map("frozen_jina1m_map")
    nn = D.truth("jina", 400)
    a, b = map_score(m["pos_q"], m["pos_ref"], nn, [15, 100]), map_score(r1m["pos_q"], r1m["pos_ref"], nn, [15, 100])
    out["builder_check"] = {"rebuilt_B15": float(100 * a["k15"].mean()), "round1_B15": float(100 * b["k15"].mean()),
                            "rebuilt_B100": float(100 * a["k100"].mean()), "round1_B100": float(100 * b["k100"].mean()),
                            "c_coarse_max_abs": float(np.abs(m["c_coarse"] - l2_normalize(r1m["c_coarse"].astype(np.float32))).max()),
                            "w_coarse_max_abs": float(np.abs(m["w_coarse"] - r1m["w_coarse"]).max())}
    R.log(TAG, "builder check", json.dumps(out["builder_check"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["a", "b", "c", "d", "e"])
    ap.add_argument("--pairs", nargs="*", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r5_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    n_boot = int(settings["stats"]["query_n_boot"])
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "r1_results.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    if out and out.get("settings_sha256") not in (None, sha):
        raise R.SettingsMismatchError(f"existing r1_results.json ran under {out.get('settings_sha256')}, now {sha}")
    for kk in ("settings_sha256", "settings_used", "timestamp_utc", "rules", "rule_r1", "complete"):
        out.pop(kk, None)
    t0 = time.monotonic()
    data: dict[str, Data] = {}
    with R.gpu_lease("r5-r1", "round 5 R1: keep-fine replication (maps, transfer, placement)", vram_gb=20):
        for c in a.configs:
            for name, A, B, kind, chain_to in CONFIG_PAIRS[c]:
                if a.pairs and name not in a.pairs:
                    continue
                if name in out and "wall_s" in out[name]:
                    continue
                for k in list(data):
                    if k != kind:
                        del data[k]
                for k in [k for k in _ROOMS if k[0] != kind]:
                    del _ROOMS[k]
                if kind not in data:
                    data[kind] = Data(kind, settings)
                D = data[kind]
                D.drop((A, B) + ((chain_to,) if chain_to else ()))
                if kind == "fw1m" and "builder_check" not in out:
                    builder_reproduction(D, settings, out)
                    D.drop((A, B) + ((chain_to,) if chain_to else ()))
                run_pair(name, A, B, D, settings, sha, out, n_boot, chain_to=chain_to)
    out["rules"] = rules(out, settings)
    out["rule_r1"] = summary_rule(out["rules"], settings)
    R.write_result(p, out, settings, sha)
    R.ledger({"step": f"r1_process:{','.join(a.configs)}", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    R.log(TAG, json.dumps(out["rule_r1"]))
    R.log(TAG, json.dumps({k: {"meets": v["meets"], "worst": v["worst"], "missed": v["missed_clauses"]} for k, v in out["rules"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
