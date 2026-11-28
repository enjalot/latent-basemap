"""Plato round 3, U3: replace the encoder, keep the layout (decision test).

Map A is round 1's frozen map; every reference and query row is re-embedded with encoder B.
  transfer          A's fine centroids keep their members (each reference row's nearest A fine
                    centroid in A's vectors) and their 3D positions; each centroid's vector is the
                    normalised mean of its members' B vectors; every row is placed with its B vector
                    among those centroids by the map's own rule. No training.
  transfer-refit-eN e-means in B's space started from the transferred centroids, N epochs, revival
                    off, three seeds; centroids keep their 3D positions; rows re-placed.
  ctrl-shuffled     transfer with the membership shuffled across rows (control: must fail quality)
  native-aligned    B's own round-1 map aligned to A's in 3D (round 1's native-B-procrustes3d:
                    Umeyama on the first 25,000 anchor rows), three seeds
  native            B's own round-1 map unaligned (quality ceiling; three seeds)
Scores: map score (share of true k nearest among the k nearest in 3D) for B's truth and A's truth;
stability against A's map: rooms are a mass-weighted 3D k-means of A's fine-centroid positions
(K = 150 and 2,000), a position's room is its nearest room center.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r3_common as R  # noqa: E402
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126.r2_t2_upgrade import knn3d  # noqa: E402
from experiments.plato_20261126.p1_docking import apply_umeyama_3d, fit_umeyama_3d, place_vectors_on_frozen_map  # noqa: E402
from experiments.plato_20261126.plato_metrics import bootstrap_mean_ci, faiss_exact_topk, l2_normalize, mknn_per_query  # noqa: E402

TAG = "r3_u3"
OUT = R.R3_ROOT / "u3"
PY_EMEANS = "/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python"
EXPECTED = {
    "r3.u3.refit_epochs": [1, 3, 10],
    "r3.u3.refit_seeds": [42, 43, 44],
    "r3.u3.refit_unused_threshold": 0.0,
    "r3.u3.shuffle_seed": 8128,
    "r3.u3.room_ks": [150, 2000],
    "r3.u3.ks": [15, 100, 400],
    "r3.u3.native_seeds": [42, 43, 44],
    "r3.u3.rule_u3_min_ratio": 0.90,
    "r3.u3.rule_u3_min_room_kept_150": 0.80,
    "r3.u3.rule_u3_max_median_move_radii": 1.0,
    "p1.primary_anchor_n": 25000,
    "stats.query_n_boot": 1000,
}


def native_map(enc: str, seed: int) -> dict[str, np.ndarray]:
    d = R.R1_ROOT / "p1" / f"native_{enc}_map_s{seed}"
    return {f: np.load(d / f"{f}.f32.npy") for f in ("pos_ref", "pos_q", "pos_anc")}


def map_score(qpos, rpos, truth, ks) -> dict[str, np.ndarray]:
    ids = knn3d(qpos, rpos, max(ks))
    return {f"k{k}": mknn_per_query(ids, truth, k).astype(np.float32) for k in ks}


class Rooms:
    def __init__(self, w_fine, mass, k, pos_ref_A, seed=0):
        from sklearn.cluster import KMeans
        from scipy.spatial import cKDTree
        keep = mass > 0
        km = KMeans(n_clusters=k, n_init=2, random_state=seed, max_iter=100).fit(np.asarray(w_fine[keep], np.float64), sample_weight=mass[keep])
        self.k = k
        self.center_cut = km.cluster_centers_
        self.tree = cKDTree(self.center_cut)
        self.before = self.room_of(pos_ref_A)
        cnt = np.bincount(self.before, minlength=k)
        self.n_empty = int((cnt == 0).sum())
        self.cen_before = self.group_mean(pos_ref_A)
        d = np.linalg.norm(pos_ref_A.astype(np.float64) - self.center_cut[self.before], axis=1)
        order = np.argsort(self.before, kind="stable"); b = np.searchsorted(self.before[order], np.arange(k + 1))
        self.radius = np.array([np.median(d[order[b[r]:b[r + 1]]]) if b[r + 1] > b[r] else np.nan for r in range(k)])
        self.nn5_before = self.nn5(self.cen_before)

    def room_of(self, pos):
        return self.tree.query(np.asarray(pos, np.float64), k=1, workers=12)[1].astype(np.int64)

    def group_mean(self, pos):
        cnt = np.bincount(self.before, minlength=self.k).astype(np.float64)
        out = np.zeros((self.k, 3))
        for dd in range(3):
            out[:, dd] = np.bincount(self.before, weights=np.asarray(pos[:, dd], np.float64), minlength=self.k) / np.maximum(cnt, 1)
        out[cnt == 0] = np.nan
        return out

    def nn5(self, cen):
        ok = np.isfinite(cen[:, 0])
        c = np.where(ok[:, None], cen, 1e9)
        dd = np.linalg.norm(c[:, None] - c[None], axis=2); np.fill_diagonal(dd, np.inf)
        return np.argsort(dd, 1)[:, :5]

    def stability(self, pos_ref_A, pos_new) -> dict[str, float]:
        after = self.room_of(pos_new)
        move = np.linalg.norm(np.asarray(pos_new, np.float64) - pos_ref_A, axis=1) / self.radius[self.before]
        nn_after = self.nn5(self.group_mean(pos_new))
        ok = np.isfinite(self.cen_before[:, 0])
        kept = np.array([len(np.intersect1d(self.nn5_before[r], nn_after[r])) / 5.0 for r in np.flatnonzero(ok)])
        return {"room_kept": float((after == self.before).mean()), "move_median_radii": float(np.median(move)),
                "move_p90_radii": float(np.quantile(move, 0.9)), "nn5_rooms_kept": float(kept.mean())}


def transfer_centroids(memb, Xb, k):
    cnt = np.bincount(memb, minlength=k)
    S = torch.zeros((k, Xb.shape[1]), dtype=torch.float64, device="cuda")
    for a in range(0, len(Xb), 262144):
        S.index_add_(0, torch.from_numpy(memb[a:a + 262144]).cuda(),
                     torch.from_numpy(np.ascontiguousarray(Xb[a:a + 262144], np.float32)).cuda().double())
    keep = np.flatnonzero(cnt > 0)
    Sn = S.cpu().numpy()
    del S
    torch.cuda.empty_cache()
    return l2_normalize(Sn[keep].astype(np.float32)), keep, cnt


def run_emeans(Xb_path, init, epochs, seed, tag, unused):
    tmp = OUT / "tmp"
    init_p, out_p, spec_p = tmp / f"{tag}_init.npy", tmp / f"{tag}_out.npy", tmp / f"{tag}_spec.json"
    R.assert_writable(init_p)
    np.save(init_p, init.astype(np.float32))
    spec_p.write_text(json.dumps({"x": str(Xb_path), "init": str(init_p), "out": str(out_p), "epochs": int(epochs), "seed": int(seed),
                                  "unused_threshold": float(unused), "cap_gib": 24.0}))
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PATH": "/usr/bin:/bin", "HOME": "/home/enjalot"}
    r = subprocess.run([PY_EMEANS, "/home/enjalot/code/latent-basemap/experiments/plato_20261126/r3_emeans_worker.py", str(spec_p)],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"e-means worker failed ({tag}): {r.stderr[-3000:]}")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    C = np.load(out_p)
    for p in (init_p, out_p, spec_p):
        p.unlink(missing_ok=True)
    return C, info


def summ(pq, n_boot):
    return {k: bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) for k, v in pq.items()}


def run_pair(pair, A, B, kind, E, settings, sha, out, n_boot):
    cfg = settings["r3"]["u3"]
    ks = [int(k) for k in cfg["ks"]]
    t0 = time.monotonic()
    tmap = C2.load_target_map(settings, A)
    Cf = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
    Wf = np.asarray(tmap["w_fine"], np.float64)
    nnA, nnB = C2.load_native_nn(kind, A), C2.load_native_nn(kind, B)
    XA, XB = E[A]["ref"], E[B]["ref"]
    QB = E[B]["query"]
    n_ref = len(XA)
    assert len(XB) == n_ref and len(tmap["pos_ref"]) == n_ref and len(QB) == len(tmap["pos_q"]) == len(nnB)
    posA, posA_q = tmap["pos_ref"].astype(np.float64), tmap["pos_q"]
    _, m1 = faiss_exact_topk(XA, Cf, k=1, use_gpu=True)
    memb = m1[:, 0].astype(np.int64)
    k = len(Cf)
    res = {"pair": pair, "A": A, "B": B, "n_ref": n_ref, "n_query": int(len(QB)), "k_fine": k, "arms": {}}
    rooms = {K: Rooms(Wf, np.bincount(memb, minlength=k).astype(np.float64), int(K), posA) for K in cfg["room_ks"]}
    res["rooms"] = {str(K): {"k": K, "empty_rooms": r.n_empty, "radius_median": float(np.nanmedian(r.radius))} for K, r in rooms.items()}

    def record(arm, qpos, rpos, extra=None, stab=True):
        pqB = map_score(qpos, rpos, nnB, ks); pqA = map_score(qpos, rpos, nnA, ks)
        rec = {"B_truth": summ(pqB, n_boot), "A_truth": summ(pqA, n_boot), **(extra or {})}
        if stab:
            rec["stability"] = {str(K): r.stability(posA, rpos) for K, r in rooms.items()}
        res["arms"][arm] = rec
        R.log(TAG, f"{pair} {arm}: B15 {100 * pqB['k15'].mean():.2f} B100 {100 * pqB['k100'].mean():.2f} A15 {100 * pqA['k15'].mean():.2f}"
                   + (f" kept150 {rec['stability']['150']['room_kept']:.3f} move {rec['stability']['150']['move_median_radii']:.2f}" if stab else ""))
        out[pair] = res
        R.write_result(OUT / "u3_results.json", out, settings, sha)

    # references: A's own map, native B maps (three seeds), native-aligned (three seeds)
    record("A-map (no change)", posA_q, posA.astype(np.float32))
    for s in cfg["native_seeds"]:
        nb = native_map(B, int(s))
        record(f"native-s{s}", nb["pos_q"], nb["pos_ref"], stab=True)
        um = fit_umeyama_3d(nb["pos_anc"][:int(settings["p1"]["primary_anchor_n"])], tmap["pos_anc"][:int(settings["p1"]["primary_anchor_n"])])
        record(f"native-aligned-s{s}", apply_umeyama_3d(nb["pos_q"], um), apply_umeyama_3d(nb["pos_ref"], um), extra={"umeyama_scale": um["scale"]})
    # transfer
    Cb, keep, cnt = transfer_centroids(memb, XB, k)
    res["transfer_info"] = {"centroids_with_members": int(len(keep)), "centroids_empty": int(k - len(keep)),
                            "members_median": float(np.median(cnt[keep]))}
    Wk = Wf[keep]

    def place(X, Cc):
        p, _, s15 = place_vectors_on_frozen_map(np.ascontiguousarray(X, np.float32), Cc, Wk, use_gpu=True)
        return np.asarray(p, np.float32), s15[:, 0]

    pr, s_ref = place(XB, Cb); pq_, _ = place(QB, Cb)
    record("transfer", pq_, pr, extra={"cos_to_own_centroid_median": float(np.median(s_ref))})
    perm = np.random.default_rng(int(cfg["shuffle_seed"])).permutation(n_ref)
    Cs, keep_s, _ = transfer_centroids(memb[perm], XB, k)
    assert np.array_equal(keep_s, keep)
    pr, _ = place(XB, Cs); pq_, _ = place(QB, Cs)
    record("ctrl-shuffled-membership", pq_, pr)
    # refits
    xb_path = OUT / "tmp" / f"{pair}_XB.f16.npy"
    R.assert_writable(xb_path); xb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(xb_path, XB.astype(np.float16))
    try:
        for ep in cfg["refit_epochs"]:
            for s in cfg["refit_seeds"]:
                R.check_all(TAG)
                Cr, info = run_emeans(xb_path, Cb, int(ep), int(s), f"{pair}_e{ep}_s{s}", float(cfg["refit_unused_threshold"]))
                drift = float(np.median((Cr * Cb).sum(1)))
                pr, _ = place(XB, Cr); pq_, _ = place(QB, Cr)
                record(f"transfer-refit-e{ep}-s{s}", pq_, pr, extra={"emeans": info, "median_cos_refit_vs_transfer_centroid": drift})
    finally:
        xb_path.unlink(missing_ok=True)
    res["wall_s"] = round(time.monotonic() - t0, 1)
    out[pair] = res
    R.write_result(OUT / "u3_results.json", out, settings, sha)


def rules(out, settings):
    cfg = settings["r3"]["u3"]
    rr = {}
    for pair, res in out.items():
        if not isinstance(res, dict) or "arms" not in res:
            continue
        arms = res["arms"]
        nat = {k: max(arms[f"native-s{s}"]["B_truth"][k]["mean"] for s in cfg["native_seeds"]) for k in ("k15", "k100", "k400")}

        def line(a):
            r15 = arms[a]["B_truth"]["k15"]["mean"] / nat["k15"]; r100 = arms[a]["B_truth"]["k100"]["mean"] / nat["k100"]
            st = arms[a]["stability"]["150"]
            q = r15 >= cfg["rule_u3_min_ratio"] and r100 >= cfg["rule_u3_min_ratio"]
            s = st["room_kept"] >= cfg["rule_u3_min_room_kept_150"] and st["move_median_radii"] < cfg["rule_u3_max_median_move_radii"]
            return {"ratio15": r15, "ratio100": r100, "ratio400": arms[a]["B_truth"]["k400"]["mean"] / nat["k400"],
                    "room_kept150": st["room_kept"], "move_median": st["move_median_radii"], "quality": bool(q), "stability": bool(s), "meets": bool(q and s)}

        groups = {"transfer": ["transfer"]}
        for ep in cfg["refit_epochs"]:
            groups[f"transfer-refit-e{ep}"] = [f"transfer-refit-e{ep}-s{s}" for s in cfg["refit_seeds"]]
        tr = {}
        for g, members in groups.items():
            if not all(m in arms for m in members):
                continue
            per = {m: line(m) for m in members}
            tr[g] = {"per_seed": per, "meets": bool(all(p["meets"] for p in per.values()))}
        ctrl = line("ctrl-shuffled-membership")
        nal = {f"native-aligned-s{s}": line(f"native-aligned-s{s}") for s in cfg["native_seeds"]}
        rr[pair] = {"native_denominator": nat, "arms": tr, "met": bool(any(v["meets"] for v in tr.values())),
                    "met_by": [g for g, v in tr.items() if v["meets"]],
                    "control_shuffled": ctrl, "control_fails_quality": not ctrl["quality"], "native_aligned": nal,
                    "a_map_unchanged": line("A-map (no change)")}
    return rr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r3_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    n_boot = int(settings["stats"]["query_n_boot"])
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "u3_results.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc", "rules", "complete"):
        out.pop(kk, None)
    pairs = [x for x in settings["r3"]["u3"]["pairs"] if a.pairs is None or x[0] in a.pairs]
    t0 = time.monotonic()
    with R.gpu_lease("r3-u3", "round 3 U3: transferred centroids, e-means refits, placement", vram_gb=20):
        for kind in ("fw", "m2"):
            todo = [x for x in pairs if x[3] == kind and not (x[0] in out and "wall_s" in out[x[0]])]
            if not todo:
                continue
            if kind == "fw":
                encs = tuple(sorted({e for x in todo for e in (x[1], x[2])}))
                E = C2.load_fw_encoders(settings, encs)
            else:
                E = C2.load_m2_encoders(settings)
            for pair, A, B, _ in todo:
                run_pair(pair, A, B, kind, E, settings, sha, out, n_boot)
            del E
    out["rules"] = rules(out, settings)
    out["complete"] = all(x[0] in out and "wall_s" in out[x[0]] for x in settings["r3"]["u3"]["pairs"])
    R.write_result(p, out, settings, sha)
    R.ledger({"step": "u3_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    R.log(TAG, json.dumps({k: {"met": v["met"], "met_by": v["met_by"]} for k, v in out["rules"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
