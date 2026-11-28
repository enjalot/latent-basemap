"""E3 (measurement): which rows jump under keep-fine (A5: diagnostics 1, 5, 6 and the reading aid).

Reused, read-only: round 5's saved keep-fine coordinates (fw500 1M: qwen3/nomic onto Jina, Jina onto
Qwen3/Nomic; fw120 2M: bge/nomic/jina onto MiniLM) and round 7 M1's (fw120 1M: Jina <-> Nomic,
MiniLM <-> bge). Rooms are each file's saved 150-room cut (centres, rows' rooms before, radii).
Stayer: same 150-room room and move < 0.5 radii. Jumper: room changed and move > 1.0 radii.
1. Map A features (x_A vs map A's fine centroids): cos1 - cos2, cos1 - cos15, entropy of the 150-room
   labels of the 15 nearest fine centroids. Medians / IQRs, AUROC per feature, logistic AUROC (half fit,
   half test), rank-biserial effect size.
5. Same chunk, two target encoders, same map A: Jaccard and lift of the jumper sets (fw500 Jina map:
   Qwen3 vs Nomic, three seeds; fw120 2M MiniLM map: bge vs Nomic vs Jina, labelled extra).
6. jina-colbert-v2 tokens (shard 0's first 10,000 rows, the saved asset): within-chunk dispersion
   (1 - mean pairwise token cosine; 1 - PCA1 explained share) for jumpers vs stayers.
Reading aid: 15 fw500 + 15 fw120 fixed-seed jumpers with old/new rooms' three representative rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402
from experiments.embedding_push_20261126 import ep_data as D  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "e3"
OUT = C.EP_ROOT / "e3"
R1 = Path("/data2/latent-basemap-research/plato-20261126")
R5 = Path("/data2/latent-basemap-research/plato-20261126-r5")
R7 = Path("/data2/latent-basemap-research/plato-20261126-r7")
EXPECTED = {"e3.stayer_max_move_radii": 0.5, "e3.jumper_min_move_radii": 1.0, "e3.diagnostics": [1, 5, 6],
            "e3.reading_examples": {"fw500": 15, "fw120": 15, "seed": 31, "excerpt_chars": 200}, "e3.auroc_seed": 32}

CONFIGS = {  # name: (A encoder, B encoder, row set, coords file stem)
    "qwen3_onto_jina": ("jina", "qwen3", "fw1m", "r5"), "nomic_onto_jina": ("jina", "nomic", "fw1m", "r5"),
    "jina_onto_qwen3": ("qwen3", "jina", "fw1m", "r5"), "jina_onto_nomic": ("nomic", "jina", "fw1m", "r5"),
    "jina_onto_nomic@fw120_1m": ("nomic", "jina", "fw120_1m", "r7"), "nomic_onto_jina@fw120_1m": ("jina", "nomic", "fw120_1m", "r7"),
    "minilm_onto_bge@fw120_1m": ("bge", "minilm", "fw120_1m", "r7"), "bge_onto_minilm@fw120_1m": ("minilm", "bge", "fw120_1m", "r7"),
}
EXTRA_D5 = ["bge_onto_minilm", "nomic_onto_minilm", "jina_onto_minilm"]  # round 5, fw120 2M, map A = MiniLM


def coords(name: str, src: str, s: int):
    p = (R5 / "r1" / "coords" / f"{name}_A{s}.npz") if src == "r5" else (R7 / "m1" / "coords" / f"{name}_A{s}.npz")
    return dict(np.load(p))


def map_A(enc: str, rows: str, s: int):
    if rows == "fw1m":
        if enc == "jina" and s == 42:
            d = R1 / "p1" / "frozen_jina1m_map"
        elif enc in ("qwen3", "nomic"):
            d = R1 / "p1" / f"native_{enc}_map_s{s}"
        else:
            d = R5 / "maps" / f"fw1m_{enc}_s{s}"
        out = {f: np.load(d / f"{f}.npy") for f in ("c_fine", "w_fine")}
        pr = d / "pos_ref.f32.npy"
        out["pos_ref"] = np.load(pr if pr.exists() else d / "pos_ref.npy")
        return out
    if rows == "fw120":
        d = R5 / "maps" / f"fw120_{enc}_s{s}"
    else:
        d = R7 / "maps" / f"fw120_1m_{enc}_s{s}"
    return {f: np.load(d / f"{f}.npy") for f in ("c_fine", "w_fine", "pos_ref")}


def r7_subset() -> np.ndarray:
    s7 = json.loads((R7 / "frozen-settings.json").read_text())
    n_full = int(s7["r5"]["fw120"]["n_ref"])
    return np.sort(np.random.default_rng(int(s7["r7"]["m1"]["subset_seed"])).choice(n_full, int(s7["r7"]["m1"]["subset_n"]), replace=False)).astype(np.int64)


def vectors_A(enc: str, rows: str) -> np.ndarray:
    if rows == "fw1m":
        from experiments.plato_20261126 import r2_common as C2
        return C2.load_fw_encoders(D.settings_r1(), (enc,))[enc]["ref"]
    X = np.load(R5 / "fw120" / f"{enc}_ref.f16.npy", mmap_mode="r")
    if rows == "fw120_1m":
        return l2_normalize(np.asarray(X[r7_subset()], np.float32))
    return l2_normalize(np.asarray(X, np.float32))


def classify(z: dict, posA: np.ndarray, cfg: dict):
    from scipy.spatial import cKDTree
    after = cKDTree(z["room_centers150"]).query(np.asarray(z["pos_ref"], np.float64), k=1, workers=K.THREADS)[1]
    before = z["room_before150"].astype(np.int64)
    move = np.linalg.norm(np.asarray(z["pos_ref"], np.float64) - np.asarray(posA, np.float64), axis=1) / z["room_radius150"][before]
    changed = after != before
    jump = changed & (move > cfg["jumper_min_move_radii"])
    stay = (~changed) & (move < cfg["stayer_max_move_radii"])
    return jump, stay, after, before, move


def auroc(x, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x))


def feature_stats(F: dict, jump, stay, seed):
    from sklearn.linear_model import LogisticRegression
    m = jump | stay
    y = jump[m].astype(int)
    out = {}
    for k, v in F.items():
        vj, vs = v[jump], v[stay]
        a = auroc(v[m], y)
        out[k] = {"jumper_median": float(np.median(vj)), "jumper_iqr": [float(np.quantile(vj, .25)), float(np.quantile(vj, .75))],
                  "stayer_median": float(np.median(vs)), "stayer_iqr": [float(np.quantile(vs, .25)), float(np.quantile(vs, .75))],
                  "auroc": a, "rank_biserial": 2 * a - 1}
    X = np.stack([F[k][m] for k in F], 1)
    X = (X - X.mean(0)) / X.std(0)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)); h = len(y) // 2
    lr = LogisticRegression(max_iter=1000).fit(X[idx[:h]], y[idx[:h]])
    out["logistic_test_auroc"] = auroc(lr.predict_proba(X[idx[h:]])[:, 1], y[idx[h:]])
    out["logistic_features"] = list(F)
    return out


def top15_cpu(X, Cf, k=15, block=20000):
    """Exact float32 top-k on the CPU (numpy BLAS, 8 threads) — used when E3 runs while the GPU queue waits."""
    I = np.empty((len(X), k), np.int64); Sx = np.empty((len(X), k), np.float32)
    for a in range(0, len(X), block):
        s = np.asarray(X[a:a + block], np.float32) @ Cf.T
        ii = np.argpartition(-s, k - 1, axis=1)[:, :k]
        ss = np.take_along_axis(s, ii, 1)
        o = np.argsort(-ss, 1)
        I[a:a + block] = np.take_along_axis(ii, o, 1); Sx[a:a + block] = np.take_along_axis(ss, o, 1)
    return I, Sx


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    C.check_all(TAG)
    cfg = S["e3"]
    p = OUT / "e3_results.json"
    out = json.loads(p.read_text()) if p.exists() else {"configs": {}}
    if out.get("complete"):
        C.log(TAG, "E3 already complete; nothing to do")
        return 0
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    out["top15_device"] = "cpu (numpy float32, exact)" if args.cpu else "cuda (float32, TF32 off)"
    sets = {}
    import contextlib
    cm = contextlib.nullcontext() if args.cpu else C.gpu_lease("ep-e3", "E3 jumper forensics: Map-A top-15 features (1M rows x 8 maps)", vram_gb=8, job_timeout_s=3 * 0.4 * 3600)
    with cm:
        cache_X = {}
        for name, (A, B, rows, src) in CONFIGS.items():
            C.heartbeat(); C.check_wall()
            z = coords(name, src, 42)
            M = map_A(A, rows, 42)
            jump, stay, after, before, move = classify(z, M["pos_ref"], cfg)
            sets[name] = jump
            rec = {"A": A, "B": B, "rows": rows, "n": int(len(jump)), "jumper_share": float(jump.mean()), "stayer_share": float(stay.mean()),
                   "room_changed_share": float((after != before).mean())}
            if name not in out["configs"] or "diag1" not in out["configs"][name]:
                key = (A, rows)
                if key not in cache_X:
                    cache_X.clear(); cache_X[key] = vectors_A(A, rows)
                XA = cache_X[key]
                assert len(XA) == len(jump)
                Cf = l2_normalize(np.asarray(M["c_fine"], np.float32))
                I15, S15 = top15_cpu(XA, Cf) if args.cpu else K.top15(XA, Cf)
                from scipy.spatial import cKDTree
                croom = cKDTree(z["room_centers150"]).query(np.asarray(M["w_fine"], np.float64), k=1)[1]
                lab = croom[I15]
                srt = np.sort(lab, 1)
                ch = np.concatenate([np.ones((len(srt), 1), bool), srt[:, 1:] != srt[:, :-1]], 1)
                gid = np.cumsum(ch, 1) - 1
                cnt = np.zeros((len(srt), 15), np.float64)
                np.add.at(cnt, (np.repeat(np.arange(len(srt)), 15), gid.ravel()), 1.0)
                pr_ = cnt / 15.0
                ent = -(np.where(pr_ > 0, pr_ * np.log2(np.where(pr_ > 0, pr_, 1.0)), 0.0)).sum(1)
                F = {"margin_1_2": S15[:, 0] - S15[:, 1], "margin_1_15": S15[:, 0] - S15[:, 14], "room_entropy_top15": ent}
                rec["diag1"] = feature_stats(F, jump, stay, int(cfg["auroc_seed"]))
                C.save_npz(OUT / "features" / f"{name.replace('@', '_')}_A42.npz", jump=jump, stay=stay, move=move.astype(np.float32),
                           **{k: v.astype(np.float32) for k, v in F.items()})
                C.log(TAG, f"{name}: jumpers {rec['jumper_share']:.3f}; AUROC " + ", ".join(f"{k} {rec['diag1'][k]['auroc']:.3f}" for k in F)
                      + f"; logistic {rec['diag1']['logistic_test_auroc']:.3f}")
            else:
                rec["diag1"] = out["configs"][name]["diag1"]
            out["configs"][name] = rec
            C.write_result(p, out, S, sha)
    # ---------------- diagnostic 5: same chunk, two target encoders
    d5 = {}
    for s in (42, 43, 44):
        M = map_A("jina", "fw1m", s)
        jq = classify(coords("qwen3_onto_jina", "r5", s), M["pos_ref"], cfg)[0]
        jn = classify(coords("nomic_onto_jina", "r5", s), M["pos_ref"], cfg)[0]
        both = (jq & jn).sum(); uni = (jq | jn).sum()
        d5[f"fw500_jina_A{s}:qwen3_vs_nomic"] = {"jumpers_qwen3": int(jq.sum()), "jumpers_nomic": int(jn.sum()), "both": int(both),
                                                "jaccard": float(both / max(uni, 1)), "lift": float((both / max(jq.sum(), 1)) / max(jn.mean(), 1e-12)),
                                                "chance_jaccard": float((jq.mean() * jn.mean()) / max(jq.mean() + jn.mean() - jq.mean() * jn.mean(), 1e-12))}
    M = map_A("minilm", "fw120", 42)
    J = {b: classify(coords(b, "r5", 42), M["pos_ref"], cfg)[0] for b in EXTRA_D5}
    for i, a in enumerate(EXTRA_D5):
        for b in EXTRA_D5[i + 1:]:
            both = (J[a] & J[b]).sum(); uni = (J[a] | J[b]).sum()
            d5[f"fw120_2m_minilm_A42:{a}_vs_{b}"] = {"jumpers_a": int(J[a].sum()), "jumpers_b": int(J[b].sum()), "both": int(both),
                                                     "jaccard": float(both / max(uni, 1)), "lift": float((both / max(J[a].sum(), 1)) / max(J[b].mean(), 1e-12)),
                                                     "chance_jaccard": float((J[a].mean() * J[b].mean()) / max(J[a].mean() + J[b].mean() - J[a].mean() * J[b].mean(), 1e-12)),
                                                     "extra": True}
    out["diag5"] = d5
    C.write_result(p, out, S, sha)
    C.log(TAG, "diag5", json.dumps({k: (round(v["jaccard"], 3), round(v["lift"], 2)) for k, v in d5.items()}))
    # ---------------- diagnostic 6: ColBERT token dispersion (shard 0, first 10,000 rows)
    spl = np.load(R1 / "p0" / "splits_fw500.npz")
    off = np.load(Path(S["assets"]["fw500_colbert"]) / "chunk_offsets.npy")
    tok = np.load(Path(S["assets"]["fw500_colbert"]) / "data-00000.npy", mmap_mode="r")
    n_cb = len(off) - 1
    from experiments.plato_20261126.p0_audit import list_fw500_aligned_shards
    sh0 = list_fw500_aligned_shards(D.settings_r1())[0]
    ref = spl["ref"]
    pos_in = np.flatnonzero(ref < min(n_cb, sh0["n_aligned"]))
    d6 = {}
    for name in ("qwen3_onto_jina", "nomic_onto_jina"):
        f = np.load(OUT / "features" / f"{name}_A42.npz")
        rows = pos_in[(f["jump"][pos_in]) | (f["stay"][pos_in])]
        disp, pca = np.empty(len(rows)), np.empty(len(rows))
        for j, i in enumerate(rows):
            r = int(ref[i])
            T = l2_normalize(np.asarray(tok[off[r]:off[r + 1]], np.float32))
            G = T @ T.T
            n = len(T)
            disp[j] = 1.0 - (G.sum() - n) / max(n * (n - 1), 1)
            Tc = T - T.mean(0)
            sv = np.linalg.svd(Tc, compute_uv=False) ** 2
            pca[j] = 1.0 - sv[0] / max(sv.sum(), 1e-12)
        jm = f["jump"][rows]
        d6[name] = {"rows_overlap": int(len(pos_in)), "jumpers": int(jm.sum()), "stayers": int((~jm).sum()),
                    "dispersion_jumper_median": float(np.median(disp[jm])), "dispersion_stayer_median": float(np.median(disp[~jm])),
                    "dispersion_auroc": auroc(disp, jm.astype(int)),
                    "pca1_resid_jumper_median": float(np.median(pca[jm])), "pca1_resid_stayer_median": float(np.median(pca[~jm])),
                    "pca1_resid_auroc": auroc(pca, jm.astype(int))}
    out["diag6"] = d6
    C.write_result(p, out, S, sha)
    C.log(TAG, "diag6", json.dumps(d6))
    # ---------------- reading aid
    ra = cfg["reading_examples"]
    from experiments.plato_20261126.p0_audit import gather_fw500_texts
    sh_r1 = list_fw500_aligned_shards(D.settings_r1())
    examples = []
    for name, rows, nwant in (("qwen3_onto_jina", "fw1m", int(ra["fw500"])), ("minilm_onto_bge@fw120_1m", "fw120_1m", int(ra["fw120"]))):
        A = CONFIGS[name][0]
        z = coords(name, CONFIGS[name][3], 42)
        M = map_A(A, rows, 42)
        jump, stay, after, before, move = classify(z, M["pos_ref"], cfg)
        pick = np.sort(np.random.default_rng(int(ra["seed"])).choice(np.flatnonzero(jump), nwant, replace=False))
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(M["pos_ref"], np.float64))
        reps = {}
        for r_ in set(before[pick].tolist()) | set(after[pick].tolist()):
            _, ii = tree.query(z["room_centers150"][r_], k=3)
            reps[r_] = [int(x) for x in np.atleast_1d(ii)]
        need = sorted(set(pick.tolist()) | {x for v in reps.values() for x in v})
        if rows == "fw1m":
            txt = dict(zip(need, gather_fw500_texts(sh_r1, spl["ref"][need])))
        else:
            sel = np.load(R5 / "fw120" / "selection.npz")
            glob = sel["ref"][r7_subset()][need]
            sh120 = D.fw_shards(S, "fw120", int(sel["offsets"][-1]))
            txt = dict(zip(need, D.texts(sh120, glob)))
        cut = int(ra["excerpt_chars"])
        for i in pick.tolist():
            examples.append({"config": name, "row": int(i), "move_radii": float(move[i]), "old_room": int(before[i]), "new_room": int(after[i]),
                             "excerpt": txt[i][:cut], "old_room_reps": [txt[x][:cut] for x in reps[int(before[i])]],
                             "new_room_reps": [txt[x][:cut] for x in reps[int(after[i])]]})
    out["reading_aid"] = examples
    out["complete"] = True
    C.write_result(p, out, S, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
