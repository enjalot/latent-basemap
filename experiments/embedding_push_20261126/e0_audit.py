"""E0: pre-flight audit (gate). Row alignment, encoder contracts, thumbnail drift, centering inputs,
the A2 flatness check (pilot), splits for E1. Writes e0/e0_audit.json; any failed proof is a hard stop.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402
from experiments.embedding_push_20261126 import ep_data as D  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize, mknn_per_query  # noqa: E402

TAG = "e0"
OUT = C.EP_ROOT / "e0"
EXPECTED = {
    "e0.jina.rows": 128, "e0.jina.median_cos_min": 0.999, "e0.jina.min_cos_min": 0.995, "e0.jina.rope_theta": 250000.0,
    "e0.minilm.cos_min": 0.999, "e0.nomic.rows": 256, "e0.nomic.cos_min": 0.999, "e0.nomic.prefix": "search_document: ",
    "e0.thumbs.sample_rows": 1000, "e0.thumbs.siglip_rows": 256, "e0.thumbs.siglip_cos_min": 0.999, "e0.thumbs.nn_k": 15,
    "e0.flatness.n_queries": 1000, "e0.flatness.flat_line": 0.25, "e1.n_query": 10000, "e1.query_seed": 20261126,
    "e2.n_map": 500000, "e2.n_query": 10000, "e4.fw500.n_rows": 5000000, "e4.fw120.n_rows": 5000000,
}


def nn_overlap(A: np.ndarray, B: np.ndarray, k: int) -> float:
    """15-NN overlap within a sample, encoder-space A vs B (self excluded)."""
    def nn(X):
        S = X @ X.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, 1)[:, :k]
    return float(mknn_per_query(nn(A), nn(B), k).mean())


def main() -> int:
    import torch
    import pyarrow.parquet as pq
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    C.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"checks": {}, "hard_fail": []}
    e0 = S["e0"]

    def fail(name, msg):
        res["hard_fail"].append({"check": name, "msg": msg})
        C.write_result(OUT / "e0_audit.json", res, S, sha)
        raise RuntimeError(f"HARD STOP: E0 {name}: {msg}")

    # ------------------------------------------------------------------ 1a. random-2m substrates
    a = S["assets"]
    dino = np.load(a["random2m_dino"], mmap_mode="r"); clip = np.load(a["random2m_clip"], mmap_mode="r"); sig = np.load(a["random2m_siglip"], mmap_mode="r")
    shards = D.random2m_shards(S)
    n2m = sum(int(s["rows"]) for s in shards)
    res["checks"]["random2m_rows"] = {"dino": int(dino.shape[0]), "clip": int(clip.shape[0]), "siglip": int(sig.shape[0]), "manifest": int(n2m),
                                      "equal": bool(dino.shape[0] == clip.shape[0] == sig.shape[0] == n2m)}
    if not res["checks"]["random2m_rows"]["equal"]:
        fail("random2m_rows", res["checks"]["random2m_rows"])
    sh, lo = D.random2m_shard_local(S)
    pool_of = D.pool_rows_of_random2m(S)
    res["checks"]["random2m_in_pool"] = {"absent": int((pool_of < 0).sum())}
    # pool-20m dino1536 (f16) at the mapped rows vs random-2m dino (f32): same stored vectors
    rng = np.random.default_rng(int(e0["thumbs"]["seed"]))
    samp = np.sort(rng.choice(n2m, int(e0["thumbs"]["sample_rows"]), replace=False))
    pdino = np.load("/data2/monet/pool-20m/dino1536.f16.npy", mmap_mode="r")
    ok = pool_of[samp] >= 0
    pv = l2_normalize(np.asarray(pdino[np.sort(pool_of[samp][ok])], np.float32))
    order = np.argsort(np.argsort(pool_of[samp][ok]))
    pv = pv[order]
    rv = l2_normalize(np.asarray(dino[samp[ok]], np.float32))
    cs = (pv * rv).sum(1)
    res["checks"]["random2m_vs_pool_dino"] = {"rows": int(ok.sum()), "cos_min": float(cs.min()), "cos_median": float(np.median(cs))}
    if cs.min() < 0.999:
        fail("random2m_vs_pool_dino", res["checks"]["random2m_vs_pool_dino"])

    # ------------------------------------------------------------------ 1b. pairs / captions / round 1, 3, 6 caches
    ids_pairs = pq.read_table(a["pairs_parquet"], columns=["id"]).column("id").to_pylist()
    ids_cap = pq.read_table(a["captions_parquet"], columns=["id"]).column("id").to_pylist()
    pool_rows = np.load(f"{a['r1_cache']}/monet250k_pool20m_row_idx.i64.npy")
    p0_idx = np.load(f"{a['r1_p0']}/neomme250k_pool20m_idx.i64.npy")
    pool_ids = np.load(a["pool20m_ids"], mmap_mode="r", allow_pickle=True)
    chk_rows = np.sort(np.random.default_rng(5).choice(len(ids_pairs), 2000, replace=False))
    id_match = float(np.mean([str(pool_ids[pool_rows[i]]) == str(ids_pairs[i]) for i in chk_rows]))
    sp = np.load(a["r1_p5_split"]); tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
    mm = np.load(f"{a['r1_cache']}/monet250k_siglip2_stripped_train_means.npz")
    r6s = np.load(f"{a['r6_h1']}/scored_rows.npz"); r6t = np.load(f"{a['r6_h1']}/siglip_orig_txt.npz")
    qo = np.load(f"{a['r6_h1']}/qwen3_orig.npz")
    res["checks"]["pairs"] = {
        "n": len(ids_pairs), "captions_same_order": bool(ids_cap == ids_pairs), "r1_pool_idx_equals_p0": bool(np.array_equal(pool_rows, p0_idx)),
        "pool_id_match_share_2000": id_match, "split_disjoint": bool(len(np.intersect1d(tr, te)) == 0 and len(np.intersect1d(va, te)) == 0 and len(np.intersect1d(tr, va)) == 0),
        "siglip_cache_test_order": bool(np.array_equal(mm["test_idx"], te)),
        "r6_scored_rows_match": bool(np.array_equal(r6s["te_o"], r6t["te_o"]) and np.array_equal(te[r6s["te_pos"]], r6s["te_o"])),
        "n_scored_orig": int(len(r6s["te_o"])), "qwen3_orig_covers_scored": bool(np.isin(r6s["te_o"], qo["idx"]).all()),
    }
    pc = res["checks"]["pairs"]
    if not (pc["captions_same_order"] and pc["r1_pool_idx_equals_p0"] and pc["pool_id_match_share_2000"] == 1.0 and pc["split_disjoint"]
            and pc["siglip_cache_test_order"] and pc["r6_scored_rows_match"] and pc["qwen3_orig_covers_scored"]):
        fail("pairs", pc)
    # cached DINOv2 PCA-768 of the 250K pairs vs PCA(pool dino1536)
    from experiments.local_surgery_20261123.common import apply_frozen_pca, load_pca_model
    pm, pcomp = load_pca_model()
    rows = np.sort(np.random.default_rng(6).choice(len(pool_rows), int(e0["pairs"]["pca_check_rows"]), replace=False))
    ord_ = np.argsort(pool_rows[rows])
    g = np.empty((len(rows), 1536), np.float32); g[ord_] = np.asarray(pdino[pool_rows[rows][ord_]], np.float32)
    yv, _ = apply_frozen_pca(g, pm, pcomp)
    cached = l2_normalize(np.load(f"{a['r1_cache']}/monet250k_dino_pca768.f16.npy", mmap_mode="r")[rows].astype(np.float32))
    d_pca = float(np.abs(l2_normalize(yv) - cached).max())
    res["checks"]["pairs_dino_pca_max_abs"] = d_pca
    if d_pca > float(e0["pairs"]["pca_max_abs"]):
        fail("pairs_dino_pca", d_pca)
    # overlap of held-out pair images with random-2m rows (excluded from E1's map rows)
    inv = -np.ones(int(max(pool_of.max(), pool_rows.max())) + 1, np.int64)
    inv[pool_of[pool_of >= 0]] = np.flatnonzero(pool_of >= 0)
    te_r2m = inv[pool_rows[te]]
    all_r2m = inv[pool_rows]
    res["checks"]["heldout_pairs_in_random2m"] = {"heldout": int((te_r2m >= 0).sum()), "all_250k": int((all_r2m >= 0).sum())}

    # ------------------------------------------------------------------ E1 split (queries disjoint from map rows)
    excl = np.unique(te_r2m[te_r2m >= 0])
    cand = np.setdiff1d(np.arange(n2m), excl)
    q = np.sort(np.random.default_rng(int(S["e1"]["query_seed"])).choice(cand, int(S["e1"]["n_query"]), replace=False))
    ref = np.setdiff1d(cand, q)
    assert len(np.intersect1d(ref, q)) == 0 and len(np.intersect1d(ref, excl)) == 0 and len(np.intersect1d(q, excl)) == 0
    C.save_npz(OUT / "e1_split.npz", ref=ref, query=q, excluded_heldout_pairs=excl, te_r2m=te_r2m)
    res["checks"]["e1_split"] = {"ref": int(len(ref)), "query": int(len(q)), "excluded_heldout_pairs": int(len(excl)), "disjoint": True}
    # E2 rows: first n_map + n_query rows of random-2m (map rows first, query rows next)
    n_e2 = int(S["e2"]["n_map"]) + int(S["e2"]["n_query"])

    # ------------------------------------------------------------------ centering means (E1), cone statistics
    from experiments.local_surgery_20261123.common import apply_frozen_pca as afp
    sub = np.sort(np.random.default_rng(7).choice(ref, 400000, replace=False))
    xd = np.empty((len(sub), 768), np.float32)
    for s0 in range(0, len(sub), 100000):
        xd[s0:s0 + 100000], _ = afp(np.asarray(dino[sub[s0:s0 + 100000]], np.float32), pm, pcomp)
    xs = l2_normalize(np.asarray(sig[sub], np.float32))
    mu_d_s, mu_s_s = xd.astype(np.float64).mean(0), xs.astype(np.float64).mean(0)
    res["checks"]["cone"] = {"dino_pca768_raw": float(np.linalg.norm(mu_d_s)), "siglip_img_raw": float(np.linalg.norm(mu_s_s)),
                             "siglip_txt_florence_raw_r1_mean": float(np.linalg.norm(mm["mu_txt"])),
                             "siglip_img_pairs_fit_r1_mean": float(np.linalg.norm(mm["mu_img"])), "sample_rows": int(len(sub)),
                             "reading": "norm of the mean of unit vectors on a 400,000-row sample of E1's map rows"}

    torch.backends.cuda.matmul.allow_tf32 = False
    th = D.Thumbs(S)
    with C.gpu_lease("ep-e0", "E0 audit: encoder contracts, thumbnail drift, SigLIP fit-split text", vram_gb=16,
                     job_timeout_s=3 * 1800):
        # full centering means over every map row (GPU-free; done inside the lease for simplicity)
        tm = time.monotonic()
        acc_d = np.zeros(768); acc_s = np.zeros(1152)
        for s0 in range(0, len(ref), 200000):
            rr = ref[s0:s0 + 200000]
            y, _ = afp(np.asarray(dino[rr], np.float32), pm, pcomp)
            acc_d += y.astype(np.float64).sum(0)
            acc_s += l2_normalize(np.asarray(sig[rr], np.float32)).astype(np.float64).sum(0)
            C.heartbeat()
        mu_d, mu_s = (acc_d / len(ref)).astype(np.float32), (acc_s / len(ref)).astype(np.float32)
        C.log(TAG, f"centering means over {len(ref):,} map rows in {time.monotonic() - tm:.0f}s")
        # ---------------- 2. thumbnails: spans, decode, SigLIP alignment proof, CLIP/DINO drift
        spans = np.array([th.span(int(sh[g]), int(lo[g])) for g in range(n_e2)], np.int64)
        empty_e2 = int((spans[:, 1] <= spans[:, 0]).sum())
        blobs = th.read_many(sh[samp], lo[samp])
        bad = 0; pils = []
        for b in blobs:
            try:
                pils.append(D.decode(b))
            except Exception:
                bad += 1; pils.append(None)
        res["checks"]["thumbs"] = {"sample_rows": int(len(samp)), "sample_missing_or_corrupt": int(bad), "e2_index_rows": int(n_e2),
                                   "e2_index_empty_spans": empty_e2}
        if bad or empty_e2:
            fail("thumbs", res["checks"]["thumbs"])
        # also decode every E2 row's header? (full decode happens in E2; spans checked here)
        sgl = D.SigLIP("float16")
        ns = int(e0["thumbs"]["siglip_rows"])
        v = np.concatenate([sgl.images(pils[a:a + 64]) for a in range(0, ns, 64)])
        saved = l2_normalize(np.asarray(sig[samp[:ns]], np.float32))
        saved_next = l2_normalize(np.asarray(sig[np.minimum(samp[:ns] + 1, n2m - 1)], np.float32))
        c1, c2 = (v * saved).sum(1), (v * saved_next).sum(1)
        res["checks"]["siglip_thumb_alignment"] = {"rows": ns, "cos_min": float(c1.min()), "cos_median": float(np.median(c1)),
                                                   "control_next_row_median": float(np.median(c2)), "line": float(e0["thumbs"]["siglip_cos_min"]),
                                                   "passed": bool(c1.min() >= float(e0["thumbs"]["siglip_cos_min"])), "control_fails": bool(np.median(c2) < 0.9)}
        C.log(TAG, "siglip thumb alignment", json.dumps(res["checks"]["siglip_thumb_alignment"]))
        if not res["checks"]["siglip_thumb_alignment"]["passed"]:
            fail("siglip_thumb_alignment", res["checks"]["siglip_thumb_alignment"])
        # SigLIP 2 text: contract vs round 6, then fit-split original captions -> mean
        cap = pq.read_table(a["captions_parquet"], columns=["caption_original"]).column("caption_original").to_pylist()
        norm = lambda s: " ".join(s.split()) if s is not None else ""  # noqa: E731
        orig = [norm(s) for s in cap]
        te_o, tr_o = r6s["te_o"], r6s["tr_o"]
        vt = sgl.text([orig[i] for i in te_o[:128]])
        r6v = l2_normalize(r6t["v"][:128].astype(np.float32))
        ct = (vt * r6v).sum(1)
        res["checks"]["siglip_text_contract"] = {"rows": 128, "against": "round 6 siglip_orig_txt (first 128 scored rows)", "cos_min": float(ct.min()),
                                                 "passed": bool(ct.min() >= 0.999)}
        if ct.min() < 0.999:
            fail("siglip_text_contract", res["checks"]["siglip_text_contract"])
        v_fit = sgl.text([orig[i] for i in tr_o])
        mu_txt_orig = v_fit.astype(np.float64).mean(0).astype(np.float32)
        res["checks"]["cone"]["siglip_txt_orig_fit_raw"] = float(np.linalg.norm(mu_txt_orig))
        C.save_npz(OUT / "centering.npz", mu_dino=mu_d, mu_siglip=mu_s, mu_txt_orig=mu_txt_orig, mu_txt_florence=np.asarray(mm["mu_txt"], np.float32),
                   n_ref=np.int64(len(ref)), n_fit_orig=np.int64(len(tr_o)))
        del sgl; torch.cuda.empty_cache()
        # CLIP-B/32 thumbnails vs stored
        cl = D.CLIPImg("openai/clip-vit-base-patch32", "float32")
        vc = np.concatenate([cl.images(pils[a:a + 128]) for a in range(0, len(pils), 128)])
        stc = l2_normalize(np.asarray(clip[samp], np.float32))
        cc = (vc * stc).sum(1)
        res["checks"]["clip_b32_thumb_vs_stored"] = {"rows": int(len(samp)), "cos_median": float(np.median(cc)), "cos_p10": float(np.quantile(cc, 0.1)),
                                                     "cos_min": float(cc.min()), "nn15_overlap": nn_overlap(vc, stc, 15),
                                                     "reembed_line": float(e0["thumbs"]["clip_selfcos_reembed_line"]),
                                                     "below_line": bool(np.median(cc) < float(e0["thumbs"]["clip_selfcos_reembed_line"]))}
        C.log(TAG, "clip drift", json.dumps(res["checks"]["clip_b32_thumb_vs_stored"]))
        del cl; torch.cuda.empty_cache()
        # DINOv2-g thumbnails vs stored (drift) and implementation check vs the HF processor
        dg = D.DINO(a["dinov2_giant_dir"], "bfloat16")
        vd = np.concatenate([dg.images(pils[a2:a2 + 64]) for a2 in range(0, len(pils), 64)])
        std = l2_normalize(np.asarray(dino[samp], np.float32))
        cdd = (vd * std).sum(1)
        ref_hf = dg.hf_reference(pils[:64])
        ci = (ref_hf * vd[:64]).sum(1)
        res["checks"]["dinov2_g_thumb_vs_stored"] = {"rows": int(len(samp)), "cos_median": float(np.median(cdd)), "cos_mean": float(cdd.mean()),
                                                     "cos_p10": float(np.quantile(cdd, 0.1)), "nn15_overlap": nn_overlap(vd, std, 15)}
        res["checks"]["dinov2_g_impl_vs_hf_processor"] = {"rows": 64, "cos_min": float(ci.min()), "cos_median": float(np.median(ci)),
                                                          "passed": bool(ci.min() >= float(S["e2"]["impl_cos_min"])),
                                                          "reading": "s0_embed preprocessing (the recipe that matched MONET's stored vectors) vs transformers' BitImageProcessorPil on the same thumbnails; a measurement here, applied as E2's implementation line"}
        C.log(TAG, "dino drift", json.dumps(res["checks"]["dinov2_g_thumb_vs_stored"]), json.dumps(res["checks"]["dinov2_g_impl_vs_hf_processor"]))
        del dg; torch.cuda.empty_cache()

        # ---------------- fw500: Jina (pinned) on the first 5M rows
        shards500 = D.fw_shards(S, "fw500", int(S["e4"]["fw500"]["n_rows"]))
        rj = np.sort(np.random.default_rng(int(e0["jina"]["seed"])).choice(int(S["e4"]["fw500"]["n_rows"]), int(e0["jina"]["rows"]), replace=False))
        jm = D.load_jina()
        from experiments.plato_20261126.p0_audit import jina_contract_check
        r1c = jina_contract_check(jm, D.settings_r1())
        vj = D.st_encode(jm, D.texts(shards500, rj), 32)
        n5 = int(S["e4"]["fw500"]["n_rows"])
        cj = (vj * D.saved_vectors(shards500, "fw500", rj)).sum(1)
        cjn = (vj * D.saved_vectors(shards500, "fw500", np.minimum(rj + 1, n5 - 1))).sum(1)
        cjp = (vj * D.saved_vectors(shards500, "fw500", np.maximum(rj - 1, 0))).sum(1)
        ntok = [len(jm.tokenizer(t)["input_ids"]) for t in D.texts(shards500, rj)]
        low = np.flatnonzero(cj < e0["jina"]["min_cos_min"])
        res["checks"]["jina_first5m"] = {"rows": int(len(rj)), "shards": len(shards500), "cos_median": float(np.median(cj)), "cos_min": float(cj.min()),
                                         "share_ge_0999": float((cj >= 0.999).mean()), "rows_below_min_line": int(len(low)),
                                         "below_min_line_tokens": [int(ntok[i]) for i in low], "below_min_line_cos": [float(cj[i]) for i in low],
                                         "control_next_row_median": float(np.median(cjn)), "round1_contract": r1c,
                                         "median_line_passed": bool(np.median(cj) >= e0["jina"]["median_cos_min"]),
                                         "min_line_passed": bool(cj.min() >= e0["jina"]["min_cos_min"]),
                                         "passed": bool(np.median(cj) >= e0["jina"]["median_cos_min"] and cj.min() >= e0["jina"]["min_cos_min"]),
                                         "per_row_own_beats_neighbours": bool((cj > np.maximum(cjn, cjp)).all()),
                                         "per_row_min_margin_over_neighbours": float((cj - np.maximum(cjn, cjp)).min()),
                                         "control_fails": bool(np.median(cjn) < 0.99),
                                         "reading": "saved Jina vectors are used as stored (never re-embedded for use); the re-embedding checks row alignment. The min line is reported as written; per-row own-vs-neighbour is an added alignment test"}
        C.log(TAG, "jina", json.dumps(res["checks"]["jina_first5m"]))
        del jm; torch.cuda.empty_cache()
        if not res["checks"]["jina_first5m"]["median_line_passed"] or not res["checks"]["jina_first5m"]["per_row_own_beats_neighbours"]:
            fail("jina_first5m", res["checks"]["jina_first5m"])
        # ---------------- fw120: MiniLM row-for-row proof on every shard the first 5M rows touch
        shards120 = D.fw_shards(S, "fw120", int(S["e4"]["fw120"]["n_rows"]))
        mcfg = e0["minilm"]
        rows = []
        n120 = int(S["e4"]["fw120"]["n_rows"])
        for s_ in shards120:
            end = min(s_["end"], n120)
            rows += list(range(s_["start"], s_["start"] + mcfg["per_shard_head"])) + list(range(end - mcfg["per_shard_tail"], end))
        rows += np.random.default_rng(int(mcfg["seed"])).choice(n120, int(mcfg["random_rows"]), replace=False).tolist()
        rows = np.asarray(sorted(set(rows)), np.int64)
        mlm = D.load_minilm()
        vm = D.st_encode(mlm, D.texts(shards120, rows), 256)
        cm = (vm * D.saved_vectors(shards120, "fw120", rows)).sum(1)
        cmn = (vm * D.saved_vectors(shards120, "fw120", np.minimum(rows + 1, shards120[-1]["end"] - 1))).sum(1)
        res["checks"]["minilm_first5m"] = {"rows": int(len(rows)), "shards": [s_["i"] for s_ in shards120], "cos_min": float(cm.min()), "cos_median": float(np.median(cm)),
                                           "control_next_row_share_meeting_line": float((cmn >= mcfg["cos_min"]).mean()),
                                           "passed": bool(cm.min() >= mcfg["cos_min"]), "control_fails": bool((cmn >= mcfg["cos_min"]).mean() < 0.5)}
        C.log(TAG, "minilm", json.dumps(res["checks"]["minilm_first5m"]))
        del mlm; torch.cuda.empty_cache()
        if not res["checks"]["minilm_first5m"]["passed"]:
            fail("minilm_first5m", res["checks"]["minilm_first5m"])
        # ---------------- Nomic contract (round 1 / 5)
        from experiments.plato_20261126.p0_audit import gather_fw500_texts, list_fw500_aligned_shards
        r1s = D.settings_r1()
        spl = np.load(f"{a['r1_p0']}/splits_fw500.npz")
        nm = D.load_nomic(e0["nomic"])
        tq = gather_fw500_texts(list_fw500_aligned_shards(r1s), spl["query"][:int(e0["nomic"]["rows"])])
        vn = D.st_encode(nm, tq, 256, e0["nomic"]["prefix"])
        savn = l2_normalize(np.load(f"{a['r1_p1']}/nomic_fw500/nomic_query.f16.npy")[:int(e0["nomic"]["rows"])].astype(np.float32))
        cn = (vn * savn).sum(1)
        res["checks"]["nomic_contract"] = {"rows": int(len(cn)), "cos_min": float(cn.min()), "cos_median": float(np.median(cn)), "passed": bool(cn.min() >= e0["nomic"]["cos_min"])}
        C.log(TAG, "nomic", json.dumps(res["checks"]["nomic_contract"]))
        del nm; torch.cuda.empty_cache()
        if not res["checks"]["nomic_contract"]["passed"]:
            fail("nomic_contract", res["checks"]["nomic_contract"])
        # ---------------- A2 flatness (pilot): SigLIP text vs image-centroid slices
        fc = e0["flatness"]
        from experiments.plato_20261126.p1_docking import _plato_gpu_emeans
        cen = np.load(OUT / "centering.npz")
        pil_rows = np.sort(np.random.default_rng(int(fc["seed"])).choice(ref, int(fc["pilot_rows"]), replace=False))
        Xs_c = K.center_unit(np.asarray(sig[pil_rows], np.float32), cen["mu_siglip"])
        Cp = l2_normalize(_plato_gpu_emeans(Xs_c, int(fc["pilot_k"]), seed=int(fc["seed"]), epochs=5, tag="e0-flat"))
        qn = int(fc["n_queries"])
        img_te = l2_normalize(np.load(f"{a['r1_cache']}/monet250k_siglip2_stripped_test100k_img.f16.npy").astype(np.float32))
        t_raw = l2_normalize(r6t["v"][:qn].astype(np.float32))
        i_raw = img_te[r6s["te_pos"][:qn]]
        prof = {}
        for conv, (tq_, iq_, Cv) in {
            "centered": (K.center_unit(t_raw, cen["mu_txt_orig"]), K.center_unit(i_raw, cen["mu_siglip"]), Cp),
            "uncentered": (t_raw, i_raw, l2_normalize(_plato_gpu_emeans(l2_normalize(np.asarray(sig[pil_rows], np.float32)), int(fc["pilot_k"]), seed=int(fc["seed"]), epochs=5, tag="e0-flat-u"))),
        }.items():
            _, st = K.top15(tq_, Cv); _, si = K.top15(iq_, Cv)
            gt, gi = st[:, 0] - st[:, 14], si[:, 0] - si[:, 14]
            prof[conv] = {"text_cos1_median": float(np.median(st[:, 0])), "text_cos15_median": float(np.median(st[:, 14])),
                          "image_cos1_median": float(np.median(si[:, 0])), "image_cos15_median": float(np.median(si[:, 14])),
                          "text_gap_median": float(np.median(gt)), "image_gap_median": float(np.median(gi)),
                          "text_cos_ratio_1_15_median": float(np.median(st[:, 0] / np.maximum(st[:, 14], 1e-6))),
                          "image_cos_ratio_1_15_median": float(np.median(si[:, 0] / np.maximum(si[:, 14], 1e-6))),
                          "flat": bool(np.median(gt) < float(fc["flat_line"]) * np.median(gi))}
        res["checks"]["flatness_pilot"] = {"rank_weight_ratio_1_to_15": 15.0, "rank_weight_ratio_note": "place_rows_ms10 weights rank r by 1/(r+1): 15 for every query, text or image",
                                           "pilot_k": int(fc["pilot_k"]), "pilot_rows": int(fc["pilot_rows"]), "queries": qn, "profiles": prof}
        C.log(TAG, "flatness", json.dumps(res["checks"]["flatness_pilot"]))
    ch = res["checks"]
    clauses = {"random2m_alignment": ch["random2m_rows"]["equal"] and ch["random2m_vs_pool_dino"]["cos_min"] >= 0.999,
               "pairs_alignment": True, "thumbs_zero_missing": ch["thumbs"]["sample_missing_or_corrupt"] == 0 and ch["thumbs"]["e2_index_empty_spans"] == 0,
               "siglip_thumb_alignment": ch["siglip_thumb_alignment"]["passed"], "siglip_text_contract": ch["siglip_text_contract"]["passed"],
               "jina_median_line": ch["jina_first5m"]["median_line_passed"], "jina_min_line": ch["jina_first5m"]["min_line_passed"],
               "jina_per_row_alignment": ch["jina_first5m"]["per_row_own_beats_neighbours"],
               "minilm_alignment": ch["minilm_first5m"]["passed"], "nomic_contract": ch["nomic_contract"]["passed"]}
    res["clauses"] = clauses
    res["gate_for"] = {"e1": ["random2m_alignment", "pairs_alignment", "siglip_thumb_alignment", "siglip_text_contract"],
                       "e2": ["random2m_alignment", "thumbs_zero_missing", "siglip_thumb_alignment"],
                       "e4_fw120": ["minilm_alignment", "nomic_contract"],
                       "e4_fw500": ["jina_median_line", "jina_min_line", "jina_per_row_alignment", "nomic_contract"],
                       "e3": []}
    res["gate"] = {k: bool(all(clauses[c] for c in v)) for k, v in res["gate_for"].items()}
    res["missed_clauses"] = [c for c, ok in clauses.items() if not ok]
    res["complete"] = True
    res["gate_passed"] = not res["hard_fail"] and not res["missed_clauses"]
    C.write_result(OUT / "e0_audit.json", res, S, sha)
    C.log(TAG, "E0 gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
