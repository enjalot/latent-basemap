"""Plato round 6, H1 (GPU part): human-written text (the source dataset's original captions) on the
frozen 19.3M image map.

Inside one GPU lease:
  1. Qwen3 embeddings of the original captions (fit, validation and held-out rows that have one),
     under round 1's document contract (checked against round 1's cache on Florence captions);
     SigLIP 2 text embeddings of the held-out original captions (round 1's text contract, checked).
  2. Translators: orig-trained (3 seeds), mixed-trained (3 seeds), shuffled-pair control on
     original captions (1 seed), ridge on original captions; round 3's translators loaded unchanged.
  3. Every arm docked on both texts for the identical 83,100 scored held-out rows; placed by the
     map's own rule; 50 nearest map rows (all 19.3M) for round 4's votes; 50 nearest held-out images
     (restricted gallery) for retrieval arms and SigLIP 2.
Outputs go to plato-20261126-r6/h1/. Scoring is r6_h1_score.py (CPU, no GPU).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r6_common as R  # noqa: E402  (patches earlier writers first)
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126 import r3_trans as RT  # noqa: E402
from experiments.plato_20261126.r3_v1 import load_pairs  # noqa: E402
from experiments.plato_20261126.r3_v2 import Qwen3Embedder, load_stripped_captions  # noqa: E402
from experiments.plato_20261126.r3_map19 import gallery_topk  # noqa: E402
from experiments.plato_20261126.plato_metrics import (  # noqa: E402
    apply_ridge_rescaled, faiss_exact_topk, fit_ridge_rescaled, l2_normalize)

import torch  # noqa: E402

TAG = "r6_h1_gpu"
OUT = R.R6_ROOT / "h1"
V1 = R.R3_ROOT / "v1"
V2 = R.R3_ROOT / "v2"
EXPECTED = {
    "r6.h1.expected_has_text": {"fit": 83189, "val": 13280, "heldout": 83100},
    "r6.h1.qwen3_contract_rows": 128,
    "r6.h1.qwen3_contract_min_cos": 0.995,
    "r6.h1.qwen3_batch": 128,
    "r6.h1.siglip_model": "google/siglip2-so400m-patch16-256",
    "r6.h1.siglip_contract_min_cos": 0.995,
    "r6.h1.siglip_batch": 256,
    "r6.h1.seeds": [42, 43, 44],
    "r6.h1.budget_key": "100000",
    "r6.h1.vote_k": 50,
    "r6.h1.retrieve_k": 15,
    "r2.t1.chosen_loss": "cos",
    "r2.t1.control_seed": 42,
    "r2.t1.shuffle_seed": 54321,
    "r2.t1.seeds": [42, 43, 44],
    "p5_pre.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    "r4.q2.vote_k": 50,
}
SIGLIP_MAXLEN = 64


def normalise(s):
    return " ".join(s.split()) if s is not None else ""


def load_original(n_expected: int):
    import pyarrow.parquet as pq
    t = pq.read_table(R.CAPTIONS, columns=["id", "caption_original", "source", "license"]).to_pydict()
    ids = pq.read_table(R.PAIRS, columns=["id"]).column("id").to_pylist()
    if t["id"] != ids or len(ids) != n_expected:
        raise RuntimeError("HARD STOP: caption parquet rows are not in the pairs parquet's order")
    orig = [normalise(s) for s in t["caption_original"]]
    has = np.array([len(s) > 0 for s in orig])
    return orig, has, np.array(t["source"], dtype=object)


class CompositeProbe:
    """Mixed-trained early stopping: mean of the validation-Florence probe and the
    validation-original probe (the docked validation matrix is the two stacked)."""

    def __init__(self, p_a, n_a, p_b):
        self.p_a, self.n_a, self.p_b = p_a, n_a, p_b

    def score(self, P):
        return 0.5 * (self.p_a.score(P[:self.n_a]) + self.p_b.score(P[self.n_a:]))


def siglip_text(model, proc, texts, batch):
    out = np.empty((len(texts), 1152), np.float32)
    from experiments.plato_20261126.p5_pre_linear_ceiling import _extract_feature_tensor
    with torch.no_grad():
        for a in range(0, len(texts), batch):
            txts = [x.lower() for x in texts[a:a + batch]]
            inp = proc(text=txts, padding="max_length", truncation=True, max_length=SIGLIP_MAXLEN, return_tensors="pt")
            inp = {k: v.cuda() for k, v in inp.items() if hasattr(v, "cuda")}
            if inp["input_ids"].shape[1] != SIGLIP_MAXLEN:
                raise RuntimeError(f"SigLIP tokenizer did not pad to {SIGLIP_MAXLEN}: {inp['input_ids'].shape}")
            f = torch.nn.functional.normalize(_extract_feature_tensor(model.get_text_features(**inp)).float(), dim=1)
            out[a:a + len(txts)] = f.cpu().numpy()
    return out


def place(X, c_fine, w_fine, threads):
    from experiments.local_surgery_20261123.surgery_core import place_rows_ms10
    X = np.ascontiguousarray(X, np.float32)
    s15, i15 = faiss_exact_topk(X, c_fine, k=15, use_gpu=True)
    pos = place_rows_ms10(i15.astype(np.int32), lambda s: np.asarray(X[np.asarray(s)], np.float32),
                          w_fine, c_fine, threads=threads)
    return np.asarray(pos, np.float32), i15.astype(np.int32), s15.astype(np.float32)


def restricted_topk(Q, G, k):
    s, i = faiss_exact_topk(np.ascontiguousarray(Q, np.float32), np.ascontiguousarray(G, np.float32), k=k, use_gpu=True)
    return s.astype(np.float32), i.astype(np.int64)


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(R.CPU_THREADS)
    settings, sha = R.load_r6_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r6"]["h1"]; cfg1 = settings["r2"]["t1"]
    seeds = [int(s) for s in cfg["seeds"]]
    alphas = tuple(settings["p5_pre"]["ridge_alphas"])
    budget = str(cfg["budget_key"])
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- data, split, disjointness
    dino, cap, pool_rows, tr, va, te = load_pairs(settings)
    assert len(np.intersect1d(pool_rows[va], pool_rows[te])) == 0, "a held-out image row is also a validation image row"
    assert len(np.intersect1d(pool_rows[tr], pool_rows[va])) == 0, "a validation image row is also a fit image row"
    orig, has, source = load_original(len(dino))
    tr_o, va_o, te_o = tr[has[tr]], va[has[va]], te[has[te]]
    got = {"fit": int(len(tr_o)), "val": int(len(va_o)), "heldout": int(len(te_o))}
    if got != cfg["expected_has_text"]:
        raise RuntimeError(f"HARD STOP: rows with original text {got} != frozen {cfg['expected_has_text']}")
    for a, b in ((tr_o, te_o), (tr_o, va_o), (va_o, te_o)):
        assert len(np.intersect1d(a, b)) == 0 and len(np.intersect1d(pool_rows[a], pool_rows[b])) == 0, "split overlap"
    flo = load_stripped_captions()
    te_pos = np.flatnonzero(has[te])  # positions of the scored rows inside test_idx order (SigLIP cache order)
    assert np.array_equal(te[te_pos], te_o)
    R.log(TAG, f"rows with original text: {got}; scored rows {len(te_o):,}")
    out = {"counts": got, "n_scored": int(len(te_o)), "checks": {}, "train": {}, "stalls": []}
    np.savez(R.assert_writable(OUT / "scored_rows.npz"), te_o=te_o, te_pos=te_pos, tr_o=tr_o, va_o=va_o)

    c_fine = np.ascontiguousarray(l2_normalize(np.load(R.MAP19 / "levels" / "18" / "centroids.npy").astype(np.float32)))
    w_fine = np.load(R.MAP19 / "map" / "world-18.npy").astype(np.float64)
    t0 = time.monotonic()
    with R.gpu_lease("r6-h1", "round 6 H1: Qwen3/SigLIP2 embeds of original captions, translators, placement, 19.3M gallery", vram_gb=20):
        # ---------------- 1a. Qwen3
        emb = Qwen3Embedder(int(cfg["qwen3_batch"]))
        nchk = int(cfg["qwen3_contract_rows"])
        e_chk = emb([flo[i] for i in te[:nchk]])
        cs = (e_chk * cap[te[:nchk]]).sum(1)
        out["checks"]["qwen3_contract"] = {"rows": nchk, "min_cos": float(cs.min()), "mean_cos": float(cs.mean())}
        R.log(TAG, f"qwen3 contract {out['checks']['qwen3_contract']}")
        if float(cs.min()) < float(cfg["qwen3_contract_min_cos"]):
            raise RuntimeError(f"HARD STOP: Qwen3 contract failed (min cos {cs.min():.4f})")
        need = np.concatenate([tr_o, va_o, te_o])
        E = emb([orig[i] for i in need])
        del emb
        torch.cuda.empty_cache()
        Q_orig = np.zeros((len(dino), 1024), np.float32)
        Q_orig[need] = E
        R.save_npz(OUT / "qwen3_orig.npz", idx=need, v=E.astype(np.float16))
        # ---------------- 1b. SigLIP 2 text
        from transformers import AutoModel, AutoProcessor
        proc = AutoProcessor.from_pretrained(cfg["siglip_model"], local_files_only=True)
        sm = AutoModel.from_pretrained(cfg["siglip_model"], local_files_only=True, dtype=torch.bfloat16).cuda().eval()
        cache = R.R1_ROOT / "cache"
        mm = np.load(cache / "monet250k_siglip2_stripped_train_means.npz")
        assert np.array_equal(mm["test_idx"], te), "SigLIP cache is not in test_idx order"
        sig_img = l2_normalize(np.load(cache / "monet250k_siglip2_stripped_test100k_img.f16.npy").astype(np.float32))
        sig_txt_flo = l2_normalize(np.load(cache / "monet250k_siglip2_stripped_test100k_txt.f16.npy").astype(np.float32))
        s_chk = siglip_text(sm, proc, [flo[i] for i in te[:nchk]], int(cfg["siglip_batch"]))
        cs = (s_chk * sig_txt_flo[:nchk]).sum(1)
        out["checks"]["siglip_contract"] = {"rows": nchk, "min_cos": float(cs.min()), "mean_cos": float(cs.mean())}
        R.log(TAG, f"siglip contract {out['checks']['siglip_contract']}")
        if float(cs.min()) < float(cfg["siglip_contract_min_cos"]):
            raise RuntimeError(f"HARD STOP: SigLIP 2 text contract failed (min cos {cs.min():.4f})")
        sig_txt_orig = siglip_text(sm, proc, [orig[i] for i in te_o], int(cfg["siglip_batch"]))
        ntok = []
        for a in range(0, len(te_o), 4096):
            enc = proc(text=[orig[i].lower() for i in te_o[a:a + 4096]], padding=False, truncation=False)
            ntok += [len(x) for x in enc["input_ids"]]
        out["checks"]["siglip_orig_share_truncated_at_64_tokens"] = float(np.mean(np.array(ntok) > SIGLIP_MAXLEN))
        del sm
        torch.cuda.empty_cache()
        R.save_npz(OUT / "siglip_orig_txt.npz", v=sig_txt_orig.astype(np.float16), te_o=te_o)

        # ---------------- 2. translators
        def train(Xtr, Ytr, Xv, probe, ridge, s, shuffled=False):
            if shuffled:
                Ytr = Ytr[np.random.default_rng(int(cfg1["shuffle_seed"])).permutation(len(Ytr))]
            m, meta, st = RT.train_with_stall_rule(
                lambda ss: RT.train_translator_r3(Xtr, Ytr, Xv, probe, ridge, cfg1["chosen_loss"], ss, cfg1, budget), s)
            out["stalls"] += [dict(r, arm=("shuffled" if shuffled else "")) for r in st]
            return m, meta

        models = {}
        # orig-trained
        Xtr, Ytr, Xva, Yva = Q_orig[tr_o], dino[tr_o], Q_orig[va_o], dino[va_o]
        ridge_o = fit_ridge_rescaled(Xtr, Ytr, Xva, Yva, alphas=alphas)
        probe_o = T.ValProbe(Yva, int(cfg1["val_k"]))
        for s in seeds:
            m, meta = train(Xtr, Ytr, Xva, probe_o, ridge_o, s)
            models[f"orig-trained-s{s}"] = m
            out["train"][f"orig-trained-s{s}"] = {k: v for k, v in meta.items() if k != "history"}
            RT.save_translator(OUT / "ckpt" / f"orig_cos_s{s}.pt", m, ridge_o, meta)
        ridge_os = fit_ridge_rescaled(Xtr, Ytr[np.random.default_rng(int(cfg1["shuffle_seed"])).permutation(len(Ytr))], Xva, Yva, alphas=alphas)
        cs_ = int(cfg1["control_seed"])
        m, meta = train(Xtr, Ytr, Xva, probe_o, ridge_os, cs_, shuffled=True)
        models["ctrl-shuffled-orig"] = m
        out["train"]["ctrl-shuffled-orig"] = {k: v for k, v in meta.items() if k != "history"}
        RT.save_translator(OUT / "ckpt" / f"orig_cos_shuffled_s{cs_}.pt", m, ridge_os, meta)
        out["ridge_orig_alpha"] = ridge_o["best_alpha"]
        # mixed-trained
        Xtr_m = np.concatenate([cap[tr], Q_orig[tr_o]]); Ytr_m = np.concatenate([dino[tr], dino[tr_o]])
        Xva_m = np.concatenate([cap[va], Q_orig[va_o]]); Yva_m = np.concatenate([dino[va], dino[va_o]])
        ridge_m = fit_ridge_rescaled(Xtr_m, Ytr_m, Xva_m, Yva_m, alphas=alphas)
        probe_f = T.ValProbe(dino[va], int(cfg1["val_k"]))
        probe_m = CompositeProbe(probe_f, len(va), probe_o)
        for s in seeds:
            m, meta = train(Xtr_m, Ytr_m, Xva_m, probe_m, ridge_m, s)
            models[f"mixed-trained-s{s}"] = m
            out["train"][f"mixed-trained-s{s}"] = {k: v for k, v in meta.items() if k != "history"}
            RT.save_translator(OUT / "ckpt" / f"mixed_cos_s{s}.pt", m, ridge_m, meta)
        out["ridge_mixed_alpha"] = ridge_m["best_alpha"]
        out["n_pairs"] = {"orig": int(len(tr_o)), "mixed": int(len(Xtr_m)), "florence (round 3)": int(len(tr))}
        del probe_o, probe_f, probe_m
        # round 3's translators, unchanged
        for s in seeds:
            models[f"florence-plain-s{s}"] = RT.load_translator(V1 / "ckpt" / f"cap2dino_cos_s{s}.pt", cfg1, 1024, 768)[0]
            models[f"florence-aug-s{s}"] = RT.load_translator(V2 / "ckpt" / f"cap2dino_cos_aug_s{s}.pt", cfg1, 1024, 768)[0]
        models["ctrl-shuffled-r3"] = RT.load_translator(V1 / "ckpt" / "cap2dino_cos_shuffled_s42.pt", cfg1, 1024, 768)[0]
        ck = torch.load(V1 / "ckpt" / "cap2dino_cos_s42.pt", map_location="cpu", weights_only=False)
        ridge_f = {k: (np.asarray(v, np.float32) if isinstance(v, list) else v) for k, v in ck["ridge"].items()}

        # ---------------- 3. dock both texts for the scored rows
        texts = {"orig": Q_orig[te_o], "florence": cap[te_o]}
        V = {}
        for tname, X in texts.items():
            for name, m in models.items():
                V[f"{name}|{tname}"] = T.dock_np(m, X)
            V[f"ridge-orig|{tname}"] = l2_normalize(apply_ridge_rescaled(X, ridge_o).astype(np.float32))
            V[f"ridge-florence|{tname}"] = l2_normalize(apply_ridge_rescaled(X, ridge_f).astype(np.float32))
        V["oracle|image"] = dino[te_o]
        # re-docking check: round 3's saved held-out vectors for Florence text
        chk = {}
        for s in seeds:
            sv = np.load(V1 / f"docked_test_s{s}.npz")["v"].astype(np.float32)[te_pos]
            chk[str(s)] = float(np.abs(sv - V[f"florence-plain-s{s}|florence"]).max())
        out["checks"]["redock_vs_round3_max_abs"] = chk
        if max(chk.values()) > 2e-3:
            raise RuntimeError(f"HARD STOP: re-docked round-3 translators differ from round 3's vectors {chk}")
        del models
        torch.cuda.empty_cache()
        keys = sorted(V)
        out["vector_sets"] = keys
        # ---------------- placement
        R.check_all(TAG)
        pos, cen_cos = {}, {}
        for k in keys:
            p, _, s15 = place(V[k], c_fine, w_fine, R.CPU_THREADS)
            pos[k] = p; cen_cos[k] = s15[:, 0]
        R.save_npz(OUT / "placed.npz", **{f"{k}__pos": v for k, v in pos.items()}, **{f"{k}__cos1": v for k, v in cen_cos.items()})
        R.log(TAG, f"placed {len(keys)} vector sets")
        # ---------------- restricted gallery (100K held-out images): translator sets + SigLIP 2
        G = dino[te]
        rest = {}
        for k in keys:
            if k.startswith("oracle"):
                continue
            s_, i_ = restricted_topk(V[k], G, int(cfg["vote_k"]))
            rest[k] = (s_, i_)
        for tname, Xs in (("orig", sig_txt_orig), ("florence", sig_txt_flo[te_pos])):
            s_, i_ = restricted_topk(Xs, sig_img, int(cfg["vote_k"]))
            rest[f"siglip|{tname}"] = (s_, i_)
            out["checks"][f"siglip_top1_own_image|{tname}"] = float((i_[:, 0] == te_pos).mean())
        R.save_npz(OUT / "restricted_top50.npz", **{f"{k}__idx": v[1].astype(np.int32) for k, v in rest.items()},
                   **{f"{k}__sim": v[0].astype(np.float16) for k, v in rest.items()})
        # ---------------- full 19.3M gallery, 50 nearest rows (round 4's votes)
        R.check_all(TAG)
        gk = [k for k in keys if not k.startswith("oracle")]
        n = len(te_o)
        Q = np.concatenate([V[k] for k in gk])
        R.log(TAG, f"{len(Q):,} text vectors; full-gallery {int(cfg['vote_k'])}-NN")
        gs, gi = gallery_topk(Q, k=int(cfg["vote_k"]))
        R.save_npz(OUT / "gallery_top50.npz", **{f"{k}__idx": gi[j * n:(j + 1) * n].astype(np.int32) for j, k in enumerate(gk)},
                   **{f"{k}__sim": gs[j * n:(j + 1) * n].astype(np.float16) for j, k in enumerate(gk)})
    out["gpu_wall_s"] = round(time.monotonic() - t0, 1)
    out["complete"] = True
    R.write_result(OUT / "h1_gpu.json", out, settings, sha)
    R.log(TAG, f"done ({out['gpu_wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
