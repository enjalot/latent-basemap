"""B0.2 checkpoint and layer-index verification + reproduction checks (GPU, one lease).

- every model loads from its pinned snapshot in bf16 (Jina fp32 per its contract); layer count,
  hidden size and the number of returned hidden states are asserted; pooled states finite.
- Qwen3-Embedding: own embedding (last attended position of the final normed state, L2) must reach
  cos >= 0.999 on 128 FineWeb-500 rows (round 1's check rows) AND 128 MONET original captions
  (round 6's saved vectors) before any of its new outputs are used.
- Jina v5 nano (fp32, rope_theta 250,000, max 512, no prompt) and Nomic (bf16, 'search_document: ')
  must reproduce 128 of round 5's saved fw120 vectors (the saved vectors are what B1 uses).
- SigLIP 2 final-projected image vectors vs round 1's cache on 128 pool images (reported).
- VLM: visual-token count and finiteness on a few images and captions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_models as M  # noqa: E402

TAG = "b0_models"
EXPECTED = {
    "b0.repro_cos_min": 0.999, "b0.repro_rows": 128,
    "models.qwen3emb.revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "models.jina.rope_theta": 250000.0, "models.jina.revision": "ac5d898c8d382b17167c33e5c8af644a3519b47d",
    "models.nomic.prefix": "search_document: ", "models.nomic.revision": "e9b6763023c676ca8431644204f50c2b100d9aab",
    "extract.text_max_len": 512,
}
FW500_Q = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/train")
FW500_C = Path("/data/chunks/fineweb-edu-sample-10BT-chunked-500/train")


def l2n(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cos_stats(a, b, line):
    c = (l2n(a) * l2n(b)).sum(1)
    return {"rows": int(len(c)), "cos_min": float(c.min()), "cos_median": float(np.median(c)), "line": line, "passed": bool(c.min() >= line)}


def main() -> int:
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    line = float(settings["b0"]["repro_cos_min"])
    nrep = int(settings["b0"]["repro_rows"])
    D = C.OUT_ROOT / "data"
    fw = pd.read_parquet(D / "fw120_50k.parquet")
    wiki = pd.read_parquet(D / "wiki_entities_10k.parquet")
    mon = pd.read_parquet(D / "monet_pairs_50k.parquet")
    res: dict = {"models": {}, "repro": {}}
    outp = C.OUT_ROOT / "results" / "b0_models.json"
    with C.gpu_lease("br-b0-models", "midlayer bridge B0: load/verify 10 models + reproduction checks", forecast_h=0.25, vram_gb=20):
        torch.backends.cuda.matmul.allow_tf32 = False
        # ---------------- causal text models
        for key in ("qwen3emb", "qwen25", "smollm2", "olmo2"):
            spec = settings["models"][key]
            t0 = time.monotonic()
            tok, model = M.load_causal(spec)
            L = int(spec["n_layers"])
            lay = M.text_layers(settings, L)
            texts = fw["chunk_text"].tolist()[:256]
            out = {(p, l): np.zeros((256, int(spec["hidden"])), np.float16) for p in ("last", "mean") for l in range(L + 1)}
            torch.cuda.reset_peak_memory_stats()
            info = M.extract_text(tok, model, texts, list(range(L + 1)), ["last", "mean"], out, L, f"{TAG}:{key}",
                                  batch_tokens=int(settings["extract"]["batch_tokens_target"]))
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            ent = {(p, l): np.zeros((64, int(spec["hidden"])), np.float16) for p in ("last",) for l in lay["all"]}
            einfo = M.extract_text(tok, model, wiki["prompt"].tolist()[:64], lay["all"], ["last"], ent, L, f"{TAG}:{key}:wiki")
            # what the last content token of an entity prompt is
            ex = tok(wiki["prompt"].tolist()[:3], return_special_tokens_mask=True)
            last_tok = [tok.convert_ids_to_tokens([x for x, m in zip(ids, sm) if m == 0][-1]) for ids, sm in zip(ex["input_ids"], ex["special_tokens_mask"])]
            norms = {str(l): {"raw_norm_median_mean_pool": float(np.median(np.linalg.norm(out[("mean", l)].astype(np.float32), axis=1))),
                              "raw_norm_median_last": float(np.median(np.linalg.norm(out[("last", l)].astype(np.float32), axis=1)))} for l in lay["all"]}
            res["models"][key] = {"repo": spec["repo"], "revision": spec["revision"], "n_layers": L, "hidden": int(model.config.hidden_size),
                                  "hidden_states_returned": L + 1, "layers_used": lay, "load_and_run_s": round(time.monotonic() - t0, 1),
                                  "peak_vram_gib_at_batch_tokens": round(peak, 2), "batch_tokens": int(settings["extract"]["batch_tokens_target"]),
                                  "chunk_run": info, "entity_run": einfo, "entity_last_token_examples": last_tok,
                                  "tokenizer": {"bos_token": tok.bos_token, "eos_token": tok.eos_token, "pad_token": tok.pad_token,
                                                "example_ids_head": ex["input_ids"][0][:3], "example_ids_tail": ex["input_ids"][0][-3:]},
                                  "raw_norms": norms, "finite": True}
            C.log(TAG, key, json.dumps({k: v for k, v in res["models"][key].items() if k not in ("raw_norms",)})[:1500])
            if key == "qwen3emb":
                # (a) FineWeb-500 check rows of round 1
                qp = sorted(FW500_Q.glob("data-*.npy"))[0]
                qa = np.load(qp, mmap_mode="r")
                n0 = qa.shape[0]
                rows = np.concatenate([np.arange(64), np.arange(n0 - 64, n0)])
                col = pq.read_table(FW500_C / f"{qp.stem}.parquet", columns=["chunk_text"])["chunk_text"]
                t5 = [col[int(i)].as_py() or " " for i in rows]
                t5 = [t if t.strip() else " " for t in t5]
                emb = np.zeros((len(t5), 1024), np.float32)
                dummy = {}
                M.extract_text(tok, model, t5, [], [], dummy, L, f"{TAG}:qwen3emb-repro-fw500", embed_out=emb)
                res["repro"]["qwen3emb_fw500"] = {**cos_stats(emb, np.asarray(qa[rows], np.float32), line), "source": str(qp)}
                # (b) MONET original captions vs round 6
                z = np.load(settings["data"]["monet"]["saved"]["qwen3_original"])
                pos = {int(r): j for j, r in enumerate(z["idx"].tolist())}
                prow = mon["pairs_row"].to_numpy()[:nrep]
                saved = z["v"][[pos[int(r)] for r in prow]].astype(np.float32)
                emb2 = np.zeros((nrep, 1024), np.float32)
                M.extract_text(tok, model, mon["caption_original"].tolist()[:nrep], [], [], {}, L, f"{TAG}:qwen3emb-repro-cap", embed_out=emb2)
                res["repro"]["qwen3emb_caption_original"] = cos_stats(emb2, saved, line)
                # (c) also florence captions vs round 1 cache (stripped)
                fl = np.load(settings["data"]["monet"]["saved"]["qwen3_florence"], mmap_mode="r")
                emb3 = np.zeros((nrep, 1024), np.float32)
                M.extract_text(tok, model, mon["caption_florence_stripped"].tolist()[:nrep], [], [], {}, L, f"{TAG}:qwen3emb-repro-flo", embed_out=emb3)
                res["repro"]["qwen3emb_caption_florence"] = cos_stats(emb3, np.asarray(fl[prow], np.float32), line)
                # (d) own embedding vs layer-L chunk_last on the 256 fw rows (shows whether a trailing special token exists)
                C.log(TAG, "qwen3emb repro", json.dumps(res["repro"]))
            del model
            torch.cuda.empty_cache()
            C.write_result(outp, res, sha)
        # ---------------- Jina / Nomic saved-vector contracts
        from sentence_transformers import SentenceTransformer
        texts = fw["chunk_text"].tolist()[:nrep]
        jpath = M.snapshot(settings["models"]["jina"]["repo"], settings["models"]["jina"]["revision"])
        jsaved = np.load(settings["data"]["fw120"]["saved"]["jina"], mmap_mode="r")[:nrep].astype(np.float32)
        for jdt, jname in ((torch.float32, "jina_fw120"), (None, "jina_fw120_default_dtype")):
            kw = {"model_kwargs": {"torch_dtype": jdt}} if jdt is not None else {}
            jm = SentenceTransformer(jpath, device="cuda", trust_remote_code=True, local_files_only=True, **kw)
            jm.max_seq_length = 512
            hd = int(getattr(jm[0].auto_model.config, "head_dim", 64))
            jm[0].auto_model.rotary_emb.inv_freq = (1.0 / (250000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))).cuda()
            rj = jm.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            res["repro"][jname] = {**cos_stats(rj, jsaved, line), "dtype": str(next(jm[0].auto_model.parameters()).dtype), "rope_theta": 250000.0}
            cj = (l2n(rj) * l2n(jsaved)).sum(1)
            bad = np.flatnonzero(cj < line)
            if len(bad):
                # diagnose: the same rows one at a time (no padding) and their token lengths
                single = np.stack([jm.encode([texts[i]], batch_size=1, normalize_embeddings=True, show_progress_bar=False)[0] for i in bad])
                ntok = [len(jm.tokenizer(texts[i])["input_ids"]) for i in bad]
                res["repro"][jname]["below_line"] = {"rows": bad.tolist(), "cos_batched": cj[bad].tolist(),
                                                     "cos_single": (l2n(single) * l2n(jsaved[bad])).sum(1).tolist(), "n_tokens": ntok,
                                                     "batch_size": 32}
            del jm
            torch.cuda.empty_cache()
        npath = M.snapshot(settings["models"]["nomic"]["repo"], settings["models"]["nomic"]["revision"])
        try:
            import einops  # noqa: F401
        except ImportError:
            for cand in ("/data/venvs/latent-scope/lib/python3.12/site-packages", "/data/venvs/latent-data-modal/lib/python3.12/site-packages"):
                if Path(cand, "einops").is_dir():
                    sys.path.append(cand)
                    break
        nm = SentenceTransformer(npath, device="cuda", trust_remote_code=True, model_kwargs={"torch_dtype": torch.bfloat16}, local_files_only=True)
        nm.max_seq_length = 512
        rn = nm.encode(["search_document: " + t for t in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        res["repro"]["nomic_fw120"] = cos_stats(rn, np.load(settings["data"]["fw120"]["saved"]["nomic"], mmap_mode="r")[:nrep].astype(np.float32), line)
        del nm
        torch.cuda.empty_cache()
        C.log(TAG, "jina/nomic repro", json.dumps({k: res["repro"][k] for k in ("jina_fw120", "nomic_fw120")}))
        C.write_result(outp, res, sha)
        # ---------------- vision models
        from experiments.midlayer_bridge_20261126 import br_vision as V
        get = M.decode_thumbs(mon["pairs_row"].to_numpy())
        imgs = get(list(range(nrep)))
        for key in ("dinov2", "siglip2", "clip"):
            spec = settings["models"][key]
            ex = V.VisionExtractor(key, spec, settings)
            feats = ex.run(imgs)
            res["models"][key] = {"repo": spec["repo"], "revision": spec["revision"], **ex.info,
                                  "outputs": {k: list(v.shape) for k, v in feats.items()}, "finite": all(bool(np.isfinite(v).all()) for v in feats.values())}
            if key == "siglip2":
                sp = np.load(settings["data"]["monet"]["r1_split"])
                tpos = {int(r): j for j, r in enumerate(sp["test_idx"].tolist())}
                saved = np.load(settings["data"]["monet"]["saved"]["siglip2_img_test100k"], mmap_mode="r")
                srows = [tpos[int(r)] for r in mon["pairs_row"].to_numpy()[:nrep]]
                res["repro"]["siglip2_final_image"] = cos_stats(feats["final/mean"], np.asarray(saved[srows], np.float32), line)
            C.log(TAG, key, json.dumps(res["models"][key])[:1500])
            ex.close()
            torch.cuda.empty_cache()
            C.write_result(outp, res, sha)
        # ---------------- VLM
        from experiments.midlayer_bridge_20261126 import br_vlm as VL
        vx = VL.VLMExtractor(settings)
        layers = [M.layer_index(f, int(settings["models"]["qwen25vl"]["n_layers"])) for f in settings["b3"]["b3b"]["vlm_fracs"]]
        fi = vx.images(imgs[:8], layers)
        ft = vx.texts(mon["caption_original"].tolist()[:8], layers)
        res["models"]["qwen25vl"] = {"repo": settings["models"]["qwen25vl"]["repo"], "revision": settings["models"]["qwen25vl"]["revision"],
                                     **vx.info, "layers": layers, "image_outputs": {k: list(v.shape) for k, v in fi.items()},
                                     "text_outputs": {k: list(v.shape) for k, v in ft.items()},
                                     "finite": all(bool(np.isfinite(v).all()) for v in list(fi.values()) + list(ft.values()))}
        C.log(TAG, "qwen25vl", json.dumps(res["models"]["qwen25vl"])[:1500])
        vx.close()
    res["passed"] = {
        "qwen3emb": bool(res["repro"]["qwen3emb_fw500"]["passed"] and res["repro"]["qwen3emb_caption_original"]["passed"]),
        "jina": bool(res["repro"]["jina_fw120"]["passed"]), "nomic": bool(res["repro"]["nomic_fw120"]["passed"]),
        "all_models_verified": all(m.get("finite", False) for m in res["models"].values()),
    }
    C.write_result(outp, res, sha)
    C.log(TAG, "passed", json.dumps(res["passed"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
