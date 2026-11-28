"""E2 inputs (A4): fetch facebook/dinov2-base and openai/clip-vit-large-patch14 (the only network use;
weights + configs only), then embed the first 510,000 random-2m rows (500,000 map rows, 10,000 query
rows) from the same 256px thumbnails with DINOv2-B/14, DINOv2-g/14 (the surgery campaign's cached
model and its s0_embed preprocessing for both DINOv2 models), CLIP-B/32 and CLIP-L/14 (the CLIP image
processor). fp16 memmaps under e2/emb/, resumable.
  python -m experiments.embedding_push_20261126.e2_embed --download   (CPU, network)
  python -m experiments.embedding_push_20261126.e2_embed              (GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_data as D  # noqa: E402

TAG = "e2_embed"
OUT = C.EP_ROOT / "e2"
EXPECTED = {"e2.n_map": 500000, "e2.n_query": 10000, "e2.batch": 128, "e2.impl_check_rows": 64, "e2.impl_cos_min": 0.999}
DL = {"facebook/dinov2-base": ["config.json", "model.safetensors", "preprocessor_config.json"],
      "openai/clip-vit-large-patch14": ["config.json", "model.safetensors", "preprocessor_config.json", "tokenizer.json",
                                        "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"]}


def download(S, sha) -> int:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    res = {}
    for repo, files in DL.items():
        got = {}
        for f in files:
            cached = try_to_load_from_cache(repo, f, cache_dir="/data/hf/hub")
            if isinstance(cached, str) and os.path.exists(cached):
                got[f] = "cached"
                continue
            try:
                hf_hub_download(repo, f, cache_dir="/data/hf/hub")
                got[f] = "downloaded"
            except Exception as exc:  # recorded; the arm is skipped downstream (no fallback)
                got[f] = f"FAILED: {type(exc).__name__}: {str(exc)[:300]}"
        res[repo] = got
        C.log(TAG, repo, json.dumps(got))
    res["cache_gib"] = C.check_hf_cache()
    C.write_result(OUT / "download.json", res, S, sha)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    if a.download:
        return download(S, sha)
    e0 = C.read_result(C.EP_ROOT / "e0" / "e0_audit.json", sha)
    if not e0["gate"]["e2"]:
        raise RuntimeError("HARD STOP: E0 gate for E2 not passed")
    dl = C.read_result(OUT / "download.json", sha)
    ok = {r: all(not str(v).startswith("FAILED") for v in dl[r].values()) for r in DL}
    C.check_all(TAG)
    cfg = S["e2"]
    n = int(cfg["n_map"]) + int(cfg["n_query"])
    sh, lo = D.random2m_shard_local(S)
    sh, lo = sh[:n], lo[:n]
    th = D.Thumbs(S)
    models = {"dinov2_giant": True, "dinov2_base": ok["facebook/dinov2-base"], "clip_b32": True, "clip_l14": ok["openai/clip-vit-large-patch14"]}
    p = OUT / "embed_results.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        res.pop(kk, None)
    res["skipped"] = {m: "download failed or needed authorisation" for m, v in models.items() if not v}
    dims = {m: int(cfg["models"][m]["dim"]) for m in models}
    (OUT / "emb").mkdir(parents=True, exist_ok=True)
    arrs = {m: np.lib.format.open_memmap(OUT / "emb" / f"{m}.partial.f16.npy", mode="r+" if (OUT / "emb" / f"{m}.partial.f16.npy").exists() else "w+",
                                         dtype=np.float16, shape=(n, dims[m])) for m in models if models[m]}
    donef = OUT / "emb" / "done.json"
    done = int(json.loads(donef.read_text())["rows"]) if donef.exists() else 0
    bs = int(cfg["batch"])
    with C.gpu_lease("ep-e2-embed", "E2: DINOv2-B/g + CLIP-B/32, L/14 on 510K thumbnails", vram_gb=16, job_timeout_s=3 * 1.0 * 3600):
        from huggingface_hub import snapshot_download  # noqa: F401
        enc = {}
        enc["dinov2_giant"] = D.DINO(S["assets"]["dinov2_giant_dir"], "bfloat16")
        if models["dinov2_base"]:
            enc["dinov2_base"] = D.DINO("facebook/dinov2-base", "bfloat16")
        enc["clip_b32"] = D.CLIPImg("openai/clip-vit-base-patch32", "float16")
        if models["clip_l14"]:
            enc["clip_l14"] = D.CLIPImg("openai/clip-vit-large-patch14", "float16")
        # implementation checks (first 64 rows): DINOv2 s0 preprocessing vs the HF processor; CLIP-B/32 here (fp16) vs fp32
        pil = D.decode_parallel(th.read_many(sh[:int(cfg["impl_check_rows"])], lo[:int(cfg["impl_check_rows"])]))
        impl = {}
        for m in ("dinov2_giant", "dinov2_base"):
            if m in enc:
                c_ = (enc[m].images(pil) * enc[m].hf_reference(pil)).sum(1)
                impl[m] = {"vs": "BitImageProcessorPil", "cos_min": float(c_.min()), "cos_median": float(np.median(c_)), "passed": bool(c_.min() >= float(cfg["impl_cos_min"]))}
        c32 = D.CLIPImg("openai/clip-vit-base-patch32", "float32")
        c_ = (enc["clip_b32"].images(pil) * c32.images(pil)).sum(1)
        impl["clip_b32"] = {"vs": "same processor, float32 forward", "cos_min": float(c_.min()), "passed": bool(c_.min() >= float(cfg["impl_cos_min"]))}
        del c32
        res["impl_checks"] = impl
        C.write_result(p, res, S, sha)
        C.log(TAG, "impl", json.dumps(impl))
        pre_same = None
        if "clip_l14" in enc:
            pre_same = enc["clip_b32"].proc.to_dict() == enc["clip_l14"].proc.to_dict()
        res["clip_processors_identical"] = pre_same
        t0 = time.monotonic(); r0 = done
        ex = ThreadPoolExecutor(max_workers=C.CPU_THREADS)

        def prep(a_, b_):
            pils = D.decode_parallel(th.read_many(sh[a_:b_], lo[a_:b_]))
            dino_arr = np.stack(list(ex.map(D.DINO.pre, pils)))
            px = enc["clip_b32"].pixel(pils)
            return dino_arr, px, pils
        nxt = ex.submit(prep, done, min(n, done + bs)) if done < n else None
        while done < n:
            e = min(n, done + bs)
            dino_arr, px, pils = nxt.result()
            nxt = ex.submit(prep, e, min(n, e + bs)) if e < n else None
            for m in ("dinov2_giant", "dinov2_base"):
                if m in enc:
                    arrs[m][done:e] = enc[m].embed_arrays(dino_arr).astype(np.float16)
            arrs["clip_b32"][done:e] = enc["clip_b32"].embed_pixels(px).astype(np.float16)
            if "clip_l14" in enc:
                arrs["clip_l14"][done:e] = (enc["clip_l14"].embed_pixels(px) if pre_same else enc["clip_l14"].images(pils)).astype(np.float16)
            done = e
            if (done // bs) % 200 == 0 or done == n:
                for v in arrs.values():
                    v.flush()
                donef.write_text(json.dumps({"rows": done}))
                C.heartbeat(); C.check_wall()
                C.log(TAG, f"{done:,}/{n:,} ({(done - r0) / max(time.monotonic() - t0, 1e-6):.0f} img/s)")
        ex.shutdown()
    for m, v in arrs.items():
        v.flush(); del v
        os.replace(OUT / "emb" / f"{m}.partial.f16.npy", OUT / "emb" / f"{m}.f16.npy")
    res["embedded"] = {"rows": n, "models": sorted(arrs), "seconds": round(time.monotonic() - t0, 1)}
    res["complete"] = True
    C.write_result(p, res, S, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
