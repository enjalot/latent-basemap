"""B1 / B3a inputs: pooled hidden states of the four causal text models (one GPU lease).

Per model (qwen3emb first: its outputs are used only after B0's reproduction check passed):
  wiki prompts  -> entity_last at every used layer (depth layers + Doshi previous layers)
  fw120 chunks  -> chunk_last and chunk_mean at every used layer; qwen3emb also its own embedding
  qwen25 only   -> MONET captions (original, florence-stripped): mean and last at the depth layers
Files: OUT/cache/text/<model>/<dataset>_<pooling>_L<l>.f16.npy (rows in pool order).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_models as M  # noqa: E402

TAG = "extract_text"
CACHE = C.OUT_ROOT / "cache" / "text"
EXPECTED = {
    "b1.depth_fracs": [0.15, 0.35, 0.5, 0.75, 1.0], "b1.doshi_fracs": [0.35, 0.5],
    "extract.text_max_len": 512, "extract.padding_side": "left", "extract.batch_tokens_target": 65536,
    "extract.store_dtype": "float16",
}
ORDER = ("qwen3emb", "qwen25", "smollm2", "olmo2")


def main() -> int:
    import pandas as pd
    import torch
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    b0 = C.read_result(C.OUT_ROOT / "results" / "b0_models.json", sha)
    if not b0["passed"]["all_models_verified"]:
        raise RuntimeError("HARD STOP: B0 model verification did not pass")
    D = C.OUT_ROOT / "data"
    fw = pd.read_parquet(D / "fw120_50k.parquet")
    wiki = pd.read_parquet(D / "wiki_entities_10k.parquet")
    mon = pd.read_parquet(D / "monet_pairs_50k.parquet")
    res_p = C.OUT_ROOT / "results" / "extract_text.json"
    res = C.read_result(res_p) if res_p.exists() else {}
    res.pop("settings_sha256", None)
    bt = int(settings["extract"]["batch_tokens_target"])
    with C.gpu_lease("br-extract-text", "midlayer bridge B1: hidden states of 4 text LLMs on 10K entities + 50K chunks (+ qwen25 captions)",
                     forecast_h=0.5, vram_gb=22):
        torch.backends.cuda.matmul.allow_tf32 = False
        for key in ORDER:
            if key == "qwen3emb" and not b0["passed"]["qwen3emb"]:
                C.log(TAG, "qwen3emb reproduction check failed in B0: arm skipped (no fallback)")
                res.setdefault("skipped", {})["qwen3emb"] = "B0 reproduction below 0.999"
                continue
            spec = settings["models"][key]
            L = int(spec["n_layers"])
            lay = M.text_layers(settings, L)
            d = int(spec["hidden"])
            mdir = CACHE / key
            jobs = [("wiki", wiki["prompt"].tolist(), ["last"], lay["all"]),
                    ("fw", fw["chunk_text"].tolist(), ["last", "mean"], lay["all"])]
            if key == "qwen25":
                jobs += [("cap_original", mon["caption_original"].tolist(), ["last", "mean"], lay["depth"]),
                         ("cap_florence", mon["caption_florence_stripped"].tolist(), ["last", "mean"], lay["depth"])]
            tok, model = M.load_causal(spec)
            for ds, texts, pools, layers in jobs:
                tagk = f"{key}:{ds}"
                if tagk in res.get("done", {}):
                    C.log(TAG, f"{tagk}: cached")
                    continue
                C.check_all(TAG)
                paths = {(p, l): mdir / f"{ds}_{p}_L{l}.f16.npy" for p in pools for l in layers}
                outs = {k: M.open_out(v, len(texts), d) for k, v in paths.items()}
                emb = None
                if key == "qwen3emb" and ds == "fw":
                    emb_path = mdir / "fw_embed.f32.npy"
                    emb = M.open_out(emb_path, len(texts), d, np.float32)
                info = M.extract_text(tok, model, texts, layers, pools, outs, L, f"{TAG}:{tagk}", batch_tokens=bt, embed_out=emb)
                for k, v in paths.items():
                    M.close_out(outs[k], v)
                if emb is not None:
                    M.close_out(emb, emb_path)
                res.setdefault("done", {})[tagk] = {**info, "layers": layers, "poolings": pools, "files": len(paths)}
                C.write_result(res_p, res, sha)
                C.log(TAG, f"{tagk}: {json.dumps(info)}")
            del model
            torch.cuda.empty_cache()
    res["campaign_gib"] = C.dir_size_gib(C.OUT_ROOT)
    C.write_result(res_p, res, sha)
    C.log(TAG, "done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
