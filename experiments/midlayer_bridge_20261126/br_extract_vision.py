"""B2 / B3a inputs: per-layer pooled states of DINOv2-base, SigLIP 2 and CLIP on the 50K MONET
thumbnails (one GPU lease). Files: OUT/cache/vision/<model>/<layer>_<pooling>.f16.npy.
Images are decoded on 8 CPU threads ahead of the GPU batch.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_models as M  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_vision as V  # noqa: E402

TAG = "extract_vision"
CACHE = C.OUT_ROOT / "cache" / "vision"
EXPECTED = {
    "b2.layers": {"dinov2": [3, 6, 9, 12], "siglip2": [7, 13, 19, 24, 27, "final"], "clip": [3, 6, 9, 12, "final"]},
    "b2.poolings": {"dinov2": ["cls", "mean"], "siglip2": ["mean"], "clip": ["cls"]},
    "extract.store_dtype": "float16",
}
BATCH = 256


def main() -> int:
    import pandas as pd
    import torch
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    b0 = C.read_result(C.OUT_ROOT / "results" / "b0_models.json", sha)
    if not b0["passed"]["all_models_verified"]:
        raise RuntimeError("HARD STOP: B0 model verification did not pass")
    mon = pd.read_parquet(C.OUT_ROOT / "data" / "monet_pairs_50k.parquet")
    n = len(mon)
    get = M.decode_thumbs(mon["pairs_row"].to_numpy())
    res_p = C.OUT_ROOT / "results" / "extract_vision.json"
    res = C.read_result(res_p) if res_p.exists() else {}
    res.pop("settings_sha256", None)
    with C.gpu_lease("br-extract-vision", "midlayer bridge B2: DINOv2-base / SigLIP 2 / CLIP per-layer states on 50K MONET images",
                     forecast_h=0.4, vram_gb=16):
        torch.backends.cuda.matmul.allow_tf32 = False
        for key in ("dinov2", "siglip2", "clip"):
            if key in res.get("done", {}):
                C.log(TAG, f"{key}: cached")
                continue
            C.check_all(TAG)
            ex = V.VisionExtractor(key, settings["models"][key], settings)
            outs, paths = {}, {}
            t0 = time.monotonic()
            last = t0
            batches = [list(range(a, min(n, a + BATCH))) for a in range(0, n, BATCH)]
            with ThreadPoolExecutor(8) as pool:
                fut = pool.submit(get, batches[0])
                for bi, b in enumerate(batches):
                    imgs = fut.result()
                    if bi + 1 < len(batches):
                        fut = pool.submit(get, batches[bi + 1])
                    feats = ex.run(imgs)
                    if not outs:
                        for k, v in feats.items():
                            paths[k] = CACHE / key / f"{k.replace('/', '_')}.f16.npy"
                            outs[k] = M.open_out(paths[k], n, v.shape[1])
                    for k, v in feats.items():
                        outs[k][b[0]:b[-1] + 1] = v.astype(np.float16)
                    if time.monotonic() - last > 60:
                        C.log(TAG, f"{key}: {b[-1] + 1:,}/{n:,} images, {(b[-1] + 1) / (time.monotonic() - t0):.0f}/s")
                        last = time.monotonic()
            for k in outs:
                M.close_out(outs[k], paths[k])
            res.setdefault("done", {})[key] = {"seconds": round(time.monotonic() - t0, 1), "keys": sorted(paths), "info": ex.info,
                                               "dims": {k: int(np.load(paths[k], mmap_mode="r").shape[1]) for k in paths}}
            ex.close()
            C.write_result(res_p, res, sha)
            C.log(TAG, key, json.dumps(res["done"][key])[:800])
    res["campaign_gib"] = C.dir_size_gib(C.OUT_ROOT)
    C.write_result(res_p, res, sha)
    C.log(TAG, "done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
