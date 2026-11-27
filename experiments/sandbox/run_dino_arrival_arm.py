"""Card-005 DINO arrival arm trainer — reuse image_map_pipeline knn/fuzzy/train via a monkeypatched DATASETS entry
(no shared-file edit). Full DINOv2-1536, PRENORMALIZED substrate (skips the RAM-doubling _norm — memory guard),
x_residency=device_int8 (payload int8 ~ N*1536 bytes, NOT the ~44GB the all-array _norm path would spike), champion
md000/dose4/pos0.10/bs16k + rankneg (25% of N), grouped+reuse via env. Env: DINO_DRAW=t0|final, RANKNEG.
Usage: DINO_DRAW=t0 RANKNEG=500000 run_dino_arrival_arm.py {knn|fuzzy|train}
"""
import os, sys
import numpy as np
sys.path.insert(0, "/home/enjalot/code/latent-basemap/experiments/sandbox")
sys.path.insert(0, "/home/enjalot/code/latent-basemap")
import image_map_pipeline as P

mode = os.environ["DINO_DRAW"]; rankneg = int(os.environ.get("RANKNEG", "500000"))
ds = f"dino-arrival-{mode}"; sub = f"/data/latent-basemap/substrates/dino-arrival-{mode}"
arm = {"md": "000", "dose": 4, "extra": {"fneg_weight": 1.0, "neg_tanh_gamma": 4.0, "pos_ratio": 0.10,
                                         "rankneg_window": rankneg, "batch_size": 16384, "x_residency": "device_int8"}}
P.DATASETS[ds] = {
    "load": (lambda s=sub: np.asarray(np.load(f"{s}/substrate.f16.npy", mmap_mode="r"), np.float32)),
    "subsets": (lambda s=sub: np.load(f"{s}/subsets.npy", allow_pickle=True)),
    "prenormalized": True,                      # substrate is L2=1.0 on disk -> skip _norm (guard against the 44GB spike)
    "arms": {"champion-bs16k": arm},
}
step = sys.argv[1]
raise SystemExit({"knn": P.knn, "fuzzy": P.fuzzy, "train": P.train}[step](ds))
