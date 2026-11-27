"""Train a jina ladder arm by REUSING the proven image_map_pipeline knn/fuzzy/train, without editing that shared
file: monkeypatch a DATASETS entry at runtime, then dispatch the step. Parameterized by env (backward-compatible
defaults reproduce the original 2M-2D champion):
  MODE     draw mode / substrate suffix (proportional, sqrt_lang, en40, ...)   [required]
  SIZE     2m | 6m  (substrate dir + rankneg default)                          [default 2m]
  NCOMP    output dimension 2 | 3                                              [default 2]
  RANKNEG  rankneg_window (25% of N: 500000 @2M, 1500000 @6M)                  [default 500000]
Arm = champion md000/dose4/pos0.10/bs16k/fneg1.0/tanh4.0 + rankneg + n_components; x_residency OMITTED → default
'auto' (matches the existing jina heads → device_fp16). grouped+reuse + checkpoints via env (set by the driver).
Substrate f16 L2-normed; NOT flagged prenormalized so the pipeline re-_norm's it (cheap; corrects f16 denorm).
Usage: MODE=en40 [SIZE=2m] [NCOMP=2] [RANKNEG=500000] run_jina_ladder_arm.py {knn|fuzzy|train}
"""
import os, sys
import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap/experiments/sandbox")
sys.path.insert(0, "/home/enjalot/code/latent-basemap")
import image_map_pipeline as P

mode = os.environ["MODE"]; size = os.environ.get("SIZE", "2m")
ncomp = int(os.environ.get("NCOMP", "2")); rankneg = int(os.environ.get("RANKNEG", "500000"))
ds = f"jina-ladder-{size}-{mode}" + ("-3d" if ncomp == 3 else "")
sub = f"/data/latent-basemap/substrates/jina-ladder-{size}-{mode}"
arm = {"md": "000", "dose": 4, "extra": {"fneg_weight": 1.0, "neg_tanh_gamma": 4.0, "pos_ratio": 0.10,
                                         "rankneg_window": rankneg, "batch_size": 16384}}
if ncomp == 3:
    arm["extra"]["n_components"] = 3
P.DATASETS[ds] = {
    "load": (lambda s=sub: np.asarray(np.load(f"{s}/substrate.f16.npy", mmap_mode="r"), np.float32)),
    "subsets": (lambda s=sub: np.load(f"{s}/subsets.npy", allow_pickle=True)),
    "arms": {"champion-bs16k": arm},
}
step = sys.argv[1]
raise SystemExit({"knn": P.knn, "fuzzy": P.fuzzy, "train": P.train}[step](ds))
