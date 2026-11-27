"""Train the 3D twin of an existing jina ladder arm (card-003 stage A), REUSING that arm's exact draw + kNN + fuzzy
graph (dimension-independent, symlinked by the driver). Monkeypatches a DATASETS entry pointing at the SOURCE arm's
substrate; champion recipe + n_components=3 + auto residency (device_fp16 at 2M, as in 2D); grouped+reuse via env. No shared-source edit; never
overwrites the source 2D arm. Usage: SRC_MODE=proportional run_jina_ladder_3d.py {train}
"""
import os, sys
import numpy as np
sys.path.insert(0, "/home/enjalot/code/latent-basemap/experiments/sandbox")
sys.path.insert(0, "/home/enjalot/code/latent-basemap")
import image_map_pipeline as P

src_mode = os.environ.get("SRC_MODE", "proportional")
ds = f"jina-ladder-2m-{src_mode}-3d"
sub = f"/data/latent-basemap/substrates/jina-ladder-2m-{src_mode}"   # the EXACT existing 2D draw
# Match the actual proportional 2D run: auto resolves to device_fp16 at 2M.
arm3d = {"md": "000", "dose": 4,
         "extra": {"fneg_weight": 1.0, "neg_tanh_gamma": 4.0, "pos_ratio": 0.10, "n_components": 3,
                   "rankneg_window": 500_000, "batch_size": 16384, "x_residency": "auto"}}
P.DATASETS[ds] = {
    "load": (lambda s=sub: np.asarray(np.load(f"{s}/substrate.f16.npy", mmap_mode="r"), np.float32)),
    "subsets": (lambda s=sub: np.load(f"{s}/subsets.npy", allow_pickle=True)),
    "arms": {"champion-bs16k": arm3d},
}
step = sys.argv[1]
raise SystemExit({"knn": P.knn, "fuzzy": P.fuzzy, "train": P.train}[step](ds))
