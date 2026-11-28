"""Round 3 U3 e-means refit worker (runs under the e-means environment's python).

Spherical e-means (faiss.contrib.e_means.Emeans, in-memory GPU path as round 1/2's own rooms) on
the rows of an fp16 .npy, started from given centroids, revival disabled (unused_threshold from
the spec, frozen at 0.0 so each centroid keeps its identity and therefore its 3D position).
spec json: {"x": path, "init": path, "out": path, "epochs": int, "seed": int, "unused_threshold": float, "cap_gib": float}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from faiss.contrib.e_means import Emeans

spec = json.loads(Path(sys.argv[1]).read_text())
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, float(spec["cap_gib"]) * 1024 ** 3 / total))
torch.backends.cuda.matmul.allow_tf32 = False
X = np.load(spec["x"], mmap_mode="r")
n, d = X.shape
Xt = torch.empty((n, d), dtype=torch.float32, device="cuda")
for a in range(0, n, 262144):
    Xt[a:a + 262144] = torch.nn.functional.normalize(torch.from_numpy(np.asarray(X[a:a + 262144], np.float32)).cuda(), dim=1)
init = torch.from_numpy(np.load(spec["init"]).astype(np.float32)).cuda()
k = init.shape[0]
t0 = time.time()
em = Emeans(d, k, nepochs=int(spec["epochs"]), seed=int(spec["seed"]), spherical=True,
            unused_threshold=float(spec["unused_threshold"]))
C, lab = em.train(Xt, init_centroids=init)
torch.cuda.synchronize()
C_np = C.float().cpu().numpy()
C_np /= np.maximum(np.linalg.norm(C_np, axis=1, keepdims=True), 1e-12)
assert np.isfinite(C_np).all() and C_np.shape == (k, d)
np.save(spec["out"], C_np.astype(np.float32))
print(json.dumps({"n": n, "d": d, "k": k, "epochs": int(spec["epochs"]), "seed": int(spec["seed"]),
                  "seconds": round(time.time() - t0, 1), "recipe": {kk: (vv if isinstance(vv, (int, float, str, bool)) else str(vv)) for kk, vv in em.recipe.items()},
                  "peak_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)}), flush=True)
