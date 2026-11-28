# B0: pinned environment for Part B

**What.** A separate venv at `gsv:/data2/latent-basemap-research/ruler-20261109/env/oct` matching the October receipts. The shared `latent-basemap/.venv` was not touched.

**October versions, from the October 31 stage receipt** (`structured-basemap-20261031/phase-b/p2-r2/qualification-01/gpu-paired-root-cost/retained/stage.json`): torch 2.11.0+cu128, numpy 2.4.4 (bundles OpenBLAS 0.3.31.188.0, `libscipy_openblas64_-32a4b2a6.so`, the binary named in the MONET frozen-PCA digest receipt), scipy 1.17.1, scikit-learn 1.8.0, numba 0.65.1, threadpoolctl 3.6.0, triton 3.6.0. The October `-cu12` NVIDIA libraries were kept at their exact versions.

**What could not be pinned.** Six small pure-Python packages that were also upgraded on November 9 have no October record: filelock 4.2.10, fsspec 2026.9.0, markupsafe 3.0.4, networkx 3.7, typing-extensions 4.16.0 are at the current versions; setuptools is 81.0.0 because torch 2.11 needs <82. llvmlite 0.47.0 was chosen by the resolver for numba 0.65.1. None of these do numerical work in the scored paths.

**Checks.** Package list hash `f107e686c20352cd1dfa092dfae18f4897296a2b85f46270e1db79acc6f829f8` (121 packages, `env/oct-freeze.txt`). Every Part B job starts through `experiments/ruler_20261109/envrun.sh`, which refuses to run if the hash changed. CUDA matmul works on the 5090 with torch 2.11.0+cu128. The MONET frozen-PCA digests pass on 60,000 training rows. L0 then reproduced October's placement bit for bit (see `l0-learning.md`), which is the real test.

**Note.** `download-r2.pytorch.org` is unreachable from inside the tool sandbox; the install ran outside it.
