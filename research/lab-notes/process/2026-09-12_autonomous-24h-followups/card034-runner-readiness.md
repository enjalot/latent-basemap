# Card034 readiness after root review

Updated 2026-09-12T14:50:14.074835+00:00. CPU preparation passes; conditional GPU release only. No Card034 GPU job has run. The original readiness is preserved in `card034-runner-readiness-v1.md`.

Root owns this runtime and all scoring/releases. The runner now prepares Card038 in a different worktree. Executable runtime: `gsv:/data/latent-basemap/sandbox/card034-code`, commit `a22b159`, manifest SHA `9b0984dfba19710063c180c3be48bc5d4feb930596e88efa81b5e737b093db16`.

The scientific design remains three fresh 300K/2D heads, 60K successful updates each, with identical attempted grouped 9:1 streams. UMAP and learned-normalizer NCE are controls; only InfoNCE is a prospective candidate. The fixed InfoNCE coefficient is **16779.54690644897**, derived from the prescribed 16 training-only calibration batches. It matches initial model-gradient scale, not later gradients. The large coefficient is disclosed and is not tuned against quality.

Final repairs distinguish the original raw-parameter hash `589895f037d406ae` from the named/sorted hash `fc7eeddda0e3c1ae`; both identify the same unchanged initial tensors. A direct CPU import and tensor check exposed this difference before any device job. The actual GradScaler schema uses `_growth_tracker`, and the validator now loads that real state rather than an invented fixture field. Resume validation also binds the real model shapes, Adam moments/counters, coefficient, generator content, permutation length, actual exposure and checkpoint/manifest agreement. Full-state resume twins are mandatory on the device. Actual input-bank dtype/device/shape are reported directly by the standalone trainer.

The preflight exercises the shared production engine at 1K and 3K successful updates for **each** objective, including model/PERM setup and complete checkpoint serialization. The slowest measured rate conservatively admits all three unchanged 60K arms; no dose truncation. Card cap 7,200 seconds, cumulative 1,800 seconds per arm, both leases, global VRAM below 30 GiB, host RSS below 48 GiB, absolute end September 13 at 01:52:44 UTC. All attempts and controller time are charged, including failures.

CPU evidence: 28 objective/sampler checks, 30 validator cases, actual imports/init/calibration arithmetic, and the independent scorer/auditor's 1,936 checks on archived geometry. A tampered confidence interval is rejected, and beating only one control cannot pass. These are engineering checks, not research results. Actual-device resume/math and whole-recipe measured-cost gates are still required.

Order: active033 →029 retry →032 retry →035 full-corpus projection if available →037 fresh4M confirmation if selected →034. CPU scoring and audit run separately after trained/validated completion. No public model replacement is authorized by a development pass alone.
