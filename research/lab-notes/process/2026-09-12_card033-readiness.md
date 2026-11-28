# Matched 4M 3D scale-up admitted after fresh confirmation

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/substrates/card033-scale4m/`, `gsv:/data/latent-basemap/sandbox/card033-code/`; [protocol](2026-09-12_autonomous-24h-followups/card033-scale4m-conditional.md), [release](2026-09-12_autonomous-24h-followups/card033-launch-release.json).

Card031 passes every fresh gate and its independent audit. Card033 is now queued after the full-corpus reference-density audit. Two fresh 4M full-D DINO 3D heads compare ordinary versus half-strength local scale at 800K successful positive-LR updates each. The same initialization, graph, dose, negative recipe and device FP16 inputs are used. The original 2M real-only draw is preserved as a byte-identical prefix, with 2M additional eligible real-image rows.

Isolated runtime commit `8b7ecab` is pushed to `basemap-100m/card033-scale4m`. CPU validation passes 23 completion/resume cases and 24 scorer checks. A real stored checkpoint also passes the adapted schema check. Mandatory exhaustive-graph numerical/cost checks, full-4M device resume tests and two-point training timing remain before production. Nine GPU-stage hours is a cap, not an estimate; graph is capped at 1,800 seconds, each arm at 14,500 cumulative seconds, and the owner's September13 01:52:44 UTC deadline remains binding. Admission stops rather than shortening the draw or dose.

Data preparation required two honest repairs. The first attempt wrote a partial array then failed on the final 2M-prefix slice length. The next build produced valid bytes but reached 64,448 MiB RSS because scattered memory-mapped source pages remained resident. Both attempts and receipts are preserved. Explicitly discarding copied source mapping pages produced the same data SHA in 49.18 CPU seconds at 19,822 MiB peak RSS under a 32 GiB service limit. No GPU training occurred during these repairs. The same bounded-residency precaution was added to Card032's streaming scan before its launch.

The frozen 4M evaluation uses the original development instrument and source/sparse/continuity guards. Card031 is a prerequisite, not independent confirmation of models that have yet to be trained. No public model replacement follows automatically.

## 13:08UTC: graph and device admission pass; first800K arm training

The exhaustive4M graph, independent neighbor/radius checks,23-case CPU validator and real4M device canary all pass. The canary proves ones-radius equivalence, an active half-radius effect, true resume equivalence and specific wrong-arm/radius rejection. Two-point timing measures61.85 updates/s. Its conservative estimate is13,850.83seconds per800K arm,27,701.66seconds for both, within all unchanged caps and the wall deadline. Ordinary3D began13:07:41UTC; half3D follows automatically. Observed globalVRAM22.56GiB; service peak host memory about37.87GiB.

Card036 freezes CPU analysis of every100/200/400/600/800K snapshot before the first100K snapshot exists. This will describe training-dose efficiency without changing033's endpoint, dose or verdict.
