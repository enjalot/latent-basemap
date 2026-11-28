# Card038 — direct compact graph training at a fixed arithmetic budget

Issued 2026-09-12T14:06:36.265449+00:00 under the existing24h autonomous authority. CPU preparation first; root reviews and releases within the remaining September13 01:52:44UTC window. Planned cumulative GPU-stage cap5400s, wide arm1800s and compact arm3000s; canaries/preflight/attempts charged. Both leases, globalVRAM<30GiB/RSS<32GiB. No change to current033/034/035/037 jobs or public defaults.

## Why this is distinct

Cards016/020 tested compact approximation of a neural teacher's coordinates and did not qualify. That does not establish failure of direct graph training at smaller capacity. Sainburg etal.2021 §5.6/Fig15 compare direct graph loss and coordinate regression at limited width; direct optimization can choose a layout suited to the network. Their result uses MNIST/nonparametric targets, whereas our failed teacher was already neural and our target is DINO3D, so this is motivation, not a transferred result. Official UMAP documentation also permits custom architectures and defaults to much smaller networks than ours; that default is not evidence a tiny model can represent103.8Mimages.

Primary sources: https://escholarship.org/content/qt6dc0b8c0/qt6dc0b8c0.pdf (§5.6/Fig15); https://umap-learn.readthedocs.io/en/latest/parametric_umap.html .

CPU architecture inspection: H2048 residual bottleneck has14,170,627 parameters, H1024 has4,332,803 (3.2705× fewer;3.2718× fewer linear multiply-add operations per row). H768 was costed only and is NOT an admitted treatment. Ratios are not measured GPU speedups.

## Fixed experiment

Reuse original Card013300K full1536 DINO draw, exact binary directed15 graph and half-strength local radii from Card014 (sqrt of Card013radii); unchanged rows/radius scale. Fresh ResidualBottleneckMLP with3 outputs,3layers,neck_fraction.75, ReLU and linear output, no sigmoid/batchnorm/dropout. Construct each width independently at torchseed42 and persist full init/parameter hashes before training; different-width states cannot be bitwise identical. Reset training/sampler random seeds independently after initialization.

Two fits produce three declared comparison heads:

1. wide2048: exactly60,000 successful positive-LR updates.
2. compact1024: exactly180,000 successful positive-LR updates; persist60K/120K/180K snapshots and genuine resume checkpoints. The60Ksnapshot is the fixed equal-dose diagnostic;180K is the ONLY prospective compact candidate. Do not restart at60K or select an intermediate head by its score.

At180K, compact has about.917× the wide60K linear network arithmetic; actual elapsed/occupancy and input/sampler overhead are measured, not called exactly equal compute. Shared recipe: LR.001constant, AdamW modelWD.01,gradnormclip1,seed42,deviceFP16bank/AMP,batch16384,posratio.1,rankneg75000,fneg1,tanh4,binary15, half local-scale kernel. All replay/anchor/derivative/shape/activation/normalizer/grouped-objective/mid-near/density/correlation interventions off. Use original sampler, not034grouped noise. Match attempted sampler streams at common probes; AMP-skipped attempts and successful positive/noise exposure recorded separately, so do not falsely claim identical successful-edge exposure after unequal skips.

## Admission and engineering evidence

New isolated worktree with frozen executed imports; no edits to active runtimes. Existing core supports width and radius; no core change expected. Save model architecture/config consistently (load() must restore1024 rather than accidentally recreate2048). Resume binds width/dose/kernel/radii/data/seed/init/runtime/optimizer/precision and every scientific setting; wrong width/dose/radius rejects before restore. Preserve full Adam/scaler/RNG/PERM/epoch position and snapshots matching exact checkpoint states. Device canary: true mid-epoch/boundary resume bitwise equality for both widths with half radii active, eachwidthparametercount exact, outputload/forward identity, intervention active, wrong-config rejection. CPU radius/zero-gradient safeguards inherited and checked.

Measure two-dose throughput including actual checkpoint work for both widths. Both unchanged fits plus canaries, graph/setup/endpoints and conservative reserves must fit the5400scap/perarmcaps and remainingwindow. Stop admission on miss; no automatic dose truncation or width sweep.

After training, benchmark BOTH loaded models at strictFP32/TF32off on the same frozen250Kreference inputs, same8192forward batch, GPU resident input plus outputhostcopy. One warmup then5alternating passes, synchronized; requirefinite3Dcoordinates and CPU/GPUreferencefidelity. Reportmedian/dispersion, peakVRAM and parameterbytes. Primary speed gate compact/wide >=2× rows/sec. This is warm model+transfer speed, NOT a full-corpus disk-I/O speed claim. CPU scoring outsideGPUlease.

## One prospective candidate

Primary compact180K versus wide60K on original common250Kreference/10660queries, exactFP64/tie-aware B250/B2000 and full1536encoder15truth. Require both equal-nine paired95%CI lower bounds>=-.005, every-source loss<=.01, sparse8–10 meanloss<=.005 and eachsparsedecile<=.01,continuityloss<=.005, radiusSpearmanloss<=.02 AND radius-difference95%CIlower>=-.02, plus measuredwarmFP32speed>=2×. AND all gates. One seed/development; pass only licenses fresh confirmation or a larger support test.

Report compact60K equal-dose performance with the same metrics, clearly descriptive (not an alternate promotion route). Counts of final-inactive outputs, anisotropy and cross-card comparisons descriptive. Failure of compact180K is failure of this width/dose/recipe, not proof no smaller map can work. Existing distillation and scale gates remain immutable.
