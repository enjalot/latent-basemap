# Card040: learn a tiny correction from frozen pre-final features

CPU preparation issued 2026-09-12T15:56:55.001631+00:00 under the active24h authority; GPU release waits for root implementation review and the existing033→projection/confirmation→034→038 queue. WholeGPU-stage cap1800seconds, including bank build, canaries, attempts, two fixed fits, benchmark and evaluation projections. Fits each have600seconds maximum. Hard end September13 01:52:44UTC. Both leases, globalVRAM<30GiB, processRSS<12GiB. No changes to admitted code or public defaults.

## Why this follow-up has evidence

Card039 frozen tiny slope improves118-case B15 by.06614 but remains.04746 below the two-backbone repair. General/source/movement guards pass;1289 independent checks validate the honest fidelity FAIL. Frozen pre-final features retain variation lost by the final ReLU. Rather than fit another full input-to-map model, learn only the missing correction from that existing representation. Adapter literature motivates reuse, but does not establish our quality or displacement claims.

## Fixed model and training data

Use original12M/PCA7682D teacher T and fixed Card019 leaky continuation L, with original Card021 hashes. Let z(x) be T's final linear preactivation and h(x)=ReLU(z). Let F(x) be the same-weight slope.0001 readout from Card039. The target map is the original confirmed C(x)=FP32(T+0.01*(L-T)), composed inFP64. One T backbone forward supplies T,z,h and F; F's separate final linear readout is cheap but counted in actual benchmarking.

Reuse the ENTIRE existing Card019300K training draw, in its original row order. It is already a training support, not a new held-out sample. Assert no overlap with Card021 confirmation queries or032/037 fresh query reserves before projection. References may contain training rows, as in the existing evaluation. Use original rawFP16→FP32 PCA768→L2 inputs, storedFP32; no second FP16 training quantization. No draw enlargement, slope sweep, body fine-tuning or new embeddings.

CPU prepares300K inputs/ID provenance only. GPU builds one frozen feature bank at strictFP32,TF32off,batch256: z inFP32, F/T/C coordinates and target residual d=C-F inFP32. All body/output tensors frozen. Record exact PCA/model/input hashes, ordered row identity, pre/post activation checks, per-source counts and native target residual norms. Bank half-precision storage is not permitted. Target scalar s=sqrt(mean(d^2)); fail if zero/nonfinite. Normalize features separately for each basis with training-column mean and population std, std floor.001; compute statistics inFP64 then persistFP32. No evaluation-derived normalization.

Two matched readout arms, same initial readout weights, seed40040, AdamW LR.001constant,wd.01,gradnormclip1,FP32(noAMP), exactly20000 successful updates each, batch4096:

- post: G((h-mu_post)/sigma_post).
- pre: G((z-mu_pre)/sigma_pre), sole prospective candidate.

G=Linear(2048,64)→GELU→Linear(64,2). Last linear weights/biases start at exact zero; earlier weights share one persisted initialization. Output is FP32(F+s*G), composition inFP64. Zero G must reproduce F bitwise. This is a new unbounded correction formula: stability remains an empirical gate, not an analytic guarantee.

Each batch samples2048 training rows whose frozen h is all zero and2048 remaining rows, with replacement and one independent CPU row RNG. Both arms use identical row streams. At least40 inactive and40 active training rows are required; otherwise stop readiness honestly without enlarging/reselecting the draw. Loss is mean squared error between G and d/s. This balances the targeted training defect, without using held-out cases. All20K exposure and source counts are recorded; step checkpoints at5K/10K/15K/20K retain model,Adam,CPU sampler/global RNG,CUDA RNG and full immutable admission identity. No early checkpoint selection.

## Engineering and scoring

Real device canaries must prove frozen-body and row/target identity, zero-readout equality, nonzero student-only gradient, pre/post distinction on inactive features, same readout initialization and row draws, genuine resumed fit equality, wrongbasis/bank/normalization/dose rejection, finiteFP32 projection. The bank and sampler receipt should fail closed on a corrupt feature or target row. Measure actual bank/fit/projection costs; admit both unchanged fits and reserves inside1800seconds and the remaining window. No dose truncation.

Project the original exposed Card021 reference/10110 queries using strictFP32GPU,batch256 and identical PCA inputs for all paths. Compute T,L,F,post,pre in one shared-pass evaluation where possible; each path has its OWN reference and query outputs. Compose C=T+.01(L-T) inFP64. Retain all controls and validate CPU64/CPU32/GPU fidelity on fixed reference and failure spots. This is adaptive engineering evaluation, not a new confirmation. Never open Card037.

CPU exactFP64/tie-aware B15/B250/B2000 and paired2000 query bootstrapsseed40040. Pre must: gain>=.02 failureB15 withpositiveCI over BOTH post andF; be within.005 failureB15 ofC; lose<=.005 failureB250 versusT,C,F andpost; generalB250/B2000 pairedCIlower>=-.005 and each n>=100source loss<=.01 versusallfour; native generalmean<=.01,p99<=.05 againstT at original fixed radius. All requirements ANDed. Single seed, one candidate, no promotion from target MSE alone.

Actual warm projection benchmark: same100K PCA inputs from fixed training draw,residentGPU,strictFP32/TF32off,batch256,CPU outputcopy included; onewarmup then5alternating passes for T,C,post,pre. Pre must be>=1.5× as fast asC and take<=1.25× T's time. Parameter counts alone are not speed evidence. GPU outputs supply primary quality scores; CPU precision comparisons are diagnostic with original tolerances and cannot substitute afterfailure.

A pass licenses separate fresh-row confirmation, not public replacement. A failure is evidence about this fixed representation/readout/sampling recipe, not all adapters. Preserve all attempts, counts, receipts, code and exact model/feature provenance.

2026-09-12T15:59:21.041491+00:00 pre-output guard refinement: freeze a1800-row subset of the existing general10K panel with seed40041, store full1536 encoder15-neighbor truth within that panel, and require mean continuity loss<=.005 versus T,C,F andpost. Report paired panel differences. This is an additional prospective practical guard, before any040input preparation orcandidate projection/training.
