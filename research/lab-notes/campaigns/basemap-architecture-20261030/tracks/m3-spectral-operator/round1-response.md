# M3 response to independent round1 review

All six objections are accepted as requiring a design or interpretation correction. The original proposal, mathematics, bibliography, CPU artifacts and manifest remain unchanged. The governing revision is [round1-revised.md](round1-revised.md). The new [synthetic script](round1-revision-checks.py) and [results](round1-revision-checks.json) test only small algebraic fixtures; no GPU, corpus arrays, trained model, protected reserve, source-neighbor rebuild or queue was used. The script used the standard library, one thread, nice 19, hidden accelerators and a 384 MiB address-space cap. Its current-process VmHWM was 12,416 kB and arithmetic time about 0.008 s. The inherited process `ru_maxrss` value is recorded separately and is not presented as this interpreter's resident peak.

The revised proposal narrows the next claim to a matched auxiliary-supervision experiment. It does not claim an inference operator layer, unseen spectral ground truth, spectral mediation, a fully costed atlas, or population-shift robustness. The review found no error in the one-way heat formula; preserving that result does not defend the previous practical-target or cost omissions.

## R1 — Actual attachment and reattachment

**Accepted.** Exact-row replay was an algebra check and could not qualify a practical query rule. The revision fixes all rule components: normalize the canonical vector for this diagnostic, exhaustive FP64 squared-distance scan, k=15, adaptive Gaussian weights with bandwidth floor 10^-6, stable-ID tie breaking, matching-ID self exclusion, no other family masking, no reciprocal neighbors, and no support update. Independent roles remain family-disjoint. The declared query kernel can differ from the existing graph kernel and ordinarily does not reproduce a symmetrized training row.

The three errors now have different names and measurements: formula replay with P_i; actual self-excluded reattachment versus the stored field; and student versus its stored or one-way-extension label. For unseen points the last quantity is explicitly a mixture of extrapolation, attachment shift and approximation, not error against an identified true field. Bandwise standardized differences and missing reciprocal mass are both retained.

The new script reproduces the review's 1-NN error 0.245253 at t=1, alongside replay error 3.8×10^-17. It also applies the actual k=15 rule to a 32-node irregular circle, forming a symmetric source graph from the same outgoing kernel. Worst-row heat differences at t={1,2,4,8} are {0.098810,0.116398,0.091245,0.038950}; replay remains below 3.4×10^-16. The four standardized-band maximum discrepancies in that fixture are {0.352294,0.144362,0.149173,0.307480}, with the declared 0.05 floor. This closes a design/test-definition gap, not corpus attachment fidelity. The future audit must still measure that fidelity.

**Unresolved:** whether the declared practical attachment produces useful unseen labels. A bad extension does not mathematically invalidate the fixed-training-label S/C1 contrast, but limits its interpretation and can remove the case for spectral distillation. No expensive reciprocal-index or changed-support graph is hidden in the repair.

## R2 — Complete costs and bounded teacher population

**Accepted.** The initial document did not bound independently inserted teacher references or explicitly allocate the R_t(P)H bank. The revised diagnostic uses 256 fitted queries/4,096 fitted references, actual reattachment of those 256 queries, and 256 independent queries/2,048 independent references per source. Exactly 2,560 rows receive exhaustive support attachment, about 3.932 TFLOPs of dot products/source. Teacher geometry conclusions are panel-scoped; every trained neural model still gets the full 4,096-query/clean1M utility score.

The shared recurrence now accumulates both F and G=R_t(P)H. Eight FP64 accumulators occupy 2.048 GB, two FP32 recurrence arrays 256 MB, H 128 MB, and graph/degrees about 260 MB. Conversion is one bank at a time, so a 512 MB output file does not coincide with an unnecessary second whole copy. The memory/disk table includes graph transpose/merge buffers, degree arrays, probe projection, sentinel arithmetic, query/support tiles, top-k state, source read traffic, map-rank scans, source-distance severity gathers, and retention/deletion schedule. Replacing PCA/prototypes with one fixed random orthonormal projection eliminates unpriced fitting procedures; its 49.152 GFLOPs of projection still count.

No ANN or reverse-neighbor index exists in this recipe. Exact search remains costly: at the specified 32-query block size it reads about 246 GB of canonical vectors/source. Full map scoring and source-severity gathers are separately charged. Compatible existing exact truth is an explicit reuse condition; absent truth requires added computation and a new cost receipt, not an uncounted assumption. Host and GPU memory are separated from disk and stage time.

The initial ceilings are 2 GPU-stage hours, 32 CPU-core hours, 4 GiB new host working memory, 8 GiB peak GPU memory, 6 GiB scratch and 3 GiB retained across sequential sources. These are proposed envelopes, not measured admission evidence. A cost-only pilot on training/calibration roles must apply a 2× extrapolation safety factor and reject admission on an envelope breach. The continuation now has its own limits and uses the same target banks. The 512-channel/chart bundle has no implied cost approval.

**Unresolved:** actual kernel throughput, sparse-library workspace, storage locality and full scoring runtime. Those can block the future study even if the GPU arithmetic budget fits. The review has appropriately prevented treating a tiny synthetic check as a corpus workload benchmark.

## R3 — Same-probe comparison and honest mechanism claim

**Accepted.** The wider raw-probe bank was an uncontrolled change. C1 now receives exactly the same 32 geometric probes as S, repeated four times to match the 128-channel head. Both share the same probe transform and training-row normalization; S alone applies graph heat/band construction and its explicitly frozen per-channel scaling. C0 remains a no-auxiliary control in the same architecture. The unchanged native 3D model supplies incumbent context and is not relabeled equal support/work.

The primary estimand is now “this complete spectral-target recipe versus this undiffused same-probe recipe,” with the direct 3D source-neighborhood score as outcome. Spectral filtering changes target correlation/rank and scales; equal head width does not erase those changes. This is a controlled recipe contrast, not a universal operator-effect claim.

The revision explicitly accepts the affine-folding identity. The serving model is a pointwise MLP trained with graph-derived auxiliary labels, not a nonlocal function-to-function neural operator. The original 512-head/mixer is deferred and cannot be cited as architectural evidence merely because it has named bands.

Mean replacement is labeled a channel-necessity intervention. The jointly trained head can carry nonteacher residuals, and bypass/trunk changes can explain useful behavior. No extra teacher-decoder or detached-field fitting is tucked into the initial budget. The direct map gradient and auxiliary gradient are both shown in the recipe.

**Unresolved:** causal mediation by the actual spectral field values. A positive S/C1 result establishes the utility of the specified training intervention under its exposure/work conditions. It can remain an auxiliary-regularization result without identifying mediation. A further frozen/detached comparison would need a new allocation.

## R4 — Probe construction, normalization and null modes

**Accepted.** The new probe bank is a frozen 768×32 QR projection generated from PCG64 seed 20261030, with actual matrix bytes and library fingerprint retained. It uses uniform-training means/standard deviations, floor 10^-3 before clipping at ±5, and floor 0.05 after recentering. S targets have fixed uniform-row centering and per-channel RMS floor 0.05. β=0.1 is fixed for both auxiliary arms in both spaces, with no outcome-selected β or probe/band search.

The revision distinguishes input/probe normalization from source-truth preprocessing and the network input. It also avoids claiming that uniform probe centering removes stationary graph modes. Component and isolated mass, global versus component-constant energy, raw/scaled covariance spectra, effective rank, band energy, floor activation and numerical approximation tails are required. The full covariance audit is bounded to a fixed 8,192-row training panel; means and variances still cover the whole training support.

The complete-graph construction is retained as a real information counterexample: four accurate bands can remain scalar copies of the same rank≤32 probe span. Filters cannot excite probe-null eigenspaces, and standardization cannot repair that. The new script verifies the scalar complete-graph relation to about 1.1×10^-16. Gauge claims are conditional on the same frozen probes and operator.

A standalone-field ordering failure is scoped correctly: it rules against that field metric, while the matched learned decoder/auxiliary experiment can still be useful. Conversely successful target fit or larger effective rank does not establish 3D utility.

**Unresolved:** whether this particular small random-probe dictionary contains the relevant geometry. Random source projections are a deliberate reproducible minimal dictionary, not an assertion that PCA/RBF/learned eigenfunctions are unnecessary. A negative result rejects this recipe at adequate tested work rather than all spectral dictionaries.

## R5 — Concrete deferred atlas and valid comparison

**Accepted.** The revision removes the original simultaneous changes in probe count, bands, mixer, decoder and charts from the promised follow-up. The deeper four-hour option now continues the same S/C1 intervention to Wshort=323,102 updates. A competitive C0 cannot be ignored: it needs an explicit continuation reallocation or the strongest-control claim is withheld.

The deferred A recipe fixes a minimal-model checkpoint first, then freezes a 65,536-row training routing panel, predicted coarse code, 64 k-means++ centers, seed, 20 Lloyd passes, ties, empty-center repair, owner and second-membership rule. Frames use root centroids and RMS radii with stated floors. The root/code/router/frame state stays frozen while only a 28,163-parameter local residual decoder and chart embeddings train. Endpoint eligibility, duplicated-pair treatment, local negative population, chart scheduling and the absence of an agreement term are explicit.

Its evaluation separates whole-root, root with identical eligibility, and local coordinates in those same windows. The router baseline is a spatial tree from the same frozen neural root and training panel; retained A4M H0 is contextual unless support/population/root are genuinely matched. Both mean and p95 payload, source coverage, excluded mass, distortion, boundary motion and eligibility caches must be reported. A fixed rule that cannot match loading does not get a paired routing-win claim. Chart count, payload and examples/chart remain different axes.

The center assignments alone cost about 5.37 GFLOPs. Other extraction, membership, source-event filtering, caching and fitting work is unmeasured and explicitly unadmitted. This is an implementable next question, not a claim the atlas fits inside six hours.

**Unresolved:** the chart branch's utility, cost admission, fine-resolution behavior and scalability to 100M. Root/local coordinates remain different named frames, not a single global distance space.

## R6 — Three different shifts

**Accepted.** A final result schema separates (1) frozen-map density utility as references grow, (2) practical attachment fidelity on fixed support, and (3) operator/population shift when support and graph change. Current-target and original1M-target density scores remain mandatory and distinct. The same-index semigroup perturbation bound is not cited for a changed support set.

The review's one-way versus jointly undirected augmentation witness is carried forward: different stationary limits can occur even with exact arithmetic. That difference is not a bug in the declared one-way equation, nor evidence that F inference secretly represents a rebuilt population graph. Rare-support/bridge generalization stays empirical. No new corpus graph is requested to close this conceptual issue, and no T refit may rescue an F score.

**Unresolved:** universality under truly different support/population topology. The bounded 1M→4M frozen-reference ladder does not answer it.

## Freshness and reviewer closure request

The 03:36 evidence update is incorporated without altering historical originals. Newly complete OpenAlex neural 3D evidence is identified; neural H0 versus native H1 overview populations and costs are separated; local3D versus root3D native contrasts are not conflated. A new router is not credited merely against the weaker contextual source partition.

This revision seeks closure of the six **design-level** objections, while leaving numerical outcomes and admission pending. The surviving next test is smaller and more discriminating: cost-qualified bounded field/attachment audit, then the same minimal C0/C1/S networks on A1M in both spaces, with full-reference neural utility. The optional longer common-horizon S/C1 study competes for at most four additional GPU-stage hours inside the coordinator's 48-hour total portfolio.
