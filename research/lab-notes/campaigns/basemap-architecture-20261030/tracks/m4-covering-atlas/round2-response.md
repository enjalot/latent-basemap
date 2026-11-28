# M4 round 2 response to independent review

The [revised proposal](round2-revised.md) answers **R2-1 through R2-4** without adding a mandatory architecture fit or expanding the 3.00-hour screen. The original proposal, math, sources, checks, receipts and manifest remain frozen. The [review](../../reviews/m4-covering-atlas/round2-review.md) was read in full and its supplied SHA256 verified. This is a design repair, not a corpus result or execution authorization.

## R2-1 — source boundary and candidate-union tie semantics

**Accepted.** The previous phrase “top-15 identities” was not sufficient for a source truth distribution with more than fifteen positive-mass IDs. The revision now distinguishes the directed at-most-fifteen-neighbor **geometry training graph** from the **complete source-boundary identity/mass table** used for selectors, W's refinement and evaluation. The latter contains all strict IDs and every boundary ID, with masses 1 and `(15−strict_count)/boundary_count`. Its source eligibility, numerical tie contract, table hash and cutoff/count metadata freeze before use. Complete positive support, including unsampled boundary IDs, is excluded from W's negative pool.

W keeps a bounded event count by drawing fifteen positive slots **with replacement** per nonempty anchor, proportional to its complete positive mass inside the owner. It draws three allowed negatives per positive slot, averages the sixty events per anchor and then averages anchors. Thus its expected positive term is the conditional source-mass-weighted mean, while the completed dose is exactly **1,966,080 positive and 5,898,240 negative slots**. These are not distinct identities. Zero-positive-mass anchors remain in evaluation, and an empty required negative pool fails qualification. This keeps the old worst-case event bound but can exceed the old realized count when few positives were eligible; the repaired pilot must measure it rather than assume unchanged runtime.

The optional union now has an explicit probability law. Each map independently chooses a uniform fixed-size subset of its complete candidate boundary tie, without replacement within the map. With marginal inclusion a_jm, expected union inclusion is `1−product_m(1−a_jm)`. We report exact expected recall, unique count and duplicate-slot waste, not a fictitious deduplicated fractional list or a realized list. The union still loads/scans three views and never supplies the production choice. If it cannot fit, omit this optional diagnostic prospectively before weakening mandatory one-view comparisons.

**Evidence:** the [tiny revision receipt](round2-revision-checks.json) has seventeen source-positive IDs carrying mass fifteen; the omitted boundary record contributes exactly **1/45** recall. Conditional teacher probabilities are verified as **3/8,3/8,1/8,1/8** in a partly eligible boundary example. Exhaustive enumeration of twenty-seven independent three-way map draws gives expected unique count **19/9**, true inclusion **19/27** and duplicate-slot waste **8/9**; a shared lottery instead gives 1 and 1/3. This validates the distinction, not trained performance.

## R2-2 — warmup, state transfer and selector pairing

**Accepted.** The 8,192 checkpoint is now explicitly a **warmup/parity** checkpoint. The sole complete scientific screen uses 32,768-step banks and the completed 4,096-step refinement/selectors plus mandatory scoring. A pre-intervention I/D null cannot stop the family for lack of diversification. The 1,024 refinement/selector checkpoints are training/recovery diagnostics; no extra selector fit or intermediate utility comparison is required.

Execute the common bank warmup once, then deep-copy parameters, Adam first/second moments and counters, the 32,768-step scheduler position, clip/numerical configuration and next event cursor. D changes only its objective at update 8,193. I and D do **not** reset moments or schedules. The physical bank work is 8,192 shared updates plus 24,576 per branch, while both logical arms retain the common exposure in their ledgers. This avoids redundant identical computation and does not expand the existing head-stage allowance.

W+ copies W0's weights but resets Adam moments/counters and starts its new 4,096-step schedule. Linear selector pairs and MLP selector pairs each start from identical copied parameter bytes, fresh zero moments, identical schedules and a shared query-ID tape across I/D; geometry-derived utility labels may differ. The initialization rule, runtime identity and actual initial bytes are recorded. This is stronger than merely requesting equal random seeds.

**Evidence:** the fixture checks deep-copy independence, retained warmup counters and the W reset rule. It is a state-machine sketch, not validation of a future framework checkpoint loader. That loader must pass the bounded numerical pilot.

## R2-3 — hard resource envelope, retention and pilot

**Accepted.** The revised card adds numerical admission caps:

| Limit | Pilot | Complete card |
|---|---:|---:|
| Host memory, including pinned buffers and charged file cache | 2 GiB | 8 GiB |
| Incremental device working state | 1 GiB | 2 GiB |
| Newly written peak scratch, including provisional retained outputs/atomic copies | 512 MiB | 8 GiB |
| Retained artifacts | 64 MiB | 2 GiB including pilot |
| Free-space floor after scratch allowance | 8 GiB | 8 GiB |
| Time | 12 minutes/.25 CPU-core-hours | Original 3.00 stage-hours/6 CPU-core-hours |

The pilot is capped at **200 update equivalents total**, allocated across all required configurations, plus at most 128 training-role scoring queries against 65,536 references. Pilot states/labels cannot be promoted to the scientific fit. Its preparation, failures and profiling stay inside the original .20h slot. Main fitting restarts from registered state; pilot exposure is disclosed separately within the same training-role union.

Source blocks are at most 128×8,192, with at most four live distance/workspace block equivalents. Complete truth uses two-pass threshold/boundary construction and a global **32,000,000 ID/mass-entry cap**; overflow is a resource failure, never permission to truncate ties. Geometry head forwards reuse at most 1,952 distinct record keys per update and gather outputs back to original events without changing normalization. Forecasts use **1.25× measured operation cost plus fixed IO/initialization**, the actual reuse path, complete tie passes and mandatory artifact verification.

The retention policy explicitly keeps W0/W+, released W choices, both banks, all four selectors, common bodies, full teacher truth/labels, final canonical coordinate caches, all mandatory policy/density/budget profiles, bootstrap/tail/coverage reports, the complete common warmup fork state and actual-dose/resource logs. Common bodies and nested reference caches are shared by manifest/index; other intermediate recovery tensors are temporary and counted during atomic replacement. Numeric arrays use fixed-dtype binary/NPY layouts and compression provides no admission credit. Predicted memory/scratch/retention must fit within 80% of its hard cap, after known copies/buffers, reserving 20% for overhead/error. Peak scratch includes retained outputs. Final output above 2 GiB is an admission failure rather than outcome-dependent deletion. No mandatory arm or unfavorable profile can disappear to make the comparison fit.

The future job requires enforceable limits and available bytes at least scratch allowance plus the free-space floor; periodic checks can stop it if concurrent work consumes that margin. No controller, allocation, corpus or GPU operation was performed now. These remain limits to qualify, not measured throughput claims.

## R2-4 — empty-owner and degenerate-region API

**Accepted.** m0 is fitted on the 12,288 selector-**fit** queries. An owner with none immediately returns view zero and `NO_FIT_OWNER`; predicted utilities cannot override it. W independently chooses W0 when its selector-**calibration** owner is empty. The revision explicitly overrides the older math note's inconsistent word and separates the two roles.

That forced fallback also exposes a small mathematical qualification: the `2 eta+.01` regret bound applies to supported owners using the predicted-utility margin rule. A forced missing-fit fallback can have regret one, so its frequency and performance are reported separately. The MSE expectation bound is written as `2 sqrt(3 MSE)+.01` when MSE averages over three outputs.

Region input requires finite ordered bounds. Positive-area rectangles must have representable finite positive area. A point returns its tree owner and N/A omitted-area fraction. A zero-width or zero-height line returns `UNSUPPORTED_LINE_RECTANGLE`; reversed bounds, nonfinite values and overflowing/underflowing area get explicit errors. No epsilon inflation, silent sorting or reference lookup is allowed. Release mismatch is checked first.

**Evidence:** the fixture covers both line directions, a point on tree cuts, reversed/nonfinite bounds, area overflow/underflow, version mismatch, the four-view truncation rule and missing-fit fallback. Its source-free registry example returns omitted-area fraction .75 for a rectangle intersecting sixteen equal cells.

## Scope, checks and choice between rounds

The standard-library revision check passed in approximately .0003 seconds, one process, nice 19, CUDA hidden, all prescribed thread caps one, and a 256 MiB address-space limit. `/proc/self/status` records current-executable peak resident memory **13,436 KiB** and virtual peak **21,072 KiB**. The raw rusage counter is retained separately, as in the original receipt. These exact rational/state/API checks do not establish tensor parity, corpus recall or production memory use.

The actual one-view policy, oracle and optional union remain distinct. The 3.00-hour initial and conditional 4.50-hour density follow-up caps are unchanged and still compete for the same M4 allocation within the campaign's 48 hours.

**Choice between rounds:** prefer this round 2 screen if the immediate allocation asks for better displayed neighbor fidelity. Prefer the repaired round 1 screen if compatible switches are the primary question. Do not combine their objectives or run both automatically. Native 3D and the wide-head control may make either extra mechanism unnecessary; the portfolio should retain that possibility.
