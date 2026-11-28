# OpenAlex and MONET hierarchy campaign — October 18, 2026

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/`; implementation at `gsv:/home/enjalot/code/latent-basemap/experiments/hierarchy/`.
**Window:** October 18, 00:37:12–12:37:12 UTC; October 17, 8:37 p.m. through October 18, 8:37 a.m. EDT.
**Status:** active, owner-authorized 12-hour research goal. The [revised plan](../../guides/plan-hierarchical-relayout.md) incorporates the completed OpenAlex campaign.

## Scope and comparison

Test whether hierarchy improves both OpenAlex and MONET, using existing MONET
assets for scale checks while preserving an end-to-end OpenAlex comparison.
The previous transductive panel hierarchy probe is a mechanism lead, not an
unseen-query result. The incumbent OpenAlex recipe now uses 2M-trained 300K
heads, 4M short-refined support and conditional placement (2D 100 / 3D 10).
Its fixed fresh-query B15 is 15.8227% / 10.1533% in 2D and 17.5200% /
11.7760% in 3D on 250K / 2M reference panels. Both dimensions pass the
registered broader/cohort/movement checks. Dense superiority over the supplied
2D atlas remains unresolved. The 5K final test rows remain sealed.

The completed campaign's 128-window, 47,059-anchor-per-window default UMAP
test failed. The new paired local test changes negative sampling from 5 to 60
on exactly those graphs and windows. It measures local fit quality before
spending on full stitching and unseen placement. Its training-window scores
are not global map recall or a held-out quality claim.

The plan also adds matched parent/child hierarchies, density-adaptive windows,
graph-aware halos, fixed boundary context, strong refined-parent controls and
separate zoom-level versus flattened-map evaluation. The old approximate
"window ceiling" is a limit for window-restricted retrieval, not a universal
bound on global stitched-map recall. Observed panel plateaus do not prove a
dimensional ceiling.

## Authorized disk reclamation

**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/reclamation-20261018-v1/`.

Before starting the new goal, removed thirteen verified campaign files:
two smaller vector caches, two conditional-probability scratch arrays, six
arrays for unsuccessful alternative global affinities, and three redundant
large t-SNE restart files. Gross reclaimed allocation is 72.0393 GiB. Compact
replacement checkpoints use 0.3576 GiB, giving **71.6817 GiB net**. Free space
after cleanup is about 357.03 GiB on `/data`; `/data2` has about 313.91 GiB.

The three compact states retain exact coordinates, gains, momentum, parameters
and original metadata, with an explicitly bound shared p100 affinity state.
The interrupted 3D state's original metadata is preserved alongside its audited
successful-update count of 1894. This verifies numerical state reconstruction,
not a new optimization step. Checksum tombstones identify every removal and
its rebuild or restoration path. The smaller 2M vector cache is reproduced
exactly by the retained 4M cache prefix, including its original NPY hash.

All source embeddings, IDs, graphs, neural checkpoints, selected supports,
coordinate outputs, per-query scores, figures, contracts and audits remain.
The post-cleanup retained-evidence audit rehashes all **334** files from the
completed campaign's final audit and passes in 3.85 seconds. Original manifests
remain historical records; retired bulk files are resolved through the new
reclamation ledger. No MONET or other owner's artifacts were deleted.

## Initial registration and execution

The campaign contract is `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/contract.json`
(SHA256 `9e7f1bfdc7e25a9c51a1365c940c95cb0a83a2572a09af47deb1908ea2a9653b`).
It reserves 60 GiB for new outputs, preserves 150 GiB free on both data volumes,
requires 16 GiB available host memory, limits aggregate CPU use to 26 threads,
and retains both GPU leases and the 30 GB whole-device limit. Finalist selection
closes at hour 10, fit admission at hour 11, and all work closes at the original
12-hour cutoff. Independent CPU and GPU work can overlap within these limits.

At 00:46 UTC, launched two durable systemd studies with independent process-group
resource monitoring. Their original study deadline is about 02:16 UTC:

- `hierarchy-monet-geometry-20261018.service`: eight CPU threads, 32 GiB cgroup
  limit; training-window geometry for CLIP 4M and DINO-PCA768 12M, plus actual
  103,816,750-row CLIP map density in both dimensions. The full maps and source
  embeddings exist. A full-corpus kNN graph has not been established. The
  geometry outputs are unfiltered window candidates; role exclusions and graph
  qualification must precede fitting them.
- `hierarchy-openalex-window-pilot-v2-20261018.service`: four workers with four
  threads each, 48 GiB cgroup limit; dimensions 2/3, windows 0/16/32/48/64/80/96/112,
  negative rates 5/60, and 200 epochs. Inputs reuse the qualified local kNN
  graphs and fixed ownership. Each rate-5 replay must match its old coordinates
  exactly. Scores include the native and refined-4M anchor controls on the same
  sampled training witnesses.

The first OpenAlex version reproduced the 2D window-0 control, then encountered
a multiprocessing spawn import collision between two modules named `common`.
It was stopped after 106.94 seconds. A preserved successor uses the unique
`hierarchy_common` module and reuses the verified control. Scientific settings,
roles, resource allowance and original study deadline are unchanged. The
successor was observed completing 10 of 32 cases at 00:49 UTC. MONET had already
completed full-map geometry in both dimensions; comparative quality remained
unmeasured at this observation.

## Evaluation policy

OpenAlex selection uses the old development queries and identical reference
populations for every comparison. The current best recipe, direct native and
4M-affine controls stay visible. Promotion requires at least 0.5 percentage
point gain on both tight panels with positive family-adjusted paired intervals,
no more than 0.5 point broader loss and no more than 1 point cohort-macro loss.
Movement and boundary definitions are registered before scoring. A different
unused query panel confirms finalists; the prior campaign's already-opened
fresh queries are not called a new confirmation.

MONET quality studies must bind CLIP or DINO representation, reference identities,
training/test exclusions, duplicate/self policy and source cohorts before
candidate scores. Training-graph containment, transductive layouts, unseen
placement and full-corpus evaluation are distinct results. Stored k15 edges
must be qualified before use; induced subgraphs can miss local neighbors.
The full OpenAlex projection and product package are outside this research
window. Relevant new papers and material findings will update the library.

## 00:56 UTC — initial diagnostics complete; full OpenAlex pair admitted

The MONET geometry study finishes in 255.57 seconds including its monitor, with a sampled 5.08 GB process-group RSS peak. Median full-corpus occupancy at the 4M training-map 50K radius is 1,293,338 points in 2D and 1,292,022.5 in 3D. The radius enclosing 50K full-corpus points is about 0.134 / 0.197 of that training radius. Stored-graph containment at 50K training windows averages 88.54% / 90.29% for CLIP 4M and 93.61% / 92.70% for DINO-PCA768 12M. These are geometry and stored-edge diagnostics, not exact full-source recall. Original training versus full-map coordinate replay differs by at most 4.77e-6 / 5.72e-6 in the sampled CLIP witnesses; the two serialized maps are not claimed bit-identical.

The recovered OpenAlex paired pilot completes all 32 cases in 225.66 seconds including its monitor, with a sampled 13.56 GB aggregate RSS peak. All 16 rate-5 controls reproduce their old local coordinates exactly. Within-window map B15 credited against the stored global source graph rises from 11.97% to 21.70% in 2D and 17.15% to 26.15% in 3D. The strong 4M-refined anchor control scores 16.56% / 25.89% on the same training witnesses. The 3D incremental lead is small. These figures are neither globally stitched recall nor unseen-query scores.

A fixed full 128-window-per-dimension rate-60 study is registered before query scoring and launched as `hierarchy-openalex-nsr60-full-20261018.service`. It reuses 16 exact pilot fits and performs 240 new fits, preserving the earlier graph, initialization, ownership, 200-epoch schedule and alignment. The guarded fit forecast is 52.76 minutes, with a 90-minute study cap and 3 GiB allocation. Dimensions become available for independent placement/scoring as soon as their 128 windows assemble. The primary query comparison keeps the replicated conditional-placement, 4M-affine and direct-native controls, broader/cohort/boundary guards and a fixed 54-contrast family. A separate matched conditional-placement study is planned before opening candidate query scores, so geometry is not judged solely through an affine-only transport. MONET graph/role qualification can proceed independently.

## 01:12 UTC — exact MONET graph audit and matched OpenAlex placement

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-clip4m-graph-audit-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-nsr60-placement-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-identity-metadata-v1/`.

The retained CLIP 4M graph is audited on 512 fixed training calibration rows
against exhaustive FP64 dot products of FP32-normalized original vectors, with
exact self exclusion and a complete boundary-tie scan. Mean top-15 membership
recovery is 99.4792%, p10 100%, minimum 86.6667%; no boundary ties occur. The
prospectively registered mean gate was 99.5%, so this graph fails qualification
for truth. Its existing containment results remain approximate diagnostics.
The next full-density windows will receive exact local graphs. Eight independent
CPU full-reference witnesses agree to at most 1.11e-15. Worker time is 20.07 s;
controller time 25.07 s, sampled peak device allocation 17,556,307,968 bytes,
sampled process-group RSS 9,772,609,536 bytes. Both GPU leases are released.
The summary hash is `46f0bbc48b42a6a5a32714a9fb735a6314b87567b36e74e69cb5f5ceb816f232`.

OpenAlex 2D training-window assembly completes at 01:09 UTC while 3D fitting
continues. The separately registered placement study uses the same affine
ridge/linear cap and native total cap, then fixed independent conditional
placement with 100 / 10 updates, the selected 4M control's scale, and unchanged
FFT/Barnes-Hut kernels. The old selected recipe replays 32 rows bit-exactly in
both dimensions before candidate scores. The scalar force and finite-difference
checks pass. Its own 90-minute cap, 4 CPU threads and 20 GiB RSS guard overlap
with the 16-thread window fitter. The affine family retains seed 2026101887;
the conditional family uses 2026101888. Both have 54 contrasts and 100K paired
bootstrap draws. They are separate exploratory families, not a combined
campaign-wide confidence guarantee; fresh confirmation is still required.

MONET role preparation is now compacting the existing full-corpus IDs, SSCD
family labels and source cohorts into about 2.1 GiB of numeric metadata. One
object-encoded source field is loaded at a time, under a 22 GiB process-group
guard; no embedding copy is made. Missing family labels have a separate validity
flag and must not collapse into a shared family. This enables local-fit exclusions
for known reserved roles and new unseen query families. New GPU local graph work
depends on that role split, not on OpenAlex CPU scoring. At this stage no new
candidate has a held-out quality result.

## 01:25 UTC — OpenAlex full fit complete; MONET regional roles frozen

OpenAlex completes all 256 local windows and both assemblies in 1,794.70 s
including the monitor, versus the guarded 3,165.50 s forecast. The peak sampled
process-group RSS is 13,530,546,176 bytes. The 2D conditional map completes its
100 updates in 73.99 s; its independent point-batch replay differs by exactly
zero, fixed anchors remain unchanged, and all exported points satisfy the
native-relative displacement cap of 5. The 3D placement and shared quality
comparison remain running. The fit completion alone is not a quality result.

MONET numeric identity/family/cohort metadata finishes in 221.30 s, stores
2,180,152,518 bytes and peaks at a sampled 9.07 GB process-group RSS. All
103,816,750 IDs and family labels have valid canonical encodings. The regional
role study excludes 2,315,675 known reserved rows and their 2,306,084 known
families, including both existing CLIP and DINO validation/test roles and the
common MONET benchmark roles. Jina's multilingual indices are a different
namespace and are not applied to image rows. The retained 4M draw joins exactly
to the source identities and normalized features on 2,048 fixed witnesses.

The 32 full-density views retain 48,178–48,640 reference images each. Each view
has 128 development and 128 reserved confirmation images, balanced between the
inner and outer halves of its original native-map window. Across all views,
the 8,192 query identities and SSCD families are distinct, absent from native
4M training, and excluded from every local reference. Their normalized-vector
digests are also mutually distinct; a scan of all 4M training vectors finds no
exact match. Confirmation vectors are used only for this identity exclusion;
their neighbors and quality stay unopened.

Exact local graph construction is running independently on the GPU. It saves
30 nonself neighbors plus an explicit self column, and development truth uses
complete FP64 boundary bands with fractional credit. Eight training and eight
query CPU witnesses check each window. It writes no embedding cache. At 01:24
UTC, 11 of 32 regions are complete; the first takes 18.78 s. A separate fitting
canary checks a 100-loop parent prefix and a 200-loop flat fit in both dimensions
against the ordinary 200-epoch API. The frozen optimizer saves intermediate
snapshots after zero-based loop indices, so the API argument is `[99, 200]`.
This is a prefix of the 200-loop schedule, not a standalone 100-epoch schedule.

## 01:29–01:51 UTC — first matched results; stronger-parent follow-up

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/`;
`gsv:/home/enjalot/code/latent-basemap/experiments/hierarchy/`.

The OpenAlex nsr60 placement study completes in 1,222.86 s including its monitor
and peaks at 3,714,998,272 bytes sampled RSS. Its summary SHA256 is
`0ac88dd8f73941c54bebd645104f55dbc759033558013ed29357acf552cd7e91`.
All owned coordinates are reconstructed from local transforms, the old selected
recipe replays 32 rows exactly in both dimensions, fixed support remains
unchanged during placement, independent query batches agree, and exhaustive
metric witnesses plus an independent 256-draw bootstrap replay pass.

| Original development queries, conditional placement | Original B15 | Dense B15 |
| --- | ---: | ---: |
| Selected 4M support, 2D | 16.3027% | 10.4120% |
| Native-parent nsr60 hierarchy, 2D | 15.1907% | 9.5240% |
| Selected 4M support, 3D | 17.9133% | 12.2013% |
| Native-parent nsr60 hierarchy, 3D | 16.7027% | 10.1973% |

Both dimensions fail the registered tight and retention gates. In 3D, original
B15 loses 3.62 points on seams versus 1.02 on interiors. Neither these strata nor
the within-window training gain alone identify the causal mechanism. The next
comparison retains the stronger parent and all 4M support/search identities.

The strong-parent training pilot completes at 01:40 UTC in 255.67 s including
its monitor, sampled RSS peak 1,890,496,512 bytes. Its summary hash is
`95bb6867114537c1353e17e24c0cf8ecb8b705858605023e5aad06552ddd51df`.
In 2D, hard and tapered variants improve within-window global-source B15 by
5.163 and 1.090 points over the refined parent and pass the fixed training gate.
In 3D, hard improves 0.488 point, below the fixed 0.5-point threshold, while
taper loses 0.859 point. The 3D pair is not advanced. The full 2D follow-up
reuses eight exact pilot fits and fits 120 more windows, retaining the additional
2M support coordinates exactly. The matched query comparison was registered
before its candidate scores, with a 54-contrast primary conditional family
(seed 2026101893) and a separate secondary affine family (seed 2026101894).
These exploratory families do not replace fresh confirmation.

MONET parent-prefix parity succeeds in both dimensions: `[99,200]` snapshots
contain the first 100 loops and the final 200-loop state; the latter exactly
matches ordinary scalar-200 fitting. All 32 parent/flat fits finish at 01:35
UTC in 375.90 s including the monitor, with sampled RSS peak 12.39 GB.
The four-child graph stage first fails after one complete region because its
own CUDA context persists after releasing the leases. The successor runs each
region in a fresh GPU subprocess, so context lifetime ends with the region;
it preserves the original 02:31:48 UTC deadline and reuses the first region
after checking all hashes. It finishes 32 regions / 128 exact child graphs at
01:42 UTC in 466.09 s. The failed attempt and recovery remain in the ledger.

The matched hierarchy and restart fits finish at 01:44 UTC in 370.92 s including
the monitor, sampled RSS peak 10,131,161,088 bytes. The hierarchy allocates a
100-loop parent prefix plus 71 loops to each of four overlapping children,
each containing ceil(0.35N) references. This is about 199.4N row-epochs versus
200N for flat fitting and a parent-plus-whole-region restart. It is not an
equal wall-clock or graph-construction budget. The restart control was added
prospectively, expanding the primary family from 12 to 18 contrasts before
any MONET candidate quality was computed.

| MONET regional conditional placement | 2D B15 | 3D B15 |
| --- | ---: | ---: |
| Native geometry | 0.3092% | 0.7227% |
| Parent100 prefix | 1.7253% | 3.1185% |
| Flat200 | 1.9043% | 3.1543% |
| Whole-region restart100 | 1.7253% | 3.0534% |
| Four-child hierarchy | 1.7415% | 3.2324% |

Evaluation completes at 01:48 UTC in 90.16 s including its monitor, sampled RSS
peak 196,333,568 bytes; summary hash
`8a82f9e130df1daead3d251cfb855b4fbb22d8aafb9ecb2974e1431de32f7100`.
Every one of the 128 queries per region has an independent scalar affine check
and exhaustive map-recall check; four query rows independently replay the
conditional optimizer. The bootstrap resamples paired means of 16 selected
regions per dimension, with 100K draws, a fixed 18-contrast family and an
independent 256-draw replay. It does not establish corpus-wide confidence from
these preselected views.

Both dimensions pass against the native conditional control but fail against
flat and restart controls. Only 6/16 2D and 7/16 3D regions have nonnegative B15
change against flat200. The 2D hierarchy also loses 1.787 B2000 points against
restart100. References participated in regional fitting; development queries
are absent by ID, SSCD family and exact normalized vector. The 4,096 reserved
confirmation rows have no quality result. Next diagnose training-to-query
transfer, child coverage and true zoom routing before spending on more depth.

At 01:50 UTC, free space is 352.79 GiB on `/data` and 313.91 GiB on `/data2`,
well above the 150 GiB floors. The original 12:37:12 UTC cutoff is unchanged.

## 02:05–02:25 UTC — placement improves MONET; hierarchy retention still fails

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-zoom-scores-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-strong-parent-scores-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-4m-window-pilot-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-global-coverage-v1/`.

The full 2D strong-parent fit finishes at 02:01 UTC, 831.98 s including its
monitor and 4.46 GB sampled RSS. It reuses eight pilots and fits 120 more
windows. Assembly verifies every owned row and preserves the second 2M and
uncovered first-2M support coordinates exactly. Matched placement/scoring
finishes at 02:05 UTC, 862.27 s including the wait for geometry, sampled RSS
4.76 GB. Its summary hash is
`f7da9f9ea03f418d8b205f6393d230512e1212e8460c149c5624e905235c3116`.
Hard conditional B15 is 13.5200% / 7.3347%; taper is 14.0907% / 7.6120% on the
original / dense panels. Both lose to the selected 16.3027% / 10.4120%. Taper
retains broad recovery better, but neither passes the incumbent comparison.
Both pass against the weaker affine-only and native controls; that is not
promotion. The next support-population test locally fits both halves coherently.

MONET's fitted-reference diagnostic gives hierarchy stored-source B15 of
18.0566% / 23.2682%, versus unseen conditional 1.7415% / 3.2324%. Self is
excluded from training map ranks; this remains a fitted diagnostic, and its
source top-15 boundary ties are not expanded. The gap does not by itself prove
a placement cause. A separate family-density check finds no same-family
neighbors among the training top 15 in these regions. Mean nearest-source
cosine is 0.91273 / 0.91574 for references and 0.91216 / 0.91683 for development
queries. Geometry routing to one child retains 79.27% / 86.97% of regional
source-neighbor mass; two retain 89.82% / 93.90%.

The frozen UMAP insertion qualification uses the vendor's sequential
compatibility-SGD kernel, per-query bandwidth/pruning/schedules, 100 iterations,
learning rate 0.25 and 60 negative samples. Standard membership matches the
public single-query transform exactly in both dimensions. Scalar epoch replay
differs by at most 2.98e-8; query permutation and independent batches are exact,
and reference arrays do not move. The second membership mode adds an explicit
approximation to incoming fuzzy edges among 30 exact source candidates.
Before any quality was computed, code review corrected that mode's initializer:
membership one need not mean exact feature identity when rho is positive, so
it uses the full weighted barycenter instead of the public identity shortcut.
The revised canary passes at 02:02 UTC; summary hash
`6d31dd1d02b54d478019be7016aa4512bc3b9e64bc756d1c442d298569ac588e`.
This qualifies an insertion implementation, not identical optimization to the
Adam fits or a verified upstream UMAP version.

| Standard frozen UMAP insertion, unseen regional queries | 2D B15 | 2D B250 | 3D B15 | 3D B250 |
| --- | ---: | ---: | ---: | ---: |
| Flat200 | 10.0033% | 35.7878% | 17.3307% | 50.1628% |
| Whole-region restart | 9.8470% | 35.7780% | 17.1582% | 49.6712% |
| Static hierarchy, routed query | 10.6934% | 32.3665% | 17.7799% | 46.1686% |
| One child zoom | 11.0612% | 33.2487% | 18.3236% | 46.6243% |
| Two child zooms, fixed total candidate budget | 8.7174% | 34.5247% | 15.2246% | 47.2249% |

The new comparison finishes at 02:07 UTC in 100.19 s including its monitor,
sampled RSS 2,497,769,472 bytes. Its summary hash is
`071d458821ae58afcd9d8bfee0a0f6845a808f2f41e99398b5b748c5551c6c3c`.
Each static-map query has an exhaustive distance witness; single-route zoom
agrees with exhaustive child scoring, and two-route fusion has independent
full-child ordering witnesses. The same fixed parent routing is used for both
placement modes. Two-route retrieval merges distinct parent IDs by their best
child rank with fractional ties, spending B total candidate mass, not B per
route. The extra child search and insertion cost is explicit. All 72 primary
contrasts fail their combined gain/retention gates. The symmetric membership
variant also fails. Regional source truth and fitted references are unchanged;
this is still not global full-corpus recall.

The coherent 4M OpenAlex pilot uses 16 windows of 94,118 anchors, the same
original centers and both dimensions. CAGRA candidates receive FP64 cosine
reranking; each window is independently audited against exhaustive CPU cosine
on 128 fixed training witnesses. All pass mean 99.5% and p10 99% gates at both
k14 and k30, including complete source-boundary ties. Graphs finish at 02:17
UTC in 105.19 s, sampled RSS 7.67 GB, no embedding copy. The fit pilot finishes
at 02:24 UTC in 245.65 s, sampled RSS 7.48 GB. Within-window global-source B15
is 17.7018% versus parent 12.3633% in 2D; hard passes the fixed +0.5-point gate
and broader guard. Taper scores 11.6471% and fails. In 3D, hard scores 24.6810%
versus parent 24.9089%; both hard and taper fail. Only 2D hard advances.

The full-corpus MONET source-coverage diagnostic is registered with 512 fixed
development queries: eight inner and eight outer per region. It excludes
protected and all new query IDs/families, collapses reference IDs globally,
and excludes exact normalized query-vector clones per query. Two exhaustive
FP64 passes establish top-15 truth with complete boundary bands; eight CPU
witness queries check every eligible source vector. Both complete embedding
file hashes are computed during each pass and must match. It writes compact
truth and a reference eligibility mask, not an embedding cache. At 02:25 UTC,
reference-role qualification has reached 41.94M of 103.82M rows. Its own cap
is 90 minutes within the unchanged original campaign deadline.
The canary evaluates numerical parity and cost without reading query scores.

## 02:38–02:48 UTC — global coverage limits and constrained continuation

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-global-coverage-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-pinned-canary-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-pinned-fits-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-4m-full-fit-v1/`.

The global MONET probe completes at 02:38:42 UTC, 851.80 s including its
monitor, sampled RSS 5,222,023,168 bytes and whole-device peak 11,302,600,704
bytes. Its summary SHA256 is
`cd0b509eb9b9738e896ea1bd28c862fec1fc95d8cba892a7c1d289a79ef0cc75`.
The two exhaustive FP64 passes cover 101,076,700 eligible references and
compute identical hashes for both original embedding files. All eight CPU
witnesses agree on complete source-truth identities; maximum score discrepancy
is 3.33e-15. The fixed 512 development queries do not open confirmation.

| Global source top-15 mass available to the view | 2D | 3D |
| --- | ---: | ---: |
| Original regional rows | 52.5781% | 56.1979% |
| Original regional identities | 52.5781% | 56.1979% |
| First routed child | 45.3646% | 50.0260% |
| Union of first two routed children | 48.8542% | 52.9688% |

This is a coverage diagnostic, not full-map rank recall. It makes coverage
versus geometric region size and graph-aware region construction higher-priority
tests; improving regional recall alone cannot recover missing global neighbors.

The pinning canary completes at 02:43:39 UTC, 50.10 s including its monitor,
sampled RSS 627,228,672 bytes. Summary SHA256:
`c43e3ace0b3992a9db1560a770890c20d0232199d9f75c19ea5c02dac403ad54`.
Child0 of window0 in each dimension reproduces the public fuzzy graph exactly.
Free continuation with a no-pin wrapper is bit-exact to the unwrapped kernel;
all-pinned runs reproduce their initial arrays exactly; actual halos stay fixed
before every gradient epoch, with core movement. The frozen Adam caller uses
one block of all vertices, computes all gradients before coordinate updates,
then restores pinned positions before the next epoch. Vendor files are unchanged.

The full constrained test starts in code-v29: 32 regions, free and pinned
71-epoch children, two workers of four threads. It reuses the two qualified
child0 canaries and adds raw-frame whole-region restart100. All children use
the exact parent100 coordinates and one retained parent similarity. This
isolates pinning from the public fit's per-axis initial rescaling. The queued
code-v30 scorer registers 84 contrasts, standard insertion, fixed prior routes,
static and single-child zoom, and flat200/public-restart/raw-restart controls.
The same 4,096 development queries are reused; confirmation stays unopened.

OpenAlex's code-v25 graph job follows the completed global probe under both GPU
leases. Code-v26 fits 128 coherent all-4M 2D windows, three workers of four
threads, reusing eight pilots. Code-v28 waits for fit exit before all-row
ownership replay and matched affine/conditional placement. Its conditional
27-contrast family and secondary affine 27-contrast family are fixed before
candidate query scores. This tests the mixed-support explanation of the prior
failure without changing support identities or source search.

## 02:51–03:12 UTC — independent audits, size ladder and broader context

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/comparison-audit-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-pinned-scores-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/pinned-comparison-audit-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-global-radius-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-source-partitions-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-full-context-fits-v1/`.

The independent audit of the two completed OpenAlex and two earlier MONET
comparisons passes at 02:52 UTC. It binds 2,688 artifacts, reconstructs per-query
means and cohort macros, differences, family intervals and gate decisions,
and explicitly replays 256 bootstrap draws per family. It imports neither the
production scorer nor its bootstrap routine. Maximum arithmetic discrepancy is
2.30e-15; summary SHA256
`2292a9b72035dcb6a591807c59fb76494c83dd3f620eafd3d5a5acce72439d60`.
Existing force/distance witnesses are retained, rather than rescoring every map.

All 128 coherent OpenAlex 4M 2D window graphs qualify at 02:51 UTC. The new
120 graphs take 752.92 s including CPU audits; eight pilots are reused.
Whole-device sampled peak is 1,846,542,336 bytes and sampled group RSS is
8,318,271,488 bytes. Summary SHA256:
`2f1e4a7340fbe4c3e4cc60e05192c3537246f5d4cd81d7d462b407ef07503be6`.
The CPU fitting pipeline continues; matched placement remains queued for exit.

The pinned/free MONET fits finish at 02:58:25 UTC, 761.84 s including monitor,
sampled RSS 1.55 GB. Scoring finishes at 03:00:03 UTC; its 721.60 s includes
waiting for fitting, with sampled RSS 1.49 GB. Score summary SHA256:
`e8b29f641ee74ecf48a5c356f3912f683e301bf3f8f45c702ff05333b7b0b8b5`.

| Standard insertion, same regional development queries | 2D B15 | 2D B250 | 2D B2000 | 3D B15 | 3D B250 | 3D B2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat200 | 10.0033% | 35.7878% | 51.6178% | 17.3307% | 50.1628% | 69.9577% |
| Raw-frame whole restart100 | 10.1432% | 36.5820% | 53.6458% | 17.1647% | 50.1465% | 70.7259% |
| Free static children | 9.0527% | 31.0612% | 48.5937% | 17.1354% | 44.7656% | 67.6139% |
| Pinned static children | 9.6029% | 31.9141% | 50.5371% | 17.3470% | 45.6152% | 68.5449% |
| Free child zoom | 10.8333% | 33.7370% | 51.3053% | 18.0404% | 46.6504% | 67.8841% |
| Pinned child zoom | 10.3548% | 33.1966% | 50.8887% | 17.8516% | 46.4355% | 67.6237% |

Pinning improves static recovery relative to its paired free control, but loses
to free children in zoom views. No contrast passes all gates in the registered
84-contrast family. An independent audit checks 3,973 bound artifacts and
663,342 pinned row occurrences, reproducing every decision with maximum
arithmetic difference 2.78e-17. Audit summary SHA256:
`db27d3ffe042e45391648db4f47bef6738b4caea639967c49c4a92f1237ff4a8`.
The monitors sample RSS every five seconds; their tiny audit RSS observations
are not claimed as exhaustive memory peaks for these short audit processes.

The full-corpus geometric coverage ladder finishes at 02:57:46 UTC in 225.50 s,
sampled RSS 5.43 GB. Its summary SHA256 is
`d928b28b7ecd40dddb57fbc884996cb9eb1bfeb28001865f58aaffc531b18aa8`.
It uses the same 512 development queries and complete global source truth.
Each source neighbor's geometric rank band is counted over every eligible
reference; sixteen independent all-row distance witnesses per dimension and
center mode agree exactly. Both native map files receive full SHA256 bindings.

| Eligible geometric context | Regional center 2D | Query center 2D | Regional center 3D | Query center 3D |
| --- | ---: | ---: | ---: | ---: |
| 50K | 53.9323% | 64.8698% | 57.0312% | 69.8438% |
| 200K | 79.5052% | 80.8854% | 80.0781% | 80.7292% |
| 1M | 89.7396% | 89.9219% | 87.8906% | 88.0990% |
| 2M | 92.7344% | 92.7344% | 91.0938% | 91.1979% |
| 4M | 94.4271% | 94.4531% | 93.6458% | 93.6458% |
| 12M | 96.3542% | 96.3542% | 96.5885% | 96.7188% |

These are source-neighbor coverage values, not fitted-map recall. Geometric
counts include all globally eligible rows, while exact query-vector clones are
excluded from source truth. Original regions selected 50K unfiltered rows before
role exclusion, so their 52.58%/56.20% coverage differs from 50K eligible contexts.

The source-partition baseline finishes at 03:06:43 UTC, 360.85 s including
monitor, sampled RSS 5.33 GB and whole-device peak 3.08 GB. Summary SHA256:
`d1d447b93892e90551346af8baa6dc0e6cc095f327fefa20586cfedddcef1fa1`.
Flat128 and coarse32/four-child spherical k-means use 100K fixed eligible native
training anchors and 30 Lloyd iterations per fit. Centroid sums are independently
checked on CPU, coarse32 repeats bit-exactly, and every streamed block has 32
CPU assignment witnesses. Both complete embedding hashes match the earlier
global probe; assignment maximum score discrepancy is 2.55e-15. Only uint8
labels, counts, centroids and receipts are saved; no embedding cache.

At approximately 1M candidate rows per query, flat single-route coverage is
75.29%/77.76% in 2D/3D, versus equal-population regional geometry's
89.61%/87.94%. The two-level single route is 73.33%/68.20%, versus
89.90%/88.41% for matched geometry. Two flat routes reach 90.86%/90.23%
at about 2.04M/2.06M rows, close to but below geometry's 92.24%/91.07%.
Two sibling hierarchy routes reach only 82.53%/76.95%. These development
queries were selected from geometric views, not a corpus probability sample.
This rejects these hard centroid partitions as a coverage improvement here;
it does not test graph-derived random-walk influence or the HSNE implementation.

The complete-parent-context canary passes at 03:04 UTC, 85.19 s including
monitor, sampled RSS 702 MB. Summary SHA256:
`e9c47078287b8a0719ba4c31090a90e7118960c173f54eed1747609c29e925a7`.
All-core updates reproduce the unchanged full optimizer exactly in both
dimensions. Partial cores retain all their parent fuzzy edges after common
pruning, synchronize core positions after each all-core gradient block, and
keep every outside position fixed. No query features or quality are read.
Code-v36 now fits one100 and two50 core sweeps plus whole100 and whole50+50
controls, with exactly 200N row-epochs for every arm. Code-v37 queues a
36-contrast evaluation with identical full-regional query search/insertion.
The complete context is regional, not the global 103.8M graph.

Code-v38 prepares nested 200K/1M eligible references at fixed windows 0,4,8,12
in both dimensions. This geometry stage does not admit fitting: exact query
vector exclusion and source graph qualification must follow. At 1M, include
an explicit full-range negative control because the frozen default 200K
negative range changes repulsion locality. At 03:10 UTC, free space is
347.87 GiB / 313.91 GiB and this campaign occupies 9.2 GiB. The original
12:37:12 UTC deadline remains unchanged.

The nested scale-window preparation completes at 03:13:24 UTC in 95.21 s,
sampled RSS 5.59 GB. All eight regions retain the original references inside
their 200K prefix, with 1M supersets and independent exhaustive boundary-count
checks. Summary SHA256:
`4a96147d3b42c22d66c7a1f10562dd45a65f51b6534b2f91bd8e326b4553491d`.
Its receipt deliberately keeps training admission false until vector-clone
exclusion and source-neighbor qualification are complete.

### 03:44 UTC — coherent4M and full-context results audited; scale and insertion follow-ups

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/`.

The coherent4M OpenAlex 2D fit completes at 03:18:23 UTC, 2,530.52 seconds
including monitoring, sampled process-group RSS 7.44 GB. Summary SHA256:
`061cedbaf4acd0031d2d7182a2d0b762fd79cef64c9114f6e6cc7c64b9f3c187`.
Its score job finishes at 03:20:23 UTC; the 2,159.66-second controller duration
includes waiting for the fit, so it is not scoring compute time. Summary SHA256:
`118bd6f7e1384ea8d0e16db5eb58d469f8bb8667ef4344092c63456d0666adf6`.
All4M ownership and all128 local transformations replay exactly. Conditional
original/dense B15 is 15.5680%/10.9387%, versus the selected control's
16.3027%/10.4120%. The dense gain is +0.5267 points, but original B15 loses
0.7347 points and both B250 panels lose. The seam cohort loses 1.8348 original
B15 points and 3.1681 dense B250 points. The candidate fails the incumbent
screen. Conditional and affine diagnostics have separate 27-contrast families.

MONET full-parent-context fitting finishes at 03:22:02 UTC in 942.24 seconds,
sampled RSS 1.57 GB; summary SHA256:
`3a68c28f4c933886160a3ad91b56b2e05938fbfb4a4d391673af143e30796983`.
Scoring finishes at 03:22:47 UTC; summary SHA256:
`4608ee70393a331e616ee38576f60fa1287589dade1b298caf1cd800f0b44127`.

| Dimension / method | B15 | B250 | B2000 |
| --- | ---: | ---: | ---: |
| 2D flat200 | 10.0033% | 35.7878% | 51.6178% |
| 2D whole100 | 10.3841% | 37.0378% | 53.8184% |
| 2D block100 | 10.0163% | 36.3346% | 53.3496% |
| 3D flat200 | 17.3307% | 50.1628% | 69.9577% |
| 3D whole100 | 17.2526% | 50.0553% | 70.5111% |
| 3D block100 | 17.1517% | 50.1465% | 70.3353% |

All36 full-context contrasts fail the hierarchy screen; two50-epoch sweeps
also fail. Context recovers much of the broader loss seen with isolated
children, but blocking itself has no demonstrated advantage. The independent
context-comparison audit finishes at 03:23:58 UTC. It binds 2,712 artifacts,
reproduces both OpenAlex families and MONET's36 contrasts, independently
reassembles96 blocked stages, and checks256 explicit bootstrap draws per family.
Maximum arithmetic difference is2.47e-15. Summary SHA256:
`5f6baa1410b1a3b5e1833a69d3f3462d7de9df182715c16d3e4f3a08483490df`.
The five-second monitor interval misses this short audit's peak RSS; its first
sample must not be reported as peak working memory.

All eight200K MONET source graphs qualify at03:29:15 UTC, 435.96 seconds
including monitoring, sampled process-group RSS12.32GB, whole-device peak2.05GB.
Minimum audited mean recall is99.9740% and every tenth percentile is100%,
at14 and30 neighbors. None of1.6M regional row occurrences matches any of the
8,192 query digests. The metric remains FP64 dot of FP32-normalized source
vectors, without a second normalization. Summary SHA256:
`c4f133d3f84e0c6040dc82eda6b3ce73c4cc2a2d138214ef08815840e79ee690`.
The200K fits finish at03:40:15 UTC,866.93seconds, sampled RSS18.83GB.
Summary SHA256:
`612b61270fb8b0d8426f74c289fc7f2ab4fed55d16ba49376be7eaf2be9219a7`.
Flat200, raw whole100 continuation, and four complete-context cores each use
200N row-epochs including the common parent100 prefix. One2D scalar200 replay
is an additional validation cost and reproduces the prefix fit's final exactly.

The scale score worker completes all eight regions, including exhaustive map
witnesses, but its final aggregation fails on a missing `panel` dictionary key.
Code-v50 corrects only that lookup and hardlinks every validated regional array
into a new output directory. The original failure and receipts remain. The
registered48 contrasts, thresholds, exact256 regional bootstrap draws and query
roles are unchanged. Repaired summary SHA256:
`60c450b27c5a468576b420e02e2196b358bae0ff2af9dd40a6b085144fb4d1ef`.

The200K pilot does not clear its follow-up screen. On the fixed64-query global
probe per dimension, flat200 B15/B250/B2000 is8.0208%/33.4375%/51.2500% in2D,
versus old48K flat200's9.7917%/33.8542%/43.6458%. In3D it is
10.4167%/30.4167%/46.5625%, versus12.0833%/25.5208%/36.2500%.
Larger context improves broad recovery here but loses tight recovery. Both
candidate sizes use exactly the original48K frame and native cap5. These are
regional candidate views scored against full-corpus source truth, not global
map retrieval. The1024-query regional panel keeps200K source truth fixed for
all methods, including old48K views receiving zero for missing neighbors.
Only four regions per dimension are sampled; confirmation is still unopened.
The new48-contrast result still needs an independent statistical audit.

OpenAlex source-neighbor routing is frozen before local insertion: geometric
and weighted-source-vote routes agree on75.8989% of2,005,000 rows. Only395 rows
have zero source votes and fall back to geometry. The route receipt SHA256 is
`596c0957dd3225592debd2574c180b38fd291816d17719f3df381b1600e5e2f2`.
All128 local query searches qualify by03:36:36 UTC,466.14seconds including
monitoring, sampled RSS8.36GB, whole-device peak1.85GB. Minimum audited mean
recall is99.6875%, all tenth percentiles100%, at15 and30 query neighbors.
Summary SHA256:
`0cd4c835726aec64064ef3343413012311275ea8fb38f59a19ff3cc32c40514e`.
Code-v44 inserts queries into raw local fits using the qualified standard
UMAP-SGD rule; the first actual OpenAlex window reproduces two public
single-query transforms exactly. It builds both2M-reference maps under the
original cap. Code-v45 queues the unchanged54-contrast evaluation against
selected,4M-affine and native controls. No insertion quality result yet.

The1M MONET source-graph job runs after OpenAlex releases both GPU leases;
its first region qualifies at03:40:53 UTC. The20GB RMM ceiling remains below
the30GB whole-device ceiling. Source inspection adds a necessary factorial:
above200K, the frozen Adam runtime changes both negative range and strength.
With default adaptation, the prior scale is `(range/N)^0.75`; adaptation runs
for whole layouts but not partial cores. Code-v48 therefore qualifies explicit
full/local range crossed with unit/corrected strength, adaptation disabled.
Both dimensions pass old-default replay, all-core/whole bit parity, partial-core
fixed-context checks, and all30 traced parameter calls per cell. The50.11-second
canary has summary SHA256:
`c7f26642dcce4af8b5e00a4a41223b45fd0d84e708475400eae93bdb0a7a12a4`.
This is implementation qualification on48K regions, not1M quality evidence.
A separate graph-only fit canary compares a one-column API placeholder with
the actual200K CLIP fit; only bit-exact parent and final coordinates in both
dimensions will permit1M fitting without rereading dense embeddings.

The original12:37:12 UTC deadline remains fixed. At03:39 UTC free space is
345.75GiB/313.91GiB, above both150GiB floors. Current follow-ups target larger
context, objective-matched insertion and source-driven routing; no hierarchy
has earned production promotion.

### 03:54 UTC — graph-only fitting qualifies; unrestricted zoom still trades away breadth

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/`.

The graph-only canary completes at03:44:57 UTC in230.42seconds, sampled RSS
1.04GB. Both200K dimensions reproduce the actual CLIP512 parent100 and flat200
bit-for-bit with the same supplied graph and an N-by1 API placeholder. This
qualifies this graph-driven fit path only; it does not make arbitrary feature
transforms valid. Summary SHA256:
`8368bac8648cd3a52d4fa7274202dfa83395ed0dea38bf6e5cb64c653ad1110d`.

The200K independent audit completes at03:51:00 UTC:723 bound artifacts,
256 independent global coverage checks, eight block assemblies and all256
exact bootstrap draws. Every48-contrast pilot decision is reproduced with
zero arithmetic discrepancy. Summary SHA256:
`d70a2c8b163e72afa701660f4d27fb569ae8f9d8e10fde3d645e5a8a8b865bfe`.
The monitor again misses the subsecond worker's true peak RSS.

The new unrestricted zoom comparison finishes at03:51:49 UTC,125.21seconds,
sampled RSS1.47GB. Summary SHA256:
`636ef8ceef1c48ae6ed6e6b1533466d22aff1d24e6f472e0578c0f9bbfbd4964`.
Every flat, whole and child insertion reproduces its old capped query exactly
before scoring raw local views. Source-vote routing uses existing full-regional
top30 query neighbors and overlapping child membership; ties retain the old
parent-route order. These are independent zoom views with matched unrestricted
controls, not relaxed acceptance criteria for a bounded static map.

| Dimension / view | Regional B15/B250/B2000 | Global-probe B15/B250/B2000 |
| --- | --- | --- |
| 2D flat200 | 12.3958/43.9811/59.5508% | 8.1510/27.7344/36.4323% |
| 2D whole100 | 13.0859/45.5827/62.3698% | 8.8802/28.9583/37.7083% |
| 2D source zoom1 | 13.9453/40.8398/58.2943% | 11.0156/26.8229/36.0156% |
| 3D flat200 | 19.2383/53.8346/72.7799% | 13.3333/33.5677/44.1406% |
| 3D whole100 | 19.2025/53.8444/73.4049% | 13.8021/33.4896/44.6615% |
| 3D source zoom1 | 20.5697/50.6738/71.4486% | 13.9583/30.6771/42.3698% |

Only2D global source-zoom1 versus flat200 passes its joint screen. Against the
stronger whole100 control it loses2.1354 B250 and1.6927 B2000 points, so it does
not qualify. Two source routes again dilute tight recovery at the same total
budget. The72-contrast family uses the same4096 development queries and512
global probes; it still needs an independent statistical audit. No confirmation
was opened.

Code-v53 launches the1M fit family after the zoom scorer exits, keeping aggregate
CPU at most26. It uses qualified graph-only fitting, explicit full-range versus
adaptive-default public200 fits, then a common full-range parent100 for a
2x2 continuation factorial and a matched full-context block update. The two
strength values are **1 and `(200000/N)^0.75`**; the slash in the intent's short
factorial description denotes alternatives, not division. Code and recorded
numeric options use that power directly. Adaptation is disabled in every
factorial/block continuation. Every final arm has200N row-epochs; a3-epoch
actual1M whole/all-core replay on window0 per dimension is extra validation.
The12CPU/24GiB RSS fit allowance and4-hour study deadline fit inside the original
campaign cutoff. The measured200K cost suggests roughly two hours for eight
regions, subject to actual1M timing. The1M score family must still be registered
before viewing new map quality.

At03:53 UTC, four1M source graphs are qualified, OpenAlex local insertion has
completed95of128 windows, and free space is344.70GiB/313.91GiB. The original
12:37:12 UTC end remains unchanged. Next tests can examine source-graph-selected
halos and separately labelled hierarchy-aware parent/child retrieval. A fused
retriever must not be reported as Euclidean recall of a single static map.

## 04:31 UTC — audited OpenAlex finalist, qualified1M graphs and source-graph halos

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/`.

The unrestricted MONET zoom audit completes at03:58:14. It binds2,856 artifacts,
independently reconstructs4,096 source-vote routes, repeats256 explicit bootstrap
draws and reproduces all72-family decisions (maximum difference5.55e-16).
The earlier conclusion stands: no hierarchy candidate passes against the
stronger whole-region control. The weak-flat2D global comparison alone passes.

OpenAlex local insertion completes all128 windows at04:00. Both2M reference
rows and old5K development queries use qualified local source neighbors and
standard UMAP-SGD placement, followed by the retained similarity and native cap.
The54-contrast family completes at04:00:42. Geometry routing reaches18.9533%
original and13.8933% dense B15, versus16.3027%/10.4120% for the incumbent.
Original B250 gains1.0240 points and dense B250 gains4.9320 points. It still
loses0.8493 original B2000 point and0.5453 dense B16000 point, and its worst
cohort macro loses1.1355 points. Source voting scores17.2280%/13.1227% B15 and
has worse retention. Neither passes the complete screen. Code-v56's audit
reassembles both2,005,000-row maps, verifies caps and the54-family decisions.

The first fixed blend family (25%,50%,75%local; code-v58) completes at04:12:22.
All three fail. The75%candidate gains tight recall and retains overall breadth,
but its seam denseB250 difference is−1.02564 points against a−1-point limit.
The limit is unchanged. The second registered family (code-v60) tries85%local,
50%/75%local mixed with conditional placement into the same coherent4M support,
and a smooth native-center-margin rule from75%to100%local. It completes at
04:18:55. Constant85% and the margin rule pass the unchanged72-family
development screen; the two same-support mixtures fail boundary retention.

| Candidate on old development | Original B15 | Dense B15 | Original B2000 difference | Worst cohort macro difference |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 16.3027% | 10.4120% | — | — |
| 85%local/15%incumbent | 17.8853% | 12.2120% | −0.4253 points | −0.7232 points |
| Native-margin mixture | 17.1413% | 11.3907% | −0.3093 points | −0.6044 points |

The first blend audit discovers missing combined-values receipts in the two
new scorers. Individual panel receipts, score-array hashes, maps and bootstrap
outputs remain intact. Preserve that failed audit and every original output.
Code-v63 independently reconstructs combined values from the hash-bound panels,
matches the saved values exactly, reconstructs all seven maps, checks4,096 scalar
margin weights and both54/72 families. It completes at04:24:18 with120bindings,
all decisions reproduced and maximum arithmetic difference6.66e-16. The generic
scorer now writes the missing aggregate receipt for future studies.

Freeze the simpler **85%local/15%incumbent2D** recipe before new confirmation
identities and quality. The selection receipt is
`openalex-confirmation-selection-v1.json`, SHA256
`fbe30afe638cf49e38c1166655e56f6b3c627040e773b218a61f19476b881e25`.
It fixes one candidate, original movement/cohort/boundary thresholds and a
27-contrast family against incumbent, affine4M and native. It forbids changing
weights or switching to the other development winner after confirmation opens.
The supplied2D atlas is additionally registered as a descriptive same-query
comparison; its unknown training membership prevents an equal held-out claim.
The primary family stays27. No production promotion has occurred.

Role preparation completes at04:27:08. Seed2026101958 chooses5,000 identities
from8,994,693 eligible unused rows after the first15M qualified pool entries,
excluding19 retained training/research role arrays and all prior fresh panels.
The full embedding and metadata checksums pass; exact-vector family uniqueness,
source IDs, metadata and reference prefix identities are checked. Titles and
cohorts are saved, with no abstracts. Original final rows255000:260000 stay
sealed. Code-v64 reproduces the entire incumbent16,384-row native2D batch
bit-for-bit, then projects the new queries with the same input rounding and
batch shape. No candidate score is opened.

Code-v65 builds exhaustive source truth by04:31:16. It first reproduces old
truth for queries0,1,271,4999 on both panels, then checks four new full-reference
CPU witnesses and every query's total fractional mass. Old/new maximum boundary
errors are1.11e-15/8.33e-16. This metric remains originalFP16→NumPyFP32 L2
normalization→FP64dot, without a second normalization. Local UMAP search retains
its separately qualified FP64-cosine metric. The source-truth stage takes21.52s
(25.05s including monitor), peaks at7.46GB sampled host RSS and16.46GB sampled
whole-device allocation, and writes no embedding cache. Confirmation search,
placement, scoring and the independent result audit remain to implement/run.

MONET's eight1M source graphs finish at04:09:24 in2,014.16s including the monitor.
Minimum128-witness mean recall is0.998326 at14 and0.998958 at30, passing the
registered mean/p10 gates. Sampled GPU peak is9.262GB; process-group RSS peaks
at30.010GB, below28GiB. Code-v57 freezes396 metric contrasts for all final1M
arms, fixed200K/48K controls, range/strength effects and block comparisons across
capped and free query modes. It scores each region as its complete fit arrives.
Free mode gives every control unrestricted local insertion; capped mode keeps
the exact old48K frame and movement bound. Four regions per dimension remain
a pilot with exact4^4 bootstrap enumeration, not population confirmation.

The first three concurrent1M regions finish full200/default200 around04:20 and
full_unit continuation by04:27. Public controls together take about27minutes;
continuations add about6–8minutes per100epochs in these regions. The initial
two-hour family estimate needs revision as more arms finish. Keep its original
four-hour study deadline and the campaign's12:37:12UTC cutoff.

Code-v55's equal-budget graph-halo diagnostic completes at04:06:42. In fixed
1M window0 for both dimensions,16 balanced native cores each receive200K total
context rows. Source halos maximize aggregate parent fuzzy affinity from each
core at that fixed count. All partition witnesses, source-ID mappings and
independent edge-mass sums pass; query features never choose the halo.

| Dimension | Geometric retained training affinity | Source halo retained training affinity | Geometric-route full-source coverage, geometric/source halo |
| --- | ---: | ---: | ---: |
| 2D | 89.3338% | 98.2857% | 70.00% / 75.00% |
| 3D | 91.2357% | 99.6923% | 82.0833% / 90.8333% |

Those16-query global probes per dimension measure a source-coverage ceiling.
Code-v59 now admits equal-update geometric, source and full-parent-context fits
after each1M parent receipt. Every core starts from the same raw parent100,
updates100epochs, keeps outside-core coordinates fixed, and retains original
affinities without renormalization. A single parent similarity maps all cores
back. Every final arm totals200N updated-row epochs. Fullcontext16 controls
partition granularity alongside the existing whole and four-core controls.
Code-v61 registers held-out scoring with the same full1M query insertion,
capped/free modes and96 descriptive metric contrasts. One region per dimension
cannot support a regional confidence interval; any positive mechanism needs
wider replication. These fit/score jobs are waiting for their parent dependencies.

Current CPU reservation is12 for1M fitting,8 for its scorer, and2 for halo
fitting or its mutually exclusive scorer, leaving4 for OpenAlex stages. Keep
these aggregate limits when adding audits or seed fits. Both disks retain
about343.07GiB/313.91GiB free; the campaign occupies15,001,411,584 allocated
bytes (about13.97GiB), below its60GiB allowance. No further bulk deletion is
needed. The original71.6817GiB net reclamation and retained334-file audit remain
the cleanup baseline. Campaign classification is **PROGRESS**; confirmation,
1M/halo comparisons, evidence-driven follow-ups and final cross-dataset audit
are outstanding.

Before any new confirmation map quality, register the secondary OpenAlex fit
seed as `2026101962 + 2*128 + window`. It keeps all128 graphs, initialization,
200epochs/nsr60, alignment, query searches, insertionseed42 and85%mixture
fixed. Its old-development comparison against incumbent and primary seed uses
18metrics with bootstrapseed2026101963. No best-seed selection or reuse of the
new confirmation panel is allowed. Implementation is queued after the primary
OpenAlex stages within the4CPU slot; estimated fit plus insertion is3.25hours.
The updated plan and HUMAP library note distinguish our source-halo and
transfer results from a replication of that paper. At04:38UTC, the durable
checkpoint records four active/waiting MONET jobs, completed OpenAlex source
preparation,14.04GiB campaign allocation and343.00GiB/313.91GiB free space.

### 05:08 UTC — frozen OpenAlex2D confirmation passes; seed replication starts

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-confirmation-scores-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-confirmation-audit-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-secondary-seed-v1/`.

The source-search preparation required two engineering retries, both preserved.
Code-v66 failed its28GiB RSS guard at31.728GB before producing map quality.
Code-v67 replaces the whole12GB GPU upload with32768-row chunks, synchronizes,
releases pinned staging buffers and evicts mapped pages. RSS falls to15.316GB,
but receipt generation stops at the legitimately empty window47 because the
byte-view helper rejects shape(0,768). Code-v69 flattens contiguous arrays
before hashing; empty/nonempty byte-digest parity passes. Search parameters,
identities, precision and accuracy gates stay unchanged. Earlier dependent
placement jobs stop on the failed upstream receipt and are retained as such.

Search-v3 completes05:05:20 in381.10s including monitoring. Global calibration
k15/k30 recall means are99.7917%/99.7982%, both p10=100%; the original256/4/128
search setting passes without fallback. Across nonempty local windows, minimum
mean recall is99.8582%/99.7727%, all p10=100%. Every routed query receives a CPU
exhaustive local comparison. Peak host RSS is15.270GB (14.22GiB), RMM peak26.624GB;
the sampled device peak20.104GB misses the brief allocation peak, so is not a
complete peak-memory claim. SummarySHA83e964f4b0c53b149c86aae45c9ce88c9701f2d264cf24dfea6d9961980aa835.

Incumbent-v2 completes05:05:35: both cold32 and old32+new5000 batches reproduce
all32 original affine and conditional rows bit-for-bit. Local-v2 completes
05:06:00: all128 old local rules replay, every new insertion batch reproduces
its witnesses, the public single-query canary passes, and all2,005,000 old
mixture coordinates reconstruct exactly. The local recipe is unchanged.

The explicit quality-opened receipt is05:06:07.595325UTC. The selection,
query roles, full source truths, source-search fallbacks, external descriptive
comparison, secondary-seed recipe and27-family score protocol all predate it.
Scores complete05:06:56 with summarySHA
c809e82a711417205f3d7428ebd1d83b2d790d2bfc12abbb7964ff2d7ec45934.

| New5K confirmation, fixed reference panel | Incumbent | Frozen85%local/15%incumbent | Paired difference | Family95 interval |
| --- | ---: | ---: | ---: | ---: |
| Original250K B15 | 15.9560% | 17.6093% | +1.6533pp | [+1.2520,+2.0579]pp |
| Dense2M B15 | 10.2013% | 11.7307% | +1.5293pp | [+1.1147,+1.9493]pp |
| Original B2000 | 66.1893% | 65.9653% | -0.2240pp | [-0.5739,+0.1293]pp |
| Dense B16000 | 74.1880% | 74.1933% | +0.0053pp | [-0.3752,+0.3773]pp |

The full nine-metric paired difference is
[.0165333333,.01288,-.00224,-.00110130838,.0152933333,.0428666667,
.0250533333,.0000533333,-.00101903586]. Minimum cohort macro difference is
-.00581672862. The fixed native seam contains551 queries; its worst metric
is dense B250 at-.00931639443, within the unchanged-.01 tolerance. All
primary confirmation gates pass. Broad/cohort/seam retention uses registered
point-estimate tolerances; these are not simultaneous statistical
noninferiority claims. Provider B15 is15.0333%/10.3987%; this is a descriptive
same-query comparison with unknown provider training membership.

Code-v70's independent audit completes05:07:18, binding2,561 artifacts.
It rechecks19 exclusion arrays, scalar-replays all5,000 routes, reconstructs
all local queries and all five full map/reference-prefix assemblies, recomputes
80 additional full-distance recall/continuity witnesses, and explicitly gathers
all100,000 paired bootstrap draws. Every cohort, boundary and gate agrees;
maximum arithmetic difference4.83e-15. Audit summarySHA
916b3641cb3a6f4d4425e6c53fcf775329c18045387a93309facba4910769f2e.
The score/audit controller durations476.15s/355.80s include dependency waiting;
actual score opening to completion is under50s, and audit execution after its
upstream terminal is about22s. Do not count the queue as active compute.

Code-v71 now runs the already registered secondary seed in the4CPU OpenAlex
slot after confirmation audit exit. It first repeats an actual original-seed
94118-row200epoch fit bit-for-bit, then changes only fit seed to
2026101962+2*128+window. Geometry-only subsets of the saved local query searches
avoid recomputing unused source-vote placements. All128 graphs, source vectors,
strong4M initialization,200epochs/nsr60,similarity,queryseed42,cap5 and85%mixture
stay fixed. Code-v73 queues the old-development-only18-family score with
seed2026101963; no fresh-confirmation scoring or best-seed selection is allowed.

Code-v72 queues an independent1M MONET audit after all1M scores exit, so its4CPU
reservation replaces part of the released8CPU score slot. It checks nesting,
reserved-role exclusion,384 full-source coverage calculations, all8 block
assemblies, negative-range/strength controls, equal200N row budgets, free/capped
query geometry, source cohorts and all256 exact regional bootstrap draws for
the396-metric family. It binds the scoring stage's exhaustive-distance witnesses
rather than claiming a second independent distance computation.

The new12-hour goal remains active, classified **PROGRESS**. Confirmed2D gains
do not close the MONET, second-seed,3D,serving-cost or final-report questions.
No production promotion or full125M projection is authorized by these results;
the existing experiment scope and12:37:12UTC cutoff remain unchanged.

### 05:31 UTC — 3D transfer protocol, prospective expansion and placement-cost experiment

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-transfer-intent-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-full3d-replication-intent-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-parallel-insert-intent-v1.json`.

Code-v75 freezes and queues an eight-window3D transfer pipeline. It reuses
coherent94118-anchor fits in windows0,16,...112 and changes only placement to
the qualified localUMAP-SGD rule. All2M reference coordinates remain in the
map; outside the selected windows the incumbent3D10-update coordinates stay
bit-for-bit unchanged. The primary candidate is the same85%local mixture;
pure local is descriptive. It uses a27-metric family, seed2026101965, on the
fixed routed query subset, with original tight/broad/cohort/seam thresholds,
75% regional consistency and an additional whole5000-query retention check.
Source search uses the prior128-witness accuracy gates and source-only fallback.
All stages wait for the1M MONET score reservation to release, then serialize
2CPU search and4CPU placement/scoring. No fresh confirmation is used.

The05:28:34 geometry preflight finds311 routed development queries, with
window counts[57,33,5,60,44,51,18,43]. Only8 are in the fixed native seam
stratum;303 are interior. No new3D candidate quality has been computed.
This is insufficient to establish all-window boundary behavior. Consequently,
freeze a separate full128-window3D replication BEFORE source search or3D
quality. The eight-window pilot and all its original reported decisions stay
intact; its follow-up flag is no longer the sole admission criterion for this
new family. This prospective expansion is motivated by the confirmed2D
mechanism and geometry-only sample coverage, not a favorable or unfavorable
3D score. Earlier3D training-only failures concerned a different transfer rule.

The full replication reuses8fits/graphs and qualifies/builds/fits120more with
unchanged strong4M initialization, publicUMAP200/nsr60 and original fit seeds.
Nearest-native-center routing and localSGD100/nsr60/seed42 cover all2Mrefs+old5K
queries, followed by the same85% mixture and cap5. Family27,seed2026101972,
uses the entire development panel and unchanged original gates. A new3D
confirmation would exclude every previous panel, including the new hierarchy2D
confirmation IDs. Full3D implementation/release is still pending at this entry.

A separate cost issue is concrete. The original2D local search took465.52s
for2,488,228 union-of-route row occurrences; local insertion took1759.50s with
three workers. The new single-worker geometry-only placements process about
480rows/sec/core. A simple125,130,657-row estimate is about72core-hours before
search, native/conditional placement, I/O and packaging; this is not a measured
full-corpus runtime. Source exports remain streamed: the old preflight counts
276.65GiB of source Parquet and264.22GiB of compressed embedding columns across
203.7M source rows. Do not download/cache full embeddings. The historical
full-projection-inputs.json points to pre-campaign heads and is not the current
fidelity/hierarchy production manifest; preserve it as history and produce a
new qualified handoff at closeout.

Code-v77 registers optional query parallelism. The existing sequential path
remains the default. A NumBa outer loop assigns whole independent query rows
to threads, calling the unchanged sequential edge kernel with original head
indices, RNG state, order and schedules. Reference updates and densMAP are
forbidden. Qualification requires exact coordinates/initialization/schedules
at1/2/4threads and repeated/batched/permuted/public-wrapper checks on real
OpenAlex2D/3D, MONET1M2D/3D and coincident-coordinate fixtures. It then replays
all2,005,000 primary2D local and85%mixture rows, requiring entireNPY SHA equality.
Only a successful canary permits this backend later; a failure leaves the
qualified serial engine available. No primary candidate quality is changed.
The4CPU job waits for the3D pilot score slot, staying within aggregate limits.

Code-v76 independently audits the secondary fit seed after scoring: actual
old-seed200epoch canary, all128seed/graph/alignment receipts, both full map
assemblies, source/role bindings, cohort/seam gates and all100,000 explicit
18-family bootstrap draws. It uses the existing4CPU OpenAlex slot after the
seed fit/score jobs. The last turn is **PROGRESS**: the primary2D result was
independently confirmed; live systemd handles verify that the second seed,
MONET1M and halo jobs continue. The goal and original12:37:12UTC cutoff remain.

### 05:48 UTC — full 3D implementation and independent audits queued

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/code-v78/`, `code-v79/`, `openalex-full3d-*-intent-v1.json`, `openalex-3d-audit-intent-v1.json`.

The full128-window replication registered at05:32 is now concrete. Code-v78
manifest `1c2cdf6cc1609e5b83a9388fb72f7aa65210ab8b9ddaca055b8d81c9b9c989c9`
freezes graph, fit, search, insertion and score workers. All five systemd units
are live and waiting on their explicit dependencies. The original protocol
SHA `0563f087d75494823d062218a948b52aa4cf18ba73d88ca40ba43214308b3989`
remains unchanged. No3D transfer candidate score has been seen.

Graph construction reuses eight complete graphs byte-for-byte, qualifies120
new94118-row windows, and starts only after the MONET1M fit/audit and3D pilot
score terminals. Three4CPU workers reuse eight original fits and train120
with the original public200epoch/nsr60 recipe. No global4M support assembly
is needed for local query insertion. Full query search reuses the eight pilot
searches only after exact route, identity, source-vector and graph bindings;
the other120 searches use the same accuracy gate. Source embeddings remain
memory mapped without another cache.

Insertion waits for all fit/search results and the parallel canary terminal.
Only complete qualification and entire2D NPY hash parity permit four-thread
query parallelism; otherwise three single-thread workers use the retained
serial engine. Either implementation must reproduce all eight pilot raw-query
and capped-coordinate arrays exactly. The fixed85% mixture covers every one
of2,005,000 reference/development rows once. Scoring uses27 contrasts,
seed2026101972 and the unchanged incumbent tight/broad/cohort/seam/cap gates.

Code-v79 manifest `6fb61a51d717f6fe65235088bbdc071d9b256943482cb0e3f2f0473be350aa8e`
adds the independent3D audit. Its4CPU slot replaces the parallel canary; the
worst planned overlap is fullfit12+secondaryseed4+haloaudit4+graph2+audit4=26.
Both pilot andfull audits reconstruct all map rows from raw queries and
similarities, check scalar caps, all5000 development routes plus4096 fixed
route witnesses, all source graph/search accuracy gates, and the original
role exclusions. Each independently recomputes80 full-distance recall and
continuity witnesses and every100,000 explicit bootstrap draw. A prelaunch
distance canary on old selected3D query17 matches the250K and2M panels with
zero arithmetic error. Source-vector exhaustive witnesses are bound, not
advertised as a second full source-search audit.

At05:46 the secondary seed has finished25/128 windows; MONET1M has3/8 complete
regions, with live continuation progress in the next three. The halo job has
two completed cases and11/16 cores in the2D full-context case. No aggregate
MONET1M result or halo improvement is claimed. Around342GiB remains free on
`/data`; the new3D output estimate is below5GiB. The goal remains active and
this turn is **PROGRESS**. Fresh3D confirmation, evidence-driven MONET follow-up,
cost accounting and the audited final recommendation remain outstanding.

### 05:57 UTC — guarded fresh 3D confirmation prepared without opening identities

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-confirmation3d-protocol-v1.json`, `code-v80/`, `openalex-confirmation3d-*-intent-v1.json`.

Protocol SHA `c7163b9e18beb660bf1bb783dfef17ad74cc59d19c6967f24b0a19dc784a781e`
is frozen before any new3D transfer quality. Code-v80 manifest
`13d9a0e4ae1c47e239ad595785d588af19b853d0acb9e27ef674bcd2d9a183be`
implements eight sequential stages. All eight systemd controller identities
are live and waiting. The3D selection receipt does not exist: no new identity
has been drawn. This work prepares a conditional replication, not evidence
that3D has improved.

The admission worker requires both the full128-window development screen and
its independent audit. Failure, a negative screen, or reaching the original
10:37:12 selection cutoff records a skip and propagates it downstream. It
checks the cutoff again after input hashing. A pass freezes selected085 with
input hashes before the new role draw. Four isolated fixture cases verified
failed-predecessor, late-cutoff, negative-screen and positive-selection handling;
only the positive fixture creates a selection, before its admission receipt.
All106 Python files parse, and every change from the qualified2D confirmation
workers was reviewed. Frozen older releases remain unchanged.

The new identity seed is2026101973; all ROOT training/research store-row roles
and hierarchy-created OpenAlex store-row roles are excluded, explicitly including
the2D confirmation IDs. Published new IDs must be reused after an engineering
failure. Native inference must reproduce the old16384-row batch using checkpoint
`fff4bb7230b152365533e3945baef3e6a9a8f99ff1ab757653a2a6136c718ac5`.
Source truth preserves the originalFP32-normalized/FP64-dot convention and
complete fractional rank15 boundaries. Global source search retains512 fixed
calibration queries and the source-only fallback; every local fresh query gets
an exhaustive94118-anchor CPU audit. Empty query windows retain explicit receipts.

Incumbent3D placement uses ten updates and must replay cold32 and mixed5032
batches exactly. Local insertion replays two old rows in every window and the
entire old85% mixture before new placement. The four fresh maps share their
unchanged2M reference prefixes. The27-metric family uses seed2026101974,100K
draws and all original tight/broad/cohort/seam/cap gates. Its independent audit
checks every role and route, all four map assemblies,64 new full-distance
witnesses and every explicit bootstrap draw. There is no supplied3D-atlas
comparison in this protocol.

The sequence uses one4CPU slot after the full3D audit, and native/truth/search
GPU processes exit between leases. It adds less than0.5GiB of compact outputs.
At05:57:55, about341.87GiB/313.91GiB remains free on `/data`/`/data2`. The
secondary2D seed has finished31/128 windows. MONET1M remains3/8 complete;
the last2D halo context reaches16/16 cores at05:58. Watch the1M fit's07:52:43
job deadline as the remaining3D regions finish; the overall campaign cutoff
remains12:37:12 UTC. This turn remains **PROGRESS**, with no production promotion.

### 06:20 UTC — serving checks, title-page benchmark and cost accounting

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/external-search-recheck-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/runtime-storage-accounting-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-title-pack-cost-v1/`.

Two sequential public requests at06:04 use semantic search and similar-paper
lookup, each with k=3 and abstracts=false. Both returnHTTP200, browserCORS and
no abstract fields. Their six W-IDs resolve exactly in the pinned cohort using
the488800-byte directory and49152-byte lookup pages. The existing exported
TypeScript parser accepts both saved responses, preserving IDs and ranking and
excluding abstracts/provider coordinates. The retained parser-check script and
response hashes make the check replayable. External summary SHA:
`a8918e8deef3e8baa91636e8e61b0b2818985f119160bf303a4d38dee562212b`.
This is identity/parser qualification, not browser navigation or an SLA. The
API guide now reports125188667semantic and203783900keyword records; the pinned
map remains125130657. Update `gsv:/home/enjalot/code/latent-craft/docs/openalex-search.md`
accordingly. A completed map package and navigation adapter remain pending.

The interim cost receipt SHA is
`3387611e9ad7036102664a837638506cf62a7dc74e6d68a523f61e6f268a175c`.
The summed serial-window insertion measurements imply72.219core-hours for125M
rows; they include small window/replay overhead and cover2.488M geometry/source
union row occurrences. This is not a full build ETA. It excludes incumbent
placement, native inference, source download/search, export and audits. The
successful502source-shard receipts account for268.518GiBHTTP and3.460worker-hours;
worker sums and the last resumed invocation are not total delivery wall time.
At this snapshot341.523GiB is free on `/data`. A179.001GiBfullFP16cache now fits
alone above the150GiBfloor, but leaves12.522GiBfor everything else; preserve the
bounded-streaming policy. The prior claim that this cache alone cannot fit is
no longer numerically true after reclamation.

Code-v81 (manifest`be8d784badddafb1dc27d6a0658683b7a1b5cf117a441432c2d0e4a78de3ba6d`)
queues a title-only page cost measurement, intent
`ba92fa9f4738705a1e2e0b64da6990aaf635665611670d7d9539f01141d8f3f6`.
It waits for the secondary-seed audit terminal, then uses2CPU/8GiBRSS and less
than0.1GiBoutputs. The fixed131072-row sample uses uniform12Mtraining support,
seed2026101975; random page order uses1976. The current pack format is compact
record8, gzip1, eight rows/page and12-byte index records, plus optional16-byte
offline text hashes. Verify all W-ID/source/map-row joins and every page
roundtrip; report ordering sensitivity and extrapolated bytes without calling
them a full-corpus pack or confidence interval. No embeddings, abstracts,
confirmation or final-test metadata enters this measurement. Prelaunch checks
confirm the12Midentity array exactly equals the qualified-pool prefix. A receipt
schema check caught and corrected the source-row hash location before freezing:
it belongs to candidate-pool/selection.json, not complete.json.

The literature index and existing0237UMATO note now include the2025TVCGextension,
verified from the primary arXivfulltext. Representative coarse anchors remain
a possible controlled follow-up after the pending MONET results, not a new
confirmed mechanism. The2003VisualHierarchicalDimensionReduction search hit
organizes dimensions rather than corpus points and was not adopted as a direct
map-hierarchy baseline.

At06:16, MONET1M completes its fifth region (3Dwindow0); all four2D regions are
already scored. Its last3Dfits now run with about96minutes until the07:52:43job
deadline, and the observed first3Dregion took82.6minutes. Continue watching the
margin. The original campaign cutoff and all selection gates remain unchanged.
This turn is **PROGRESS**; no production promotion is made.

### 06:40 UTC — reviewed figures and a repaired public-wrapper thread hazard

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-foundation-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-public-insert-diagnostic-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-parallel-insert-preflight-v2/`.

Three PNG/SVG figures reproduce means from saved per-query arrays and the fresh
native-boundary mask: OpenAlex2D recovery curves,27-family paired differences
plus seam/interior estimates, and MONET global-source coverage across context
sizes. All rendered PNGs were opened and reviewed for labels, scales, clipping,
legends and interpretation. Figure summary SHA
`2ec34f481ca3a5a4650278b5235cff1cd376cf74611f5125d247485b17ecd92a`;
visual-review SHA`892dd943685daf7298c2c0d35a032ea03ac37517bc8e5f78af2198d6d57b4134`.
The recovery plot distinguishes provider fit-membership uncertainty and2M-panel
recall from full125M retrieval. The difference plot exposes small continuity
losses and the originalB2000interval extending beyond−0.5point, despite passing
the registered point guard. A new interim report at
`gsv:/home/enjalot/code/latent-basemap/experiments/hierarchy/README.md` links
these figures and the audits. A20-item requirement ledger at
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/campaign-requirements-v1.json`
records remaining evidence; it is explicitly not a completion audit.

With six of eightMONET1M regions complete, only two fit workers can compute,
releasing4of12CPU slots. Code-v83 uses this slot for an early parallel insertion
preflight. It fails after passing its serial/parallel comparisons because the
public transform oracle differs at4Numba threads. The failed attempt and log
are preserved. Code-v84 traces four actual2D query rows (0,4,255,14133) at1and4
threads. Public and custom initial coordinates, edges and schedules are exactly
equal, with noFP32distance ties. At1thread all four outputs match exactly;
at4threads every public result differs. The diagnostic summary SHA is
`aee04b9642582ab9588e971302925dbc3ac731aedb318ac29b7459b0e7757eee`.

Source inspection finds that the frozen vendor's
_initialize_euclidean_compatibility selects its parallel edge kernel
unconditionally, even though the transform API passes parallel=False. Its edges
share a query's mutable coordinates and RNG. Earlier scientific jobs explicitly
use numba1; their public canaries and measured coordinates are unchanged. This
finding concerns the pinned local development snapshot, whose upstream revision
is unverified, and must not be generalized to upstream UMAP.

Code-v85 changes only wrapper_single's validation thread handling: temporarily
set1, then restore the caller in a finally block. The insert and membership
function ASTs, query kernel and canary helper are unchanged from code-v77.
The recovered preflight verifies thread restoration on success and an injected
exception, then passes all1/2/4thread two-repeat, batch, permutation and public
checks in five contexts: realOpenAlex2D1024queries, realMONET1M2D/3D128each,
and coincident2D/3D64each. A separate saved-array audit compares all1408serial
and4thread coordinate bytes exactly. Preflight summary SHA
`480db58937d3c2ce32e9f7835b66b06cc30049a5c05ba1db6f61f16ed8b362a3`;
saved-array audit SHA`4850baddec8698b265a273c3ba7a524d21583ef40ea8372949218e1ce6119369`.
For the1024-row OpenAlex2D context, serial insertion takes2.057seconds versus
0.580/0.582seconds at4threads. These tiny-context timings are not full-map or
production throughput qualification.

The original queued full canary was deliberately stopped at06:39:19, before
qualification or map work, after verifying its controller/worker start ticks.
Both processes have exited; its terminal and stop-reason are retained. The
already frozen full3D insertion therefore chooses its registered3worker
single-thread fallback. No downstream scientific stage was cancelled or
reconfigured. Code-v85 separately queues a recovered full canary at
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-parallel-insert-canary-v2/`.
It waits for the secondary-seed/title chain to release4CPU and for the actual3D
search, preserving all original full2,005,000-row local/mixture byte-parity gates.
The3Daudit retains its original CPU slot. Recovery manifest
`144d39fc909e5f5ffb8e8f9c8a2d731cf45c84eb52e3e98473911ab4e460ebde`;
recovery intent`563aa04bc0e369d6c7f49974dec838c06778ef8e50bd30b78030c4152d6c1da2`.

At06:40 the MONET1M family and OpenAlex secondary seed are still live; the
MONET3D halo cores are progressing. No3D quality or fresh3D identities have
been opened. This turn is **PROGRESS**. Final comparison, full-map speed checks,
title costs and production recommendation remain due at the original12:37:12UTC.

### 06:56 UTC — title-page format repair and independent browser audit queued

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/code-v86/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/title-format-replacement-stop-v1.json`.

Actual `PackedTextSource.sample()` requires a string in compact record slot6.
The proposed title worker used null for an unknown year. This is caught before
the waiting worker draws IDs or produces pages. The successor uses an empty
string, saves root identity-array hashes, and keeps all original input bindings,
131,072 rows and seeds2026101975/1976. The browser's AST-extracted decoder,
record mapper and `validSample` accept the repaired fixture and reject null;
Node24.16/TypeScript5.9.3 preflight is saved. All113 Python files parse.

The previous waiting parallel-canary-v2 is stopped first, then title-cost-v1,
after checking controller and worker start ticks and absence of outputs.
Both groups exit; terminal/stop receipts remain. Code-v86 queues title-cost-v2,
parallel-canary-v3 and title-pack-browser-audit-v1. Manifest SHA
`5784eab7e4ad5b0231a02143e3c7b0d7d74273e84d9668eff78b81cf61d6c0e2`
includes113 Python files and the Node validator. Title intent SHA
`bffb110e8038bf61eb355904835d2e4dc59a7bef0dca49504334214477f33be5`;
canary recovery intent`75cf238ad77be5276414bebbbe239525d9adaaa3826ee0d0dbb88a8347bc4cea`;
browser audit intent`757c1f6a1913948a4ba63eb38aa232868581fdb97ac67303819ed0563bcc2242`.

The independent audit regenerates the uniform12M sample and both permutations,
verifies immutable store/source/map/W-ID joins, and executes the actual browser
decoder and mapper on all262,144 records in both streams. It checks index12
offsets, gzip bounds, record8 shape, UTF16 limits and title hashes. It makes no
network, rendering, geometry or final navigation claim. It reserves2CPU only
after both title-cost-v2 and the halo audit finish, replacing the halo's released
slot. The canary retains its separate4CPU slot after the secondary/title chain.
Full3D keeps its already frozen serial fallback. All jobs retain11:37:12Z fit
and12:37:12Z campaign cutoffs; no scientific or evaluation roles change.

### 07:02 UTC — fixed MONET comparison figures queued behind both audits

Code-v87 prepares four PNG/SVG figures before the complete1M or halo families
are available: whole/block recovery across48K/200K/1M contexts, the prespecified
range/strength factorial and block effects with original396-family intervals,
and capped/free halo recovery against regional and global source truth.
Every plotted mean will be rebuilt from saved per-query arrays. Both independent
scale and halo audits must succeed before rendering; visual review remains
required afterwards. Four fixed regions/dimension and the single-parent halo
scope are labelled explicitly. The figures separate context-size cost changes
from the matched200N whole/block comparison; no new selection or fit is added.

Manifest`4068bcdf72fcc912abc70bc9fbb0e76d13bcbb9f8412b8aca0b146119c6c6675`;
intent`377e186dd59040c493e039788e3ee9140ee02b8966e97fc0412756de40736287`.
The2CPU/RSS4GiB job uses half of the released halo-audit4CPU slot; the browser
audit may use the other half. No other CPU allocation changes. At07:02 the last
halo case has9of16cores saved, the second OpenAlex seed has80of128windows, and
MONET1M remains6of8complete. Remaining1M stage timings still leave margin before
its07:52:43UTC job cutoff. This is **PROGRESS**, not campaign completion.

### 07:13 UTC — attempt/resource audit and exact historical literature retention

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/runtime-attempt-accounting-v3/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/prior-evidence-retention-v1/`.

The cost/attempt audit checks all111launch receipts,90release manifests, terminal
summary hashes and worker exits, current process identities/resources, and all334
paths from the prior completion audit. It records original monitor and worker
timing fields and surviving systemd CPU counters. Queue time and overlapping
monitor durations are explicitly not additive compute or wall cost; missing CPU
counters are unknown. This is a snapshot, not continuous-resource or completion
proof. Summary SHA`59e2f0b8ce59b59e82ae4d972845b7e856bfb1a3e4f8d2ba02b905eed8455588`;
code90manifest`0979f49951c95125f1defe2aecee12277dbdd8be1d95028a6419d62744be61c7`.

The first accounting release,code88, accidentally included its empty manifest
in its own file list. The controller rejects it before worker launch; it has
no scientific output. Its frozen bad release, systemd failure/journal and
prelaunch-failure receipt remain. Code89 fixes the freeze and completes a
strict retention snapshot, which flags three changed paths. There are no missing
files. HSNE0278 and HUMAP0279 have appended campaign findings; byte prefixes of
8459 and3501bytes exactly reproduce their prior SHA256 values. Those exact
versions are now immutable archives, while current library notes remain updated.
The third path is the live gpu-openalex coordination register, written by the
authorized lease lifecycle. Its old bytes are not recovered; its historical hash,
current snapshot and frozen producer code are retained. Do not claim all334
current hashes unchanged. Scientific/library historical coverage is333entries
in place or exact archives, plus one documented mutable runtime register.
The reviewed retention policy is hash-bound to code90 at
`4b6c0f0da4c07f78908fa88c514db1a2293de03dbb448e6ffac620a20bbc7332`.
The earlier negative snapshot remains; no dataset, selected map, model, graph,
fit or score discrepancy was waived. The repaired snapshot passes with no issues.

At07:12:55UTC,68programs are complete,12failed/interrupted attempts are preserved,
and31jobs are live/queued, including the accounting worker itself. There is one
additional prelaunch failure. Program completion does not imply a positive
scientific result. Campaign allocation is16.33GiB; live groupRSS13.67GiB;
available host memory103.75GiB; `/data`340.70GiB and`/data2`313.91GiBfree.
GPUprocess query is empty. MONET1M fits and scores now have7of8regions complete,
the last halo has13of16cores, and the OpenAlex second seed has88of128windows.
All original cutoffs remain. This turn is **PROGRESS**; final comparisons,
cost measurements and production recommendation remain pending.


### 07:40 UTC — completed MONET scale/halo evidence and bounded follow-ups

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-scale-scores1m-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-halo-scores-v2/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-audit-v2/`.

All eight 1M fits/scores and their independent audit complete. Of 132 contrasts
in the 396-metric family, only the 2D free block-versus-whole unit-strength
global-source comparison admits follow-up: B15 8.021% versus 6.979%, a gain
of 1.042 points with family interval [0.418, 1.665]. Its regional-truth
counterpart fails; the stronger 200K whole control scores 11.042% global B15.
This is one limited lead, not a broad hierarchy advantage. All six halo fits
also finish; neither geometric nor source-graph mode admits follow-up.
The original halo scorer asserted when no 2D global source cohort reached
its minimum eight rows. Recovery preserves all maps, IDs and thresholds,
replicates the 18 prior partial arrays byte-exactly, reports the empty cohort
macro as null and fails retention. The independent audit passes. Four new
PNG/SVG figures have numeric replay and visual review (receipt 18e9d147).

The 3D pilot's scorer uses all recall budgets for cohort guards, but the first
independent audit compressed them to nine primary metrics and omitted original
B1000, where the worst decade loss occurs. The all-budget audit correction
reproduces every decision and all 100,000 bootstrap draws, maximum arithmetic
difference 9.99e-16. The scientific pilot screen still fails retention.
The separately registered full 128-window science pipeline remains code78.
All eight original fresh-3D stages had skipped after the audit failure, before
selection or IDs. Code94 restores only stage paths/protocol hash/dependency;
normalized scientific ASTs equal code80 exactly (receipt e871e875).
Fresh selection still requires the full audited screen before 10:37 UTC.
No fresh 3D IDs have been selected; no original final test has been opened.

The reproducibility inventory binds 1,678 files totaling 17.883 GiB and exactly
replays all 128 primary local-fit alignments. It preserves original 2M/4M/12M
heads, selected 300K heads, 4M support, transforms, graphs and insertion code.
This is an inventory, not a selected full-corpus production export.

Two follow-ups are planned before any new quality is observed. The 2D 1M
continuation-seed replication is registered and launched with the same four
parents, core partitions, 200N budgets and old query roles. Only continuation
RNG changes; no best-seed selection. It uses one four-thread worker and a
24-metric family across regional/global truth. A separate cap diagnostic
will add a radius-five reference cap to the existing capped-query maps,
retaining FP64 reference precision so rounding does not confound the change.
Current MONET capped scores bound queries only; they do not describe an
all-points-bounded global map. These follow-ups do not open confirmation.
The original end remains 12:37:12 UTC (8:37 a.m. EDT).


### 07:55 UTC — cap diagnostic complete; runtime recovery preserves 3D science

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-reference-cap-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-continuation-seed-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-full3d-runtime-recovery-v1.json`.

The reference-cap diagnostic completes all 15 cases in eight regions with the
same capped query coordinates and unchanged unclipped FP64 references. No
block-versus-control screen passes in its 228-metric family. These are
**preliminary until the queued independent audit completes**. For 2D full-unit
1M maps, global B2000 rises from 20.833% to 34.375%, but B15 moves only from
0.625% to 0.833%; the 200K whole control remains 5.938% B15 under the same
reference-cap intervention. Consistent movement limits repair part of broad
recovery, not the tight-neighbor deficit. Code96 manifest 9af6d36b; intent
8b663116. The continuation-only seed repetition uses code95 (99689222),
intent e70d3682, one four-thread worker, and the same four 2D parents/cores.
Its independent code97 audit waits for that worker to exit, then checks both
studies' geometry, source-distance witnesses, all 24/228 metrics and all
256 regional resamples. No best-seed selection or confirmation opening.

A broader queue inspection finds that the original full3D search controller
failed at 07:15 when a process disappeared between `/proc` listing and stat
reading (`ProcessLookupError`). It had created zero arrays and had not acquired
its GPU lease. All 128 graph qualifications nevertheless finish at 07:41,
and fitting continues. Queued dependent insert/score/audit controllers are
stopped only after PID/start-tick verification, with receipts. The process
helper now handles both ordinary absent-file and vanished-process cases;
both simulated exit races and a real live PID pass the fixture. Full search,
insertion and scoring scripts are byte-identical to code78; only common
output/intent paths advance to v2. Audit-v3 keeps every all-budget science
check and waits for the twelve fit CPUs to exit before its four-CPU work.
Code97 manifest fd1c59c4; recovery receipt 0376c7dd; audit intent b464e743.
The passed pilot audit from v2 remains preserved, despite cancellation of its
later waiting full-stage controller.

Fresh3D truth-v2 also failed on import because its assigned cuVS interpreter
lacks PyTorch. All v2 stages are now terminal without admission, selection,
arrays or quality. The v3 protocol (5e3799ae) retains every original scientific
field, seed, candidate and cutoff, while pointing at the recovered full-stage
and audit paths. Ten module ASTs remain unchanged after explicit path/hash
normalization (99f626e8). All eight modules import successfully in their actual
assigned environments before launch (a17f715c); truth now uses the existing
PyTorch environment. Code98 manifest 94233b07. No fresh 3D IDs are selected.
At 07:52, full fits reach 80/128, recovered search 45/128, and the second 2D
seed 115/128. Both original final test panels remain sealed.

The resource schedule remains at most 26 CPU threads, one GPU lease, 96 GiB
aggregate working RSS and 150 GiB disk floors. At 07:54 `/data` has 336.72 GiB
free and `/data2` 313.91 GiB. A new attempt/retention snapshot is running.
A possible later mechanism diagnostic is fitted-reference fidelity versus
leave-one-out reinsertion on fixed 1M graph-audit rows. Exact source truth for
those training probes would first need reconstruction: current graph artifacts
retain audit recall, not the full training-probe truth arrays. This idea has
not been registered or launched and supplies no result yet.


### 08:06 UTC — independent cap result and exact seed-replay recovery

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-followup-audit-v3/cap-audit.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-continuation-seed-v2/`.

The reference-cap result now passes its independent audit: all 228 metrics,
all 256 regional resamples, every gate and 1,920 independently remapped
full-distance query witnesses agree. No block-versus-control screen passes.
Cap receipt SHA `2a754bf5a7dee263ec6fa5145ea06d75d303a7744898476ab93e84145fe5608f`; scorer summary `0a4e51de5427f0accd10daf31073a7e2c9165a5c8c72b1bf23590e72e9311c80`.
The cap subsection is complete; the combined follow-up auditor still waits for
seed replication. These remain eight fixed regional comparisons, not a complete
103.8M map. The broad gains do not resolve tight fidelity.

The first seed-repeat region completed both fits and all scores, then its JSON
writer rejected an ndarray from the insertion debug report. Code99 retains
scalar/hash fields and reruns the identical fixed seed, requiring all 16 prior
NPY files to reproduce SHA-exactly before the other three regions continue.
An actual two-query insertion/serialization fixture passes (e22f8311).
Fit, graph, alignment and insertion calls, plus every contrast and statistical
function, have identical ASTs (45ba3309). No scores or seeds were reselected.
Code99 manifest aac20886; seed-v2 intent 28c7950e. The original failure and
arrays remain. Full first-region replay is still pending.

The first cap audit reached 1,680 distance witnesses, then incorrectly applied
a dimensionless absolute score tolerance to coordinate values near 300. One
FP64 ULP there is 5.684e-14, larger than its 5e-14 absolute check. Recovery uses
an independent extended-precision geometric oracle with a magnitude-aware
forward-rounding bound. Actual production reference hashes still replay exactly,
and every metric/cohort/bootstrap tolerance is unchanged. All 15 cases in the
failed region qualify first. The final audit checks every coordinate; maximum
error is 5.684e-14 and at most 9.19% of the forward-error bound. Full-distance
witnesses evaluate the actual byte-replayed map. Code100 manifest 8fe4b788;
intent f33e4d3b; oracle fixture 8aaa87a7. The original audit failure is retained.

All 128 full3D query searches complete at 07:57:33, summary 3dbf8f90. At08:05:51
local fits reach 119/128; the second2D seed reaches 123/128. Current execution
lineage is graph/fits-v1, search/insert/scores-v2, independent3D audit-v3,
conditional fresh stages-v3. No fresh3D IDs or original final tests are opened.
The 07:54 runtime snapshot passes 140 launch receipts and 98 code releases,
with 331 original files unchanged, two exact historical literature archives,
and one documented mutable GPU register. Its 95 complete/23 failed/22 live
counts are a timestamped snapshot, before subsequent seed/audit recoveries.
Summary3f315469; allocated campaign upper bound20.32GiB, live groupRSS12.21GiB,
remaining disk336.72/313.91GiB. It is not the campaign completion audit.

The cap experiment motivates another possible mechanism test: optimize within
movement limits at every update, with a matched whole-layout control, rather
than applying the limit only after fitting. First separate fitted-reference
fidelity from leave-one-out insertion on fixed graph-audit rows. Neither new
mechanism experiment has been registered or launched. Any admission must retain
all original protected roles and fit/end cutoffs. The 12-hour goal stays active.


### 08:29 UTC — second-seed stability, measured titles and placement diagnostic

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-secondary-seed-audit-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-title-pack-cost-v2/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-fit-insertion-diagnostic-v1/`.

The prespecified second OpenAlex 2D fit seed passes the same development screen.
Original/dense B15 are 17.8667% / 12.1173%, gains of 1.5640 / 1.7053 points over
the incumbent. Both family-adjusted intervals are positive; registered point,
cohort and seam retention pass. Against the primary seed, tight changes are
−0.0187 / −0.0947 point; point stability passes, without a statistical
noninferiority claim. Fresh confirmation is not reopened and no best-seed
choice occurs. Independent full 2,005,000-coordinate reconstruction, all 128
fit/graph/alignment receipts and the 18-metric/100K-draw family pass.
Scores SHA a034ff9ba03813911cb2f00e5d01d2b907e2fda871d498da3cec1a28c112880b;
audit SHA 1741d2ab044be63cfd3e527199a727451c371fd1344b37de5c9307c5df4fc29d.

The fixed 131,072-title sample and both page orders pass independent source,
map-row and work-ID joins. At 125,130,657 rows, compressed page8 records plus
12-byte page index project to 10.19 GiB in sampled source order or 10.99 GiB
in randomized order. These are ordering sensitivities, not confidence bounds;
source-order sample pages are not contiguous full-corpus pages. Optional offline
16-byte title hashes add 1.86 GiB. Coordinates, lookup, geometry, labels and
transfer costs remain excluded. Titles have median83 UTF-8 bytes, 21 empty
values, and zero truncations. The actual decoder/mapper runs through Node Web
APIs and passes all 262,144 records. This does not yet validate HTTP range
transport, browser rendering or navigation. No abstracts/embeddings are read.
Cost SHA c702ff31d28d2d409f2d23bcf95c8f2b73c355531769df1154046e35f53269cd;
browser audit SHA 2e80b9b40b12a117165894237d267b45f81436ddedb508b8fe8cb5565626b721.

MONET's new registered mechanism diagnostic uses all eight existing1M regions,
two128-point training-probe panels per region (uniform graph-audit rows and
64 inner/64 outer fixed-core rows), five map cases and a native control. It
removes each probe from exact source truth, every map ranking and its insertion
reference array, then compares fitted position with standard100-update
reinsertion. Existing fitted geometry included the probes, so this remains
transductive; it is not held-out validation or leave-one-out refitting.
108 family metrics use all256 regional resamples. A fitted-minus-reinserted
B15 gain of at least2 points with a positive adjusted lower interval is a
placement-loss lead, not candidate promotion. Independent source witnesses,
coordinate replay, public insertion witnesses and exhaustive map checks are
registered before new quality. Core IDs exclude protected query families but
may overlap native-head training. Diagnostic code101 manifest ea0a627f;
intent88ce13d8; audit intent1164030f; actual removal/tie/public fixtures20549aee.
One4CPU worker and a dependent2CPU auditor fit the existing26CPU/96GiB budget.

All128 full3D local fits finished08:09; all128 source/search graphs qualify.
Full3D insertion reaches88/128, the separate2D parallel canary94/128. The
MONET continuation seed has completed2/4 regions and SHA-reproduced all16 NPY
files from its original failed reporting attempt. No fresh3D IDs are selected.
Free space is335.93/313.91GiB, above both150GiB floors. Original selection,
fit and final cutoffs remain10:37:12/11:37:12/12:37:12 UTC. Goal stays active.


### 08:44 UTC — 3D rejects transfer, second MONET continuation is inconclusive

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-full3d-scores-v2/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-followup-audit-v3/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-openalex-followups-v1/`.

Full OpenAlex3D is complete and independently checked. On the same5000 old
development queries, 85%local original/dense B15 is21.1120%/16.0267%, gains
of3.1987/3.8253 points over the incumbent. Both adjusted intervals are positive.
Original B2000 falls1.1013 points, dense B16000 falls0.9173; the374 seam queries
lose1.8717/2.1569 points on these broader measures. Worst cohort macro change
is−1.1506 points. Broader/cohort/seam retention fails, so the fixed recipe is
not admitted. The independent audit reproduces all2,005,000 coordinates,
118,838 pilot-window coordinate rows,80 new distance/continuity witnesses,
all100,000 bootstrap draws and every27-family gate. Score SHA70bc0984;
audit SHA bbd468f8937d1ed6dc0a4909727196fd66e4de1112d74a6fdec6351c3ad77d95.
All eight fresh3D stages finish as conditional skips. No selection file, IDs,
truth or fresh-quality arrays were created; no fallback is selected.

The four-region MONET continuation-seed repeat finishes08:39:38. New block
versus matchedwhole global B15 is8.2292% versus6.3542%, a1.8750-point gain
with24-family interval[−0.6950,+5.5290]. Tight replication therefore fails.
Regional1M gain is0.2474 point, also failing. Positive broader changes do not
rescue that decision. The original parent, core assignments and insertion RNG
stay fixed; this is continuation stability, not a new hierarchy draw. No seed
selection. Seed summary SHA c05aeccca76fd97c7d6310e8c736d83a314bc7b181750d026d389c8d50e0ee87.
Combined audit completes08:39:46: seed24/cap228 metrics, all256 regional draws
per family,128 new seed and1920 cap full-distance witnesses; no screenpasses.
Audit SHA a721855a8c8d5fe7715b2be9a6ca997cb313dfebe16b75fb2abbb6fdbf5bcf36.

The parallel2D canary finishes08:33:08 with all2,005,000 local and85%mixture
coordinate bytes identical. Four threads require1190.258s (19.84min), yielding
a linear local125M-component estimate20.634h and82.537 reserved corehours.
This is not an end-to-end build ETA. Prior serial timing covers2,488,228
geometry/source-vote union occurrences; the new replay covers one native-route
occurrence perrow, so their aggregate times are not a matched speedup measure.
The old72.219core-hour estimate remains separately scoped. Source/search,
native inference, incumbent placement and packaging remain outside both.
Canary SHA2ad74279; updated cost snapshot0ed712d65261fa5caea7c85cb5d5c9630151f2a5748d8eefa5202c0ae2aa487b.
A full179.00GiB FP16 cache would leave only6.75GiB above the150GiB floor in this
snapshot, insufficient for the shared title pack and outputs. Keep streaming.

Three new OpenAlex figures show the full3D tradeoff, its boundary losses and
second2D-seed changes. Raw query means and every plotted interval replay;
allPNG/SVG exports are visually reviewed. Figure summarybb1bfb4f;
visual review849c8fba5bedad5b4b320b6de89e526e4ae9ef94f7ded3d152fb06b6f909ab1e.

The registered conditional MONET dose study waits for the independent
fit-versus-insertion diagnostic. Trigger: full_unit/core training-probe
fitted-minus-reinserted B15 at least2points with positive adjusted lower bound
in either dimension. Then all eight regions, both dimensions, three maps
(200Kwhole,1Mwhole,1Mblock) and100/400/1600 updates run on the same exposed
unseen development. Each dose restarts from the public initialization with
its dose-dependent pruning/annealing; it is not a continuation. All100-update
coordinates and scores must replay exact oldbytes.204 metrics include dose,
block, smaller-context and dose-by-block interactions; all256 regional draws,
original1point gain/broad/cohort guards, no winner selection or confirmation.
Independent audit has72 coordinate reconstructions,216 new public-transform
queries and1152 new source-remapped full-distance witnesses. Synthetic actual
public-wrapper checks at all doses/dimensions pass; fixture82b325fc.
Frozen code102 b8cf66b7; intent a1e58e9dff6b217aa4be761087d10d3c46eaf893dedfcad4a84e389ffa7eb19a;
audit intentd2040085. Both2CPU workers are durably queued in succession after
the mechanism's4CPU slot; no new embeddings or GPU use. Original cutoffs stay.


The08:44 runtime snapshot passes149 launch receipts and103 frozen releases:
118complete,26failed/interrupted,5live/waiting including the auditor itself.
All failures remain accounted for. Allocated campaign output upper bound is
21.316GiB of60GiB; sampled live groupRSS7.761GiB and GPU compute list empty.
Both volumes have335.72/313.91GiB free. Prior evidence recheck preserves
331files in place, exact historical versions of2literature notes, and documents
the1mutable GPU runtime register. Summary SHA
caf58bb8a9dd2d67e1e36ee58a5fe4f4eeb9faaa1297e8dd9d2e330de15075a8.
This remains a snapshot, not the required final completion audit. Mechanism
diagnostic has completed4/8 regions; conditional dose and audits remain queued.


## 09:10 UTC — source-graph partitions qualify; matched map fits begin

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-graph-partition-v2/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-graph-core-maps-v1/`.

The mechanism diagnostic finishes08:56:31 on all eight1M regions. Core-probe
whole-map fitted-minus-reinserted B15 is1.067708 /1.757813 points in2D/3D,
with108-family intervals[0.323260,1.711064] /[0.426658,3.366970] points.
Both means are below the unchanged2-point trigger. Fitted-minus-reinserted
B2000 is−0.833333 /−1.888021 points. This is a transductive diagnostic: the
points participated in fitting, then were removed from source truth, rankings
and reinsertion reference arrays. It does not establish unseen performance or
a causal explanation for the full scale gap. Independent audit remains active;
the conditional100/400/1600 dose workers wait for its result. Diagnostic SHA
ada801fe8e553d86321990481496aae240fde24835875d121e8cbfd3b9b39ffc.

A new source-graph ownership control was specified08:55 before corpus
partitions or new map quality. Four METIS cores target the existing four
geometric core sizes. Its training gate requires10% overall cut reduction,
5% per dimension,6/8 improving regions and at most2% relative size error.
The original float affinities, parent100 layout, full parent interactions,
100-epoch child updates and200N total row-epochs remain fixed. Child RNG is
original fit_seed+50000+10000*j; core labels are preserved. Placement stays
standard100/nsr60/seed42 regardless of the separate dose result. The fixed
72-metric family compares geometric blocks, full1M and whole200K controls in
free and consistently capped views, on the same1024 development queries and
128 global probes. All256 regional resamples, original gain/broad/cohort
guards and an independent geometry/distance audit are required. No protected
confirmation or production selection.

The first partition attempt failed before METIS: the original exact-weight
symmetry assertion did not hold for the vendor's FP32 fuzzy union
a+(b−a*b). In the first graph, reverse orientations differ on390088 entries
by at most5.960464477539063e−8; sparsity is exactly symmetric and edge count
23934498 matches the old optimizer. Direct integer rounding leaves132
asymmetric entries. The corrected partition input takes the FP64 mean of
both directions before integer quantization. It requires exact sparsity and
at most oneFP32 epsilon weight discrepancy. Optimizer affinities and directed
float cut metrics are unchanged. Synthetic asymmetric fixtures independently
check paired means, ties-even rounding, public partition replay, cut counts
and unchanged float arrays. Both original failures remain retained.

All eight partitions finish09:06:11. Mean cut reduction is17.217498% overall,
23.968426% in2D and9.066013% in3D. Seven regions improve; the maximum
relative size error is1.010804%. The3D w12 cut worsens4.416503%→4.763876%,
and remains included. Independent public replays, longdouble paired-weight
upper-triangle cuts, directed14NN counts and all admission gates pass09:08:11.
Partition summary SHA d3683231b991a2c1c645d34a591e43f75c5e0b80a6552859a20c9566a70220a3;
audit SHA86a9e313469b8754a50e2318debfb9d4ee7e7833b3674532c657b4bbcb88f2f7.
A better cut is only admission to fitting, not evidence of better map recovery.

Frozen code105 contains the numerical input recovery; code106
05edf5323f547a33207c193fde811855d29d6f67c8379787291c34ac99f25f03
contains the map comparison and independent auditor. Map intent SHA
6bfac9102070f2fd68a59ada16fc8fee197cb4a83bce017a33d1d02597f4b7c8;
audit intent903284d7049ed9eb9e9f1710d1bc8a39f61af8ceeb9abefb9a8378d1f4a6d761.
Admission is recorded09:09. Two four-thread fit workers are observed live,
with16GiB aggregate RSS ceiling; the two-thread auditor waits for their exit.
No GPU or new source-embedding cache. Free space is335.69/313.91GiB, above
150GiB floors. Original selection10:37, fitting11:37 and final12:37 UTC
cutoffs remain fixed.

The literature library now includes0283 Karypis/Kumar1998, from the published
SIAM paper, author METIS manual and official PyMetis interface. Source copies
and hashes are retained. Its graph partition objective motivates this control;
no historical speed claim is transferred to our machine, and no HSNE/HUMAP
landmark-influence implementation is claimed. The current report and living
plan are updated. The12-hour goal remains active.


## 09:30 UTC — mechanism and 3D response audited; coordinated sweeps launched

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-strength-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-feedback-sweeps-v1/`.

The MONET mechanism audit finishes09:15:43 with64 source-distance witnesses,
704 map-distance witnesses,120 public insertion replays and all108 metrics/256
regional resamples reproduced exactly. It finds no qualifying placement-loss
lead. Audit SHA08efa19d8c45382f046dd50d4cdd75a4e7e9de468eca567e2af25651eb2f9795.
The conditional dose experiment therefore records a skip, with independent
skip audit09:15:53. Dose/audit summary SHAs
c2f3e9bb119421204873c66e3be872fa446ab346e9431dada0e5ccba31c748a3 /
788445322cc578e2cbcf859adbae6f97bb68008e1bd3153c754be94ad646f04c.
No100/400/1600 corpus comparison was executed; no conclusion about longer
placement efficacy follows from this skip.

A fixed OpenAlex3D strength response, registered before new quality, adds
25/50/75% local coordinate mixtures to existing85/100% endpoints. All use
the same2,005,000rows, source truths, native cap, full128-window local map and
incumbent. It is a separate exposed-development diagnostic: the original85%
rejection, eight fresh-stage skips and absent selection file remain unchanged.
The45-metric family covers all five changes versus incumbent,100K paired
resamples(seed2026102005), original0.5-point tight/broad and1-point cohort/
boundary guards. No best weight or production selection.

All five weights fail the combined gate.25% gains0.426667/0.564000 B15 points
and passes retention but misses the first tight minimum.50% gains1.209333/
1.429333 points with positive adjusted intervals; mean/cohort retention passes,
but boundary denseB16000 falls1.051693 points, just beyond the1-point tolerance.
75% gains2.656000/2.989333 but loses0.740000/0.634667 on the broadest budgets.
85/100% retain their stronger local-versus-broad tradeoff. The boundary result
is a point tolerance on374 queries, not statistical noninferiority or a reason
to tune to a nearby weight. Source/score SHA
bc24f768e406d143e3896d4e7e9b897794f1bf929393d8dac5c1b50d8e5d6e5f;
audit772b4a15d00c96349d945999e6e86c7ac5f00c2d9facde45f92e2e440c39470d.
The audit reconstructs all coordinates, checks96 new full-distance/continuity
witnesses and reproduces every100K draw and all gates; max arithmetic error
1.22125e−15. Frozen code10761eec66a; intentb491e75f4a8e71ecee3084cbc000b52d9397083fc451050a4898c7209743527c.

The five-figure follow-up bundle(code108aeb6b3e3) renders the completed
mechanism and strength figures first, then waits for the full source-core map
audit. Numeric means/intervals replay from raw arrays. Those first two PNGs
have passed visual review; the remaining three and final bundle review are
pending. Partial review SHA2f640a9c597f27b71ecde71ce2a525667e8d21778a628fb315f3bce9e2e548ae.

A distinct MONET follow-up asks whether cores need feedback from the other
updated cores. Its science is registered before new fits and before complete
one-sweep map quality is opened. For each of the same eight1M regions, two
synchronous50-epoch graph-core sweeps replace one100-epoch sweep. Every core
starts from one common parent within a sweep; only after all cores finish is
their complete map assembled and supplied to the second sweep. The matched
whole-map arm also restarts after50 epochs. Both new arms share50-epoch
pruning and annealing resets, fullN negative context, scale1, adaptation0 and
nsr60. Total row-epochs per map remain200N including the reused parent100;
insertion stays100 updates. Original graph-block/full1M/whole200K controls
must reproduce exact query coordinates and scores.

The120-metric family contains coordinated-block versus restarted-whole, block
and whole schedule effects, their interaction, and coordinated-block versus
200K. It includes both dimensions, regional/global truth, and free/consistent
caps. All256 regional draws and existing1-point tight/broad,2-point cohort
and3/4 regional-consistency rules apply to noninteraction comparisons.
Interactions are diagnostic with no promotion gate. No protected confirmation.
Both dimensions pass synthetic actual50-epoch checks: reversing core order
gives identical stage/final coordinates, the second stage uses the first
assembly, whole restarts reproduce an independent two-call composition,
parents remain unchanged, records serialize, and all120 arithmetic metrics/
256 draws pass. Fixture SHA725a067de97399ef4df101a20737a1a60595d645863d170f5cfd84a041223a5a.
Prespec SHAafe853c808342275ffa61e35dd080cd006f811accbd0038ebef4b77fda543f64.
Frozen code10997574c39370cf2ac6558ff6849ed80f8e21956c8957b1dccaabbe6b9383ee5a7;
launch intente8884f990b200faac4d59fac5d204a3db2d825911b2a0d73b58e835576051bbe.
Two four-thread workers,18GiB process-group limit,7200s maximum; the2CPU
independent auditor has48 new public queries,1280 full-distance witnesses,
stage/context/geometry/budget reconstruction and all120 family decisions.
Old one-sweep independent audit must pass before a new final summary.
All work remains subject to the original11:37 fit and12:37 final cutoffs.

The09:33 runtime snapshot passes161 launches and109 frozen releases, with
127complete,28failed/interrupted and6live/waiting including the auditor.
All334 prior evidence paths are rechecked:331 unchanged in place,2 exact
historical library archives and1 documented mutable runtime register.
Conservative allocated campaign output is21.579GiB; observed live group RSS
6.586GiB, available host109.567GiB, free volumes335.459/313.911GiB. GPU compute
list is empty. Summary SHA2a07ded22e1f93cbba0dec96bd4067efdb00fe9e15134581235f61062a4ec4f2.
This is a point-in-time audit, not continuous resource-limit proof or campaign
completion. At09:34, the original graph-core comparison is6/8; both new
feedback workers have matching live process identities.


### 09:45 UTC — source-graph core comparison complete; figure correction

All eight source-graph core maps finish at09:39:13; independent audit completes
at09:40:23. None of24 comparisons passes the fixed72-metric family. Relative
to geometric blocks, free regional B15 changes−0.1172/+0.2344 points in2D/3D;
global-source B15 changes0.0000/−0.8333. The2D global comparison against whole1M
has+1.0417 points but adjusted interval[−0.3798,+2.0649], failing the positive
interval requirement. Both dimensions remain behind whole200K in tight recovery.
All eight ownership/assembly/full-context/row-budget checks, all72 metrics and
256 regional draws,1,024 independent full-distance witnesses and24 new public
insertion replays pass. Maximum metric arithmetic discrepancy is0; maximum
cap coordinate difference5.684e−14 is within the independent rounding bound.
The17.22% lower training cut therefore does not establish a map-quality gain.
Summary SHA bc05a309ed35dd27dfbc4711e13dffad735897521bec0907bfc3336e74b3563d;
audit SHA d2a69fe061bb3afc0ea8877560e40abdfdfb6fd0ea258943e3a7575ba7c49233.

Visual review found the original graph-boundary figure's right legend covered
two bottom-row observations. Frozen code110 moves both legends above panels
without changing data or arithmetic. Four other PNGs are byte-identical to
previously reviewed plots. The revised five-figure bundle is numerically
replayed and visually accepted; old figures and the rejection receipt remain.
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-hierarchy-followups-v2/`.
Bundle summary SHA202211f1c6da890591c823937aeec7463b73d1429a3aa34a2d45884b8f7f34bf;
visual review SHA287d8db737ccabedfc5e91582b0d907c81c4012a445937fc64bbf4f5b92b9f41.
Code110 manifest60b346f8561d32bb5d24bb344b76a7571750f520f4746b0887380c5daecb1b8f.
Three feedback-sweep figures are registered to wait for the complete120-metric
study and independent audit, then reconstruct every plotted mean, paired effect
and interval from the raw arrays and all256 regional draws. No partial-region
quality is inspected. Final visual review remains required after rendering.
The feedback fit/audit pair remains active; all original cutoffs stay fixed.


### 09:58 UTC — expand global measurement without changing maps

The small MONET global panel remains a material uncertainty:16 probes per
region, only64 per dimension. A registered follow-up expands to all128 existing
development queries in each of the eight1M regions,1024 total. Regional quality
on these queries was already exposed. This is not fresh confirmation and does
not increase the four independent region units per dimension. All128 old global
probes remain included, with exact source truth and map-score replay required.
Prespec SHA8eb946530c8902b967728c31dd813e65795447b8c806a3d21150e68f4e5f3658,
registered before the expanded truth or scores. The original source mask has
101,076,700 eligible references and excludes all8192 development/confirmation
identities and families plus reserved roles. It is reused byte-exactly.

The frozen code111 truth scan reuses the qualified two-pass FP64 cosine loop,
FP32 source normalization, per-query exact-vector exclusion and1e−12 fractional
source ties. It parameterizes query count1024, reuses the reference mask, and
checks both full-source hashes against the previous scan. Sixteen new CPU
full-reference witnesses are the first previously unselected query in each
inner/outer64 half per region. Peak tensor allocation observed by09:57 is
3.477GB; maximum CPU/GPU dot discrepancy2.998e−15. Both GPU locks and the
whole-device watchdog are active; other coordination files were read and idle.
The dated September electricity rule has expired. No source cache is copied.
Truth job4CPU/20GiB/3600s; code111 manifest
582f6f56ea273746732c0dde2be54f9f54bc886a716566478f4b4479c2936083.

Seven fixed maps are scored after the complete feedback audit:48K/200K whole,
full1M, geometric blocks, source-graph blocks and both two-sweep arms. The
72-metric family includes six effects by dimension/cap mode/budget: matched
two-sweep blocks versus whole, block and whole schedule effects, their
interaction, two-sweep blocks versus200K, and geometric blocks versus whole1M.
The interaction has no gate. Other diagnostic screens retain1-point tight gain,
positive adjusted interval,1-point broader and2-point source-cohort macro
tolerances and3/4 nonnegative regions. With512 queries per dimension, the
registered cohort minimum is20. No selection into confirmation or production.

Independent source-feature gathering matches all1024 vectors exactly. Synthetic
positive and negative families reproduce72 expected contrasts and all256
regional draws, with20/0 passing noninteraction screens respectively. Fixture
SHAb20ed521f81a3597e77b811aeb75f2ebb0086cfd9bbf41715fa1709be11615e5.
Code112 manifestb1a52b77dce7c56534f0bdd9f70bb57c5428c14544da0a5e36c26bb2d8ece767;
score intent5cbd8ea58e29ec58f08f988bb5320e9e71460a9b322a2b219dea31555884acdc;
audit intent7ebe87c04196a001d3532522796adca34ae4cbd3af707c997cbd9d5a11f38c65.
The auditor independently remaps source identities, checks all included source
weights/query features, all old scores, and1,344 new exhaustive map-rank
witnesses: first six non-old-global queries in each half, per region/case/mode.
Every mean/cohort/72-metric interval and256 resamples must replay. Score and
audit each reserve4CPU/14GiB; they wait on actual dependencies. The whole scan's
16 independent CPU witnesses establish completeness witnesses; no third full
CPUscan of all1024 queries is claimed.

Three additional report figures are registered under code113: recovery curves,
all paired effects/budgets, and original16-versus-expanded128 probe means.
They wait for complete independent audit and show all seven maps. More probes
are not presented as more independent regions or fresh validation. Code113
manifestb9ea29940ea5a8565646bbc1a19cd602386a37c132927831d9ab1902d75eee20.
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-expanded-global-truth-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-expanded-global-scores-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-expanded-global-audit-v1/`.
All work remains bounded by the original11:37 fit and12:37 final cutoffs.


### 10:11 UTC — expanded global truth complete; closeout integrity prepared

The1024-query source scan completes at10:06:45 in1010.82worker seconds;
controller exit is10:06:51. All128 old global probes reproduce their normalized
query vectors, complete truth identities and fractional weights exactly. Both
full-source hashes match the earlier scan. All16 independent CPU full-reference
witnesses agree, maximum dot discrepancy2.998e−15. Reference population remains
101,076,700. Tensor peak3.477GB, reserved peak11.838GB, sampled whole-device
peak12.469GB, all below the30GB device cap. The worker has exited and both GPU
leases are released; the live compute-process list is empty.
Summary SHAc82fd3e15b8a41bfb195d3651a7e3796b32f4085ad25be9e519208dd3009fb6e.
This completes source truth, not the seven-map quality comparison: scoring
waits for the complete feedback study and independent audit. At10:10, both
feedback fit workers have matching live identities and increasing CPU ticks;
four2D regions are complete, and the first two3D regions are in whole-map
continuation after their graph sweeps. No partial-region quality is selected.

Closeout preparation inventories21 completed binding catalogs,23,157 unique
files totaling18.187GiB before the additional1,678-file build inventory, with
no conflicting digests or missing paths. This is metadata inspection, not yet
a completed content rehash. A final verifier is authored to rehash these
selected audit bindings, original six heads, retained build inputs and all
reviewed figures after the remaining studies finish. One cap-stage catalog is
not independently named in the final audit summary, but every one of its2,115
entries is identical to an entry in the2,209-item final anchored catalog. The
verifier requires this exact-subset proof, retaining the intermediate file.
The full selected corpus source arrays remain represented by the completed
two-pass scan hashes; the verifier does not claim a third full source scan.

The resource review distinguishes50 GPU watcher records from two host-resource
snapshots in the same directory. One historical watcher retained its last
watching status after a04:44 failed search. Its exact parent identity is absent,
the matching launch has a terminal−15 record, and no campaign GPU watchdog is
live now. The old receipt is preserved; reconciliation is recorded separately
at `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/resource-watch-reconciliation-1008-v1.json`.
Across completed worker monitors, minimum sampled available host memory is
79.482GiB and maximum single process-group RSS is29.549GiB. The largest recorded
whole-device peak is20.104GB. These are sampled observations, not continuous
aggregate resource proof or campaign completion.


### 10:34 UTC — feedback and expanded global audit negative; fixed zoom policy launched

The eight-region feedback study completes at10:26:18, with independent audit
complete at10:27:24. None of32 gated contrasts passes; eight schedule
interactions have no selection gate. All120 metrics and256 regional draws
replay, with1,280 independent distance witnesses and48 public insertion
checks. SummarySHA2ee0eb79653a0f23049f0a2a013048a81121cd82395670705bdaea906f5b9ee6;
auditSHA12ce9dd9f077f49add89a63f82a2f74b3587a3b06118b7ec727a79095390dee1.

The expanded global comparison completes at10:29:41, audit at10:30:23. All128
old truth/query rows and all seven maps' two-mode old scores replay exactly;
1,344 new exhaustive map witnesses and every72-metric/256-draw decision pass.
None of20 gated contrasts qualifies; four interactions are diagnostic only.
Expanded2D free B15 is5.924% for geometric blocks versus6.276% for whole1M:
the original+1.042-point small-probe advantage becomes−0.352 point. In3D the
expanded gain is only+0.169 point. Both dimensions'1M arms remain below the
strong200K whole control in tight recovery. This uses1024 old development
queries on the same four regions per dimension, not new regions or fresh
confirmation. AuditSHA3feb2153b70bd5869e511a08e6ea090f451608c45367b965b6ee290fc90eb21f.
All six feedback/expanded PNGs were visually inspected: labels, legends and
intervals are legible with no obscured observations. PNG/SVG and data bindings
are retained, bringing reviewed figures to21.

The small48K free-zoom evidence needs a precise qualification. Its2D global
source_zoom1 passes against flat200 (+2.865 B15 points), but fails broader
retention against stronger coarse200 (parent100 plus whole100). Against that
control tight gain is+2.135 points, broad losses−2.135/−1.693 points. The old
independent auditor explicitly replays256 bootstrap draws, not all100000.

A final fixed two-level experiment was registered at10:22:34 before new300N
controls or policy quality. It uses source-routed fine coordinates atB15,
coarse200 atB250/B2000, and parent routing as secondary. Both stronger controls
are required: coarse200+100 restart and parent100+200 long continuation. All32
old regions, two dimensions, two panels and72 metrics are retained. Each flat
control receives300N row-epochs; the hierarchy receives200N plus the actual
four-child row counts times71epochs, at most300N. Its small rounding slack,
extra overlapping coordinate/ID storage, two placements if both levels are
used, and training-only similarity transition displacement are recorded.
These endpoints are different zoom views, not a single static coordinate
map or nested neighbor list. No outcome can enter confirmation or production.
PrespecSHA74d4bc4860fabc1d8ba0c34c41403202237273c46b52a220d7d6b58e4b590fff.

Code114 manifest9ae377a58486ba363eeafdb578f0ea9b9b7cd0198a5b60de065834519e3fad7c;
positive/negative fixtures replay all72 metrics and100000 explicit draws,
plus public placement on existing2D/3D controls. FixtureSHA
679b8e71b7ebdb7121a2286dc6a47f1a887e774d9253871d592bf95a3f6e5dd4.
Producer8CPU/16GiB and audit4CPU/12GiB launched10:30:36; producer deadline
11:30:36 and audit deadline11:37:12. Audit includes all32 budgets,192 public
placements,768 new full-distance witnesses,128 independent similarity
transforms, all100000 draws and all family/cohort/lead decisions. Four regions
are complete at10:32; no partial quality is selected. Three report figures
wait on full independent audit under code115, manifest
be40c66054d2b948db878f954093e8efaed9b3a9348698e5bd70a48a4946e62b.
Original10:37/11:37/12:37 selection/fit/final cutoffs are unchanged.


### 10:49 UTC — small zoom policy complete; scale-level extension running

All32 small regions and64 new300N controls finish at10:40:10, with independent
audit complete at10:40:22. Neither dimension meets the primary rule across
both panels andboth300N controls. Five of24 individual contrasts pass: both2D
global policies against the restarted300N control, and3D regional source
routing against allthree controls. The2D regional source-policy tight gain is
0.859/0.820/0.615 points against coarse/restart/long, below the minimum1point.
Its global gain against long300N is1.849 points, adjusted interval−0.372 to
4.773; against restarted300N it is2.552 points, interval0.339 to5.208. In3D,
regional gains1.302–1.367 points pass but global gains0.156–0.833 do not.
SummarySHA6b55f3e135dbdaca103314eae17889a8d64ccf0c8fb7cbd85166d64c709ae66e;
auditSHAdeae10b62fcb40260ff37fef203b7b60c44129a81342fcb9e9f8794ec629fae0.
All32budgets,192public/768distance witnesses,128training-only transforms and
all100000bootstrap draws pass. Actual rowepochs are about99.80% of300N;
coarse plus overlapping children stores about2.4N coordinate/ID rows. Allthree
figures were viewed and accepted, bringing reviewed figures to24. Transition
movement is appreciable even after training-only similarity; no seamless
browser animation or static global map is qualified.

The expanded global scale evidence motivates a distinct fixed-level extension:
primary48K/B15,200K/B250,1M/B2000 andsecondary48K/B15,1M/B250+B2000. Both
newflat1M controls receive250N rowepochs, covering allthree existing maps'
actual training cost. One continues full_unit200N for50epochs, the other
parent100 for150. Both use the frozen1M unitnegative context and original
unpruned fuzzygraph with each schedule's own pruning. Existing small/medium
optimizers differ, so this tests a multilevel recipe rather than hierarchy-only
causality. All1024expanded oldqueries, eightfixedregions, two dimensions,
two source-truth panels and72metrics are fixed. Costs include duplicate
coordinate/ID rows and up tothree queryplacements. Two training-only shared-ID
transition fits perregion measure movement between scales.

PrespecSHA936c93bf250ab5be818f267a8f69e1e45da8c6e0f404960310cf1d3ff51d6cc7.
Code116manifest84e3babd155b4f29fb43c924dbc9da51ca644f7b57e9c7d4bf26d67dd36f1655;
fixtures42e0dc5fbc74871c15a05d86c3f21536a7f6b06150f67fe2097d6f90586a826a
check all72positive/negative arithmetic/256draws andall8actual costbudgets.
Producer16CPU/24GiB, audit4CPU/16GiB, GPUunused. The independent audit requires
48public replays,384full-distance witnesses, independent source remapping,
16training transitions andallfamily/cohort/256draw decisions. Code117 registers
three figures to render only after complete audit. Allwork is still clipped
to11:37:12fit/final-studies cutoff and12:37:12finalreport deadline.
The scale extension was registered after10:37confirmation cutoff; nooutcome
can admit fresh validation. Selection-closure receiptd8f38d04aa60960e92c769ce8cbd3a7dfbc1f50ca201d00929d4caa29b8de2e0
binds the sole original2D selection andeight3D conditional skips. Original
OpenAlexfinal andMONETconfirmation quality remain unused.

Attempt-resolution ledgerd920b666c2a1cdb7806e2dfbb754f7da31f7d134a6748a7640b8d666b2a11c3a
accounts for all28failed/interrupted attempts with completed successors or
audited conditional skips, preserving original logs and terminal receipts.
Code118 changes only the runtime collector's immutable file list to exclude
resource-progress.json, which the controller updates until worker exit.
Manifest24a5009632811bad3735feb08983503c3d4d0f840ba59d9b01d0b029f34b02fe.
Runtime snapshot-v7 passes174attempts/118releases with noissues. It rehashes
all334prior evidence paths:331unchanged, twoexacthistorical literaturearchives,
one documentedmutable GPUregister. Campaign allocated upperbound23963807744
bytes (22.32GiB); free359402860544/337058897920bytes on/data and/data2. GPU
compute list empty. These are snapshots, not continuous aggregate proof.


### 11:20 UTC — closeout preparation while final scale controls run

The final eight-region scale-level study has completed its four 2D regions;
3D long-continuation controls are still running under the original11:37:12
cutoff. No partial scale-level quality has been selected. The independent
audit and three figure exports remain dependency-gated.

The original seven numbered ladder questions now have an explicit disposition
in the living plan. Adaptive source-mass window allocation, a full HSNE-style
influence hierarchy, wider seam-pass variants, a new neural training objective
and a seamless browser package are follow-on ideas, not claimed implementations.
A structured29-requirement semantic review draft covers20original requirements
and9registered follow-ups. It will be completed only after the final scientific
audit, reviewed figures, byte-integrity audit and terminal/resource reconciliation.

Frozen code119 adds only campaign_completion_review.py to code118's151unchanged
files. Manifest a1669a2add1c2093888a84ab0ed894a26b8304bdb2fe00ae197dc4bfbfd8f1d8.
The review checks actual exited identities/process groups, original deadlines,
all failed-attempt successors, reclamation tombstones and compact replacements,
protected role evidence, fixed study decisions, relevant indexed literature,
final prose and every requirement's conclusion. Its resource calculation
charges each study's sampled peak throughout its entire launch-to-terminal
interval, including queues; this remains a sampled envelope, not continuous
CPU or memory instrumentation. No completion claim is made yet.

At11:16:08the current census is143complete/28failed-or-interrupted/3livejobs.
Free space is334.64GiB on/data and313.91GiB on/data2; the campaign's conservative
allocated output upper bound is22.40GiB. The71.68GiBnet reclamation is separate.


### 11:28 UTC — scale zoom passes in 2D; all experiments and numerical audits complete

The final scale producer finishes11:20:38; independent audit11:21:25 and
figures11:21:28. Three-level48K/B15,200K/B250,1M/B2000 passes its primary2D
rule on both panels against both250N flat controls. No3D comparison passes.
Ten of24 individual comparisons pass, all2D. Against long continuation,
global2D B15 rises6.237%→11.263% (+5.026points, adjusted interval1.536–7.471),
B250 rises35.820%→40.820%, andB2000 falls62.813%→61.888% (−0.924point).
The broadest mean is within the registered1point guard but its interval
−1.853to−0.270 does not establish noninferiority. The cohort-macro guard
also permits individual losses:20cc12m queries lose2.667globalB250points.
Twolevels fail against long continuation because B250 loses1.159global /
1.354regional points; the intermediate200Kview matters under this policy.

This is exposed development in fourfixedregions/dimension, registered after
confirmation closed. It motivates a fresh2D replication, not reopening this
campaign's confirmation or production promotion. Existing level optimizers
differ. Threelevels store1.248N coordinates/IDs including duplicates and need
up tothree placements; rowepochs use99.87–99.88% of250N. Fine-to-medium
95thpercentile movement reaches1.232 larger-mapRMSradii after alignment,
so no seamless morph is qualified. All8budgets,16newfits,48public insertions,
384new map-distance witnesses,16transitions and72metrics/256draws pass audit.
Allthree actual PNGs were viewed and accepted; total reviewed figures27.

Scale summarySHA e6160273e3ce1164f0e39eb489225412222b71188317947f78c397a927cb1812;
auditSHA556bf4216063df6c724c47ececb35d7e06000bb3f542aa6b444564863758ef2b;
visualreviewSHA64eb8ee755cf01a969b47fdca311031bce5d537bb6257c008d7d831c715587e8.
The final26,097-file current artifact audit completes11:24:16, checking
51,381,913,796summedbytes, all23independent audit roots,27reviewed figures,
all1678build inputs andthe originalsixheads. No issues. SummarySHA
8eaafc52672a74f219be814097c13ced2dc716c88f814523fdf130fe7eddfa78.

Runtime-v8 completes11:25:45 with no issues across176attempts/119releases.
Its only live job at the snapshot is itself; its successfulterminal follows
11:25:46. Finaldurablecensus148complete/28failed-or-interrupted, no live
workers; all28failures have recorded completed successors/conditional skips.
All334prior paths are retained under the recorded historical/mutable policy.
Outputupperbound24,105,582,592bytes; GPUcompute list empty. The final semantic
review will independently reconcile exited process groups, resource envelope,
reclamation and all29requirements before the goal is marked complete.

The recommendation now preserves OpenAlex2D's confirmed unchanged recipe for
a follow-on build, keeps the incumbent3D, and prioritizes fresh MONET2D
three-level replication. Subsequent tests should separate optimizer/scale,
addworst-cohort checks andmoreindependentregions, and test explicit transitions.
Full-corpus exports and LatentCraftpackaging remain follow-on. Three broken
cross-repository guide links were corrected; two report figures now link to
the reviewed v2bundle. Dated history and the initial plan remain preserved.


### 11:30 UTC — foreground review schema recovery; runtime census refreshed

The first foreground completion review stops before producing a completion
summary because the resource-watches directory contains50watch receipts and
twohistorical aggregate snapshots with different identity-check fields.
Its failure is preserved at campaign-completion-review-v1/failure.json.
Code120 recognizes both exact snapshot schemas, checks their RSS/availability/
disk observations, retains their bindings separately and still checks all50
watcher parents. No scientific arrays, gates, confirmation or deadlines change.
Manifest25da13868d54dba19a25425abc7569a15a399b60621ffaae05222dfd2dc743e5.

Runtime-v9 passes at11:29:56, terminal11:29:58. It validates120releases and
177durable attempts; after its own exit the census is149complete/28failed,
with no live owned work. All334prior evidence paths are rechecked and GPU
compute remains empty. SummarySHA d1669da182069635eb28345dd0e626aa7b7486957e36fd8c26fbb8ed519406e9.
This separate foreground bookkeeping failure is distinct from those28durable
attempt failures and the one older nonadmitted manifest failure. The final
review now targets campaign-completion-review-v2 using the unchanged scientific
audits and updated29requirement conclusions; only after it passes may the
research goal be marked complete.
