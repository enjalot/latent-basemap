"""Build a source-linked report after the campaign readouts and audits finish."""
from .report_sources import *
import sys


def run(tag):
    final=tag=='final'
    sections=[f'''# OpenAlex tiled-map research — 12-hour campaign

Campaign: **24 October 2026, 02:01–14:01 UTC**. Report snapshot: {now()}.

The strongest completed 2D map reaches **28.794% recall@15 against eight million references**, with **61.834% recall@2000**. It fits every reference and development query jointly inside 512 frozen tiles. Adding the corrected window loss improves precision by {comparison('round56-cold-full-8m','cold_full','cold1000')} over the full cold layout. Broad recall changes by {comparison('round56-cold-full-8m','cold_full','cold1000',2)}. The paired intervals are exploratory and pointwise.

The small fitted panel reaches **36.253% in 2D**, with full-pipeline seed repeats of **35.959% and 36.072%**. A separate 3D result reaches **38.188%**. Frozen 2M support with independently inserted 8M references and queries is a harder, different condition: source offsets reach **12.127% in 2D / 12.440% in 3D**. The 12.534% shrinkage result has an unresolved increment over the 3D source-offset control. The 27% joint result must not be described as unseen insertion or a new neural-model benchmark. A separate reference-only map with independently inserted queries reaches 26.445% after the final geometric extension; those development queries are excluded from reference fitting.

## Recipe and evaluation contract

The [recipe audit]({ROOT}/reports/recipe-and-target-audit-v1.json) confirms that the October 22 OpenAlex tiling already used the corrected `common-v3` parents. The October 17 historical local-window probe used an older parent. This campaign binds the corrected 2M 2D/3D and 4M 2D checkpoints by SHA-256. The 2M 2D checkpoint starts `44ee83966d82`; the 3D checkpoint starts `979dc4a65096`.

The accepted 2M recipe uses 323,102 updates, batch 16,384, positive ratio .1, a three-layer residual bottleneck of width 2,048, AdamW at .001 with .01 weight decay, and AMP. Runtime positives per update are 1,638. The inherited horizon calculation refers to 410 positives; the audit records that distinction rather than silently changing the accepted recipe. No new neural parent was trained in this campaign.

The historical **27.408%** was measured on 2,581 selected queries in 32 local windows. Our small target uses all 5,000 queries and all 250,000 references, with all 255,000 points participating in layout. Large panels use the unchanged 4,096 development queries against 1M, 8M, or 10M references. The 10M panel mixes 2M fitted training points with 8M independently inserted points and has its own truth; it is not an 8M-plus-constant comparison.

Recall@B is the fraction of the exact source-space top 15 recovered within the map's top B. The denominator stays 15, reference eligibility is global, stable IDs exclude self matches, and cutoff ties receive fractional credit. Neighbor loss at a tile boundary is not removed from the denominator. The [qualified GPU ranker]({ROOT}/reports/gpu-rank-qualification-v2.json) uses FP64 component-order distances; every large score also replays six full-reference scalar rank/top-15 witnesses. Readouts independently reconstruct recall from bound truth and rank intervals.

All panels are exposed development data. The paired intervals use 2,000 identity-family bootstrap draws and are not adjusted for the many adaptive comparisons. Protected test roles remained closed.

## Windows beyond kmeans

The small screen favored source-graph partitions over geometric clustering. Actual 2M routing uses the inherited approximate source15 graph; a 4,096-anchor exact probe agrees on 99.762% of neighbor identities. Large joint charts use exact source neighbors within each frozen owner. With the same 128 windows and heavy-tail local solver, METIS reaches 31.720% versus 28.243% for kmeans: a paired +3.477 pp [3.064,3.891]. Its mean loaded reference count is 1,978 versus 2,341 for kmeans. The [matched readout](/data/latent-basemap/sandbox/openalex-windows-20261024/reports/matched-kmeans-metis-comparisons-v1.json) was computed after both coordinate sets were frozen. METIS gives balanced source-neighbor groups; Potts/Leiden communities allow variable group sizes. Their assignments are packed into rectangular ownership trees before local optimization. A fixed-slot semantic swap preserves the coordinate multiset while changing which point occupies each slot inside its own tile. A subsequent fixed-count occupancy loss refines local distances under a movement cap.

{table(SMALL_ROWS)}

The neural row is the unchanged pretrained control; every local chart fits all 255,000 panel points. The three full-pipeline 2D seeds use different community detection, layout, swap and loss seeds; their recall@15 values are 36.253%, 35.959% and 36.072%. They share the same exposed fitted panel, so this is seed robustness rather than unseen confirmation. See the [replication readout]({ROOT}/reports/round17-replication-comparisons-v1.json).

The unusual connections were useful when translated into concrete controls: [Potts community detection](https://arxiv.org/abs/cond-mat/0603718), [graph matching](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0121002), and [finite-temperature occupations](https://docs.onetep.org/onetep_edft_documentation.html). The occupancy loss is an analogy to a fixed particle count, not a physical simulation or a reproduction of those methods.

## Window-aware loss at scale

At 1M jointly fitted references:

{table(JOINT1_ROWS)}

At 8M jointly fitted references:

{table([r for r in JOINT8_ROWS if r[1].exists()])}

The first particle-scaled loss improved 1M but degraded 8M. A sparse-exposure control reproduced that failure at 1M: 8,192 updates with only 64 anchors per update fell to 26.366%. Lowering the rate from .02 to .0025 restored the gain. At 8M, the lower-rate pilot reached 24.854%; extending to 65,536 updates and refreshing candidates every 8,192 updates reached 26.149%. Both exposure and the refresh clock changed in that extension, so their separate effects are not identified.

Cold local fitting centers the inherited coordinates, rescales the first-axis standard deviation to 1e-4, and runs 250 exaggerated plus 750 ordinary heavy-tail updates before packing. The [Barnes–Hut particle-tree connection](https://arxiv.org/abs/1301.3342) made these fixed-tile fits practical. A matched 1M 250-update tree/FFT comparison had unresolved precision difference and about 10.8 times less completed-leaf worker time for the tree, under different concurrent loads. This is not an isolated hardware speed benchmark.

The strongest composition uses the cold 1,000-update layout followed by 65,536 occupancy updates, batch 512, rate .0025, cosine decay, temperature .1, target count 15, and penalty .01. Movement is capped at one initial local map15 radius, clipped relative to the owner median. Candidates combine exact near proposals, retained source15 neighbors and 32 population-weighted sampled negatives. The surrogate is approximate; exact global recall is scored afterward. All 512 owner rectangles and their 256 ancestors remain fixed. Parent and child charts may differ inside their parent tile; smooth transitions were not an acceptance criterion for the planned tiled viewer.

The 8M cold layout took 89.0 minutes of elapsed CPU-stage time with 16 workers. Its occupancy stage took 12.1 minutes including preparation (10.8 minutes in the optimizer). The shorter reference-only layout later took 20.5 minutes with 16 workers. These are measured stages, not total end-to-end costs: graph construction, inherited partition/support assets, scoring and other preparation are separate.
''']
    seed_report=report('round60-seed-replication-8m')
    if seed_report.exists():
        seed=read(seed_report)['records'][0]
        sections.append(f"The seed43 occupancy repeat reaches **{pct(seed['global_recall'][0])}%**, changing recall@15 by {comparison('round60-seed-replication-8m','seed43','seed42')} versus seed42. Only occupancy sampling changes; the graph, cold layout, ownership and development queries are fixed. This is optimizer-seed sensitivity, not a second full-pipeline or independent-data replication. The export retains the seed42 result chosen before this repeat.\n")
    elif final:raise RuntimeError('seed replication incomplete')
    sections.append(f'''## Independent insertion with frozen 2M support

These 8M references and queries do not participate in fitting the 2M teacher:

{table(INSERT_ROWS)}

The completed 2D BCE control reaches **{pct(read(scale(PARENT,'world_bce256'))['global_recall'][0])}%** recall@15 at 8M and **{pct(read(scale(PARENT,'world_bce256',PANELS[2]))['global_recall'][0])}%** at mixed 10M. At 8M, its paired precision difference from nearest-anchor insertion is {comparison('graph-bce-large-0','graph-bounded','graph-nearest')}; recall@2000 changes by {comparison('graph-bce-large-0','graph-bounded','graph-nearest',2)}. The [8M readout]({ROOT}/reports/graph-bce-large-0-scale-comparison-v1.json) and [10M readout]({ROOT}/reports/graph-bce-large-1-scale-comparison-v1.json) also compare with UMAP and neural BCE controls.

The large-panel BCE result therefore improves broad recovery while sharply losing tight-neighborhood precision. Its 1M precision did not transfer to denser insertion. These results support measuring recall@15 and recall@2000 separately rather than treating either as a complete quality score.

The late 1M BCE controls also matter. Potts routing reaches 16.426%, close to the balanced-graph control's 16.481%. In 3D, BCE insertion reaches 18.761%; using the window-loss teacher raises this to 18.953%, a paired {comparison('round25-voxel-loss','bce','bce')}. Its recall@2000 change is {comparison('round25-voxel-loss','bce','bce',2)}. These 3D BCE results have not been extended to 8M; the source-offset and query-loss results below do not answer that question. See the [3D control readout]({ROOT}/reports/round25-voxels-scale-comparison-v1.json).

The completed padded 2D query-loss replacement reaches 10.309% at 8M, below nearest-anchor insertion. The 3D common-randomness variant reaches 10.827%, versus 10.824% for the original padded 3D query loss; that tiny difference does not establish an improvement.

A small local source regression gives each inserted point an offset inside a disjoint nearest-anchor ball. The 2D offset improves over nearest-anchor insertion by about .495 percentage points at 8M. 3D source offsets improve over 2D by .313 points, with a positive paired interval. These are useful but much smaller than the joint-fitting gains.

Query-only occupancy reaches 17.290% at 1M in 3D, then falls to 10.824% at 8M. Fixed shrinkage recovers much of that loss: one-eighth correction reaches 12.534%, compared with 12.440% for source offsets. Its paired increment is +.094 pp [−.037,+.226], so a precision improvement is not established. Half correction is best among the four fixed arms at 1M, while a much smaller correction behaves better at 8M. No additional alpha search followed these results. See the [all-arm 8M readout]({ROOT}/reports/round57-shrink-1-scale-comparison-v1.json).

## Adaptive hierarchy and loading

The first useful hierarchy divides selected 256-owner tiles into 512 leaves. Each accepted split preserves at least 90% mean retention of the source neighbors available inside that parent, and later variants add a 50% bottom-decile guard. Owners and ancestor IDs freeze before relayout. Mean query-tile loading is an estimate of point payload for loading the query's tile; it is not a measured rendering latency.

For fixed 2M support and source-offset insertion at 8M:

| Policy | Leaves | Mean loaded references | Loading reduction | Recall@15 | Recall@2000 |
|---|---:|---:|---:|---:|---:|
| Parent | 256 | 32,266 | — | 12.127% | 54.548% |
| All accepted children | 512 | 17,523 | 45.69% | 12.100% | 55.109% |
| Post-layout strict source check | 393 | 24,565 | 23.87% | 12.184% | 54.821% |
| Post-layout 1pp source budget per parent | 468 | 20,151 | 37.55% | 12.173% | 54.893% |

The all-child precision difference is −.0277 pp [−.1824,+.1335], while recall@2000 improves by .5615 pp. At 10M, it gives 15.895% recall@15 and 56.701% recall@2000, versus 16.053% and 56.310% for the parent. The [hierarchy figure]({ROOT}/delivery/hierarchy-frontier-v2.png) and its CSV/PDF/SVG give matched paired intervals for all three reference panels.

Tail-protected and ordinary splits were also compared with the same Barnes–Hut solver at actual 2M. Tail protection does not establish a precision benefit at 1M, 8M or 10M. Source retention alone does not ensure that a packed child chart preserves global neighbors. Extra fitted levels using METIS or diffusion cuts missed their quality/loading gates. Zero-update subdivision at 8M saved 13.33% loading but missed its predeclared 15% loading target.

The [extra-level figure](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/joint-hierarchy-frontier-v1.png) shows loading savings beside paired recall costs on the strongest joint 8M parent. The final hierarchy rounds use an a posteriori check inspired by [adaptive-mesh refinement](https://www.sciencedirect.com/science/article/pii/0021999184900731): preview each child chart, measure captured-source recovery on every fitted point in its parent, then retain or prune the split. Per-parent strict limits keep few splits. A [source-coding/tree-pruning connection](https://www.stat.rice.edu/~cscott/pubs/pruningTSP.pdf) motivates allocating a shared source-loss budget to the splits with the greatest loading reduction per unit loss. This is a greedy allocation, not an optimal pruning theorem or a guarantee about global retrieval.
''')
    for tag_,regnum,title in [('round58-defect-8m',58,'Per-parent certificates'),('round59-source-budget-8m',59,'Shared source-loss budgets')]:
        path=report(tag_)
        if not path.exists():
            if final:raise RuntimeError(f'{tag_} incomplete')
            continue
        reg=read(ROOT/'registrations'/f'round{regnum}-v1.json');lines=[f'### {title}: cold-plus-loss 8M map','', '| Policy | Leaves | Loading reduction | Recall@15 | Paired change vs parent |','|---|---:|---:|---:|---|']
        for row in read(path)['records']:
            fit=read(ROOT/'fits'/reg['fit_names'][PANELS[1]][row['name']]/'fit.json');part=read(fit['partition']['path'])
            lines.append(f"| {row['name']} | {part['realized_leaves']} | {100*(1-fit['query_loaded_references']['ratio']):.2f}% | {pct(row['global_recall'][0])}% | {comparison(tag_,row['name'],'parent_coldloss')} |")
        sections.append('\n'.join(lines)+'\n')
    path=report('round61-reference-only-8m')
    if path.exists():
        reg=read(ROOT/'registrations/round61-v1.json');rows=[(m,scale(reg['name'],m)) for m in reg['query_methods']]
        geometry_path=scale(reg['name'],'querygeometry_source15_r1')
        if geometry_path.exists():rows.append(('Finite geometry search after query loss',geometry_path))
        sections.append(f'''## Fitting references while withholding queries

The last diagnostic fits all eight million references with **every development query removed from affinities, repulsion, centering and density scaling**. It then inserts each query independently. The source90 lists are filtered to reference-only nearest neighbors before optimization; query-to-reference source anchors are used only for insertion. The fixed ownership and 250-update warm schedule match the short joint control. This is a third evaluation condition: the references are fitted, the queries are not.

{table(rows)}

[The consolidated readout]({ROOT}/reports/reference-insertion-8m-scale-comparison-v1.json) compares each method with joint warm250 and the same hierarchy under frozen 2M source-offset insertion. The fit and insertion receipts separately record that no query participates in reference optimization. This is a development diagnostic, not protected-test confirmation. A full cold1,000-plus-loss reference-only run would be the next useful experiment; it was too long for the remaining fit window.
''')
    elif final:raise RuntimeError('reference-only diagnostic incomplete')
    geometry_report=report('round62-query-geometry-8m')
    if geometry_report.exists():
        geometry=read(geometry_report)['records'][0]
        sections.append(f"A final independent-query postprocessing check reaches **{pct(geometry['global_recall'][0])}%** recall@15. Its increment over query occupancy is {comparison('round62-query-geometry-8m','geometry','queryfermi_source10')}; recall@2000 changes by {comparison('round62-query-geometry-8m','geometry','queryfermi_source10',2)}. It evaluates 577 fixed proposals made from source-anchor positions and pair/triple centroids, plus the existing predictors, inside the same trust ball and tile. The idea is motivated by [order-k Voronoi rank cells](https://doi.org/10.1109/TC.1982.1676031), but does not construct a full diagram or guarantee the best possible position. Selected and baseline local source scores are densely replayed for every query; all proposals are densely checked on three fixed witnesses. The 4,096-query placement batch took 6.4 seconds, excluding reference fitting and source-anchor construction. No references or shared model parameters changed. The one registered arm passes its quality gate; no further geometric tuning followed.\n")
    elif final:raise RuntimeError('query geometry result incomplete')
    sections.append(f'''## Stopped directions and numerical corrections

- Strong fitted gains from slot swaps and teacher occupancy did not reliably transfer to independently inserted points at actual 2M. Their larger continuations stopped at the registered gates.
- Hypergraph-star partitions, wider/annealed source affinities, halo losses, shared tangent/random-feature charts, and several masked-query/pushforward losses did not pass their relevant quality guards. Their registrations and negative readouts remain in the round catalog.
- Sparse row-local Adam matched the corrected dense learning rate without an established improvement; masked global moments lost precision. Importance sampling by current source defect did not beat its matched uniform sampler.
- FFT joint and tail-hierarchy fits were stopped on runtime. Their partial leaves were retained but were not scored as complete maps. Successful matched tree fits have separate identities.
- An original query-loss shard failed strict individual-request replay by a rounding-scale coordinate difference. The failed result remains recorded. Aligned candidate/coordinate padding was qualified, and complete padded replacements were scored. No partial large panel was substituted for the failed run.
- A hierarchy label/index error was corrected in a separate immutable record. Results here match model and placement identities, not row positions.
- Stopped multiprocessing groups underreported worker CPU in raw resource receipts. Conservative accounting now charges failed groups at least wall time times reserved worker/controller count. Raw receipts remain unchanged; the correction is explicit.

## Artifacts, costs and next experiments

The [8M tile bundle]({ROOT}/delivery/joint-8m-tiles-v1/README.md) contains 512 independently loadable files with stable int64 IDs and exact FP64 coordinates for three views: frozen-support insertion, warm joint250, and the primary cold-plus-loss map. All eight million rows pass ownership, ancestor, source-ID and binary round-trip checks. Its point payload is 448 MB. Query rows participated in joint fitting but are excluded from the export.

The [reference-only 8M bundle](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/reference-8m-tiles-v1/README.md) exports the fitted reference map as 512 tiles with 192 MB of point payload. A separate 262 KB query layer contains source-offset, occupancy and geometric placements for the 4,096 queries excluded from map fitting. Its coordinates, IDs and ownership are replayed exactly.

The [10M hierarchy bundle]({ROOT}/delivery/hierarchy-source10-10m-v1/README.md) contains exact parent and child source-offset coordinates, including the adaptive pruning policies. Its 512 binary files total 400 MB of point payload. All bundles retain original ancestors, so the viewer can switch charts within a loaded parent tile without changing which points belong to that parent.

Use the [final overview figure]({ROOT}/delivery/frontier-v6.png), [hierarchy figure]({ROOT}/delivery/hierarchy-frontier-v2.png), and their CSV/PDF/SVG companions for comparison. The [round catalog]({ROOT}/delivery/final-rounds.csv) links every registered round, unusual literature connection, decision and completed readout. Each fit, score and job has bound inputs, exact arguments, resource receipts and content-addressed source snapshots. [The code guide]({REPO}/experiments/openalex_windows_20261024/README.md) explains those entry points.

The practical next experiments are:

1. Fit the full cold-plus-loss recipe on references only, then freeze it before applying the now-fixed query loss and geometric extension. This tests how much of the 28.794% result can survive without fitting the queries.
2. Confirm the frozen winning recipe on genuinely unused query families before more tuning. Current bootstrap intervals do not correct for adaptive selection.
3. Measure incremental updates of individual loaded tiles, with fixed ancestor ownership, and compare their cost with a full tile refresh. Retain precision, broad recall and point payload as separate objectives.
4. Extend the successful 2D large-map recipe to 3D at a modest scale first. The small 3D result and fixed-support 3D insertion do not establish the quality or cost of an 8M joint voxel map.
5. Complete the 8M/10M extension of 3D BCE insertion and its window-loss teacher control. Their late 1M results are stronger than the source-offset controls, but scale transfer remains unmeasured.

The campaign reuses existing neural checkpoints, role manifests, exact truth and source-anchor artifacts. Reported resource costs are incremental campaign costs and exclude producing those inherited assets. No paid cloud work or external publication was performed.
''')
    inventory=ROOT/'reports'/f'{tag}-campaign-inventory.json';audit=ROOT/'reports'/f'{tag}-source-snapshot-audit.json'
    if inventory.exists():
        v=read(inventory)
        sections.append(f"At the accounting snapshot: **{v['conservatively_charged_cpu_core_hours']:.3f} conservatively charged CPU core-hours** ({v['measured_cpu_core_hours']:.3f} measured), **{v['gpu_stage_hours']:.3f} GPU stage-hours**, and **{v['campaign_allocated_bytes']/2**30:.3f} GiB** allocated in the campaign root. Caps were 220 CPU core-hours, 9 GPU stage-hours and 50 GiB. [Inventory]({inventory}). Stage-hours are controller wall time with a GPU reservation, not device-utilization hours.\n")
    if audit.exists():
        v=read(audit);sections.append(f"The [source snapshot audit]({audit}) reports `{v['status']}`. It checks that used source dependencies did not change during each execution and replays earlier audit records. Metric, ownership and insertion-independence qualifications remain linked from individual receipts.\n")
    if final:assert inventory.exists() and audit.exists()
    output=ROOT/'delivery'/('final-report.md' if final else tag+'-report.md');assert not output.exists();output.write_text('\n\n'.join(sections))
    print('REPORT WRITTEN',output,flush=True)

if __name__=='__main__':run(sys.argv[1])
