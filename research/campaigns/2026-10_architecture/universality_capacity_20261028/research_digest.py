"""Portable question-level reports from completed immutable scientific outputs."""
from .common import *
import csv
import numpy as np


def records(folder):
    out=[]
    for p in sorted((ROOT/folder).glob('*.json')):
        r=read(p)
        if r.get('status')=='complete':out.append((p,r))
    return out


def artifact(p):return f'[{p.name}]({p}) (gsv)'
def pct(x):return f'{100*x:.3f}'
def interval(ci,scale=100):return '['+', '.join(f'{scale*x:+.3f}' for x in ci)+']'
def write_report(name,lines):(DOCS/name).write_text('\n'.join(lines)+'\n')


def density_plot(data):
    if not data:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':10})
    for readout in ['current','fixed_1m_targets']:
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        for row,ds in enumerate(['openalex','monet']):
            for col,policy in enumerate(['clean','serving']):
                ax=axes[row,col]
                for n in [1000000,4000000]:
                    for w in [1024,2048]:
                        values=sorted([r for _,r in data if r['dataset']==ds and r['reference_policy']==policy and r['training_n']==n and r['width']==w],key=lambda r:r['reference_rows'])
                        if not values:continue
                        x=[r['reference_rows'] for r in values];y=[100*r['readouts'][readout]['budgets']['B250']['mean_recall'] for r in values]
                        ci=np.asarray([r['readouts'][readout]['recall_uncertainty']['ci95_percentile'][1] for r in values])*100
                        color={1024:'#2171b5',2048:'#cb181d'}[w];ax.plot(x,y,marker='o',color=color,linestyle='-' if n==4000000 else '--',label=f'{n//1000000}M trained / width {w}')
                        ax.fill_between(x,ci[:,0],ci[:,1],alpha=.1,color=color)
                ax.set_xscale('log');ax.set_title(f'{ds.title()} / {policy}');ax.set_xlabel('Eligible reference records');ax.set_ylabel('Recovery at 250 candidates (%)');ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=8)
        fig.suptitle(('Current-population neighbors' if readout=='current' else 'Fixed 1M neighbor targets among more competitors')+'\n1024 fixed dev queries; intervals conditional on fitted models')
        fig.savefig(DOCS/'figures'/('density-'+readout+'.svg'));plt.close(fig)


def refresh():
    stamp=now();density=records('density-scores');paired=records('contrasts');geometry=records('geometry');reliability=records('reliability');native=records('native-scores');precision=records('precision')
    original=[(p,read(p)) for p in sorted((ROOT/'reports').glob('original-dino-*-v1.json')) if read(p).get('status')=='complete' and 'mean_fractional_neighbor_overlap' in read(p)]
    original_maps=[(p,read(p)) for p in sorted((ROOT/'reports').glob('original-target-map-*-v1.json')) if read(p).get('status')=='complete']
    scales=records('scale-diagnostics');errors=records('error-agreement')
    statep=ROOT/'research-digest-state.json';previous=read(statep) if statep.exists() else {};all_records=density+paired+geometry+reliability+native+precision+original+scales+errors+original_maps
    changed=[(p,r) for p,r in all_records if str(p) not in previous.get('seen',[])]
    if [str(p) for p,_ in density]!=previous.get('density',[]):density_plot(density)
    header=lambda title:['# '+title,'',f'Updated {stamp}. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)','']
    lines=header('How much reference competition can a map support?')+[
        'Every row uses the same frozen 1,024 development queries within its space. CPU FP32 model coordinates and CPU FP64 source truth are used consistently at every tier; primary GPU profiles remain separate. Clean references exclude the full possible training union; serving references may include training members. Current truth changes with reference size. Fixed targets retain the source neighbors defined at 1M and rank them among the larger population.','',
        'Validity: complete source cutoff ties and exact map rank intervals passed qualified numerical controls. Mechanism: compare changed neighbors with increased competition. Utility: inspect the full recall, tail, zero, coverage, inverse-budget and cost profiles. Promotion: not assessed. Query intervals do not measure variation between fitted models.','',
        '| Space / support / width | Reference policy / size | Current B15 % | Current B250 % [95% CI] | Fixed-target B250 % | Current B15 zero % | Source |',
        '|---|---|---:|---|---:|---:|---|']
    csvrows=[]
    for p,r in density:
        c=r['readouts']['current'];f=r['readouts']['fixed_1m_targets'];ci=c['recall_uncertainty']['ci95_percentile'][1]
        lines.append(f"| {r['dataset']} / {r['training_n']//1000000}M / {r['width']} | {r['reference_policy']} / {r['reference_rows']:,} | {pct(c['budgets']['B15']['mean_recall'])} | {pct(c['budgets']['B250']['mean_recall'])} {interval(ci)} | {pct(f['budgets']['B250']['mean_recall'])} | {pct(c['zero_recovery_fraction'][0])} | {artifact(p)} |")
        for key,summary in r['readouts'].items():
            for budget,v in summary['budgets'].items():csvrows.append(dict(dataset=r['dataset'],training_n=r['training_n'],width=r['width'],policy=r['reference_policy'],reference_rows=r['reference_rows'],readout=key,budget=budget,mean_recall=v['mean_recall'],p05=v['p05_recall'],p50=v['p50_recall'],p95=v['p95_recall'],source=str(p)))
    if not density:lines+=['| Pending completed map profiles | — | — | — | — | — | — |']
    if density:lines+=['','![Current neighbor density profile](figures/density-current.svg)','![Fixed target competition](figures/density-fixed_1m_targets.svg)','',
        'The source JSON links per-query arrays, inverse budgets at 10/25/50/75/90% recovery, all percentage budgets, exact collisions, distance excess and timings. [Portable table](density-table.csv). Missing tiers are pending or resource-limited; lines connect completed observations only.']
    lines+=['','Unanswered: whether these curves persist across independently fitted maps, whether d16 changes the density ceiling, and whether source or model failures dominate the worst queries. The discriminating observations are matched native-dimension density profiles and conditional error/coverage strata, followed by separately scheduled replication.']
    write_report('density-report.md',lines)
    if csvrows:
        with (DOCS/'density-table.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    lines=header('What changes with width, support, work, or output dimension?')+[
        'Differences below are paired on exactly the same development queries and reference truth. Positive recovery differences favor the named intervention. 95% family-bootstrap intervals are conditional on these fixed fits and are not simultaneous intervals. The registered useful B15 margin is 0.5 percentage points; this margin is not a technique-family rejection rule. Endpoint reports retain all quality and cost dimensions.','',
        '| Comparison / source | Contrast | Dev B15 change (pp) [95% CI] | Dev B250 change (pp) [95% CI] | B15 zero change (pp) |','|---|---|---|---|---:|']
    for p,r in paired:
        group=r.get('groups',{}).get('dev') or r.get('groups',{}).get('dense_dev')
        if not group:continue
        for name,c in group['contrasts'].items():
            f=c['features'];a=f['recall:B15'];b=f['recall:B250'];z=f['zero:B15']
            lines.append(f"| {artifact(p)} | {name} | {100*a['mean_change']:+.3f} {interval(a['ci95_percentile'])} | {100*b['mean_change']:+.3f} {interval(b['ci95_percentile'])} | {100*z['mean_change']:+.3f} |")
    if not paired:lines+=['| Pending matched profile sets | — | — | — | — |']
    lines+=['','Validity: exact paired identity checks precede contrasts. Mechanism: width, support, work, and native dimension are separate interventions. Utility: evaluate broad-budget changes, zero recovery, distance excess and inverse budgets alongside B15. Promotion: not assessed. Continuing final-quarter learning prevents an irreducible-capacity claim. Unrun draws, wider support policies and optimization continuations remain separate questions.']
    write_report('comparison-report.md',lines)
    lines=header('Do similar scores hide different geometry?')+[
        'The similarity transform is estimated on 16,384 alignment-fit points and checked on a separate 16,384-point population. Radius normalization uses the reference map on the check population. Reflection and scale are explicit. These comparisons change support or parameters; they are not the missing A/B/C × seed universality block.','',
        '| Space / comparison / updates | Native normalized RMS | Aligned normalized RMS | Scale | Reflection | Mean 15-neighbor overlap | Source |','|---|---:|---:|---:|---|---:|---|']
    for p,r in geometry:lines.append(f"| {r['dataset']} / {r['contrast']} / {r['update']:,} | {r['native_normalized_rms']:.4f} | {r['normalized_rms']:.4f} | {r['alignment']['scale']:.4f} | {r['reflection']} | {pct(r['mean_neighbor_overlap'])}% | {artifact(p)} |")
    if not geometry:lines+=['| Pending projected endpoints | — | — | — | — | — | — |']
    lines+=['','Per-point movement and neighbor-overlap distributions are retained. A lower aggregate residual does not certify every neighborhood. Independently repeated fits and draws are required to distinguish systematic architectural geometry from execution variation.']
    write_report('geometry-report.md',lines)
    lines=header('Can observable features identify unreliable queries?')+[
        'Ridge predictors use only 512 calibration labels and fixed feature sets. A separate 512-query calibration check and 4,096 dev queries are reported. Source-region geometry is calibration-defined. The table retains the half of dev queries with lowest predicted risk; the full 10/25/50/75/90/100% curves and conditional intervals are in the source. This is abstention ranking; no fallback success or complete query-service latency is claimed.','',
        '| Space / support / width | Features | Zero-recovery AUC | Retained-half B15 % | All-dev B15 % | Source |','|---|---|---:|---:|---:|---|']
    for p,r in reliability:
        for name,result in r['results'].items():
            d=result['dev'];half=next(v for v in d['risk_coverage'] if v['requested_coverage']==.5);auc=d['zero_recovery_auc']
            lines.append(f"| {r['dataset']} / {r['training_n']//1000000}M / {r['width']} | {name} | {auc:.3f} | {pct(half['mean_recall'][0])} | {pct(d['random_retention_expected_mean_recall'][0])} | {artifact(p)} |" if auc is not None else f'| {artifact(p)} | {name} | Undefined: one class | — | — | — |')
    if not reliability:lines+=['| Pending scored calibration/dev profiles | — | — | — | — | — |']
    if reliability:
        from . import reliability_figures
        reliability_figures.refresh()
        lines+=['','![Quality versus retained-query coverage](figures/reliability-risk-coverage.svg)']
    lines+=['','A useful ordering still leaves the rejected queries unanswered. The next discriminating test would measure the full cost and quality of a specified fallback under a frozen policy, then test calibration transfer.']
    write_report('reliability-report.md',lines)
    lines=header('What does the nonparametric baseline cost to reuse?')+[
        'The two pinned UMAP layouts use the same A1M source support and qualified graph as the neural comparisons. Fitted query members keep fitted coordinates; unseen queries and clean1M references use a declared frozen 15-neighbor insertion recipe. Source search, source vectors, index state, layout, insertion and cold reconstruction are separate costs. The registered RAM-file execution revision serializes the complete index under an additional4GiB RAM reservation, measures its bytes and hash, and checks neighbor/similarity reload parity before closing it. Its serialization/reload timings measure RAM I/O, not disk or cold-service latency. A persisted warm service is not claimed.','',
        '| Space | Dev B15 % | Dev B250 % | Dev B2000 % | Source |','|---|---:|---:|---:|---|']
    for p,r in native:
        g=r['groups']['dev']['budgets'];lines.append(f"| {r['dataset']} | {pct(g['B15']['mean_recall'])} | {pct(g['B250']['mean_recall'])} | {pct(g['B2000']['mean_recall'])} | {artifact(p)} |")
    if not native:lines+=['| Fitted layouts complete; reusable insertion evaluation pending | — | — | — | — |']
    lines+=['','| Space | Layout fit / complete preparation (s) | Full search stage (s) | Index build (s) | Serialized index incl. vectors (GiB) | Reference insertion (s) | Evidence |','|---|---:|---:|---:|---:|---:|---|']
    for ds in ['monet','openalex']:
        fp=SECONDARY/'native'/f'{ds}-A1000000-s42/fit.json'
        sp=ROOT/'data'/ds/'native-insertion-v1/search.json'
        pp=ROOT/'data'/ds/'native-insertion-v1/projection.json'
        fit=read(fp) if fp.exists() else None;search=read(sp) if sp.exists() else None;projection=read(pp) if pp.exists() else None
        layout=f"{fit['fit_seconds']:.1f} / {fit['elapsed_seconds']:.1f}" if fit else 'pending'
        stage=f"{search['elapsed_seconds']:.1f}" if search else 'pending'
        build=f"{search['source_index_build_seconds']:.1f}" if search else 'pending'
        serialized=f"{search['full_serialized_serving_index_bytes']/GIB:.3f}" if search else 'pending'
        insertion=f"{projection['insertion_seconds']['reference']:.1f}" if projection else 'pending'
        links='; '.join(artifact(path) for path in [fp,sp,pp] if path.exists())
        lines.append(f'| {ds} | {layout} | {stage} | {build} | {serialized} | {insertion} | {links} |')
    lines+=['','The pinned local UMAP0.6.0 implementation uses Adam (learning rate1.0), a rank-local negative-selection policy and adaptive negative-force scaling with128 audit samples. The explicit scale is None, so the source-defined prior is(range/n)^0.75 and adaptation runs during the first half of optimization. Graph-neighbor exclusion is disabled. This is the exact bound implementation, not a claim about classic uniform-negative UMAP. [Verified constructor defaults and all-six-fit source identity]('+str(ROOT/'reports/native-layout-pinned-defaults-v1.json')+') (gsv).']
    lines+=['','Times above are wall times. Layout fitting and insertion run on CPU; the source-search stage reserves GPU and includes canonical source preparation and exact search witnesses. Measured CPU-core and GPU-stage charges are separate in the resource ledger. The full serialized index already includes source vectors: do not add their bytes again. Retained source-neighbor arrays and layout are additional artifacts. The native 200-epoch fit and neural successful-update schedule are different workloads. Their sampler ranges also differ: the native layout uses an absolute 100,000-record negative-selection range (10% of A1M), while the A1M neural fit uses 250,000 (25%). Thus this compares the declared reusable recipes; it does not isolate architecture under a matched optimization or sampling policy. All roles, conditional intervals, six budgets, zero fractions, tails, distance severity and inverse requirements are retained in the profile artifacts.']
    lines+=['','A reusable-path comparison separates free-coordinate fit quality from inductive placement. A poor insertion result does not show that the fitted layout itself lacks useful neighborhoods. Source-search recall and insertion controls must pass before interpreting utility.']
    from . import native_diagnostic_reporting
    native_diagnostic_reporting.append(lines)
    write_report('native-baseline-report.md',lines)
    lines=header('How much do representation and numerical arithmetic change the target?')+[
        'MONET’s original DINO1536 source-neighbor audit uses the same eligible IDs and clean1M reference population as PCA768. It assesses representation retention, not neural-map quality. Separately, the arithmetic audit crosses CPU/GPU coordinates with FP64/FP32 source truth on 256 calibration queries. Neither audit changes the registered primary representation or gates.','',
        '| Original-DINO panel | Queries | Mean fractional source15 overlap with PCA768 | 95% family interval | Source |','|---|---:|---:|---|---|']
    for p,r in original:lines.append(f"| {r['population']} | {r['queries']} | {pct(r['mean_fractional_neighbor_overlap'])}% | {interval(r['conditional_family_interval']['ci95_percentile'][0])}% | {artifact(p)} |")
    if not original:lines+=['| Pending cost-admitted original-space audit | — | — | — | — |']
    lines+=['','| Space / support / width | CPU/GPU normalized coordinate RMS | Source-truth mass overlap | Combined B15 change (pp) [95% CI] | Source |','|---|---:|---:|---|---|']
    for p,r in precision:
        d=r['paired_recovery_changes']['combined_backend_change'];lines.append(f"| {r['dataset']} / {r['training_n']//1000000}M / {r['width']} | {r['reference_coordinate_normalized_rms']:.3g} | {pct(r['mean_truth_fractional_overlap'])}% | {100*d['mean'][0]:+.4f} {interval(d['ci95_percentile'][0])} | {artifact(p)} |")
    if not precision:lines+=['| Pending overlapping CPU/GPU projection paths | — | — | — | — |']
    lines+=['','Small measured arithmetic differences on this panel are local evidence, not a device-independent equivalence theorem. A low representation overlap would motivate evaluation against the original source space; it would not retrospectively invalidate correctly scoped PCA768 results.']
    lines+=['','## Unchanged maps evaluated against original DINO targets','',
        'This supplemental evaluation was registered after the source-overlap audit. All four full-horizon MONET2D models use the identical CPU coordinates,1024 dev-density queries and clean1M references as their PCA profiles. Only the source-target definition changes. Both original-DINO and PCA truth use exhaustive FP64 comparisons on their normalized FP32 vectors. The model input and training targets remain PCA768.','',
        '| Support / width | Original-DINO B15 % | Original-DINO B250 % | B15 change from PCA (pp) [95% CI] | B250 change from PCA (pp) [95% CI] | Source |','|---|---:|---:|---|---|---|']
    for p,r in original_maps:
        g=r['original_dino_profile']['budgets'];a=r['paired_original_minus_pca']['recall:B15'];b=r['paired_original_minus_pca']['recall:B250']
        lines.append(f"| {r['training_n']//1000000}M / {r['width']} | {pct(g['B15']['mean_recall'])} | {pct(g['B250']['mean_recall'])} | {100*a['mean']:+.3f} {interval(a['ci95_percentile'])} | {100*b['mean']:+.3f} {interval(b['ci95_percentile'])} | {artifact(p)} |")
    if not original_maps:lines+=['| Pending the registered alternate-target evaluations | — | — | — | — | — |']
    lines+=['','These are conditional paired query intervals on exposed development evidence. All budgets, tails, coverage, inverse budgets and representation-specific source-distance excess remain linked. Exact map-neighbor identities are unchanged, and every recall difference must obey the source-distribution total-variation bound. Representation and map error fractions are not additive. No original-DINO-trained model, largest-population conclusion or confirmation result is implied.']
    write_report('representation-report.md',lines)
    lines=header('Why can relation loss rise while neighbor ranks improve?')+[
        'This bounded diagnostic was registered after the conflicting calibration curves became visible. At each saved checkpoint, one global map scale is fitted on the first 128 calibration queries and evaluated on the last 128. The relation targets are neighbors within a 16,384-record panel; they are coarser than training-graph targets. Original models, retrieval results and stopping gates remain unchanged.','',
        'Positive loss changes are worse. Negative changes are better. The intervals below resample the 128 heldout calibration-query families and are conditional on each fixed model. Uniform scale preserves Euclidean ranks mathematically, while changing the UMAP-kernel relation probabilities.','',
        '| Model | Late map RMS ratio | Raw heldout loss change [95% CI] | Scale-adjusted heldout loss change [95% CI] | Source |','|---|---:|---|---|---|']
    for p,r in scales:
        c=r.get('late_comparison')
        if not c:continue
        cv={v['successful_updates']:v for v in r['curves']};ratio=cv[650874]['panels']['calibration']['rms_radius']/cv[488156]['panels']['calibration']['rms_radius']
        raw=c['raw_late_heldout_loss_change'];adj=c['scale_adjusted_late_heldout_loss_change']
        lines.append(f"| {r['cell']} | {ratio:.4f} | {raw['mean'][0]:+.5f} {interval(raw['ci95_percentile'][0],1)} | {adj['mean'][0]:+.5f} {interval(adj['ci95_percentile'][0],1)} | {artifact(p)} |")
    if not scales:lines+=['| Pending bounded diagnostic | — | — | — | — |']
    lines+=['','When adjustment removes rising heldout loss, the raw loss increase can be explained partly by global size rather than worse ordering of neighbors. This does not establish convergence or explain all local changes. A matched longer fit and a separately defined sample of the actual training objective would distinguish continued optimization from mismatch between the panel diagnostic and training targets. Fitted-panel and calibration positive/negative losses, every scalar, map radii and original B15 curves remain in the source artifacts.']
    write_report('loss-diagnostic-report.md',lines)
    lines=header('Do changes in capacity and support solve different queries?')+[
        'All four prospective width/support contrasts use the same 4,096 development queries and clean1M references at the full common horizon. This supplements paired mean quality with conditional error agreement. It does not estimate variation across independently fitted seeds or draws.','',
        'For each target, exact rank ties define an inclusion probability. Joint and union source recovery are reported as bounds over unspecified cross-map tie coupling; the bounds coincide for binary inclusions. A union uses two candidate lists, costing up to twice the listed per-map budget. It is a complementary-error diagnostic, not a cost-matched ensemble result.','',
        '| Space / contrast | Map-top15 overlap % | B15 recovery correlation | Both B15 zero % | Joint B250 recovery bounds % | Union B250 recovery bounds % | Source |','|---|---:|---:|---:|---|---|---|']
    for p,r in errors:
        # The original final auditor traverses reports but predates this result
        # directory. Retain an immutable wrapper with every original binding.
        immutable(ROOT/'reports'/f"error-agreement-{r['dataset']}-evidence-v1.json",dict(status='complete',artifact=bind(p),result=r))
        for name,v in r['pairs'].items():
            a=v['budgets']['15'];b=v['budgets']['250']['means'];m=a['means'];corr=a['recall_pearson']
            lines.append(f"| {r['dataset']} / {name} | {pct(m['stable_id_top15_map_overlap']['mean'])} | {corr:.3f} | {pct(m['both_zero']['mean'])} | {pct(b['joint_lo']['mean'])}–{pct(b['joint_hi']['mean'])} | {pct(b['union_lo']['mean'])}–{pct(b['union_hi']['mean'])} | {artifact(p)} |" if corr is not None else f'| {r["dataset"]} / {name} | Undefined correlation: constant recovery | — | — | — | — | {artifact(p)} |')
    if not errors:lines+=['| Pending all four paired endpoints in each space | — | — | — | — | — | — |']
    lines+=['','The source artifacts retain conditional family intervals, unique contributions in each direction, B2000, zero-event intersections and per-query arrays. Distinct errors could motivate a future ensemble or targeted fallback, but its complete cost and a frozen selection policy would need to be tested. Similar errors would motivate a shared-bottleneck investigation; they do not identify its cause by themselves.']
    write_report('error-agreement-report.md',lines)
    links=['[Paired model comparisons](comparison-report.md)','[Reference density and fixed-target competition](density-report.md)','[Heldout geometry](geometry-report.md)','[Calibration-only reliability](reliability-report.md)','[Reusable UMAP baseline](native-baseline-report.md)','[Representation and arithmetic audits](representation-report.md)','[Loss and map scale](loss-diagnostic-report.md)','[Capacity/support error agreement](error-agreement-report.md)']
    report=DOCS/'report.md';text=report.read_text();text+='\n## Detailed question reports\n\n'+' · '.join(links)+'\n\n'+f'Completed supplemental outputs: {len(density)} density tiers, {len(paired)} paired comparison sets, {len(geometry)} geometric comparisons, {len(reliability)} reliability models, {len(native)} native baseline profiles and {len(precision)+len(original)} numerical/representation audits. These are analyses, not additional independent fitted models.\n';report.write_text(text)
    # Persist each meaningful newly completed output, without repeating it every timer tick.
    if changed:
        journal=['',f'## {stamp} — New question-level evidence','',
            '**What did we test?** The registered fixed-model density, paired-intervention, geometry, reliability, native-baseline or representation questions listed below. **What changed?** New completed outputs now have portable reports and immutable per-query artifacts. **How certain?** Query intervals are conditional on the stated fits/populations; no confirmation, draw robustness, or promotion claim is added.','']
        for p,r in changed:
            if 'readouts' in r:
                c=r['readouts']['current'];f=r['readouts']['fixed_1m_targets'];learn=f"{r['dataset']}, trained {r['training_n']//1000000}M / width {r['width']}, {r['reference_policy']} {r['reference_rows']:,}: current B15 {pct(c['budgets']['B15']['mean_recall'])}%, B250 {pct(c['budgets']['B250']['mean_recall'])}%; fixed1M-target B250 {pct(f['budgets']['B250']['mean_recall'])}%."
            elif 'normalized_rms' in r:learn=f"Aligned normalized RMS {r['normalized_rms']:.4f}; mean check-panel neighbor overlap {pct(r['mean_neighbor_overlap'])}%."
            elif 'late_comparison' in r:
                c=r['late_comparison'];learn=(f"{r['cell']}: raw late heldout relation-loss change {c['raw_late_heldout_loss_change']['mean'][0]:+.5f}; after a separately fitted global scale {c['scale_adjusted_late_heldout_loss_change']['mean'][0]:+.5f}." if c else 'Prefix scale/loss diagnostic completed; full last-quarter comparison is unavailable.')
            elif 'mean_fractional_neighbor_overlap' in r:learn=f"Original-DINO/PCA source15 fractional overlap {pct(r['mean_fractional_neighbor_overlap'])}% on {r['population']}."
            elif 'original_dino_profile' in r:learn=f"MONET{r['training_n']//1000000}M / width{r['width']}: original-DINO B15 {pct(r['original_dino_profile']['budgets']['B15']['mean_recall'])}%, paired change from PCA {100*r['paired_original_minus_pca']['recall:B15']['mean']:+.3f} pp. Coordinates and candidate population are unchanged."
            elif 'paired_recovery_changes' in r:learn=f"CPU/GPU coordinate normalized RMS {r['reference_coordinate_normalized_rms']:.3g}; source-truth overlap {pct(r['mean_truth_fractional_overlap'])}%."
            elif 'pairs' in r:learn='; '.join(f"{name}: map-top15 overlap {pct(v['budgets']['15']['means']['stable_id_top15_map_overlap']['mean'])}%, both B15-zero {pct(v['budgets']['15']['means']['both_zero']['mean'])}%" for name,v in r['pairs'].items())
            elif 'coefficients' in r:
                g=r['groups'].get('dev') or r['groups'].get('dense_dev');learn='; '.join(f"{k}: B15 {100*v['features']['recall:B15']['mean_change']:+.3f} pp" for k,v in g['contrasts'].items()) if g else 'Separate scoped population contrasts completed.'
            else:learn='The full scoped utility and cost profile is now available in its question report.'
            journal.append('- **Learned:** '+learn+' '+artifact(p))
        journal+=['','**What remains unanswered?** Unfinished tiers, independently fitted variability and untested operating ranges remain in the register. **What observation would distinguish explanations?** Matched work/support/width/dimension changes distinguish capacity from optimization; current versus fixed targets separates changed neighbors from competition; crossed numerical paths isolate arithmetic differences; heldout risk curves test whether failures can be anticipated.']
        with (DOCS/'journal.md').open('a') as f:f.write('\n'.join(journal)+'\n')
    digest=DOCS/f'daily-{stamp[:10]}.md'
    with digest.open('a') as f:f.write('\nQuestion-level results now include '+str(len(density))+' density tiers and '+str(len(paired))+' paired comparison sets. '+ ' · '.join(links)+'\n')
    daily=[]
    for ds in ['openalex','monet']:
        paths=[ROOT/'scores'/f'{ds}-n4000000-w{w}-u650874-clean-r1000000.json' for w in [1024,2048]]
        if all(p.exists() and read(p).get('status')=='complete' for p in paths):
            a,b=[read(p)['groups']['dev']['budgets'] for p in paths]
            daily.append(f"{ds.title()},4M support: width1024→2048 changes clean1M dev B15 {pct(a['B15']['mean_recall'])}%→{pct(b['B15']['mean_recall'])}% and B250 {pct(a['B250']['mean_recall'])}%→{pct(b['B250']['mean_recall'])}%. These are fixed-fit endpoint means; paired intervals and the complete cost/tail profile are in the comparison reports.")
        ladder=sorted([r for _,r in density if r['dataset']==ds and r['training_n']==4000000 and r['width']==2048 and r['reference_policy']=='clean'],key=lambda r:r['reference_rows'])
        if len(ladder)>1 and ladder[0]['reference_rows']==1000000:
            a,b=ladder[0],ladder[-1]
            daily.append(f"{ds.title()},4M medium model: current B250 {pct(a['readouts']['current']['budgets']['B250']['mean_recall'])}% at clean1M versus {pct(b['readouts']['current']['budgets']['B250']['mean_recall'])}% at the largest completed clean tier ({b['reference_rows']:,}). Fixed1M-target recovery at that tier is {pct(b['readouts']['fixed_1m_targets']['budgets']['B250']['mean_recall'])}%. Larger tiers, if pending, remain unresolved.")
    if daily:
        with digest.open('a') as f:f.write('\nObserved tradeoffs so far:\n\n'+'\n\n'.join(daily)+'\n\n[The dated scientific interpretation](findings.md) explains competing mechanisms and the observations needed to distinguish them. No promotion or universality claim has been made.\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence['supplemental_scientific_reports']=[bind(p) for p,_ in all_records];write(DOCS/'evidence/manifest.json',evidence)
    write(statep,dict(updated_utc=stamp,seen=[str(p) for p,_ in all_records],density=[str(p) for p,_ in density]))
