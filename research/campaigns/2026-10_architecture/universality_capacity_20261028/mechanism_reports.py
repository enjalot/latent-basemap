"""Persist bounded post-observation diagnostics without changing primary claims."""
from .common import *


def gather(folder):
    return [(p,read(p)) for p in sorted((ROOT/folder).glob('*.json')) if read(p).get('status')=='complete']


def link(p):return f'[{p.name}]({p}) (gsv)'


def refresh():
    stamp=now();regional=gather('regional-geometry');locality=gather('locality-loss');statep=ROOT/'mechanism-report-state.json';old=read(statep) if statep.exists() else {};new=[(p,r) for p,r in regional+locality if str(p) not in old.get('seen',[])]
    lines=['# Regional movement and local deformation','',f'Updated {stamp}. [Campaign](README.md) · [Global geometry](geometry-report.md) · [Register](register.md)','',
        'This diagnostic was registered after the large global width-comparison residuals were seen. Source regions come from 64 calibration-defined centroids. A global similarity, per-region translation after that global transform, and independent per-region similarities are fitted only on alignment-fit points. All residuals below use the **same supported alignment-check points** and the same full-reference RMS radius. Regions need 32 fit and 16 check points.','',
        '| Comparison | Check coverage | Global normalized RMS | With region translation | With region similarity | Source |','|---|---:|---:|---:|---:|---|']
    for p,r in regional:
        v=r['supported_normalized_rms'];lines.append(f"| {p.stem} | {100*r['supported_fraction']:.2f}% | {v['global']:.4f} | {v['region_translation']:.4f} | {v['region_similarity']:.4f} | {link(p)} |")
    if not regional:lines.append('| Pending qualified region diagnostics | — | — | — | — | — |')
    lines+=['','A large reduction from translation supports relocation of source-defined regions as one cause of global disagreement. Remaining similarity residual measures deformation that these regional transforms do not remove. More transforms provide more flexibility; this is a mechanism diagnostic, not a new continuous map. The previously exposed check population is development evidence, not confirmation. Source regions are geometric strata, not verified semantic classes. Per-region counts, transformations, unsupported coverage and per-point errors remain in the source.','',
        'The next discriminating observations are independent draw/seed comparisons and a prospectively specified shared anchoring or regional-constraint intervention. Small corrected residuals alone do not establish interchangeable raw coordinates.']
    (DOCS/'regional-geometry-report.md').write_text('\n'.join(lines)+'\n')
    lines=['# Training-graph targets versus the coarse diagnostic panel','',f'Updated {stamp}. [Campaign](README.md) · [Loss/scale diagnostic](loss-diagnostic-report.md) · [Register](register.md)','',
        'Every comparison holds the first 256 fitted anchor identities fixed. The graph target is the actual selected 15-neighbor graph on the full support; the coarse target is the fixed 16,384-point panel. CPU FP32 projections and the unchanged UMAP kernel give both losses below. Full-support uniform negatives are also retained, but they do **not** reconstruct the adaptive, degree-weighted training event law.','',
        '| Model | Full-graph / coarse source-radius ratio | Wshort graph / coarse positive loss | Wlong graph / coarse positive loss | Source |','|---|---:|---|---|---|']
    for p,r in locality:
        values=[]
        for u in ['323102','650874']:
            v=r['checkpoints'][u]['readouts']['raw'];values.append(f"{v['mean_graph_positive_loss']:.4f} / {v['mean_coarse_panel_positive_loss']:.4f}")
        lines.append(f"| {r['cell']} | {r['mean_paired_source_radius_ratio']:.4f} | {values[0]} | {values[1]} | {link(p)} |")
    if not locality:lines.append('| Pending fixed-anchor diagnostics | — | — | — | — |')
    lines+=['','The linked records also apply the independently fitted calibration scalar, report negative losses, and quantify the CPU/GPU difference in the original coarse loss. A discrepancy between graph and coarse-panel losses identifies a target-definition limitation in the proxy; it does not invalidate correctly computed panel results. The registered potentially-unfinished trigger is unchanged. Actual-objective sampling and matched longer training would be separate experiments.','',
        'Architecture controls also hold the negative **policy** fixed, not the realized negative pairs: the sampler refreshes ranks from each learned map, so width or native dimension can change the sampled pairs through geometric feedback. A fixed-negative or fixed-window intervention is needed to isolate that pathway. No output-dimension result is interpreted as a theorem about pure geometric capacity.']
    from . import main_fits
    graph_bindings=[];sampling_bindings=[]
    lines+=['','## Source-graph structure and the effective positive recipe','',
        'These complete-graph summaries were recorded during qualified graph construction; they require no new fit or graph rebuild. Quantiles describe the fixed graph, with no independent support-draw uncertainty.','',
        '| Space | Training support | Directed fuzzy edges | Connected components | Outdegree p10 / median / p90 / p99 / max | Stored weight p10 / median / p90 |','|---|---:|---:|---:|---|---|']
    for ds in ['monet','openalex']:
        for n in [1000000,4000000]:
            p=main_fits.graph_dir(ds,n)/'fuzzy.json'
            if not p.exists():continue
            g=read(p);graph_bindings.append(bind(p));degree=g['degree_quantiles'];weights=g['weight_quantiles']
            lines.append(f"| {ds} | {n:,} | {g['edge_count']:,} | {g['connected_components']} | "+' / '.join(f'{degree[i]:g}' for i in [1,2,3,4,5])+' | '+' / '.join(f'{weights[i]:.4f}' for i in [1,2,3])+' |')
    lines+=['','The degree distribution concerns the symmetrized retained fuzzy-edge graph, so it differs from the directed 15-neighbor source list. Connected-component counts alone do not reveal component mass or establish widespread fragmentation. Those sizes were not retained in the original construction summary.','',
        '| Completed neural fit | Positive target | Observed edge sampling | Weighted sampling effective | With replacement |','|---|---|---|---|---|']
    for p in sorted((SECONDARY/'fits').glob('*/fit.json')):
        fit=read(p);stats=fit['training_stats'];sampling_bindings.append(bind(p))
        lines.append(f"| {p.parent.name} | {fit['recipe']['kwargs']['positive_target_mode']} | {stats.get('pipeline_positive_sampling','unreported')} | {stats.get('pipeline_weighted_effective','unreported')} | {stats.get('pipeline_positive_with_replacement','unreported')} |")
    lines+=['','For the binary/uniform neural recipe, stored fuzzy weights are neither positive probability targets nor fuzzy-weight-proportional sampling probabilities. They influence which edges survive graph construction, while uniform traversal of retained edges gives source nodes with more outgoing edges more positive appearances. The actual event/exposure audits remain necessary; a change in stored weight quantiles alone cannot explain a change through a weighted objective that was not run. Native UMAP has its own optimization/sampling recipe and is reported separately.','']
    for b in graph_bindings:lines.append('- '+link(Path(b['path'])))
    (DOCS/'locality-loss-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Regional movement diagnostic](regional-geometry-report.md) · [Graph targets versus coarse-panel loss](locality-loss-report.md)\n')
    if new:
        journal=['',f'## {stamp} — Bounded mechanism diagnostics','',
            '**What did we test?** Whether global map disagreement is primarily regional movement, and whether coarse-panel losses reflect the same positives as the training graph. **What changed?** New results below preserve the original models, gates and development roles.','']
        for p,r in new:
            if 'supported_normalized_rms' in r:
                v=r['supported_normalized_rms'];message=f"Normalized check RMS {v['global']:.4f} globally, {v['region_translation']:.4f} after region translations and {v['region_similarity']:.4f} after region similarities, on {100*r['supported_fraction']:.2f}% identical supported points."
            else:
                v=r['checkpoints']['650874']['readouts']['raw'];message=f"At Wlong, selected graph-positive loss {v['mean_graph_positive_loss']:.4f} versus coarse-panel-positive loss {v['mean_coarse_panel_positive_loss']:.4f} on the same fitted anchors."
            journal.append('- **Learned:** '+message+' '+link(p))
        journal+=['','**How certain?** Separate transform-fitting/check records and frozen source strata control flexibility; these are exploratory analyses motivated by exposed development. **What remains unanswered?** Independent fit/draw behavior and the exact adaptive training objective. **Distinguishing observation:** A matched fixed-negative/anchoring or longer-training intervention, with the complete quality and movement profile.']
        with (DOCS/'journal.md').open('a') as f:f.write('\n'.join(journal)+'\n')
    scales=gather('scale-diagnostics');full=[r for _,r in scales if r.get('late_comparison')]
    with (DOCS/f'daily-{stamp[:10]}.md').open('a') as f:
        if full:
            raw_up=sum(r['late_comparison']['raw_late_heldout_loss_change']['mean'][0]>0 for r in full);adjusted_down=sum(r['late_comparison']['scale_adjusted_late_heldout_loss_change']['mean'][0]<0 for r in full)
            f.write(f'\nChanged interpretation of the learning curves: raw late heldout panel loss rises in {raw_up}/{len(full)} completed full-horizon diagnostics; after a separately fitted global scale, its mean improves in {adjusted_down}/{len(full)}. This supports a scale-sensitive proxy explanation, with conditional intervals in [the loss report](loss-diagnostic-report.md); it does not establish convergence.\n')
        f.write(f'\nFurther mechanism outputs: {len(regional)} regional geometry comparisons and {len(locality)} graph/coarse-target comparisons. [Regional movement](regional-geometry-report.md) · [Target locality](locality-loss-report.md).\n')
    e=read(DOCS/'evidence/manifest.json');e['bounded_mechanism_reports']=[bind(p) for p,_ in regional+locality];e['graph_structure_summaries']=graph_bindings;e['positive_sampling_receipts']=sampling_bindings;write(DOCS/'evidence/manifest.json',e)
    write(statep,dict(updated_utc=stamp,seen=[str(p) for p,_ in regional+locality]))
