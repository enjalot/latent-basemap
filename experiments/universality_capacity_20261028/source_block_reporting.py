"""Portable source-block survey evidence and scoped learning journal entries."""
from .common import *


def figure(record):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    blocks=record['blocks'];values=np.asarray([b['row_region_proportions'] for b in blocks]);delta=100*(values-values[0])
    maximum=max(float(np.abs(delta).max()),.0001)
    fig,ax=plt.subplots(figsize=(13,max(4,len(blocks)*.23)),constrained_layout=True)
    im=ax.imshow(delta,aspect='auto',cmap='RdBu_r',vmin=-maximum,vmax=maximum)
    ax.set_yticks(range(len(blocks)),[b['id'] for b in blocks]);ax.set_xticks(range(0,64,4))
    ax.set_xlabel('Calibration-defined source region');ax.set_ylabel('Frozen family-disjoint training block')
    ax.set_title(record['dataset']+': record-weighted composition difference from A-block1\nExact finite-block counts; geometric regions, not semantic labels')
    fig.colorbar(im,ax=ax,label='Proportion difference (percentage points)')
    p=DOCS/'figures'/('source-block-composition-'+record['dataset']+'.svg');fig.savefig(p);plt.close(fig)
    return bind(p)


def refresh():
    records=[]
    for ds in ['openalex','monet']:
        p=ROOT/'reports'/f'source-block-survey-{ds}-v1.json'
        if p.exists() and read(p).get('status')=='complete':records.append((p,read(p)))
    statep=ROOT/'source-block-report-state.json';previous=read(statep) if statep.exists() else {};seen=previous.get('reported',{});figures=previous.get('figures',{})
    lines=['# Source composition across the reserved training blocks','',f'Updated {now()}. [Campaign](README.md) · [Register](register.md) · [Cohort quality](cohort-report.md) · [Plan coverage](plan-coverage.md)','',
        'This source-only survey covers the frozen prospective training union:12M OpenAlex and23M MONET records. It partitions each reserved stream at complete-family boundaries near one million rows and compares all blocks using the same64 calibration-defined regions. The larger eligible reference inventory is outside this survey. No learned-map universality conclusion follows from source-mixture similarity.','',
        'The region counts and centroid-distance distributions are exhaustive for each finite block, conditional on the existing encoder and fixed region centers. Row weighting and equal-family weighting answer different composition questions. Fixed512-row source probes are retained per block, with family-bootstrap intervals for their mean centroid distance; these intervals do not estimate map, draw or region-fit robustness.','']
    if not records:lines+=['Both bounded CPU surveys are registered and pending. No source-block outcome has completed.','']
    for p,r in records:
        ds=r['dataset'];binding=bind(p)
        if seen.get(ds)!=binding['sha256']:
            figures[ds]=figure(r)
            tv=[b['row_region_proportions_TV_from_A1'] for b in r['blocks'] if b['id']!='A-block1']
            with (DOCS/'journal.md').open('a') as f:
                f.write('\n## '+now()+' — Source-only block composition: '+ds+'\n\n')
                f.write(f"**What did we test?** All{len(r['blocks'])} family-disjoint blocks in the reserved{r['rows']:,}-row training union, using the same64 source regions. **What changed?** Exhaustive row/family composition and centroid-distance distributions are now available, together with frozen source probes. **What did we learn?** Record-weighted total variation from A-block1 spans{min(tv):.6f}–{max(tv):.6f} over the other blocks; the full table retains every block and both weighting schemes. **How certain?** These counts are exact for the finite blocks and fixed centers; they are not map quality or robustness estimates. **What remains unanswered?** Finer/semantic coverage, the remaining eligible inventory and whether these source differences change learned maps. **Distinguishing observation:** A separately registered coverage intervention or targeted unusual-block fit, with its selection distinguished from a random-draw variance study. No such fit is automatically admitted.\n")
            seen[ds]=binding['sha256']
        lines += [f"## {ds}: {len(r['blocks'])} blocks, {r['rows']:,} rows",'',
            '| Block | Rows | Families | Row-composition TV from A1 | Equal-family TV from A1 | Mean centroid distance | Distance p90 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for b in r['blocks']:
            lines.append(f"| {b['id']} | {b['rows']:,} | {b['families']:,} | {b['row_region_proportions_TV_from_A1']:.6f} | {b['equal_family_region_proportions_TV_from_A1']:.6f} | {b['source_centroid_distance_mean']:.5f} | {b['source_centroid_distance_quantiles'][3]:.5f} |")
        lines += ['',f'![Source composition differences](figures/source-block-composition-{ds}.svg)',
            f"[Exact report]({p}) (gsv) · [All64 region counts and weighting schemes](source-block-survey-{ds}.csv).{r['reused_A4M_rows']:,} existing A4M assignments were reused;{r['newly_assigned_rows']:,} additional rows were assigned. Predictor parity passed on all16,384 calibration rows. Registered bounds and measured elapsed time remain in the report and stage receipt.",'']
    lines+=['**Validity:** frozen whole-family boundaries and source-only probe identities, qualified fixed-region assignment, and no heldout confirmation opening. **Mechanism:** coarse source composition, not quality equivalence. **Utility:** a basis for deciding whether coverage interventions should target an unusual block or finer variation within common regions. **Promotion:** not assessed.','',
        'Centroid distance is not nearest-support distance, local intrinsic dimension or a semantic rarity label. Small total variation at64 regions cannot rule out rare missing subregions. An outlying block is descriptive evidence and would require a separately identified targeted fit; it must not silently enter the original random-draw variance estimate.']
    (DOCS/'source-block-report.md').write_text('\n'.join(lines)+'\n')
    write(statep,dict(updated_utc=now(),reported=seen,figures=figures))
    evidence=read(DOCS/'evidence/manifest.json');evidence['reserved_source_block_surveys']=[bind(p) for p,_ in records];evidence['source_block_figures']=list(figures.values())
    write(DOCS/'evidence/manifest.json',evidence)
    if records:
        day=DOCS/f'daily-{now()[:10]}.md'
        with day.open('a') as f:f.write('\n[Source-only training-block composition](source-block-report.md) reports exhaustive coarse-region counts without substituting them for fit replication or semantic coverage.\n')


if __name__=='__main__':refresh()
