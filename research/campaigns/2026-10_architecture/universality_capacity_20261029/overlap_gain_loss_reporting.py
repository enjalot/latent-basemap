"""Unbound explanation of the coverage-to-ranking diagnostic."""
from .common import *
from .window_population_reporting import interval


def figure():
    files=[ROOT/'hierarchy'/ds/'overlap-gain-loss-v1/complete.json' for ds in ('openalex','monet')]
    if not all(p.exists() for p in files):return False
    cache=dict(renderer_revision=1,inputs=[bind(p) for p in files]);dest=DOCS/'figures/overlap-new-target-ranks.svg';manifest=dest.with_suffix('.sources.json')
    if dest.exists() and dest.with_suffix('.png').exists() and manifest.exists() and read(manifest)==cache:return True
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order=['aligned_nearest_adjacent','guarded_nearest_adjacent','aligned_adjacent_union','guarded_adjacent_union']
    labels=['Nearest adjacent / aligned','Nearest adjacent / guarded','All adjacent / aligned','All adjacent / guarded']
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharex=True,sharey=True)
    for ax,p,name in zip(axes,files,('OpenAlex','MONET')):
        cells={c['name']:c for c in read(p)['cells']}
        for row,key in enumerate(order):
            q=cells[key]['new_target_ranks']['rank_lower_quantiles'];color='#286a9f' if key.startswith('aligned') else '#b46a27'
            ax.errorbar(q[2],row,xerr=[[q[2]-q[1]],[q[3]-q[2]]],fmt='o',color=color,capsize=4,lw=2)
        ax.axvline(2000,color='#a12732',linestyle='--',label='B2000');ax.set_xscale('log');ax.set_xlim(1200,160000)
        ax.set_xticks([2000,10000,50000,100000],['2K','10K','50K','100K']);ax.set_yticks(range(4),labels)
        ax.set_title(name);ax.set_xlabel('Rank among visible map points');ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis();fig.suptitle('Newly visible source neighbors remain far down the map ranking',fontsize=15)
    fig.text(.5,.025,'Dots: source-mass-weighted median rank. Whiskers: 10th–90th percentiles, not confidence intervals.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.08,1,.9));dest.parent.mkdir(parents=True,exist_ok=True);fig.savefig(dest);fig.savefig(dest.with_suffix('.png'),dpi=140);plt.close(fig);write(manifest,cache);return True


def refresh():
    reg=ROOT/'registrations/hierarchy-overlap-gain-loss-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[]
    lines=['# Why did added window coverage produce almost no recovery?','',
        f'[Achieved overlap ranking](overlap-ranking.md) · [Frozen diagnostic registration]({reg}) · [Resource accounting](resource-accounting.md)','',
        'The parent experiment found much higher source-neighbor coverage with nearly unchanged B15/B250/B2000 recovery. This adaptive diagnostic separates newly visible target gains from losses on previously visible targets caused by extra competition. Their difference must reproduce every original per-query recall change, including fractional map ties. No points are reranked or refitted.','',
        'All four frame/visibility cells, both datasets and the same 4,096 exposed development families are retained. The three-stage bound is 0.450 CPU-core hours, zero GPU time and 0.03 GiB. The original quality margins remain unchanged; this diagnostic introduces no acceptance threshold.','']
    if figure():lines += ['![Ranks of newly visible source neighbors](figures/overlap-new-target-ranks.svg)','',
        'The red line is the existing B2000 inspection budget. Quantiles weight newly visible targets by source-neighbor mass; they are descriptive target quantiles, not query quantiles or uncertainty intervals.','']
    for ds,label in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'overlap-gain-loss-v1/complete.json';lines+=['## '+label,'']
        if not p.exists():lines+=['Diagnostic pending.',''];continue
        v=read(p);lines+=['| Frame / visibility | Added coverage, pp | New-target gain at B2000, pp | Old-target loss at B2000, pp | New target mass beyond B2000, % | Median new-target rank |','|---|---|---|---|---|---|']
        for c in v['cells']:
            ci=c['groups']['all'];rank=c['new_target_ranks']
            lines.append(f"| {c['name']} | {interval(ci,0)} | {interval(ci,3)} | {interval(ci,9)} | {100*rank['source_mass_weighted_new_rank_lower_above2000']:.4f} | {rank['rank_lower_quantiles'][2]:,} |")
        lines+=['',f'[All six budgets, paired gain/loss terms, source/identity checks, boundary cohorts and rank intervals]({p}).','']
        events.append((str(p),f"### {label} — where newly visible source neighbors rank\n\n**What did we test?** Exact decomposition of H15 recall changes into new-target gain and old-target crowding loss. **What changed?** Analysis of retained sufficient statistics only; no geometry, query or source target changed. **What did we learn?** [Complete decomposition]({p}) separates very low newly visible target recovery from cancellation. **How certain?** Exact algebra identities and conditional family intervals; descriptive target-rank quantiles. **What remains unanswered?** Which geometry intervention can bring those source neighbors closer while preserving useful local detail and the overview. **Distinguishing observation:** A future matched overlap-geometry intervention must move target rank mass into useful budgets while retaining the full neighborhood/tail/movement profile.\n"))
    lines += ['For these two fixed frames, increased reachability does not translate into inspected-neighborhood recovery. Newly visible targets mostly rank far beyond B2000; small old-target losses do not explain the large coverage-to-recovery gap. This supports investigating shared or overlapping geometry under a new identity. It does not prove why the learned charts separate the targets, establish a general limit on windows, or justify a new selector from these outcomes.','',
        'Validity, mechanism, utility and promotion remain separate. The result explains a tested tradeoff; promotion and confirmation are not assessed.','']
    (DOCS/'overlap-gain-loss.md').write_text('\n'.join(lines));return events
