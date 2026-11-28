"""Unbound presentation of window coverage ceilings and candidate payload."""
from .common import *

LABELS={'owner':'Owner','nearest_adjacent':'Nearest adjacent','adjacent_union':'All adjacent',
        'two_hop_union':'Two hops','all_windows':'All windows','oracle_adjacent_one':'Ideal adjacent (oracle)',
        'oracle_any_one':'Ideal anywhere (oracle)'}


def interval(ci,i,scale=100):
    lo,hi=ci['ci95_percentile'][i]
    return f"{scale*ci['mean'][i]:.3f} [{scale*lo:.3f}, {scale*hi:.3f}]"


def figure(records):
    if not records:return None
    dest=DOCS/'figures/overlap-coverage-ceilings.svg'
    inputs=[bind(p) for ds,p,v in records];manifest=dest.with_suffix('.sources.json')
    if dest.exists() and manifest.exists() and read(manifest)==inputs:return dest
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#777777','#984EA3','#111111']
    fig,axes=plt.subplots(1,len(records),figsize=(6*len(records),4.5),squeeze=False)
    for ax,(ds,p,v) in zip(axes[0],records):
        for i,policy in enumerate(v['policy_order']):
            ci=v['summaries'][policy]['all']['mean_intervals'];mean=ci['mean'];bounds=ci['ci95_percentile']
            x,y=100*mean[8],100*mean[0]
            xe=[[max(0,x-100*bounds[8][0])],[max(0,100*bounds[8][1]-x)]]
            ye=[[max(0,y-100*bounds[0][0])],[max(0,100*bounds[0][1]-y)]]
            ax.errorbar(x,y,xerr=xe,yerr=ye,fmt='*' if policy.startswith('oracle') else 'o',
                color=colors[i],ms=10 if policy.startswith('oracle') else 6,capsize=2,label=LABELS[policy])
        ax.set(xlim=(0,104),ylim=(0,104),xlabel='Mean candidate rows (% of population)',ylabel='Source15 mass available (%)',
               title={'openalex':'OpenAlex','monet':'MONET'}[ds]+' · 262,144 references')
        ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
    fig.suptitle('Coverage ceilings of fixed window unions');fig.tight_layout(rect=(0,.17,1,.94))
    dest.parent.mkdir(exist_ok=True);fig.savefig(dest);fig.savefig(dest.with_suffix('.png'),dpi=160);plt.close(fig)
    write(manifest,inputs)
    return dest


def refresh():
    reg=ROOT/'registrations/hierarchy-overlap-coverage-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[];f=r['forecasts'];plot=[]
    lines=['# Can adjacent windows recover excluded neighbors?', '',
        f'[Scientific plan](overlap-coverage-plan.md) · [Frozen registration]({reg}) · [Actual chart quality](overview-charts.md) · [Seams](frame-translations.md) · [Resources](resource-accounting.md)', '',
        'This study changes candidate-window membership on the existing16-window overview atlas. It computes source-neighbor coverage ceilings and candidate-row payload. All coordinates, fits and source targets are inherited. It does not compute achieved ranking, multi-chart placement, seam continuity or complete serving latency.', '',
        'The nearest-adjacent rule uses only the fixed overview. The two ideal extra-window rules use known source neighbors and are unavailable at serving; their gaps bound selection and nonadjacency limitations. Even two choices with the same number of windows can load different numbers of candidate rows. Nested coverage improvements are guaranteed by inclusion, so a positive sign is not a utility pass.', '',
        f"New full-stage bounds:{f['new_cpu_core_hours_bound']:.3f} CPU-core hours,0 GPU-stage hours and0.02GiB. Complete enrolled forecast at admission:{f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before closeout reserve and{f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. Post-capacity storage:{f['post_capacity_peak_gib']:.3f}/6GiB. Existing36-hour cutoff and physical floors remain.", '']
    q=ROOT/'reports/hierarchy-overlap-coverage-qualification-v1.json'
    lines += [f"Numerical qualification: **{read(q)['status']}**. [Independent grid, fractional mass, exhaustive choices and persistence checks]({q})." if q.exists() else 'Qualification awaits both wide-fit archives; no new coverage result is claimed.', '']
    current=[ROOT/'hierarchy'/ds/'overlap-coverage-v1/262144.json' for ds in ('openalex','monet')]
    if all(p.exists() for p in current):
        rows=[read(p) for p in current]
        values=[{key:v['summaries'][key]['all']['mean_intervals']['mean'] for key in v['policy_order']} for v in rows]
        lines += [
            'The available source relationships are often in adjacent overview windows. At262,144 references, adding the nearest adjacent window raises mean coverage from '
            + ' and '.join(f"{100*v['owner'][0]:.2f}% to{100*v['nearest_adjacent'][0]:.2f}% in{ds}" for ds,v in zip(('OpenAlex','MONET'),values))
            + '. Candidate payload roughly doubles. This is evidence for an overlap investigation, not achieved neighbor recovery.', '',
            'At a two-window cardinality, the ideal choice among adjacent windows exceeds the geometric nearest-adjacent rule by '
            + ' / '.join(f"{100*(v['oracle_adjacent_one'][0]-v['nearest_adjacent'][0]):.2f}pp" for v in values)
            + ' (OpenAlex/MONET). Allowing that ideal extra window to be anywhere adds only '
            + ' / '.join(f"{100*(v['oracle_any_one'][0]-v['oracle_adjacent_one'][0]):.2f}pp" for v in values)
            + '. Thus choosing which adjacent window to include is the larger gap for this two-window comparison. Both ideal choices use unavailable source truth and can have different candidate-row counts.', '',
            'Including every adjacent window reaches '
            + ' / '.join(f"{100*v['adjacent_union'][0]:.2f}%" for v in values)
            + ' coverage while loading '
            + ' / '.join(f"{100*v['adjacent_union'][8]:.2f}%" for v in values)
            + ' of all references on average. Two hops approaches99% coverage but loads about three quarters of the population. These payload tradeoffs limit the value of simply opening more windows. The next population study tests actual ranking as a fixed atlas receives more points; it does not deploy these oracle selectors.', '']
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'overlap-coverage-v1';lines+=['## '+{'openalex':'OpenAlex','monet':'MONET'}[ds],'']
        for pop in ('65536','262144','262144-fixed65536'):
            p=out/(pop+'.json')
            if not p.exists():continue
            v=read(p);lines+=['### '+pop+' references / targets','',
                '| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |',
                '|---|---|---|---|---|---|---|']
            for policy in v['policy_order']:
                ci=v['summaries'][policy]['all']['mean_intervals'];mean=ci['mean']
                lines.append(f"| {LABELS[policy]} | {interval(ci,0)} | {100*mean[1]:.3f} | {100*mean[4]:.3f} | {100*mean[6]:.3f} | {mean[7]:,.1f} ({100*mean[8]:.2f}%) | {mean[9]:.2f} |")
            lines+=['','| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |', '|---|---|---|---|']
            for c in v['paired']:
                ci=c['groups']['all'];lines.append(f"| {LABELS[c['candidate']]} minus {LABELS[c['baseline']]} | {interval(ci,0)} | {interval(ci,4)} | {interval(ci,7,1)} |")
            lines+=['',f"[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections]({p}). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference{v['baseline_coverage_max_abs_arithmetic_difference']:.3g}, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.",'']
            if pop=='262144':
                plot.append((ds,p,v));c=next(c['groups']['all'] for c in v['paired'] if c['candidate']=='nearest_adjacent')
                events.append((str(p),f"### {ds} — adjacent-window coverage ceiling\n\n**What did we test?** Seven frozen membership rules on the same262,144-reference overview atlas. **What changed?** Candidate windows only; no coordinates or learned geometry. **What did we learn?** Nearest-adjacent inclusion changes available source mass by{interval(c,0)}pp and candidate payload by{interval(c,7,1)}rows. [Ideal-choice gaps, hop distribution and all tails]({p}) distinguish selection from nonadjacency. **How certain?** Conditional paired family intervals for4,096 exposed queries. **What remains unanswered?** Achieved neighbor recovery, seam behavior and complete serving cost. **Distinguishing observation:** A later independently registered implementation retaining coordinates, coverage and full ranking/cost controls; these ceilings cannot certify its utility.\n"))
        p=out/'density.json'
        if p.exists():
            lines += [f"[Density comparison]({p}) verifies that fixed65K source targets preserve every selection and coverage while candidate payload grows to262K. Changing current source targets is a separate paired contrast. Candidate crowding can still worsen achieved ranking at unchanged coverage; no ranking is measured here.",'']
        else:lines += ['Population profiles and their fixed-target consistency check are pending.','']
    fig=figure(plot)
    if fig:lines[4:4]=['![Window coverage ceilings and candidate payload](figures/overlap-coverage-ceilings.svg)', '',
        'Bars show conditional95% intervals for mean coverage and payload, not joint confidence regions. Oracle points require known source targets. Candidate rows do not measure latency.', '']
    lines+=['Validity, mechanism, utility and promotion remain separate. Original B15/harm gates apply to actual ranking studies and are unchanged. Coverage cannot substitute for recovery. Missing, invalid or cost-limited cells remain unresolved; no new layout or learned selector is automatically admitted.','']
    (DOCS/'overlap-coverage.md').write_text('\n'.join(lines))
    return events
