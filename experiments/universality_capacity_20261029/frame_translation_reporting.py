"""Unbound presentation of translation-only seam diagnostics."""
from .common import *


def interval(ci,i,scale=1):
    lo,hi=ci['ci95_percentile'][i]
    return f"{scale*ci['mean'][i]:+.4f} [{scale*lo:+.4f}, {scale*hi:+.4f}]"


def figure():
    pairs=[(ROOT/'hierarchy'/ds/'frame-translations-v1/trajectory.json',
            ROOT/'hierarchy'/ds/'frame-translations-v1/262144-contrasts.json') for ds in ('openalex','monet')]
    if not all(p.exists() for pair in pairs for p in pair):return None
    dest=DOCS/'figures/frame-translation-tradeoff.svg';manifest=dest.with_suffix('.sources.json')
    inputs=[bind(p) for pair in pairs for p in pair]
    if dest.exists() and manifest.exists() and read(manifest)==inputs:return dest
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    for ax,ds,(pp,cp) in zip(axes,('OpenAlex','MONET'),pairs):
        path,quality=read(pp),read(cp);contrasts={c['name']:c['groups']['all'] for c in quality['comparisons']}
        for arm,label,color in [('aligned','Original aligned','#777777'),('free','Free translation','#0072B2'),('guarded','Overview guarded','#D55E00')]:
            i=path['coordinate_order'].index(arm);x=path['max_step_jump']['mean'][i];lo,hi=path['max_step_jump']['ci95_percentile'][i]
            if arm=='aligned':y=yl=yh=0.
            else:
                c=contrasts[arm+'_all'];y=100*c['mean'][1];yl,yh=[100*v for v in c['ci95_percentile'][1]]
            ax.errorbar(x,y,xerr=[[max(0,x-lo)],[max(0,hi-x)]],yerr=[[max(0,y-yl)],[max(0,yh-y)]],
                        fmt='o',color=color,ms=7,capsize=3,label=label)
        ax.set(title=ds+' · 262,144 references',xlabel='Mean maximum sampled jump (overview RMS)')
        ax.axhline(0,color='#aaaaaa',lw=.8);ax.grid(alpha=.2)
    axes[0].set_ylabel('B250 recovery change (percentage points)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3)
    fig.suptitle('Smaller seams can compete with shared-frame detail')
    fig.tight_layout(rect=(0,.12,1,.94));dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest);fig.savefig(dest.with_suffix('.png'),dpi=160);plt.close(fig);write(manifest,inputs)
    return dest


def refresh():
    reg=ROOT/'registrations/hierarchy-frame-translations-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[];f=r['forecasts']
    lines=['# How much seam error can chart translations remove?', '',
        f'[Scientific plan](frame-translation-plan.md) · [Frozen registration]({reg}) · [Earlier taper tradeoff](seam-taper.md) · [Resources](resource-accounting.md)', '',
        'The existing16overview-window charts keep their shapes, scales, source15 interpolation, owner assignment and2D overview. Only one constant translation per chart is fitted. The free arm solves the best globally consistent training offset fit; the guarded arm adds a fixed penalty for movement from the original overview frame. Training correspondences use reserved training records near every shared leaf boundary. No development quality selects those records or the penalty.', '',
        'A constant offset preserves each chart’s internal geometry in real arithmetic. It can still change inter-chart crowding, sampled boundary jumps and the location of a whole window. FP32 rounding and exact ranking effects remain measured. This diagnoses the translation component of seams; it is not joint geometry training, visible overlap membership, or a continuous-navigation guarantee.', '',
        f"The47-stage roster has full bounds of{f['new_cpu_core_hours_bound']:.3f} CPU-core hours,{f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and0.15GiB retained storage. Complete enrolled forecast at admission:{f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before closeout reserve,{f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. Work begins after both wide3D fits are archived; post-capacity storage forecast is{f['post_capacity_peak_gib']:.3f}GiB. Earlier fit peak and all36-hour limits remain unchanged.", '']
    qual=ROOT/'reports/hierarchy-frame-translations-qualification-v1.json'
    lines += [f"[Numerical qualification]({qual}): **{read(qual)['status']}**." if qual.exists() else 'Qualification awaits its archive/storage dependencies; no new outcome is claimed.', '']
    ready=all((ROOT/'hierarchy'/ds/'frame-translations-v1'/name).exists() for ds in ('openalex','monet') for name in ('262144-contrasts.json','trajectory.json','movement.json'))
    if ready:
        lines += [
            'The guarded translation fit is a more promising seam tradeoff than the earlier coordinate taper at the tested populations. It reduces held-out adjacent-view disagreement and mean maximum sampled path jumps while preserving every measured owner-window recovery value. It moves whole charts without changing their internal shapes. This is a mechanism and tradeoff result; no perceptual threshold or promotion was registered.', '',
            'The free offset fit removes much more seam error but badly crowds the shared frame: at 262,144 references, all-candidate B15 falls 1.341pp in OpenAlex and 1.663pp in MONET; B2000 falls 12.528pp and 7.804pp. Owner-window ranks remain identical. That directly separates inter-chart competition from damage to within-chart geometry.', '',
            'With the fixed overview guard, all-candidate B15 changes −0.008pp [−0.026,+0.007] in OpenAlex and exactly zero in MONET. OpenAlex retains a small B250 loss of 0.059pp [0.018,0.103] and a small increase in source-distance excess. Both guarded comparisons pass the original B2000 and zero-B15 harm margins; neither passes the positive B15 useful-effect margin. No gate is reinterpreted as a quality improvement.', '',
            'Mean maximum sampled path jumps fall 0.413→0.286 overview RMS in OpenAlex and 0.305→0.184 in MONET. MONET’s median stays 0.0256, avoiding the earlier taper’s increase on quieter paths. These are 64 synthetic paths with 65 samples each, not a continuous or perceptual guarantee. The guarded fit moves points between map versions by about 0.24 overview RMS on average; mean disagreement with the root view rises descriptively from 0.235→0.295 in OpenAlex and 0.290→0.326 in MONET. Better agreement between adjacent charts therefore does not settle parent/child transitions.', '']
    if figure():lines += ['![Chart translations: seam and shared-frame quality tradeoff](figures/frame-translation-tradeoff.svg)', '',
        'Horizontal bars are conditional intervals for 64 sampled paths; vertical bars are paired family intervals for 4,096 development queries. These are separate estimands, not joint confidence regions. The full six-budget, tail, root/child and cost profiles below remain part of the decision.', '']
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'frame-translations-v1';lines+=['## '+ds,'']
        p=out/'fit.json'
        if p.exists():
            v=read(p);pre=read(out/'prepare.json')
            lines += [f"Fitting used{pre['adjacent_pairs']} adjacent chart pairs,{pre['correspondence_incidences']:,} point incidences and{pre['unique_training_points']:,} distinct reserved training records. Same points may participate in several edges; fitting weights edges equally. The original aligned interpolation is bitwise preserved before offsets. [Roster and identity checks]({out/'prepare.json'}).",'',
                '| Training quantity | Mean squared seam / overview RMS² |','|---|---|',
                f"| Original frames | {v['training_baseline_mean_squared_seam_over_root_rms2']:.6f} |",
                f"| Independent-edge variance lower bound | {v['independent_edge_translation_lower_bound_over_root_rms2']:.6f} |"]
            for arm in ('free','guarded'):lines.append(f"| {arm} | {v['arms'][arm]['training_edge_mean_squared_seam_over_root_rms2']:.6f} |")
            ratio=v['irreducible_training_fraction'];value='undefined for zero baseline error' if ratio is None else f'{100*ratio:.2f}% of the baseline squared error'
            lines += ['',f'The within-edge variance is{value}. This is training evidence at fixed chart rotations/scales/shapes; it is not a held-out bound or a limit on all seam techniques. The gap above that bound includes incompatible offsets around chart cycles. [Quadratic solution, per-edge residuals, offsets, radius and covariance checks]({p}).','']
        p=out/'same-point.json'
        if p.exists():
            v=read(p);lines += ['| Held-out comparison | Nearest-adjacent distance change / overview RMS [95% CI] | Original sibling distance change |','|---|---|---|']
            for c in v['comparisons']:
                if c['cohort']=='all':lines.append(f"| {c['arm']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} |")
            lines += ['',f'[All squared-error profiles, boundary cohorts, tail quantiles, edge coverage and exact alternate-chart identities]({p}). The4,096 exposed development queries receive two named chart alternatives; these are diagnostic extrapolations, not new visible memberships.','']
            events.append((str(p),f"### {ds} — fixed chart translations, held-out seams\n\n**What did we test?** Free and overview-guarded translations of otherwise identical charts. **What changed?** Only a constant offset per chart, fitted on reserved training correspondences. **What did we learn?** [The paired same-point profile]({p}) separates nearest-adjacent and original-sibling residuals, including boundary cohorts and tails. **How certain?** Conditional family intervals for fixed frames and4,096 exposed queries. **Unanswered:** Whether any seam improvement retains whole-map quality and sampled motion tails. **Distinguishing observations:** The all-candidate/window ranking contrast, fixed-target density, unchanged-shape checks and all-path jump distribution.\n"))
        p=out/'trajectory.json'
        if p.exists():
            v=read(p);lines += ['| Coordinates | Mean maximum sampled jump / overview RMS [95% CI] | Median maximum jump |','|---|---|---|']
            for i,name in enumerate(v['coordinate_order']):lines.append(f"| {name} | {interval(v['max_step_jump'],i)} | {v['max_jump_quantiles'][i][1]:.6f} |")
            lines += ['',f"{v['paths_crossing_any']}/{v['paths_total']} original synthetic paths cross a window. All paths remain included. Maximum observed within-chart jump change from FP32 arithmetic is{v['within_chart_fp32_jump_max_abs_change']:.3g} overview RMS. [Paired path effects, crossings, tails and original endpoint identities]({p}). The65samples per path do not establish a supremum or perceptual threshold.",'']
        lines += ['| Reference population / comparison | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |','|---|---|---|---|---|---|']
        any_profile=False
        for pop in ('65536','262144','262144-fixed65536'):
            p=out/(pop+'-contrasts.json')
            if not p.exists():continue
            any_profile=True;v=read(p)
            for c in v['comparisons']:
                ci=c['groups']['all'];lines.append(f"| {pop} / {c['name']} | {interval(ci,0,100)} | {interval(ci,1,100)} | {interval(ci,2,100)} | {interval(ci,6,100)} | [Full profiles and cohorts]({p}) |")
            for c in v['missing_comparisons']:lines.append(f"| {pop} / {c['name']} | Unresolved | — | — | — | [Missing input]({p}) |")
            if pop=='262144':events.append((str(p),f"### {ds} — chart offsets and full-source quality\n\n**Test:** Translation-only frames under the same262,144reference population, with all-candidate and owner-window scopes separate. **Changed:** Inter-chart positions; local shapes, source targets and ownership stay fixed. **Learned:** [Paired quality, zero/tail and source-cohort contrasts]({p}) reveal whether alignment changes inter-chart crowding, while window contrasts expose arithmetic effects. **Certainty:** Conditional family intervals; unavailable profiles are explicitly unresolved. **Unanswered:** Other frame families, populations and naturally occurring navigation. **Distinguishing observation:** Jointly favorable held-out seams, path tails and full quality/cost, rather than training loss alone.\n"))
        if not any_profile:lines += ['| Pending | — | — | — | — | — |']
        lines+=['']
        for name,label in [('density-contrasts.json','Fixed-target competition versus changing targets'),('movement.json','Version movement and retained-overview residual')]:
            p=out/name
            if p.exists():lines += [f'[{label}]({p}).','']
        p=out/'performance.json'
        if p.exists():
            v=read(p);lines += [f"Complete insertion: fresh-worker guarded first point{v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s; source support{v['resident_support_bytes']/1024**2:.1f}MiB, root+aligned chart coordinates{v['coordinate_bytes']/1024**2:.3f}MiB, both offset arms{v['offset_bytes']}bytes. [All raw cold/warm request components and persistence checks]({p}).",'',
                '| Rule / request rows | Median warm request, ms | Observed min–max, ms |','|---|---|---|']
            for row in v['warm']:
                t=row['summary']['complete_request_seconds'];lines.append(f"| {row['model']} / {row['rows']} | {t['median']*1000:.3f} | {t['minimum']*1000:.3f}–{t['maximum']*1000:.3f} |")
            guarded={row['rows']:row['summary'] for row in v['warm'] if row['model']=='guarded'}
            if 1 in guarded and 1024 in guarded:
                lines += ['', f"The guarded offset itself takes a median {guarded[1]['fixed_offset_seconds']['median']*1e6:.2f} microseconds for one point and {guarded[1024]['fixed_offset_seconds']['median']*1e6:.2f} microseconds for 1,024 points. Complete requests still take {guarded[1]['complete_request_seconds']['median']*1000:.1f}ms and {guarded[1024]['complete_request_seconds']['median']*1000:.1f}ms respectively: source preparation and anchor lookup dominate this measured pipeline. The seam intervention adds little arithmetic, but does not remove those insertion costs."]
            lines+=['','The measured pipeline includes existing embedding/PCA, both source lookups, routing, interpolation and offsets. Encoder, map-neighbor ranking, networking and rendering are excluded. Shared host/order and three observations do not establish latency tails or causal speedup.','']
    lines += ['Validity, mechanism, utility and promotion are reported separately. A training seam reduction is guaranteed by the fitted quadratic objective and is insufficient evidence of utility. No promotion is assessed. Original quality margins stay fixed; unresolved or resource-limited cells do not reject the translation family, let alone hierarchy or local maps.','']
    (DOCS/'frame-translations.md').write_text('\n'.join(lines))
    return events
