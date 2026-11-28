"""Unbound synthesis of arrival-matched geometry and overlap effects."""
from .common import *
from .window_population_reporting import interval


def figure():
    inputs=[ROOT/'hierarchy'/ds/'overlap-geometry-arrival-v1/contrasts.json' for ds in ('openalex','monet')]
    if not all(p.exists() for p in inputs):return False
    names=('geometry_at_barycenter','geometry_after_attraction','overlap_at_barycenter','overlap_after_attraction')
    data=[{c['name']:c for c in read(p)['comparisons']} for p in inputs]
    if any(any(k not in row for k in names) for row in data):return False
    destination=DOCS/'figures/overlap-matched-arrival.svg';manifest=destination.with_suffix('.sources.json');cache=dict(render_revision=1,sources=[bind(p) for p in inputs])
    if destination.exists() and destination.with_suffix('.png').exists() and manifest.exists() and read(manifest)==cache:return True
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,3,figsize=(13,7.3));labels=['Geometry\nbarycenter','Geometry\nattraction','Overlap\nbarycenter','Overlap\nattraction'];colors=['#507c9b','#23577b','#b98b53','#8a511c']
    for row,(title,values) in enumerate(zip(('OpenAlex','MONET'),data)):
        for column,budget in enumerate((15,250,2000)):
            ax=axes[row,column];ax.axhline(0,color='#6f7377',lw=1)
            for i,name in enumerate(names):
                a=values[name]['groups']['all'];mean=100*a['mean'][column];lo,hi=np.asarray(a['ci95_percentile'][column])*100
                ax.errorbar(i,mean,yerr=[[mean-lo],[hi-mean]],fmt='o',color=colors[i],capsize=4,lw=2,ms=7)
            ax.set_xticks(range(4),labels);ax.set_xlim(-.45,3.45);ax.set_title(title+f' · B{budget}');ax.grid(axis='y',alpha=.2);ax.margins(y=.18)
            if column==0:ax.set_ylabel('Paired recovery change, percentage points')
    fig.suptitle('Matching arrival placement reveals the overlap tradeoff',fontsize=15)
    fig.text(.5,.025,'Geometry: native context minus overview geometry. Overlap: one-hop context minus owner chart. Fixed fits; pointwise conditional 95% intervals.',ha='center',fontsize=9.5)
    fig.tight_layout(rect=(0,.06,1,.93));destination.parent.mkdir(parents=True,exist_ok=True);fig.savefig(destination);fig.savefig(destination.with_suffix('.png'),dpi=140);plt.close(fig);write(manifest,cache);return True


def refresh():
    reg=ROOT/'registrations/hierarchy-overlap-geometry-arrival-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[];lines=['# Does overlap help after matching arrival placement?','',
        f'[Scientific plan](overlap-geometry-arrival-plan.md) · [Frozen registration]({reg}) · [First context comparison](overlap-context.md) · [Resource accounting](resource-accounting.md)','',
        'One new attraction cell on unchanged overview geometry completes the expanded-context geometry-by-arrival comparison. Retained owner-chart barycenter and attraction profiles also allow overlap to be compared at the same placement rule. No map, graph, source role, optimizer step count or quality gate is retuned.','',
        'The initial shared-frame-union comparison changes several factors. After matching attraction, overlap can trade fine recovery for broader coverage. Geometry includes coordinate scale and optimization behavior; the same 32-step recipe does not establish equal convergence or scale. Context comparisons additionally change graph/negative pools, anchors, membership work and visible candidates, so they are system effects.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB; no new fitting. Both datasets retain 262,144 references, 4,096 exposed development families and the original calibration role.",'']
    if figure():lines+=['![Arrival-matched geometry and overlap effects](figures/overlap-matched-arrival.svg)','']
    models=[('owner_bary','Owner chart / barycenter'),('owner_attraction','Owner chart / attraction'),('context_root_bary','Overview context / barycenter'),('attraction','Overview context / attraction'),('context_native_bary','Native context / barycenter'),('context_native_attraction','Native context / attraction')]
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'overlap-geometry-arrival-v1';lines+=['## '+title,'','| Fixed map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        for model,label in models:
            p=out/(model+'.json')
            if not p.exists():lines.append(f'| {label} | Pending or unavailable | — | — | — | — |');continue
            g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{label}]({p}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines+=['','Full profiles retain six budgets, absolute intervals, tails, unreachable inverse budgets, source excess, density and boundary/window cohorts. Baseline numerical sufficient statistics are reused exactly; only previously different boundary labels are standardized after identity checks.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Matched change | B15, pp [95% CI] | B250 | B2000 | Original margins |','|---|---|---|---|---|']
            for c in v['comparisons']:
                a=c['groups']['all'];g=c['useful_frontier'];message='Explanatory interaction' if g is None else ', '.join(k+': '+('pass' if val else 'not passed') for k,val in g.items())
                lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {message} |")
            for c in v['unavailable']:lines.append(f"| {c['name']} | Unresolved | — | — | Missing cell |")
            lines+=['',f'[Paired effects and all retained cohorts]({p}). Conditional family intervals apply to these fixed maps and exposed queries, not fit/draw variability or simultaneous inference.','']
            selected={c['name']:c for c in v['comparisons']}
            if 'overlap_after_attraction' in selected:
                a=selected['overlap_after_attraction']['groups']['all'];learned=f'At matched attraction, overlap changes B15 {interval(a,0)}pp, B250 {interval(a,1)}pp and B2000 {interval(a,2)}pp.'
            else:learned='The overlap contrast remains unresolved.'
            events.append((str(p),f"### {title} — overlap after matching independent arrival placement\n\n**What did we test?** The expanded-context geometry×arrival factorial and owner-versus-overlap comparison at matched placement rules. **What changed?** Only one missing root-attraction cell was computed; completed controls were reused. **What did we learn?** {learned} [Full contrasts]({p}). **How certain?** Exact coordinate/target/role checks and conditional paired family intervals, not confirmation. **What remains unanswered?** Finer chart granularity, coordinate scale versus optimization convergence, and operating range under higher density. **Distinguishing observation:** A prospectively fixed finer partition with unchanged support and paired filtering/anchor/geometry/arrival controls can test the resolution-versus-exclusion tradeoff; any scale diagnostic needs its own identity.\n"))
        for name in ('movement','performance'):
            p=out/(name+'.json')
            if p.exists():lines += [f'[Root-context {name} evidence]({p}).','']
        p=out/'performance.json'
        if p.exists() and read(p).get('scientific_status')=='complete':
            v=read(p);lines += [f"Fresh worker to first point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s. Warm complete insertion includes every required context:",'','| Arrivals | Median, ms | Context memberships | Coordinate bytes |','|---|---|---|---|']
            for c in v['warm']:
                sample=c['raw'][0];lines.append(f"| {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} | {sample['emitted_context_memberships']:,} | {sample['coordinate_payload_bytes']:,} |")
            lines += ['','Ordered shared-host observations, not latency tails or causal speedups. Source/PCA and all lookups count; encoder, map-neighbor index, rendering and network do not. Prototype duplicated root-context arrays are disclosed in the artifact.','']
    lines += ['Validity, mechanism, utility and promotion remain separate. No promotion is assessed. A broader-coverage gain with a fine-detail loss is a useful tradeoff, not a universally better map or a rejection of windows.','']
    (DOCS/'overlap-geometry-arrival.md').write_text('\n'.join(lines));return events
