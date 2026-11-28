"""Portable reporting for the explicitly cost-gated native16D density test."""
from .common import *
import numpy as np


def change(e):
    lo,hi=e['ci95_percentile']
    return f"{100*e['mean_change']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def plot(ds,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for row,policy in enumerate(['clean','serving']):
        rr=sorted([r for _,r in records if r['dataset']==ds and r['reference_policy']==policy],key=lambda x:x['reference_rows'])
        for col,label in enumerate(['current','fixed_1m_targets']):
            ax=axes[row,col]
            for dim in [2,16]:
                x=[];y=[];intervals=[]
                for r in rr:
                    s=r if dim==16 else read(checked(r['paired_d2']))
                    x.append(r['reference_rows']);g=s['readouts'][label];y.append(100*g['budgets']['B250']['mean_recall']);intervals.append(np.asarray(g['recall_uncertainty']['ci95_percentile'][1])*100)
                if x:
                    ci=np.asarray(intervals);ax.plot(x,y,marker='o',label=f'{dim}D');ax.fill_between(x,ci[:,0],ci[:,1],alpha=.12)
            ax.set_xscale('log');ax.set_xlabel('Eligible references');ax.set_ylabel('B250 recovery (%)');ax.set_title(policy+' / '+label.replace('_',' '));ax.grid(alpha=.2)
            if rr:ax.legend()
    fig.suptitle(ds.title()+': native dimension under density\nSame small body,4M support,full schedule;1,024 fixed queries')
    p=DOCS/'figures'/f'd16-density-{ds}.svg';fig.savefig(p);plt.close(fig);return bind(p)


def refresh():
    records=[]
    for p in sorted((ROOT/'reports').glob('d16-density-*-v1.json')):
        r=read(p)
        if r.get('status')=='complete' and r.get('dimension')==16 and 'paired_changes' in r:records.append((p,r))
    statep=ROOT/'d16-density-report-state.json';state=read(statep) if statep.exists() else {};seen=state.get('seen',[])
    new=[(p,r) for p,r in records if str(p) not in seen];figures=dict(state.get('figures',{}))
    for ds in sorted(set(r['dataset'] for p,r in new)):figures[ds]=plot(ds,records)
    lines=['# Does native16D change the density limitation?','',f'Updated {now()}. [Campaign](README.md) · [Register](register.md) · [2D density profiles](density-report.md)','',
        'This exploratory continuation was registered after the2D results and before native16D fit outcomes. It adds no fit. It compares the small-body4M full-schedule16D model with its matching2D CPU-path density profiles on the same1,024 development queries. Current source neighbors and original1M targets are kept separate.','',
        'Reference coordinates are held in RAM and released after evaluation. They retain FP32 precision. Exact FP64 ranks, full boundary ties, source-distance severity and exact full-coordinate collision counts use the registered controls. Saved per-query evidence and source/model identities permit reconstruction; the temporary coordinate matrix is identified by its complete byte digest.','',
        '## Cost admission and scope','',
        'A256-calibration-query pilot measures source/projection, rank and collision-profile costs at1M references. It admits the largest prespecified complete group (1M,4M,16M,full) within the stage bound and remaining clock, using time only. The clean prefix can require a larger serving projection prefix; its actual mapping is included in the forecast. The queue independently enforces aggregate resources. No reduced query count or lower precision is used to obtain a result.','',
        '| Space | Calibration pilot | Admitted reference ceiling | Completion |','|---|---|---:|---|']
    admissions=[];pilots=[]
    for ds in ['monet','openalex']:
        cp=ROOT/'reports'/f'd16-density-cost-{ds}-v1.json';ap=ROOT/'reports'/f'd16-density-admission-{ds}-v1.json';sp=ROOT/'reports'/f'd16-density-suite-{ds}-v1.json'
        if cp.exists():
            c=read(cp);pilots.append(bind(cp));cost=f"{c['projection']['source_seconds']+c['projection']['inference_seconds']:.1f}s projection;{c['dual_rank_score_seconds']:.1f}s rank;{c['full_collision_profile_seconds']:.1f}s collision profile"
        else:cost='Pending fitted model and resource admission'
        if ap.exists():
            a=read(ap);admissions.append(bind(ap));ceiling=f"{a['chosen']['serving_ceiling']:,}" if a['admitted'] else 'None: forecast exceeds bound'
        else:ceiling='Pending cost pilot'
        count=sum(r['dataset']==ds for _,r in records);completion=f'{count} complete tier profiles'+('; admitted suite complete' if sp.exists() else '')
        lines.append(f'| {ds} | {cost} | {ceiling} | {completion} |')
    lines+=['','A missing or resource-limited tier is unresolved. An admitted group is not a completed group. Each complete profile is saved independently; partial suites remain visible after a failure or timeout. The primary GPU-coordinate16D evaluation remains a separate arithmetic/population contract.','',
        '## Matched dimension effects','',
        'Entries are16D minus2D, in percentage points with conditional paired95% family intervals. The last column is the change of the same B250 dimension effect from1M references. Endpoint tails, zero fractions, coverage, inverse budgets, severity, coordinate collisions and costs remain in each immutable profile.','',
        '| Space / population / references | Targets | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Change of B250 effect from1M [CI] |','|---|---|---|---|---|---|']
    for p,r in records:
        for label,cr in r['paired_changes'].items():
            e=cr['d16_minus_d2'];lines.append(f"| {r['dataset']} / {r['reference_policy']} / {r['reference_rows']:,} | {label} | "+' | '.join(change(e['recall:'+k]) for k in ['B15','B250','B2000'])+' | '+change(cr['density_change_of_dimension_effect']['recall:B250'])+' |')
    if not records:lines+=['| Pending outcomes | — | — | — | — | — |']
    for ds in ['monet','openalex']:
        if ds in figures:lines+=['',f'![{ds} dimension density profiles](figures/d16-density-{ds}.svg)']
    lines+=['','## Evidence and limits','',
        'The head changes by14,350 parameters (0.405% of the small2D model), with the body, support, work schedule and graph held fixed. These are native retrieval coordinates, with no2D display or equal-serving-cost claim. The density intervention changes competitor counts and, for current targets, the source-neighbor identities. The fixed-target profiles isolate competition for the original targets.','',
        'Intervals resample the same query families jointly across dimension and density. They condition on fixed fits, queries and finite reference roles; they do not estimate fit/draw variance or simultaneous coverage. RAM projection and rank construction are offline experimental costs, not cold start or per-request latency. Registered scientific margins remain unchanged; promotion is not assessed.','']
    for p,r in records:lines.append(f"- [{r['dataset']} / {r['reference_policy']} / {r['reference_rows']:,}: full profiles, paired effects, per-query arrays and reconstruction identities]({p}) (gsv).")
    for b in admissions+pilots:lines.append(f"- [{Path(b['path']).name}]({b['path']}) (gsv).")
    (DOCS/'dimension-density-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Native16D density continuation](dimension-density-report.md) reports calibration costs, admitted populations and matched dimension effects; unexecuted tiers remain explicit.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nNative16D density continuation: {len(records)} complete tier profiles; cost admission and all scoped results are in [the report](dimension-density-report.md). No new fits or promotion.\n')
    if new:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Native16D density profiles\n\n**What did we test?** Native dimension at fixed small body,4M support and full schedule, under identical competitor populations and CPU arithmetic. **What changed?** New matched tier profiles completed. **How certain?** Exact identities/ranks/ties and fixed-target monotonic checks passed; intervals are conditional paired family resamples.\n\n')
            for p,r in new:
                e=r['paired_changes']['current']['d16_minus_d2']['recall:B250']
                f.write(f"- **Learned:** {r['dataset']} / {r['reference_policy']} / R={r['reference_rows']:,}: current-target B250 dimension change {change(e)}pp; full adverse profiles retained.\n")
            f.write('\n**Unanswered:** Unexecuted density tiers, intermediate dimensions, optimization and serving costs. **Distinguishing observations:** Larger cost-admitted populations, matched dimension/work curves and an independently specified application operating point.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['native16D_density_profiles']=[bind(p) for p,r in records];manifest['native16D_density_cost_admissions']=admissions+pilots;manifest['native16D_density_figures']=figures;write(DOCS/'evidence/manifest.json',manifest)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in records],figures=figures))


if __name__=='__main__':refresh()
