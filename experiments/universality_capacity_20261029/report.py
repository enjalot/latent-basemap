"""Scientific question reports, figures, event journal and daily digest."""
from .common import *
from .operational import contract as effective_contract, CONTRACT
import csv,io,resource,shutil

def label(name):
    return 'Native 3D' if '-d3-' in name else 'Coverage selection' if 'coverage' in name else 'Negative window'

def pct(v):return f'{100*v:+.3f}'

def interval(ci,index):
    lo,hi=ci['ci95_percentile'][index]
    return f"{pct(ci['mean'][index])} [{pct(lo)}, {pct(hi)}]"

def learning(r):
    ci=r['groups']['dev'];mean=ci['mean'];lo,hi=ci['ci95_percentile'][0]
    if lo>.005:conclusion='The tight-neighborhood improvement exceeds the unchanged0.5 percentage-point useful margin on these fixed development queries.'
    elif hi<-.005:conclusion='The intervention harms tight-neighborhood recovery beyond the unchanged useful-effect magnitude in this tested setting.'
    elif lo>0:conclusion='Tight-neighborhood recovery improves, with remaining uncertainty about the registered useful magnitude.'
    elif hi<0:conclusion='Tight-neighborhood recovery decreases; the broader profile determines whether there is a useful tradeoff.'
    else:conclusion='The conditional interval includes no tight-neighborhood change; this comparison remains unresolved at that scale.'
    flags=[]
    if mean[2]<-.005:flags.append('Broader B2000 recovery decreases by more than0.5 percentage points.')
    if mean[6]>.01:flags.append('The zero-B15 fraction increases by more than1 percentage point.')
    return conclusion+' '+(' '.join(flags) if flags else 'Review all tails, regions and costs before choosing a follow-up.')

def refresh():
    from .scheduler import expenditure,campaign_disk_used,alive
    initial=resource.getrusage(resource.RUSAGE_SELF);stamp=now();contract=effective_contract();closed=(ROOT/'reports/batch2-closeout-v1.json').exists()
    totals=expenditure(ROOT)['all'];jobs=[];active=[]
    for p in sorted([*(ROOT/'queue').glob('*.json'),*(ROOT/'retired-queue').glob('*.json')]):
        item=read(p);spec=read(checked(item['spec']));f=ROOT/'jobs'/spec['id'];r=read(f/'receipt.json') if (f/'receipt.json').exists() else read(f/'state.json') if (f/'state.json').exists() else {}
        if p.parent.name=='retired-queue':
            r=dict(r)
            if not (f/'receipt.json').exists():
                r['status']='retired_before_execution'
                r['reason']=(r.get('reason') or '')+'; retired before execution; specification retained; no execution receipt exists'
            else:
                r['reason']=(r.get('reason') or '')+'; retired from the active queue; original execution receipt retained'
        jobs.append((spec,r))
        if r.get('status')=='running' and (alive(r.get('controller',{})) or alive(r.get('child',{}))):active.append(r)
    reserved=expenditure(ROOT,active)['all']
    active_cpu=sum((v['spec']['seconds']+20)*(v['spec']['threads']+1) for v in active)
    active_gpu=sum(v['spec']['seconds']+20 for v in active if v['spec']['gpu'])
    totals=[max(0,reserved[0]-active_cpu),max(0,reserved[1]-active_gpu)]
    contrasts=[]
    for p in sorted((ROOT/'contrasts').glob('*.json')):
        r=read(p)
        if r.get('status')=='complete':contrasts.append((p,r))
    density=[]
    for p in sorted((ROOT/'reports').glob('density-contrast-*.json')):
        r=read(p)
        if r.get('status')=='complete':density.append((p,r))
    figures=DOCS/'figures';figures.mkdir(exist_ok=True)
    figure_links=[]
    if contrasts or density:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        if contrasts:
            final=[(p,r) for p,r in contrasts if r['update']==(323102 if 'window' in r['cell_id'] else 650874)]
            if final:
                fig,ax=plt.subplots(figsize=(10,max(3,0.6*len(final))));ys=np.arange(len(final))
                for j,(caption,shift,color) in enumerate([('B15',-.2,'#0072B2'),('B250',0,'#D55E00'),('B2000',.2,'#009E73')]):
                    values=np.array([r['groups']['dev']['mean'][j]*100 for _,r in final]);ci=np.array([r['groups']['dev']['ci95_percentile'][j] for _,r in final])*100
                    ax.errorbar(values,ys+shift,xerr=np.maximum(0,np.stack([values-ci[:,0],ci[:,1]-values])),fmt='o',label=caption,color=color,capsize=2)
                ax.set_yticks(ys,[r['dataset']+' / '+label(r['cell_id']) for _,r in final]);ax.axvline(0,color='gray',lw=1);ax.set_xlabel('Recovery change versus retained 2D control (percentage points)');ax.legend();ax.set_title('Fixed-fit family intervals; clean 1M references');fig.tight_layout();fig.savefig(figures/'primary-contrasts.svg');plt.close(fig);figure_links.append('[Paired quality changes](figures/primary-contrasts.svg)')
        if density:
            fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
            for ax,ds in zip(axes,['monet','openalex']):
                rows=sorted([r for _,r in density if r['dataset']==ds and r['reference_policy']=='clean'],key=lambda r:r['reference_rows'])
                for kind,style in [('baseline','o--'),('candidate','o-')]:
                    xx=[];yy=[]
                    for r in rows:
                        v=read(checked(r[kind]));xx.append(r['reference_rows']);yy.append(100*v['readouts']['current']['recall_uncertainty']['mean'][1])
                    if xx:ax.plot(xx,yy,style,label='2D' if kind=='baseline' else '3D')
                ax.set_xscale('log');ax.set_title(ds);ax.set_xlabel('Clean unseen reference population');ax.grid(alpha=.2)
                if rows:ax.legend()
            axes[0].set_ylabel('Source15 recovery within250 map neighbors (%)');fig.tight_layout();fig.savefig(figures/'density-range.svg');plt.close(fig);figure_links.append('[2D/3D population and resolution](figures/density-range.svg)')
    result_lines=[];events=[]
    for title,kind in [('Does native 3D extend a persistent map?', 'Native 3D'),('Can training selection improve unseen coverage?','Coverage selection'),('Does the negative window change the support story?','Negative window')]:
        rows=[(p,r) for p,r in contrasts if label(r['cell_id'])==kind]
        result_lines+=['## '+title,'']
        if not rows:result_lines+=['No completed paired scientific outcome yet. Pending or resource-limited work remains unresolved.',''];continue
        result_lines+=['| Space / successful updates | B15 change, pp [95% CI] | B250 | B2000 | Evidence |','|---|---|---|---|---|']
        for p,r in rows:
            ci=r['groups']['dev'];result_lines.append(f"| {r['dataset']} / {r['update']:,} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | [Full profile and regional changes]({p}) |")
            text=f"**{r['dataset']}, {r['update']:,} updates.** {learning(r)}"
            events.append((str(p),f"### {r['dataset']} — {kind}, {r['update']:,} updates\n\n**What did we test?** {kind} against its retained matched2D control. **What changed?** The prospectively registered intervention; source roles and evaluation remain fixed. **What did we learn?** {learning(r)} B15 change: {interval(ci,0)} percentage points; B250: {interval(ci,1)}; B2000: {interval(ci,2)}. **How certain?** Conditional2000 family-bootstrap intervals on the exposed development population, with one fit/stream per cell. **Unanswered:** Population range, poorly covered regions, work sensitivity and fit robustness. **Distinguishing observation:** "+('The same gain surviving dense fixed-frame evaluation and broader geometry would support a useful3D operating-range extension.' if kind=='Native 3D' else 'Regional gains with preserved common-region quality, or a matched longer-work/density comparison, would distinguish coverage or optimization benefit from a local tradeoff.')+f" [Full evidence]({p}).\n"))
        result_lines+=['']+[f"{r['dataset']} at {r['update']:,}: {learning(r)}" for _,r in rows]+['']
        if kind=='Coverage selection':result_lines+=['[Regional exposure diagnostic](coverage-exposure.md). Optimized support is1M, chosen using source-region metadata from a reserved4M training pool and inherited16384 calibration-center inputs. This is not an information-matched1M comparison. Fitted-family diagnostics are not all selected training points.','']
        if kind=='Negative window':result_lines+=['Both maps stop at323102 updates on the unchanged650874-update cosine schedule. This tests sampler sensitivity, not full-horizon convergence or the original medium2M/4M U3 experiment.','']
    result_lines+=['## How much detail survives population growth?','','[Existing 2D population and resolution table](operating-range.md).','','The same frozen3D coordinates are scored against increasing clean and serving reference tiers. Current nearest-neighbor targets and original1M targets remain separate. CPU density arithmetic is distinct from the primary CUDA path.','']
    if density:
        result_lines+=['| Space / population | References | B250 recovery, 2D → 3D | B250 change, pp [95% CI] | Original1M-target B250 change | Zero B15, 2D → 3D | Evidence |','|---|---|---|---|---|---|---|']
        for p,r in density:
            before,after=[read(checked(r[k]))['readouts']['current'] for k in ['baseline','candidate']]
            absolute=f"{100*before['recall_uncertainty']['mean'][1]:.3f}% → {100*after['recall_uncertainty']['mean'][1]:.3f}%"
            zero=f"{100*before['zero_recovery_fraction'][0]:.3f}% → {100*after['zero_recovery_fraction'][0]:.3f}%"
            result_lines.append(f"| {r['dataset']} / {r['reference_policy']} | {r['reference_rows']:,} | {absolute} | {interval(r['readouts']['current'],1)} | {interval(r['readouts']['fixed_1m_targets'],1)} | {zero} | [Full profiles]({p}) |")
            events.append((str(p),f"### {r['dataset']} — frozen map at {r['reference_rows']:,} {r['reference_policy']} references\n\n**Test:** Native3D minus matched2D at the same population. **Changed:** One display dimension; map remains frozen. **Learned:** B250 change {interval(r['readouts']['current'],1)} percentage points; original1M targets {interval(r['readouts']['fixed_1m_targets'],1)}. **Certainty:** Same1024 development queries, conditional family intervals. **Unanswered:** Other resolution scales and population/fit generality. **Distinguishing observation:** Whether fixed-target and current-target gains persist at the next density tier, with tails and broad geometry intact. [Evidence]({p}).\n"))
    else:result_lines+=['No completed new density contrast yet; retained2D density profiles remain the baseline.']
    geometry=[]
    for p in sorted((ROOT/'reports').glob('geometry-*.json')):
        r=read(p)
        if r.get('status')=='complete':geometry.append((p,r))
    result_lines+=['','## Does broad geometry survive, and is the frame stable?','','Primary projection requires exact canonical-batch order/content/singleton parity. Broad geometry uses the fixed16384-point alignment-check panel, with1024 queries and five neighborhood scales. This panel does not establish full-corpus broad fidelity. Two-dimensional changes also report movement after alignment fitted on a separate panel.','']
    for p,r in geometry:result_lines.append(f"- {r['dataset']} / {label(r['cell_id'])}: [QNX/RNX, trustworthiness, continuity and movement]({p}).")
    result_lines+=['','## Does network capacity change the useful3D range?','','[The separately registered global capacity/dimension comparison](capacity-dimension.md) adds width2048/native3D at4M support in both datasets. Retained controls complete the width/dimension factorial; matched successful updates, paired interactions, dense fixed-target controls and broad geometry stay separate from local-window results. [The full-population follow-up](capacity-full-corpus.md) extends the same models to the largest eligible clean and serving populations without another fit.','']
    result_lines+=['','## Can reusable local charts extend universality?','','The owner reopened local layouts. [Reusable atlas experiment](hierarchy-atlas-report.md), [seam and fallback study](seam-report.md), [complete insertion cost](insertion-performance.md), [3D detail with retained overview](native3d-detail.md), [overview-window charts](overview-charts.md), [larger fitted support and insertion index](native-support.md), [window coverage findings](hierarchy-window-report.md), [3D arrival-objective factorial](anchor-dimension.md), [chart translation seam diagnostic](frame-translations.md), [adjacent-window coverage ceilings](overlap-coverage.md), [fixed-atlas population stress](window-population.md), [3D detail in fixed overview windows](overview-detail-dimension.md), [four-million fixed-window results](window-four-million.md), [matched overlapping charts](overlap-geometry-arrival.md), [16 versus 64 windows](finer-atlas.md), [original DINO targets](pca-source.md), [larger support in fixed windows](local-support.md) and the [registered hierarchy/window extension](hierarchy-plan.md) for seam, insertion and end-to-end cost questions. Fixed feed-forward maps and local-chart contracts remain separate. This branch does not depend on a positive native3D, coverage or sampler result.','','## Validity, utility and promotion','','Validity gates and exact artifact identities precede dependent results. Mechanism claims stay within the registered intervention. Utility retains the full quality, tail, coverage, density, movement and cost profile. Promotion is not assessed. A failed useful-effect margin does not reject a technique family; an unadmitted comparison is unresolved.','']
    if (DOCS/'window-synthesis.md').exists():result_lines += ['## What have the window investigations changed?', '', (DOCS/'window-synthesis.md').read_text().split('\n',1)[1], '']
    (DOCS/'report.md').write_text('# Persistent2D/3D maps: evolving research report\n\nUpdated '+stamp+'.\n\n'+' · '.join(figure_links)+'\n\n'+'\n'.join(result_lines)+'\n')
    # Experiment pages retain all roles/tails rather than only the primary mean.
    expdir=DOCS/'experiments';expdir.mkdir(exist_ok=True)
    for p,r in contrasts:
        lines=[f"# {r['cell_id']} — {r['update']:,} updates",'',f"[Paired evidence]({p}) · [Before]({r['before']['path']}) · [After]({r['after']['path']})",'',learning(r),'', 'The linked endpoint profiles preserve six recovery budgets, tails, zero fractions, source coverage, distance excess, inverse budgets, source regions and density. Query-family intervals condition on these models; confirmation remains sealed.','',f"Validity: {r['validity']}",f"Mechanism: {r['mechanism']}",f"Utility: {r['utility']}",f"Promotion: {r['promotion']}"]
        (expdir/f"{r['cell_id']}-u{r['update']}.md").write_text('\n'.join(lines)+'\n')
    from . import hierarchy_reporting
    events.extend(hierarchy_reporting.refresh())
    from . import atlas_reporting
    events.extend(atlas_reporting.refresh())
    from . import seam_reporting
    events.extend(seam_reporting.refresh())
    from . import performance_reporting
    events.extend(performance_reporting.refresh())
    from . import detail_reporting
    events.extend(detail_reporting.refresh())
    from . import overview_charts_reporting
    events.extend(overview_charts_reporting.refresh())
    from . import support_reporting
    events.extend(support_reporting.refresh())
    from . import coverage_diagnostic_reporting
    events.extend(coverage_diagnostic_reporting.refresh())
    from . import taper_reporting
    events.extend(taper_reporting.refresh())
    from . import anchor_objective_reporting
    events.extend(anchor_objective_reporting.refresh())
    from . import anchor_dimension_reporting
    events.extend(anchor_dimension_reporting.refresh())
    from . import frame_translation_reporting
    events.extend(frame_translation_reporting.refresh())
    from . import overlap_coverage_reporting
    events.extend(overlap_coverage_reporting.refresh())
    from . import window_population_reporting
    events.extend(window_population_reporting.refresh())
    from . import overview_detail_dimension_reporting
    events.extend(overview_detail_dimension_reporting.refresh())
    from . import window_population_four_million_reporting
    events.extend(window_population_four_million_reporting.refresh())
    from . import overlap_ranking_reporting
    events.extend(overlap_ranking_reporting.refresh())
    from . import overlap_gain_loss_reporting
    events.extend(overlap_gain_loss_reporting.refresh())
    from . import overlap_context_reporting, window_rank_cost_reporting
    events.extend(overlap_context_reporting.refresh())
    events.extend(window_rank_cost_reporting.refresh())
    from . import overlap_geometry_arrival_reporting
    events.extend(overlap_geometry_arrival_reporting.refresh())
    from . import finer_atlas_reporting
    events.extend(finer_atlas_reporting.refresh())
    from . import pca_source_reporting
    events.extend(pca_source_reporting.refresh())
    from . import local_support_reporting
    events.extend(local_support_reporting.refresh())
    from . import chart_projector_reporting
    events.extend(chart_projector_reporting.refresh())
    from . import full_window_population_reporting,chart_projector_diagnostic_reporting
    events.extend(full_window_population_reporting.refresh())
    events.extend(chart_projector_diagnostic_reporting.refresh())
    from . import chart_capacity_work_reporting
    events.extend(chart_capacity_work_reporting.refresh())
    from . import finer_support_reporting
    events.extend(finer_support_reporting.refresh())
    from . import finer_exclusion_reporting
    events.extend(finer_exclusion_reporting.refresh())
    from . import finer_full_population_reporting
    events.extend(finer_full_population_reporting.refresh())
    from . import window_mechanism_reporting
    events.extend(window_mechanism_reporting.refresh())
    from . import chart_supervision_reporting
    events.extend(chart_supervision_reporting.refresh())
    from . import strong_window_lookup_reporting
    events.extend(strong_window_lookup_reporting.refresh())
    from . import hierarchical_frames_reporting
    events.extend(hierarchical_frames_reporting.refresh())
    from . import cross_parent_seams_reporting
    events.extend(cross_parent_seams_reporting.refresh())
    from . import local_affine_reporting
    events.extend(local_affine_reporting.refresh())
    from . import fitted_roundtrip_reporting
    events.extend(fitted_roundtrip_reporting.refresh())
    from . import locality_target_reporting
    events.extend(locality_target_reporting.refresh())
    from . import parent_group_offsets_reporting
    events.extend(parent_group_offsets_reporting.refresh())
    from . import locality_roundtrip_reporting, full_window_lookup_reporting
    events.extend(locality_roundtrip_reporting.refresh())
    events.extend(full_window_lookup_reporting.refresh())
    from . import chart_resolution_depth_reporting
    events.extend(chart_resolution_depth_reporting.refresh())
    from . import window_index_updates_reporting
    events.extend(window_index_updates_reporting.refresh())
    from . import chart_piecewise_reporting
    events.extend(chart_piecewise_reporting.refresh())
    from . import chart_population_reporting
    events.extend(chart_population_reporting.refresh())
    from . import chart_neighbor_objective_reporting
    events.extend(chart_neighbor_objective_reporting.refresh())
    from . import chart_objective_scale_reporting
    events.extend(chart_objective_scale_reporting.refresh())
    from . import chart_scaled_objective_reporting
    events.extend(chart_scaled_objective_reporting.refresh())
    from . import chart_boundary_paths_reporting
    events.extend(chart_boundary_paths_reporting.refresh())
    from . import global_window_bridge_reporting
    events.extend(global_window_bridge_reporting.refresh())
    from . import root_cutoff_diagnostic_reporting, tapered_root_reporting, root_routing_reporting
    events.extend(root_cutoff_diagnostic_reporting.refresh())
    events.extend(tapered_root_reporting.refresh())
    events.extend(root_routing_reporting.refresh())
    from . import global_window_full_reporting
    events.extend(global_window_full_reporting.refresh())
    from . import resident_windows_reporting
    events.extend(resident_windows_reporting.refresh())
    from . import operational_profile_reporting
    operational_profile_reporting.refresh()
    from . import capacity_dimension_reporting
    events.extend(capacity_dimension_reporting.refresh())
    from . import capacity_full_reporting
    events.extend(capacity_full_reporting.refresh())
    event_path=ROOT/'reports/learning-events.json';seen=read(event_path).get('events',[]) if event_path.exists() else [];new=[]
    for key,text in events:
        if key not in seen:new.append(text);seen.append(key)
    for spec,r in jobs:
        if r.get('status')=='failed':
            key='failed:'+spec['id']
            if key not in seen:
                new.append(f"### Execution failure — {spec['id']}\n\n**Test:** {spec['experiment_id']}. **Changed:** No scientific recipe or gate changed. **Learned:** Execution ended with `{r.get('reason')}`. **Certainty:** Operational receipt, not a scientific negative. **Unanswered:** The affected comparison. **Distinguishing observation:** Diagnose the failing stage and admit any bounded repair under a new identity. [Receipt]({ROOT/'jobs'/spec['id']/'receipt.json'}).\n");seen.append(key)
    if new:
        with (DOCS/'journal.md').open('a') as f:f.write('\n## '+stamp+'\n\n'+'\n'.join(new)+'\n')
    write(event_path,dict(updated_utc=stamp,events=seen))
    active_elapsed_gpu=sum(v.get('elapsed_seconds',0) for v in active if v['spec']['gpu'])
    resource_lines=[f"Closed-stage and preparation charges: **{totals[1]/3600:.3f}/24 GPU-stage hours; {totals[0]/3600:.3f}/240 CPU-core hours**. Observed GPU-stage occupancy including elapsed active work: {(totals[1]+active_elapsed_gpu)/3600:.3f} hours (active receipt is provisional). Including full running reservations: {reserved[1]/3600:.3f} GPU-stage hours and {reserved[0]/3600:.3f} CPU-core hours. Current physical allocation, including active scratch: **{campaign_disk_used(ROOT)/GIB:.3f}/6 GiB**.",f"Free space: `/data` {shutil.disk_usage('/data').free/GIB:.2f} GiB; `/data2` {shutil.disk_usage('/data2').free/GIB:.2f} GiB. Both floors60 GiB. Inherited first-batch cost:30.807 GPU-stage hours,122.959 charged CPU-core hours,16.040 GiB; upstream encoder/data costs remain inherited, not zero."]
    from .capacity_dimension import forecast as full_enrolled_forecast
    enrolled=full_enrolled_forecast([])
    resource_lines.insert(1,f"Including **every unfinished queued stage at its full bound**, total enrolled spending forecasts **{enrolled['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours** and **{enrolled['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours**, leaving the separate 8-hour CPU closeout reserve. This includes future work waiting on resource/dependency barriers, not only currently running jobs. These are reservations, not measured spending.")
    for filename,figure_title in [('window-population-density.svg','Fixed-window population growth'),('frame-translation-tradeoff.svg','Seam and quality tradeoff'),('finer-atlas-four-million.svg','16 versus 64 windows at four million'),('full-window-population.svg','Fixed charts at the full unseen populations'),('finer-support-four-million.svg','Support and window count'),('finer-full-population.svg','Finer windows at full population'),('parent-frames.svg','Parent and overview alignment tradeoff'),('cross-parent-seams-family-v2.svg','Within-parent and cross-parent seam tradeoff'),('local-insertion-compatibility.svg','Insertion quality and fitted-geometry compatibility'),('locality-fit-insertion-v2.svg','Locality targets at fitted and unseen points'),('parent-group-offsets-v2.svg','Cross-parent seams and overview disagreement'),('full-window-index-cost-v1.svg','Static window index costs at full populations')]:
        if (DOCS/'figures'/filename).exists():figure_links.append(f'[{figure_title}](figures/{filename})')
    for filename,title in [('chart-resolution-depth-v1.svg','Weighting and depth'),('chart-population-v2.svg','Learned charts under population growth'),('chart-scaled-objective-v1.svg','Training-calibrated ordering loss'),('chart-boundary-paths-v1.svg','Finite learned-head crossings'),('global-window-bridge-v1.svg','Matched global and window maps'),('root-cutoff-diagnostic-v1.svg','Root precision and cutoff mechanism'),('tapered-root-bulk-v2.svg','Root repair quality, movement and cost'),('global-window-full-v1.svg','Global and window maps at full populations')]:
        if (DOCS/'figures'/filename).exists():figure_links.append(f'[{title}](figures/{filename})')
    if (DOCS/'figures/resident-windows-v1.svg').exists():
        figure_links.append('[Resident lookup memory/cost tradeoff](figures/resident-windows-v1.svg)')
    (DOCS/'resource-accounting.md').write_text('# Resource accounting\n\nUpdated '+stamp+'\n\n'+'\n\n'.join(resource_lines)+f"\n\n[Limits]({CONTRACT}) · [Job receipts]({ROOT/'jobs'}) · [Preparation/controller charges]({ROOT/'accounting'}). Failure charges and target/graph/projection work count.\n")
    if (DOCS/'work-and-failures.md').exists():
        with (DOCS/'resource-accounting.md').open('a') as handle:
            handle.write('\n[Work by execution role, failed attempts, sampled device utilization and idle-period scope](work-and-failures.md). GPU-stage occupancy and measured device utilization are separate.\n')
    table=['| Stage | Status | Explanation |','|---|---|---|']
    for spec,r in jobs:table.append(f"| `{spec['id']}` | {r.get('status','waiting for dependencies')} | {(r.get('reason') or '').replace('|','/')} |")
    (DOCS/'execution.md').write_text('# Execution state\n\nUpdated '+stamp+'\n\n'+'\n'.join(table)+'\n')
    status='Closed' if closed else 'Active'
    navigation = [
        '| Scientific question | Reports |',
        '|---|---|',
        '| What have we learned, and what remains? | [Window synthesis](window-synthesis.md) · [Original-plan progress](plan-progress.md) · [Decision history](next-investigations-2026-10-30.md) · [Costed next-batch option](next-batch-proposal-2026-10-31.md) · [Architecture handoff](architecture-handoff-2026-10-31.md) |',
        '| How well do persistent global maps scale? | [2D operating ranges](operating-range.md) · [Global capacity/dimension](capacity-dimension.md) · [Wider 3D at full populations](capacity-full-corpus.md) · [Coverage and exposure](coverage-exposure.md) |',
        '| What changes with a reusable local map? | [Hierarchy extension](hierarchy-plan.md) · [Window coverage](hierarchy-window-report.md) · [Initial atlas](hierarchy-atlas-report.md) · [Overview windows](overview-charts.md) |',
        '| Do local maps survive population growth? | [One-million stress](window-population.md) · [Four-million results](window-four-million.md) · [Full clean populations](full-window-population.md) · [Finer maps at full population](finer-full-population.md) · [Matched global/window at1M](global-window-bridge.md) · [Matched full-population comparison](global-window-full.md) · [Selected examples](global-window-full-cases.html) |',
        '| Where does 3D help? | [Native 3D detail](native3d-detail.md) · [Placement factorial](anchor-dimension.md) · [3D detail in a 2D overview](overview-detail-dimension.md) |',
        '| What improves new-point placement? | [Global support/index](native-support.md) · [Fixed-anchor objectives](anchor-objective.md) · [Larger support in fixed windows](local-support.md) · [Source-local affine insertion](local-affine.md) · [Fitted-geometry reinsertion diagnosis](fitted-roundtrip.md) |',
        '| Does the training neighborhood limit detail? | [Native locality targets](locality-target.md) · [Fitted versus reinserted target diagnosis](locality-roundtrip.md) · [Registered radius and degree controls](locality-target-plan.md) |',
        '| Can learned charts reduce insertion cost? | [Initial regression](chart-projector.md) · [Neighborhood-error diagnosis](chart-projector-diagnostic.md) · [Width and training budget](chart-capacity-work.md) · [Broader supervision](chart-supervision.md) · [Resolution and depth controls](chart-resolution-depth.md) · [Internal function locality](chart-piecewise.md) · [Frozen learned charts at4M](chart-population.md) · [Direct neighbor ordering](chart-neighbor-objective.md) · [Loss-scale diagnosis](chart-objective-scale.md) · [Training-calibrated loss](chart-scaled-objective.md) |',
        '| How expensive is querying and updating a fixed window map? | [Strong-map static lookup through4M](strong-window-lookup.md) · [Full-population index costs](full-window-lookup.md) · [Adding points to the index](window-index-updates.md) · [Resident lookup memory/placement tradeoff](resident-windows.md) |',
        '| Why can the overview jump, and is a repair useful? | [Precision and cutoff mechanism](root-cutoff-diagnostic.md) · [Original bounded attempt](tapered-root-pipeline.md) · [Fixed bulk-cost continuation](tapered-root-bulk.md) · [Visibility versus ranking](root-routing-decomposition.md) |',
        '| Can overlap or finer windows recover missing detail? | [Adjacent coverage](overlap-coverage.md) · [Achieved overlap ranking](overlap-ranking.md) · [Coverage-to-ranking mechanism](overlap-gain-loss.md) · [Context geometry](overlap-context.md) · [Matched arrival controls](overlap-geometry-arrival.md) · [Finer windows](finer-atlas.md) · [Support interaction](finer-support.md) · [Finer-window exclusion](finer-exclusion.md) · [Visibility, anchors and geometry](window-mechanism.md) |',
        '| How do seams, movement and costs trade off? | [Seam/fallback study](seam-report.md) · [Shared-frame taper](seam-taper.md) · [Chart translations](frame-translations.md) · [Parent-aligned 3D frames](parent-frames.md) · [Cross-parent seams](cross-parent-seams.md) · [Whole-parent translations](parent-group-offsets.md) · [Finite boundary crossings](chart-boundary-paths.md) · [Complete insertion cost](insertion-performance.md) |',
        '| How sensitive are results to source representation? | [Original DINO targets](pca-source.md) |',
        '| Which artifacts remain available? | [Storage tradeoffs](storage-retirement.md) · [Completed wide cache](completed-wide-cache-retirement.md) · [Predecessor caches](predecessor-cache-retirement.md) · [Closed chart caches](closed-chart-retirement.md) |',
    ]
    (DOCS/'README.md').write_text(
        f"# Universality: fixed maps and hierarchy — 36-hour batch\n\n**{status}.** October 29 at 5:13 p.m. to October 31 at 5:13 a.m. Eastern (09:13UTC). The owner extended the original start to 36 hours; preparation counts. Updated {stamp}.\n\n"
        '[Daily brief](daily-brief-2026-10-31.md) · [Research report](report.md) · [Hypotheses and follow-ups](register.md) · [Learning journal](journal.md) · [Resource accounting](resource-accounting.md) · [Execution state](execution.md) · [Completion requirements](completion-readiness.md) · [Parent campaign](../README.md)\n\n'
        +'\n'.join(navigation)+'\n\n'+' · '.join(figure_links)+'\n\n'+'\n\n'.join(resource_lines)
        +f"\n\nCompleted neural paired primary profiles: {len(contrasts)}. Completed paired density profiles: {len(density)}. Broad-geometry comparisons: {len(geometry)}. All are exploratory, with protected confirmation closed.\n")
    from zoneinfo import ZoneInfo
    day=datetime.now(ZoneInfo('America/New_York')).date().isoformat()
    local_stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%B %d, %I:%M %p %Z')
    failed=[spec['id'] for spec,r in jobs if r.get('status')=='failed']
    digest=['# Daily digest — '+day,'',f'Updated {local_stamp}. Batch {status.lower()}.','',
        f"Closed/preparation charges: **{totals[1]/3600:.3f}/24 GPU-stage hours, {totals[0]/3600:.3f}/240 CPU-core hours**. Current storage **{campaign_disk_used(ROOT)/GIB:.3f}/6 GiB**. Active work adds provisional charges; [accounting](resource-accounting.md) separates inherited costs, actual spending and full reservations.",'',
        'The objective remains useful persistent 2D/3D maps for larger unseen populations. The fixed overview and reusable local charts have separate quality and serving contracts. [Scientific synthesis](window-synthesis.md) · [Original-plan coverage](plan-progress.md).','',
        'Changed conclusions and useful tradeoffs:','',
        '- **Population growth:** full clean populations now have exact fixed-map comparisons in 16 and 64 windows. Native3D and denser anchors help, but most fine detail remains unrecovered. More windows do not establish a tight-detail benefit; coverage losses remain. [Full-population evidence](full-window-population.md) · [Partition controls](finer-full-population.md).',
        '- **Visibility versus geometry:** exact sequential controls separate broad boundary-exclusion losses, tight anchor-restriction losses and smaller positive fitted-geometry effects. [Mechanism report](window-mechanism.md).',
        '- **Learning the placement function:** broader supervision reduces query error and improves retrieval, but all teacher-preservation guards still fail. Affine source reconstruction also fails the map-quality comparison, including fitted-point diagnostics. These specific recipes do not reject learned local maps. [Supervision](chart-supervision.md) · [Affine](local-affine.md) · [Fitted-point diagnosis](fitted-roundtrip.md).']
    if all((ROOT/'hierarchy'/ds/'locality-roundtrip-v1/contrasts.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Training targets:** broader and capped-radius targets lose fine detail already at fitted training positions, roughly 3–5 pp B15. Reinsertion does not establish an additional worsening gap. On separate unseen 4M populations, B250 also declines. [Target tradeoff](locality-target.md) · [Matched training diagnosis](locality-roundtrip.md).')
    if all((ROOT/'hierarchy'/ds/'parent-group-offsets-v1/seams.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Seams:** shared parent-group translations cut cross-parent fine discrepancies about 73%/85% in OpenAlex/MONET, while owner/overview disagreement rises about 0.215→0.680/0.277→0.697 overview RMS. They preserve within-parent geometry, but do not provide a seamless global hierarchy. [Frame tradeoff](parent-group-offsets.md).')
    full_lookup=[]
    for ds in ('openalex','monet'):
        p=ROOT/'hierarchy'/ds/'full-window-lookup-v1/lookup.json'
        if p.exists() and read(p).get('scientific_status')=='complete':full_lookup.append(ds)
    if len(full_lookup)==2:
        digest.append('- **Serving:** the full-population static index test is complete in both datasets, with exact old coordinate hashes and all 64 owner dense oracles. Warm lookup, index construction, memory and charged coordinate reconstruction are reported separately. [Full cost profile](full-window-lookup.md).')
    else:
        digest.append('- **Serving:** four-million coordinate lookup is fast on this host; full 6.28M/69.72M index cost is now registered and running. Completed datasets: '+(', '.join(full_lookup) or 'none yet')+'. It reconstructs the old geometry exactly and charges that dependency; this is separate from new-point insertion. [Live costs](full-window-lookup.md).')
    if (ROOT/'registrations/operations-chart-resolution-depth-admission-v1.json').exists():
        state=('complete; validity and each registered comparison are reported separately' if all((ROOT/'hierarchy'/ds/'chart-resolution-depth-v1/contrasts.json').exists() for ds in ('openalex','monet')) else 'registered and executing') if (ROOT/'registrations/hierarchy-chart-resolution-depth-v1.json').exists() else 'prepared, awaiting a fresh forecast after actual serving-stage closure'
        digest.append('- **Learned-map controls:** resolution-weighted error and a nearly matched-parameter deeper function are '+state+'. Depth improves recovery in both datasets but does not preserve the native teacher. Radius weighting improves dense-region coordinate precision while hurting sparse regions and overall recovery. [Complete profiles and figure](chart-resolution-depth.md).')
    if all((ROOT/'hierarchy'/ds/'chart-piecewise-v1/contrasts.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Function locality:** four smaller functions inside each unchanged visible chart lose broader recovery in both datasets and add internal disagreement. This tests one nearly fixed-parameter allocation; it does not reject piecewise maps as a family. [Quality, seams and cost](chart-piecewise.md).')
    if all((ROOT/'hierarchy'/ds/'chart-population-v1/contrasts.json').exists() for ds in ('openalex','monet')):
        digest.append('- **More unseen points:** at4M, depth retains a broad-recovery advantage in both datasets; its tight gain becomes unresolved in OpenAlex and remains positive in MONET. Every original1M coordinate stays exact. Fixed-target profiles isolate competition from replacement of source neighbors. [Full comparison and figure](chart-population.md).')
    if all((ROOT/'hierarchy'/ds/'chart-objective-scale-v1/diagnostic.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Direct ordering loss:** the first recipe lowers training-pair error but harms unseen quality and contracts the charts. A bounded diagnostic shows that its0.01scale prefers constant output over H25 in all16parents of both datasets. Uniform contraction cannot by itself explain the quality loss; additional geometry changes matter. [Original result](chart-neighbor-objective.md) · [Loss-scale diagnosis](chart-objective-scale.md).')
    if all((ROOT/'hierarchy'/ds/'chart-scaled-objective-v1/contrasts.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Loss-scale correction:** one training-only calibrated coefficient recovers much of the original ordering loss’s damage, but broader recovery still falls below H25 in both datasets. Scale was part of the failure, not a complete repair. [Bounded correction](chart-scaled-objective.md).')
    if all((ROOT/'hierarchy'/ds/'chart-boundary-paths-v1/analysis.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Actual internal crossings:** 30/32 OpenAlex and31/32 MONET synthetic paths narrow to about1e-8 input distance while piecewise output jumps persist. Identical-midpoint head comparisons isolate learned function mismatch. Root-anchor jumps are a separate diagnostic question. [Finite traces and figure](chart-boundary-paths.md).')
    if all((ROOT/'hierarchy'/ds/'global-window-bridge-v1/contrasts.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Matched global/local tradeoff:** on exactly the same1M queries, targets and references, native windows offer modest tight-detail gains and lose about12–24pp B2000 versus the wide global3D map. Most broad loss comes from visibility restriction. Keep the global map as the main baseline; local detail needs a coverage-aware justification. This is not a matched full-population claim. [Paired comparison](global-window-bridge.md).')
    if all((ROOT/'hierarchy'/ds/'root-cutoff-diagnostic-v1/analysis.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Overview seam mechanism:** higher precision moves the router threshold but leaves median root jumps of0.050/0.077 on re-located finite paths. Zeroing the last anchor weight removes the measured jump at public precision, while changing ownership. This explains a separate root effect; learned-head disagreement remains. [Precision and cutoff controls](root-cutoff-diagnostic.md).')
    if (ROOT/'registrations/hierarchy-tapered-root-bulk-v1.json').exists():
        digest.append('- **Cost-gated continuation:** H47 stopped at its original cost gates before quality outcomes. H48 qualified fixed20k stream batches and completed the same map within the unchanged1800s bound. The original failed cost forecast remains recorded separately. [Original attempt](tapered-root-pipeline.md) · [Bulk continuation](tapered-root-bulk.md).')
    if all((ROOT/'hierarchy'/ds/'root-routing-decomposition-v1/analysis.json').exists() for ds in ('openalex','monet')):
        digest.append('- **Root-repair result:** all four H48 cells complete. At64windows, B2000 improves2.064pp OpenAlex /3.079pp MONET; tight effects and zero-recovery safeguards remain unresolved. H49 shows broad gains mainly arise from newly visible source neighbors exceeding removed-neighbor losses. Tight common-target ranking losses offset much of that benefit. [Quality, movement and costs](tapered-root-bulk.md) · [Exact decomposition](root-routing-decomposition.md).')
    if (ROOT/'audits/hierarchy-global-window-full-completed-review-v1.json').exists():
        digest.append('- **Population changes the global/window tradeoff:** at full population, native16/64 improve tight recovery in both datasets. OpenAlex still loses7.74/14.13pp B2000 versus global3D. MONET improves B250 by2.53/2.12pp while B2000 differences are unresolved. No complete combined utility guard passes. A one-million result therefore does not settle the full-population tradeoff. [Matched full comparison](global-window-full.md) · [Selected query examples](global-window-full-cases.html).')
    if (ROOT/'audits/hierarchy-resident-windows-completed-review-v1.json').exists():
        digest.append('- **Same-map placement cost:** resident exact lookup passes every1Mreference/5120query identity check in both datasets and root versions. Whole singleton medians fall53–64→9–10ms OpenAlex and152–161→99–100ms MONET with1.694GiB lookup payload for root plus both layouts. Source/PCA dominates remaining MONET singleton cost. Three ordered observations establish a descriptive memory/cost tradeoff, not production tails. [Quality-preserving implementation and raw timings](resident-windows.md).')
    if (DOCS/'window-index-updates-plan.md').exists():
        state='complete' if all((ROOT/'hierarchy'/ds/'window-index-updates-v1/updates.json').exists() for ds in ('openalex','monet')) else 'admitted and executing' if (ROOT/'registrations/hierarchy-window-index-updates-v1.json').exists() else 'prepared, awaiting storage admission'
        digest.append('- **Small arrival updates:** exact buffered versus rebuilt indices with own-ID exclusion are '+state+'. The fixed1M base and up to512 preplaced arrivals isolate index maintenance from placement and quality. [Update contract and results](window-index-updates.md).')
    digest += ['', '**Corrections and failures:** H30’s selected family labels were repaired under a separate CPU registration. Point measurements, means, tails and eligibility are unchanged; corrected intervals supersede the original bootstrap ordering. Earlier execution failures remain charged and do not count as scientific negatives. '+f'{len(failed)} historical failed stages have retained receipts. [Correction](cross-parent-seams.md) · [Execution history](execution.md).','',
        '**Next:** all admitted numerical stages are terminal. Consolidate the question reports, verify retained evidence and cost the identifiable shared-hierarchy and remaining global controls for the scheduled check-in. No automatic sweep, replication or extension is scheduled. The latest fit cutoff is1:13a.m., numerical cutoff4:13a.m., and check-in5:13a.m. Eastern on October31. [Decisions and forecasts](next-investigations-2026-10-30.md).' if not closed else 'The batch is closed. Review the question reports and costed proposals before scheduling another batch.','',
        '[Stable entry](README.md) · [Learning journal](journal.md) · [Review brief](daily-brief-2026-10-30.md)']
    if day=='2026-10-31' and (ROOT/'audits/hierarchy-resident-windows-completed-review-v1.json').exists():
        digest=['# Daily digest — '+day,'',f'Updated {local_stamp}. Batch {status.lower()}.','',
            f'Charged spending: **{totals[1]/3600:.3f}/24 GPU-stage hours, {totals[0]/3600:.3f}/240 CPU-core hours, {campaign_disk_used(ROOT)/GIB:.3f}/6 GiB**. All admitted numerical stages are terminal. Preparation allowances and inherited costs are identified in the [resource ledger](resource-accounting.md).','',
            '- **Changed conclusion:** the matched global/window tradeoff depends on population. At full OpenAlex, windows retain a broad penalty; at full MONET, they improve tight/mid-budget recovery and B2000 differences are unresolved. No complete combined utility guard passes. [Matched population evidence](global-window-full.md).',
            '- **Mechanism:** root taper improves broad recovery mainly by making new source neighbors visible. Tight ranking losses offset part of that benefit, and zero-recovery safeguards remain unresolved. Routing and version movement change. Learned-head mismatch remains a separate seam problem. [Repair](tapered-root-bulk.md) · [Target accounting](root-routing-decomposition.md).',
            '- **Useful cost tradeoff:** resident exact lookup preserves all tested coordinates. Singleton medians fall to 9–10 ms OpenAlex and 99–100 ms MONET, with 1.694 GiB lookup tensor payload for the root plus both window layouts. Cold loading and source/PCA remain material. [Raw timing ranges and memory](resident-windows.md).',
            '- **Failure kept in scope:** H47 stopped at its original cost gates before quality outcomes. H48 admitted a different, fixed bulk-cost diagnostic under the same wall bound. The failed gate is not retrospectively changed or treated as rejection of root taper. [Attempt history](tapered-root-pipeline.md).','',
            ('The batch is closed. No next batch is authorized.' if closed else 'Evidence review and documentation continue through the scheduled 5:13 a.m. Eastern check-in; no new numerical work is enrolled.'),
            'The [costed continuation option](next-batch-proposal-2026-10-31.md) balances missing global support controls, genuinely shared learned scales and larger-population root stress. Reconcile it with the [architecture portfolio handoff](architecture-handoff-2026-10-31.md) before choosing the next batch. Confirmation and predecessor reserves remain closed; replication remains deferred.','',
            '[Daily brief](daily-brief-2026-10-31.md) · [Scientific synthesis](window-synthesis.md) · [Original-plan omissions](plan-progress.md) · [Learning journal](journal.md).','']
    (DOCS/f'digest-{day}.md').write_text('\n'.join(digest)+'\n')
    write(ROOT/'reports/research-summary-live.json',dict(updated_utc=stamp,closed=closed,primary_contrasts=[bind(p) for p,_ in contrasts],density_contrasts=[bind(p) for p,_ in density],geometry=[bind(p) for p,_ in geometry],charges=totals,with_running_reservations=reserved,failed_stages=failed))
    usage=resource.getrusage(resource.RUSAGE_SELF);charge=ROOT/'accounting/report.json';old=read(charge).get('cpu_seconds',0) if charge.exists() else 0
    write(charge,dict(id='durable-report',category='preparation',card='shared',cpu_seconds=old+usage.ru_utime+usage.ru_stime-initial.ru_utime-initial.ru_stime+.1,gpu_stage_seconds=0,updated_utc=stamp))
    if closed:
        closure=read(ROOT/'reports/batch2-closeout-v1.json');proof=read(checked(closure['artifact_audit']));final=expenditure(ROOT)['all']
        summary=['# Second-batch check-in','',
            f'**The approved 36-hour batch is closed.** Closure receipt: {closure["completed_utc"]}. No further work or next batch is authorized. The original research plan is partially investigated, not completed.','',
            f'Charged spending through this final report: **{final[1]/3600:.3f}/24 GPU-stage hours**, **{final[0]/3600:.3f}/240 CPU-core hours**, and **{campaign_disk_used(ROOT)/GIB:.3f}/6GiB** allocated. CPU charges include explicit conservative preparation/closeout allowances; inherited work is separate. [Full accounting](resource-accounting.md).','',
            f'Final artifact audit: **{proof["status"]}**, {proof["job_specs"]:,} historical job specifications and {proof["bindings_checked"]:,} binding checks, with {proof["declared_unavailable_bindings"]} explicitly unavailable retired identities. These are execution/audit counts, not independent scientific experiments. [Audit]({ROOT/"reports/final-artifact-audit-v1.json"}) · [Closure receipt]({ROOT/"reports/batch2-closeout-v1.json"}).','',
            f'Another **{sum(r.get("status")=="retired_before_execution" for _,r in jobs)} specifications were retired before execution**. They remain in the execution history and are excluded from completed/failed attempt counts. [Execution history](execution.md).','',
            'The strongest findings:','',
            '- Width, native 3D and denser insertion support help, while tight-neighbor recovery still falls severely as unseen populations grow. Fixed coordinates alone do not certify useful resolution.',
            '- Global/window tradeoffs depend on dataset and population. OpenAlex retains a broad window penalty at full population. MONET gains tight/mid-budget recovery and has unresolved broad differences. [Matched comparison](global-window-full.md).',
            '- Root-anchor cutoff and learned-head mismatch are distinct seam mechanisms. Root taper helps broad recovery mainly through target visibility, with unresolved tight effects and tail safeguards. [Mechanism and quality](tapered-root-bulk.md) · [Target accounting](root-routing-decomposition.md).',
            '- Resident exact source lookup preserves every tested coordinate while lowering observed insertion cost, at a measured memory cost. It does not fix map quality or establish production tails. [Cost/identity evidence](resident-windows.md).',
            '- Deeper learned functions improve recovery but fail native-teacher preservation. Correcting one ordering-loss scale repairs part of its damage; other objectives and genuine scale sharing remain open. [Learned-map evidence](chart-population.md) · [Loss continuation](chart-scaled-objective.md).','',
            'The [costed continuation option](next-batch-proposal-2026-10-31.md) balances missing global 2M controls, two learned detail levels that share parameters, and larger-population root stress. Its initial reservation is 18.156 GPU-stage hours before reserve. It must be reconciled with the separate [architecture portfolio](architecture-handoff-2026-10-31.md) before selecting the next batch. Nothing starts automatically.','',
            '[Scientific synthesis](window-synthesis.md) · [Original-plan coverage and omissions](plan-progress.md) · [Hypothesis dispositions](register.md) · [Dated learning journal](journal.md) · [Daily brief](daily-brief-2026-10-31.md) · [Completion requirements](completion-readiness.md).','']
        (DOCS/'check-in.md').write_text('\n'.join(summary))
        entry=DOCS.parent/'README.md';content=entry.read_text()
        content=content.replace('**Second batch active through October 31, 5:13 a.m. Eastern.**','**Second batch closed October 31 at the scheduled 5:13 a.m. Eastern check-in.**')
        if '[Second-batch check-in](batch2/check-in.md)' not in content:
            content=content.replace('[Current scientific synthesis](batch2/window-synthesis.md)','[Second-batch check-in](batch2/check-in.md) · [Current scientific synthesis](batch2/window-synthesis.md)',1)
        entry.write_text(content)

if __name__=='__main__':refresh()
