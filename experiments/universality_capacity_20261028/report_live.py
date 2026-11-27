"""Durable question-based progress report, figures, journal and daily digest."""
from .common import *
from .scheduler import charged_cpu_seconds,campaign_disk_used
import csv,io,resource,time,shutil
import numpy as np


def link(path):return f'[{Path(path).name}]({path})'


def collect():
    fits={p.parent.name:(p,read(p)) for p in (SECONDARY/'fits').glob('*/fit.json') if read(p).get('status')=='complete'}
    scores={}
    for directory in ['scores','dimension-scores','large-scores']:
        for p in (ROOT/directory).glob('*.json'):
            v=read(p)
            if v.get('status')=='complete':scores[directory+'/'+p.stem]=(p,v)
    graphs={p.name:(p,read(p)) for p in (ROOT/'reports').glob('graph-locality-*-v1.json')}
    return fits,scores,graphs


def resource_summary():
    cpu=gpu=0.;counts={}
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        r=read(p);cpu+=charged_cpu_seconds(r,p.parent);gpu+=r.get('gpu_stage_seconds',0);counts[r['status']]=counts.get(r['status'],0)+1
    for p in (ROOT/'accounting').glob('*.json'):
        r=read(p);cpu+=r.get('cpu_seconds',0);gpu+=r.get('gpu_stage_seconds',0)
    return dict(closed_or_accounted_cpu_core_hours=cpu/3600,closed_or_accounted_gpu_stage_hours=gpu/3600,
        terminal_job_counts=counts,retained_gib=campaign_disk_used(ROOT)/GIB,
        free_gib={p:shutil.disk_usage(p).free/GIB for p in ['/data','/data2']},
        outstanding=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else None)


def curve_records():
    records={}
    for folder in (SECONDARY/'fits').glob('*'):
        values=[read(p) for p in sorted((folder/'curves').glob('u*.json'))]
        if values:records[folder.name]=sorted(values,key=lambda v:v['successful_updates'])
    return records


def plot_curves(records,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    for metric,title,ylabel in [('mean_relation_error','Calibration relation error','Balanced positive / negative diagnostic loss'),
                               ('mean_recall','Calibration recovery at 15 candidates','Recall (%) within the 16,384-record panel')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
        for ax,ds in zip(axes,['openalex','monet']):
            for name,values in records.items():
                if not name.startswith(ds+'-'):continue
                x=[v['successful_updates']/1000 for v in values]
                y=[v['panels']['calibration'][metric] for v in values]
                if metric=='mean_recall':y=[v[0]*100 for v in y]
                ax.plot(x,y,marker='o',markersize=3,label=name[len(ds)+1:])
            ax.set_title('OpenAlex' if ds=='openalex' else 'MONET');ax.set_xlabel('Successful optimizer updates (thousands)');ax.set_ylabel(ylabel)
            ax.grid(alpha=.2);ax.axvline(650.874,color='0.7',linestyle=':',linewidth=.8)
            if ax.lines and len(ax.lines)>1:ax.legend(fontsize=7)
        fig.suptitle(title+' — diagnostics, not 1M-reference development results')
        fig.savefig(output/f'learning-{metric}.svg');plt.close(fig)


def refresh():
    started=time.monotonic();usage=resource.getrusage(resource.RUSAGE_SELF);cpu0=usage.ru_utime+usage.ru_stime
    from . import window_fits
    window_fits.maybe_open()
    DOCS.mkdir(parents=True,exist_ok=True);figdir=DOCS/'figures';figdir.mkdir(exist_ok=True)
    fits,scores,graphs=collect();curves=curve_records();cost=resource_summary();stamp=now();contract=read(ROOT/'campaign.json')
    source_signature=hashlib.sha256(json.dumps({k:[v['successful_updates'] for v in vs] for k,vs in curves.items()},sort_keys=True).encode()).hexdigest()
    statepath=ROOT/'report-state.json';previous=read(statepath) if statepath.exists() else {}
    if source_signature!=previous.get('curve_signature') and curves:plot_curves(curves,figdir)
    text=['# What model capacity supports','',f'Updated {stamp}. The first batch ends October 29 at **9:03 a.m. Eastern / 13:03 UTC**. This is progress on the plan, not a declaration that the plan is complete.','',
        '[Entry](README.md) · [Register](register.md) · [Journal](journal.md) · [Daily digests](daily-digests.md) · [Operations](operations.md) · [Capacity table](capacity-table.csv)','',
        '## Population generalization','',
        'Complete family/exact-vector closure leaves 18,333,003 eligible OpenAlex records and 92,780,147 MONET records. New gradient, calibration, development, alignment and sealed-confirmation roles were frozen before fits. The clean reference ladder excludes the full possible training-family union; the serving ladder permits training members. Query means are conditional on these eligible finite-population frames. The inherited MONET PCA fit remains an upstream exposure.','',
        '| Space | Largest clean reference population | Largest serving population |','|---|---:|---:|','| OpenAlex | 6,275,644 | 18,275,644 |','| MONET | 69,722,800 | 92,722,800 |','',
        'These counts do not certify the unavailable rest of OpenAlex or the excluded parts of MONET. Previous fresh numerical outcomes and reserve remain closed.','',
        '## Capacity and optimization','',
        'The initial 2D roster has eight full common-horizon fits: 1M/4M support × widths 1024/2048 in each space. Each targets 650,874 successful updates and preserves Wshort (323,102), support-specific dose checkpoints and 10/25/50/75/100% diagnostics. Two width-4096 matched Wshort checkpoints are admitted after a measured remaining-resource forecast; they are unfinished long-horizon endpoints. Two additional small-body 4M fits change the native output from 2D to 16D.','',
        f'**Completed neural stages: {len(fits)}.** A stage completion and a scientific long-horizon completion are distinct.','',
        '| Model / support | Successful updates | Horizon status | Fit minutes | Last-quarter calibration signal |','|---|---:|---|---:|---|']
    for name,(p,f) in sorted(fits.items()):
        cv=curves.get(name,[]);last='Not available'
        if f['successful_updates']==650874:
            earlier=next((v for v in cv if v['successful_updates']==488156),None);end=next((v for v in cv if v['successful_updates']==650874),None)
            if earlier and end:
                a=earlier['panels']['calibration'];b=end['panels']['calibration'];gain=(a['mean_relation_error']-b['mean_relation_error'])/max(a['mean_relation_error'],1e-30);dr=b['mean_recall'][0]-a['mean_recall'][0]
                unfinished=gain>.01 or dr>.001
                last=f'Loss improvement {gain*100:.2f}%; B15 change {dr*100:+.3f} pp. '+('Optimization potentially unfinished.' if unfinished else 'Registered continuing-improvement trigger not met; no convergence proof.')
        text.append(f"| {name} | {f['successful_updates']:,} | {f['scientific_horizon_status']} | {f['fit_seconds']/60:.1f} | {last} |")
    if not fits:text.append('| Pending full fits | — | Active execution | — | No endpoint conclusion |')
    if curves:text+=['','![Calibration relation learning curves](figures/learning-mean_relation_error.svg)','![Calibration recovery learning curves](figures/learning-mean_recall.svg)','',
        'These fixed 16,384-record panels diagnose optimization. Their B15 values are not the 1M-reference development metric. Early checkpoints do not establish a plateau. The instrumented uninterrupted and resumed paths passed bitwise optimizer/sampler/RNG/weight checks.']
    text+=['','## Utility on identical reference populations','',
        'The table below uses only completed long-horizon models, the fixed 4,096-query dev role and clean 1M references. Every source report retains all six budgets, full boundary ties, inverse budgets, lower tails, zero recovery, coverage, distance excess, source cohorts and cost. The intervals describe fixed-fit query uncertainty; draw and fit variation are not estimated.','',
        '| Space | Support | Width | Native dimension | B15 (%) | B250 (%) | B2000 (%) | B15 family interval (%) |','|---|---:|---:|---:|---:|---:|---:|---|']
    table=[];capacity=[]
    from . import capacity_enrichment
    for key,(p,s) in sorted(scores.items()):
        identity=capacity_enrichment.endpoint(s)
        for population,g in s['groups'].items():
            budgets=g['budgets'];r15=budgets['B15']['mean_recall'];r250=budgets['B250']['mean_recall'];r2000=budgets['B2000']['mean_recall'];ci=g['recall_uncertainty']['ci95_percentile'][0]
            capacity.append(dict(dataset=s['dataset'],training_rows=s['training_n'],width=s['width'],native_dimension=s.get('dimension',2),updates=s['update'],reference_policy=s['reference_policy'],reference_rows=s['reference_rows'],query_role=population,queries=g['queries'],B15=r15,B250=r250,B2000=r2000,B15_ci_low=ci[0],B15_ci_high=ci[1],zero_B15=g['zero_recovery_fraction'][0],p95_source_excess=g['distance_excess_top15']['p95'],source_report=str(p),promotion='not_assessed',**identity,**capacity_enrichment.quality(g)))
            if population=='dev' and s['update']==650874 and s['reference_policy']=='clean' and s['reference_rows']==1000000:
                table.append(f"| {s['dataset']} | {s['training_n']:,} | {s['width']} | {s.get('dimension',2)} | {r15*100:.3f} | {r250*100:.3f} | {r2000*100:.3f} | [{ci[0]*100:.3f}, {ci[1]*100:.3f}] |")
    text+=table or ['| Pending independent scoring | — | — | — | — | — | — | — |']
    if capacity:
        with (DOCS/'capacity-table.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(capacity[0]));writer.writeheader();writer.writerows(capacity)
    text+=['','## Graph locality and coverage','',
        'Increasing support changes the positive neighborhoods as well as the number of examples. The following diagnostic holds the first one million anchor identities fixed and compares their independently qualified 1M/4M graphs. Exhaustive 256-query audits give mean source-neighbor recall of 99.64–99.97% across the four graphs.','',
        '| Space | Mean radius at 1M | Mean radius at 4M | Original neighbor set retained |','|---|---:|---:|---:|']
    for _,(p,g) in sorted(graphs.items()):text.append(f"| {g['dataset']} | {g['mean_paired_radius_1m']:.5f} | {g['mean_paired_radius_4m']:.5f} | {g['mean_neighbor_overlap']*100:.2f}% |")
    text+=['','The measured radii are cosine distances to the 15th neighbor. About three quarters of the original neighbors are replaced at 4M, so raw training-loss changes cannot be read solely as capacity changes. Fixed relational panels, successful-update clocks, actual endpoint exposure counts and future sampler controls address this distinction.','',
        'Sixty-four source regions are defined from calibration vectors alone. They are geometric strata, not semantic labels; coarse region coverage cannot certify coverage of rare meaningful groups. Region-balanced quality and actual positive/negative exposure remain separate from natural-population averages.','',
        '## Output dimension and teacher independence','',
        'The new 16D control uses the same 4M support, source graph, width-1024 body and long optimization schedule as its 2D comparison. Its output head adds 14,350 parameters (about 0.405%). Native retrieval is evaluated directly; a 16D gain will not be called a usable 2D display. The d3/d8 ladder and learnability-floor comparisons remain open.','',
        '## Density robustness','',
        'The 1M/4M primary profiles use qualified exhaustive CUDA FP32 source truth. A separate CPU FP64 backend is admitted for the full frozen clean/serving ladders; it recomputes every tier consistently, including 1M/4M, and requires independent full-reference scalar witnesses. Overlap differences must be quantified before the two arithmetic contracts are compared. Both full source scans are complete. Cost-admitted CPU projection and exact dual-target scoring now run alongside training; completed profiles are in the detailed density report.','',
        '## Draw interchangeability and geometric reproducibility','',
        'The historical similar means do not establish interchangeable geometry: retained normalized RMS residuals are 68–89% in MiniLM and 62–65% in CLIP. New alignment-fit and independent alignment-check roles are fixed. Full A/B/C × seed blocks and matched error/neighbor agreement are still required. One stream and seed do not support a universality claim. CPU UMAP anchors preserve actual optimizer initialization; insertion and complete serving state are separate from their fitted layouts.','',
        '## Distribution transfer and operational reliability','',
        'Fixed-size withheld-group replacements, a third-space transfer and actual fallback evaluation remain open. Fixed-recipe calibration-only abstention predictors are admitted for all eight initial models, with heldout dev risk/coverage curves. Map-only latency and weight bytes will not be described as full raw-input serving cost. MONET includes a frozen PCA transform and source-read cost.','',
        '## Validity and decisions','',
        'Validity gates cover family roles, exact source bytes, graph fidelity, numerical observation/resumption and source/map rank ties. Mechanism findings, application utility and promotion are reported separately. **Promotion is not assessed.** An unfinished run or failed engineering stage is not rejection of a technique family. Registered usefulness/retention margins are unchanged; development observations remain separate from sealed confirmation.','',
        '## Resources and next work','',
        f"Closed stages and recorded overhead: {cost['closed_or_accounted_gpu_stage_hours']:.3f} GPU-stage hours and {cost['closed_or_accounted_cpu_core_hours']:.3f} CPU-core hours. Active jobs hold additional reservations in [operations](operations.md). Retained storage: {cost['retained_gib']:.3f}/20 GiB; free /data {cost['free_gib']['/data']:.2f} GiB and /data2 {cost['free_gib']['/data2']:.2f} GiB. Ceilings are 34 GPU-stage hours, 864 CPU-core hours and the fixed 36-hour deadline.",'',
        'Complete and score the admitted long fits, large-width Wshort probes, native16D controls and full-density profiles. The UMAP reusable-insertion baseline, paired geometry, calibration-only reliability and original-DINO/arithmetic audits have separate bounded jobs. Larger comparisons need explicit cost forecasts. The next-batch proposal will name remaining uncertainty, discriminating observations and costs. Full-plan incompleteness is tracked in [open questions](open-questions.md).']
    (DOCS/'report.md').write_text('\n'.join(text)+'\n')
    new_fits=sorted(set(fits)-set(previous.get('completed_fits',[])))
    new_scores=sorted(set(k for k,(_,s) in scores.items() if s['update']==650874 and s['reference_policy']=='clean' and s['reference_rows']==1000000)-set(previous.get('primary_scores',[])))
    if new_fits or new_scores:
        with (DOCS/'journal.md').open('a') as f:
            f.write(f'\n## {stamp} — New completed stages\n\n')
            f.write('**What did we test?** Registered common-horizon model stages and their fixed-reference profiles. ')
            f.write(f'**What changed?** {len(new_fits)} additional neural stages and {len(new_scores)} additional primary long-horizon profiles completed. ')
            f.write('**What did we learn?** Their actual updates, final-quarter diagnostics and full quality profiles are now in the question report and capacity table. ')
            f.write('**How certain?** Numerical validity is checked; query intervals are conditional on these fixed fits. ')
            f.write('**What remains unanswered?** Matched contrasts, independent draw/fit variation and unrun axes remain explicit. ')
            f.write('**Distinguishing observations:** Compare matched work/support/width or dimension endpoints and the heldout geometry; use the continuing-improvement rule before interpreting a plateau.\n\n')
            for name in new_fits:f.write(f'- Completed stage: `{name}`; {fits[name][1]["successful_updates"]:,} successful updates.\n')
            for name in new_scores:
                s=scores[name][1];g=s['groups']['dev'];f.write(f'- New primary profile: `{name}`; dev B15 {100*g["budgets"]["B15"]["mean_recall"]:.3f}%, with all budgets/tails retained.\n')
    digest=['# Daily digest — '+stamp[:10],'',f'Updated {stamp}. [Question report](report.md) · [Journal](journal.md) · [Resources](operations.md)','',
        f'Completed neural stages: {len(fits)}; scored endpoint/reference profiles: {len(scores)}. These counts exclude engineering preparation as scientific fits.',
        '', 'Changed conclusions: larger support replaces about 75% of the original source-neighbor set on identical anchors and reduces its radius. Capacity and optimization must therefore be interpreted alongside changed targets. Numerical observation/resumption passed bitwise controls. No universality or promotion conclusion is inferred from one stream/seed.',
        '', 'Useful tradeoffs under investigation: support versus network parameters, native 2D versus 16D output, fitted layout versus reusable insertion, and fixed-candidate recovery versus reference density.',
        '', 'Failures retained: wrong graph environment, PCA-byte mismatch, undersized RAM reservations and qualification assertion/serialization errors were isolated and repaired under new identities. They are charged engineering failures, not model-family negatives.',
        '',f"Spending on closed stages and recorded overhead: {cost['closed_or_accounted_gpu_stage_hours']:.3f} GPU-stage h / {cost['closed_or_accounted_cpu_core_hours']:.3f} CPU-core h. Retained {cost['retained_gib']:.3f} GiB. Active reservations are additional and visible in operations.",'',
        'Next investigations: complete the admitted large-width checkpoints, native16D controls, reusable insertion and remaining matched density/cohort profiles within their bounds. Their results will determine the costed next-batch choices at the October29 check-in. Admission is not completion.']
    (DOCS/f'daily-{stamp[:10]}.md').write_text('\n'.join(digest)+'\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence.update(updated_utc=stamp,
        hypothesis_registrations=[bind(p) for p in sorted((ROOT/'registrations').glob('*.json'))],
        fit_reports=[bind(p) for p,_ in fits.values()],profile_reports=[bind(p) for p,_ in scores.values()],
        graph_diagnostics=[bind(p) for p,_ in graphs.values()],checkpoint_archives=[bind(p) for p in (ROOT/'archives').glob('*.json')])
    write(DOCS/'evidence/manifest.json',evidence)
    write(statepath,dict(updated_utc=stamp,curve_signature=source_signature,completed_fits=sorted(fits),
        primary_scores=sorted(k for k,(_,s) in scores.items() if s['update']==650874 and s['reference_policy']=='clean' and s['reference_rows']==1000000)))
    from . import research_digest
    research_digest.refresh()
    from . import mechanism_reports
    mechanism_reports.refresh()
    from . import cohort_reporting
    cohort_reporting.refresh()
    from . import plan_coverage
    plan_coverage.refresh()
    from . import cost_report
    cost_report.refresh()
    from . import source_block_reporting
    source_block_reporting.refresh()
    from . import support_distance_reporting
    support_distance_reporting.refresh()
    from . import support_reliability_reporting
    support_reliability_reporting.refresh()
    from . import multiscale_reporting
    multiscale_reporting.refresh()
    from . import density_contrast_reporting
    density_contrast_reporting.refresh()
    from . import dimension_density_reporting
    dimension_density_reporting.refresh()
    from . import approx_support_reporting
    approx_support_reporting.refresh()
    from . import fitted_unseen_reporting
    fitted_unseen_reporting.refresh()
    from . import local_dimension_reporting
    local_dimension_reporting.refresh()
    from . import disagreement_reporting
    disagreement_reporting.refresh()
    from . import geometry_conditioned_reporting
    geometry_conditioned_reporting.refresh()
    from . import free_panel_reporting
    free_panel_reporting.refresh()
    from . import collision_reporting
    collision_reporting.refresh()
    from . import window_reporting
    window_reporting.refresh()
    digest_pages=sorted(DOCS.glob('daily-????-??-??.md'))
    (DOCS/'daily-digests.md').write_text('# Daily learning digests\n\n[Campaign](README.md) · [Learning journal](journal.md)\n\nDigest filenames use UTC dates. The batch check-in is October 29 at 9:03 a.m. Eastern. Each digest records changed conclusions, tradeoffs, failures, spending and next investigations; the journal preserves individual updates.\n\n'+'\n'.join(f'- [{p.stem[6:]}]({p.name})' for p in reversed(digest_pages))+'\n')
    from . import resource_accounting
    resource_accounting.refresh()
    from . import daily_digest
    daily_digest.refresh()
    from . import entry_report
    entry_report.refresh()
    gate=ROOT/'reports/closing-window-open-v1.json'
    if datetime.now(timezone.utc)>=datetime.fromisoformat(contract['new_work_cutoff_utc']) and not gate.exists():
        immutable(gate,dict(status='complete',opened_utc=now(),campaign=bind(ROOT/'campaign.json'),purpose='Ordinary-work cutoff reached; admit bounded final evidence audit only.'))
    usage=resource.getrusage(resource.RUSAGE_SELF);cp=ROOT/'accounting/reporting.json';prior=read(cp).get('cpu_seconds',0) if cp.exists() else 0
    write(cp,dict(id='reporting',category='preparation',card='shared',cpu_seconds=prior+usage.ru_utime+usage.ru_stime-cpu0,gpu_stage_seconds=0,updated_utc=now()))
    return dict(status='complete',completed_fits=len(fits),profiles=len(scores),elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':print(json.dumps(refresh()))
