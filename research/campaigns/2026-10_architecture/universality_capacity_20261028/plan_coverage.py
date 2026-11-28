"""Explicit full-plan coverage from receipts, without adding scientific work."""
from .common import *
import csv

SIZES = [524288, 1000000, 2000000, 4000000]
WIDTHS = [1024, 2048, 4096]
LONG = 650874


def execution_state(name):
    """Follow immutable operational replacements without changing cell identity."""
    execution='10-fit-'+name
    admitted=(ROOT/'specs'/(execution+'.job.json')).exists()
    seen=set()
    while execution not in seen:
        seen.add(execution)
        path=ROOT/'jobs'/execution/'state.json'
        state=read(path) if path.exists() else {}
        if state.get('status')!='superseded':
            return admitted, state.get('status')=='running'
        receipt=read(ROOT/'jobs'/execution/'receipt.json')
        registration=read(checked(receipt['registration']))
        replacement=receipt['replacement']
        assert registration['superseded_zero_execution_ids'][execution]==replacement
        assert state['replacement']==replacement
        execution=replacement
    raise AssertionError('Cycle in operational execution replacement')


def matrix():
    rows = []
    for ds in ['openalex', 'monet']:
        for n in SIZES:
            for w in WIDTHS:
                name = f'{ds}-A{n}-w{w}-d2-s42'
                fp = SECONDARY/'fits'/name/'fit.json'
                sp = ROOT/'scores'/f'{ds}-n{n}-w{w}-u{LONG}-clean-r1000000.json'
                fit = read(fp) if fp.exists() else None
                score = read(sp) if sp.exists() else None
                admitted, running = execution_state(name)
                status = ('full_horizon_scored' if score else 'full_horizon_fit_scoring_pending'
                          if fit and fit['successful_updates'] == LONG else 'Wshort_only_long_horizon_unfinished'
                          if fit else 'running' if running else 'admitted_pending' if admitted else 'not_admitted_this_batch')
                row = dict(dataset=ds,training_rows=n,width=w,dimension=2,stream='A',seed=42,
                    planned_horizon=LONG,status=status,completed_updates=fit['successful_updates'] if fit else None,
                    fit_report=str(fp) if fit else '',quality_report=str(sp) if score else '')
                for metric in ['B15','B250','B2000']:
                    row[metric] = score['groups']['dev']['budgets'][metric]['mean_recall'] if score else None
                rows.append(row)
    assert len(rows) == 24
    return rows


def plot(rows):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    result = []
    for ds in ['openalex','monet']:
        fig,axes=plt.subplots(1,3,figsize=(12.5,5),constrained_layout=True)
        for ax,metric in zip(axes,['B15','B250','B2000']):
            values=np.full((len(SIZES),len(WIDTHS)),np.nan)
            subset=[v for v in rows if v['dataset']==ds]
            for row in subset:
                if row[metric] is not None: values[SIZES.index(row['training_rows']),WIDTHS.index(row['width'])]=100*row[metric]
            observed=[100*v[metric] for v in rows if v[metric] is not None]
            vmax=max(observed,default=1)
            cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#eeeeee')
            im=ax.imshow(values,vmin=0,vmax=vmax,cmap=cmap,aspect='auto')
            for row in subset:
                y=SIZES.index(row['training_rows']);x=WIDTHS.index(row['width'])
                label=(f'{100*row[metric]:.2f}%' if row[metric] is not None else
                       'Wshort only' if row['status']=='Wshort_only_long_horizon_unfinished' else
                       'Scoring pending' if row['status']=='full_horizon_fit_scoring_pending' else
                       'Running' if row['status']=='running' else 'Admitted' if row['status']=='admitted_pending' else 'Unrun')
                color='white' if np.isfinite(values[y,x]) and values[y,x]>.55*vmax else '#222222'
                ax.text(x,y,label,ha='center',va='center',color=color,fontsize=9)
            ax.set_xticks(range(3),['3.55M','12.60M','47.21M']);ax.set_yticks(range(4),['524,288','1M','2M','4M'])
            ax.set_xlabel('Network parameters');ax.set_ylabel('Training support rows');ax.set_title(metric)
            fig.colorbar(im,ax=ax,shrink=.65,label='Source-neighbor recovery (%)')
        fig.suptitle(f'{ds}: complete 2D common-horizon cells only\n4,096 fixed dev queries; clean 1M references; missing cells are not interpolated',fontsize=12)
        p=DOCS/'figures'/f'capacity-grid-{ds}.svg';fig.savefig(p);plt.close(fig);result.append(bind(p))
    return result


def refresh():
    rows=matrix();p=DOCS/'plan-core-matrix.csv'
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    signature=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    statep=ROOT/'plan-coverage-report-state.json';previous=read(statep) if statep.exists() else {}
    figures=previous.get('figures',[])
    if signature!=previous.get('signature'): figures=plot(rows)
    counts={k:sum(v['status']==k for v in rows) for k in sorted(set(v['status'] for v in rows))}
    completed=sum(v['status'] in ['full_horizon_scored','full_horizon_fit_scoring_pending'] for v in rows)
    lines=['# Coverage of the universality and capacity plan','',f'Updated {now()}. [Campaign](README.md) · [Scientific findings](findings.md) · [Exact 24-cell matrix](plan-core-matrix.csv) · [Unresolved work](open-questions.md)','',
        f'Of the original 24 U2 common-horizon cells, **{completed} have completed training**. Endpoint scoring is a separate status. The two large-width Wshort probes do not replace their long-horizon endpoints. The additional small-body 16D controls do not replace the planned medium-body dimension ladder.','',
        '| U2 status | Cells |','|---|---:|']+[f'| {k} | {v} |' for k,v in counts.items()]
    lines+=['','![OpenAlex capacity grid](figures/capacity-grid-openalex.svg)','![MONET capacity grid](figures/capacity-grid-monet.svg)','',
        'Each colored cell is a measured full-horizon result. Intervals, tails, fitted/unseen roles and cost are in the [capacity table](capacity-table.csv); the figures do not interpolate missing sizes or widths. These are conditional means from stream A and seed42, not a fitted scaling surface.','',
        '| Card | Informative work in this batch | Unexecuted or limited scope |','|---|---|---|',
        '| U0 | Family/vector population closure, frozen roles, qualified arithmetic/ranking, resume controls, cost pilots, historical artifact bridge, original-DINO sensitivity and evidence audit. | Historical August maps were not rerun; preserved arithmetic is not a new projection. Full raw-input cold serving cost remains unmeasured. |',
        '| U1 | One A/42 native anchor per space, registered reusable insertion, matched fitted/unseen roles, width/support geometry and error overlap. A source-only survey of every reserved training block is separately registered; its current results are linked below. | Full A/B/C ×42/43/44 neural block and A/B/C ×42/43 native block remain unrun beyond A/42. Geometry across capacities is not draw universality. The source survey covers the12M/23M training union, not the whole eligible inventory; independent seed-init variability remains unrun. |',
        '| U2 | Full1M/4M ×small/medium roster, all registered curves and dose/work checkpoints; two large1M Wshort probes. | The524,288/2M rows,4M large cells and large Wlong endpoints remain missing. No complete24-cell surface or convergence claim. Exact live statuses are above. |',
        '| U3 | Graph radius/overlap/recall, real exposure/refresh/rank audits, and fixed-anchor graph versus coarse-target loss. A separate [A1M small-body negative-window prefix pilot](window-report.md) has explicit conditional admission and outcome counts. | Original medium2M/4M full-horizon fixed-window and variable-radius/degree controls remain unrun. The adapted pilot does not complete those cells or allocate a unique fraction of the size effect to the sampler. |',
        '| U4 | Two independent small-body4M native16D controls, with matched2D retrieval and exact parameter difference. A registered [free-coordinate panel comparison](free-panel-report.md) tests fitted native2D/16D geometry; its live report distinguishes pending and completed cells. | Medium-body3D/8D/16D at4M and medium16D at1M remain unrun. No display projection or new matched-width teacher/depth intervention. Fitted-panel geometry does not establish unseen-query performance. Predecessor teacher failures stop unchanged scaling only within those targets. |',
        '| U5 | Frozen64-region profiles, natural/equal-region uncertainty, real supervision counts and fixed adverse-region examples. Exact nearest-support distance has a separate bounded pilot/scan/profile registration; [its live report](support-distance-report.md) gives completion status. | Four coverage-policy and four leave-group-out fits remain unrun. Centroid distance is not nearest-support distance; geometric cohorts are not semantic rare groups. Local-dimension estimates at three scales and two source panels have a registered exploratory diagnostic; its live report below distinguishes completion and finite-panel limits. |',
        '| U6 | Exact clean/serving source truth, current/fixed1M targets, four full-horizon2D models per space, every eligible density tier. | Individual model/tier status is in the density report. Large-width density remains unadmitted. A registered native16D RAM continuation uses a calibration-only cost pilot to admit the largest bounded tier group; [its report](dimension-density-report.md) distinguishes admission, completion and omitted tiers. The 1,024 queries do not establish very rare failure rates or certify excluded records. |',
        '| U7 | Fixed calibration-only risk/coverage predictors, followed by exact support-distance features in all eight cells. A registered A1M continuation reuses the native source search to test approximate features; [its report](approx-support-report.md) separates pending and complete cells. | The planned fixed head-disagreement feature and regional warning calibration have a separate [live report](disagreement-report.md). Actual routed fallback, single-request/cold cost, shifted calibration and A4M approximate substitution remain unrun. Useful conditional risk ordering alone does not establish a cheap or reliable service. |',
        '| U8 | Sealed new confirmation identities and reserved MONET8M support extension. | Additional crossed fit block, confirmation outcomes,8M prediction test and extrapolation remain unrun. Query-family intervals do not estimate fit robustness. |','',
        '[Source-only block survey](source-block-report.md) gives its exact completion status and finite-population scope. The bounded [small-panel scale diagnostic](multiscale-report.md) now registers RNX, trustworthiness/continuity and per-query distance-rank agreement for14 fixed checkpoints and12 matched contrasts. Its report distinguishes pending controls/pilots from completed outcomes; small-panel preservation does not establish full-catalog retrieval or calibrated metric-distance preservation.','',
        '## Missing-cost basis','',
        'Completed full small fits take roughly1.1–1.3 fit hours and medium fits about2.9 fit hours. The large-width calibration forecasts about5–6 hours per Wshort half; replace that estimate with the completed probe rate when available. These are fit-only estimates, not admission bounds: graph/source preparation, projections, evaluation, storage and contention are additional.','',
        '| Candidate work | Fit-only planning range | Caveat |','|---|---|---|',
        '| Finish both large1M common horizons after successful Wshort probes |10–12 GPU hours | Continue the original schedule; not two fresh fits. |',
        '| Four small fixed-window1M/4M controls across both spaces |4.5–5.5 GPU hours | New causal recipe, with exact graph/work identities and paired baseline comparisons. |',
        '| Original medium-body U4 ladder (8 missing fits) |About23 GPU hours | Storage and native8D/16D rank cost need a new forecast. Current small16D results can guide a smaller exploratory subset. |',
        '| Original8 U5 coverage/withheld fits |About23 GPU hours | Selection/graph construction and compatible2M mixed baselines are additional. |',
        '| Remaining16 medium neural fits in the original U1 crossed block |About46 GPU hours | Replication is deferred under the owner exploration preference; native crossed fits and evaluation add cost. |','',
        'These estimates authorize no further work. The next batch should prioritize distinguishing mechanisms across the existing spaces, using completed dimension/large-width results and measured costs. A full-plan estimate cannot be obtained by summing overlapping card counts without deduplicating their shared baselines.']
    lines += ['', '[Observed fitted/unseen query gaps](fitted-unseen-report.md) now have separate conditional intervals and changes across support, width, work, dimension and native recipes. Query groups differ; the same-query rotated A/B/C-head control remains unrun.']
    lines += ['', '[Local source dimension](local-dimension-report.md) now has a registered diagnostic at three neighborhood sizes and two fixed source panels, with explicit pending/completed status. These covariates do not establish full-population intrinsic dimension, a required output dimension or causal coverage.']
    lines += ['', '[Source-stratified width/dimension effects](geometry-conditioned-report.md) are registered before the pending new endpoint outcomes. All six local-dimension settings, both support-distance strata and all64 regions remain visible; the two interventions retain their distinct support/work contexts.']
    (DOCS/'plan-coverage.md').write_text('\n'.join(lines)+'\n')
    write(statep,dict(updated_utc=now(),signature=signature,figures=figures,table=bind(p)))
    evidence=read(DOCS/'evidence/manifest.json');evidence['plan_coverage']=dict(report=bind(DOCS/'plan-coverage.md'),table=bind(p),figures=figures)
    write(DOCS/'evidence/manifest.json',evidence)


if __name__=='__main__': refresh()
