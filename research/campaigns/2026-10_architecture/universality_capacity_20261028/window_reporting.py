"""Keep the conditional sampler pilot distinct from the original larger U3 card."""
from .common import *
from . import window_fits
import numpy as np


def refresh():
    if not window_fits.REG.exists():return
    reg=read(window_fits.REG);admission=read(window_fits.ADMISSION) if window_fits.ADMISSION.exists() else None
    fits=[];scores=[];effects=[]
    for ds in ['monet','openalex']:
        fp=SECONDARY/'window-fits'/window_fits.cell_id(ds)/'fit.json'
        sp=ROOT/'reports/window-scores'/f'{ds}-n1000000-w1024-u323102-clean-r1000000.json'
        cp=ROOT/'contrasts'/f'window500k-minus250k-{ds}-v1.json'
        for p,collection in [(fp,fits),(sp,scores),(cp,effects)]:
            if p.exists() and read(p).get('status')=='complete':collection.append((p,read(p)))
    statep=ROOT/'window-report-state.json';previous=read(statep) if statep.exists()else{};new=[(p,r)for p,r in effects if str(p)not in previous.get('seen',[])]
    status='Waiting for the core GPU portfolio and the one-shot resource forecast.' if admission is None else ('Admitted after the complete resource forecast.' if admission['status']=='admitted' else 'Not admitted: '+ ' '.join(admission['reasons']))
    lines=['# Does the negative window change utility at fixed support?','',f'Updated {now()}. [Campaign](README.md) · [Register](register.md) · [Plan coverage](plan-coverage.md)','',
        f'**{len(fits)}/2 changed-window fits, {len(scores)}/2 endpoint profiles and {len(effects)}/2 paired contrasts complete.** '+status,'',
        'This is a prospectively registered, resource-contingent adaptation of U3: double the absolute rank window from250,000 to500,000 at fixed A1M support, width1024,2D output and seed42 in both spaces. Both maps stop at323,102 successful updates on the unchanged650,874-update cosine schedule. The initial weights must exactly match the original baseline. The source graph, batch, positive policy, optimizer, repulsion coefficient and refresh clock remain fixed. Learned rank order and negative partners can diverge as consequences of the changed window.','',
        '**The original medium2M/4M full-horizon control is still unrun.** This smaller prefix experiment can establish sensitivity to the sampler policy; it cannot identify a unique fraction of the original support effect, a convergence plateau or behavior across all support sizes. Existing development results were exposed before this new hypothesis was registered. No confirmation is opened.','',
        '| Space | Candidate window / successful updates | Same initialization | Actual refresh windows | Sampled actual rank offsets: median of sample medians (candidate / matched-prefix baseline) | Fit / total stage-body seconds |','|---|---|---|---|---|---|']
    for p,r in fits:
        ds=r['cell']['dataset'];baseline=read(SECONDARY/'fits'/f'{ds}-A1000000-w1024-d2-s42/fit.json');s=r['training_stats'];bs=baseline['training_stats']
        samples=s.get('uc_negative_rank_samples',[]);prior=[v for v in bs.get('uc_negative_rank_samples',[]) if v['update']<=323102]
        med=lambda v:float(np.median([x['rank_difference_quantiles'][2]for x in v]))if v else None
        windows=sorted(set(v['rank_window']for v in s['rank_sampling_control']['refreshes']))
        lines.append(f"| {ds} | {r['constructor']['rankneg_window']:,} / {r['successful_updates']:,} | {r['init_state_sha256']==baseline['init_state_sha256']} | {windows} | {med(samples)} / {med(prior)} | {r['fit_seconds']:.1f} / {r['elapsed_seconds']:.1f} |")
    if not fits:lines.append('| No admitted/completed fit result yet | — | — | — | — | — |')
    lines+=['','Actual rank offsets are128 observed training negatives every4096 successful updates; the table summarizes those fixed samples, without a population interval. Complete refresh directions, all sampled quantiles, exposure counts, AMP skips and learning curves remain in each fit artifact. The existing baseline’s total fit cost covers the full long horizon and is not silently presented as a matched-prefix timing.','',
        '| Space | Window500k minus250k: B15 change (pp) [95% CI] | B250 (pp) [95% CI] | B2000 (pp) [95% CI] |','|---|---|---|---|']
    for p,r in effects:
        f=r['groups']['dev']['contrasts']['window500k_minus250k']['features'];values=[]
        for key in ['recall:B15','recall:B250','recall:B2000']:
            v=f[key];lo,hi=v['ci95_percentile'];values.append(f"{100*v['mean_change']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]")
        lines.append(f"| [{r['dataset']}]({p}) | "+' | '.join(values)+' |')
    if not effects:lines.append('| No paired outcome yet | — | — | — |')
    lines+=['','The paired intervals use2000 family resamples on4096 development queries and identical clean1M truth. Calibration, fitted A/B/C and density-dev roles remain separate. They condition on these fixed fits and populations, with no draw/fit or simultaneous coverage.','',
        '| Space | Window500k minus250k: zero B15 change (pp) [95% CI] | Mean candidates for90% recovery: change [95% CI] | Mean source-distance excess: change [95% CI] |','|---|---|---|---|']
    for p,r in effects:
        f=r['groups']['dev']['contrasts']['window500k_minus250k']['features'];vals=[]
        for key,scale in [('zero:B15',100),('inverse:0.9',1),('mean_top15_source_excess',1)]:
            v=f[key];lo,hi=v['ci95_percentile'];vals.append(f"{scale*v['mean_change']:+.5g} [{scale*lo:+.5g}, {scale*hi:+.5g}]")
        lines.append(f"| {r['dataset']} | "+' | '.join(vals)+' |')
    lines+=['','Every endpoint retains all six recovery budgets, tails, full source coverage, inverse-budget quantiles, distance severity, map density/collisions and source-region profiles. A positive mean effect does not establish uniform or population-wide utility; a failed margin does not reject a sampler family. Promotion is not assessed.','',
        'The complete pair reserves at most7580 GPU-stage seconds including controller allowance,19 CPU-core hours,0.85GiB peak per active fit and a1.25GiB forecast across retained-first/active-second stages. Admission preserves another0.5GiB and12 CPU-core hours for closeout. The one-shot gate waits for the original core GPU portfolio, checks complete-pair clock/budget/storage feasibility, and enqueues both fixed recipes together only if those checks pass. The second fit waits for the first checkpoint archive and projection; its inclusion does not depend on quality. Ordinary per-stage admission remains authoritative.','',
        'Validity: existing graph/truth/observer/projection controls are reused with exact source/weight identities and actual sampler audits. Mechanism: a fixed-support window-policy intervention. Utility: full matched-prefix profiles and actual costs. Unanswered: full-horizon behavior, the original medium2M/4M comparison, radius/degree targets, and interactions with output dimension. A separately scheduled matched full-horizon/control pair would distinguish a transient schedule effect from a persistent recipe effect.','',
        '[Frozen hypothesis and forecast]('+str(window_fits.REG)+') (gsv).']
    if admission:lines+=['','[One-shot admission decision]('+str(window_fits.ADMISSION)+') (gsv). Resource refusal is an unexecuted comparison, not a scientific rejection.']
    for p,r in fits+scores:lines.append(f'- [{p.name}]({p}) (gsv).')
    (DOCS/'window-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a')as out:out.write('\n[Fixed-support negative-window pilot](window-report.md) keeps admission, changed-window outcomes and the still-unrun original U3 control distinct.\n')
    if new:
        with (DOCS/'journal.md').open('a')as out:
            out.write('\n## '+now()+' — Fixed-support negative-window comparison\n\n**What did we test?** A prospectively frozen250k→500k window intervention at A1M/small/common-schedule Wshort. **What changed and what did we learn?**\n\n')
            for p,r in new:
                v=r['groups']['dev']['contrasts']['window500k_minus250k']['features']['recall:B15'];lo,hi=v['ci95_percentile'];out.write(f"- {r['dataset']}: paired B15 change {100*v['mean_change']:+.3f} percentage points [{100*lo:+.3f}, {100*hi:+.3f}]. Full adverse profiles and sampler events remain in [the report](window-report.md).\n")
            out.write('\n**How certain?** Exact identities and initial weights, conditional family intervals; no convergence, draw robustness or simultaneous claim. **Unanswered:** Full-horizon and original medium2M/4M behavior, and interactions with locality/dimension. **Distinguishing observation:** The independently registered other-space result and, in a future batch, a matched full-horizon/control comparison.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['window_pilot']=[bind(p)for p,r in fits+scores+effects];manifest['window_registration']=bind(window_fits.REG)
    if admission:manifest['window_admission']=bind(window_fits.ADMISSION)
    write(DOCS/'evidence/manifest.json',manifest);write(statep,dict(updated_utc=now(),seen=[str(p)for p,r in effects]))


if __name__=='__main__':refresh()
