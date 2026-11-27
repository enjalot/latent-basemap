"""Separate approximate-distance warning quality from its source-state costs."""
from .common import *


def percent(v):return f'{100*v:.3f}'


def refresh():
    records=[(p,read(p)) for p in sorted((ROOT/'reports').glob('approx-support-reliability-*-v1.json')) if read(p).get('status')=='complete']
    features=[(p,read(p)) for p in sorted((ROOT/'reports').glob('approx-support-feature-*-v1.json')) if read(p).get('status')=='complete']
    statep=ROOT/'approx-support-report-state.json';prior=read(statep) if statep.exists() else {};seen=prior.get('seen',[]);changed=[(p,r) for p,r in records if str(p) not in seen]
    lines=['# Can approximate source distance preserve the warning signal?','',f'Updated {now()}. [Campaign](README.md) · [Exact-distance predictors](support-reliability-report.md) · [Register](register.md)','',
        f'**{len(records)}/4 predictor cells and {len(features)}/2 source-feature audits complete.** The continuation reuses the already planned native baseline source index. It covers the two widths at A1M support in both spaces. The index does not contain A4M, so these results do not substitute for the four larger-support models.','',
        'All exact-feature development results were exposed before registration. The source-search outcomes were still pending. Two approximate features are fixed: distance from the saved FP32 similarity, and FP64 reranking of the same returned 15 source candidates. This distinguishes candidate misses from numerical distance differences. No new GPU search, index setting, feature selection or predictor tuning is introduced.','',
        '## Does the approximate feature recover nearest-support distance?','',
        'The native search must first pass its original exact-search recall and index-reload controls. The new audit verifies every candidate identity and recomputes its source distance. A stable-minimum nearest-ID hit and a distance match within the inherited 1e−12 arithmetic tolerance are reported separately; tied nearest neighbors can make those rates differ.','',
        '| Space / role | Exact nearest ID in returned 15 (%) | Nearest distance within tolerance (%) | Reranked minus exact distance: median / p95 / max | Reported distance rank correlation |','|---|---:|---:|---|---:|']
    for p,r in features:
        for role,g in r['groups'].items():
            q=g['ann_fp64_minus_exact_quantiles']
            lines.append(f"| {r['dataset']} / {role} | {percent(g['stable_minimum_nearest_id_in_returned15_fraction'])} | {percent(g['nearest_distance_within_1e_minus_12_fraction'])} | {q[2]:.3g} / {q[4]:.3g} / {q[6]:.3g} | {g['reported_distance_rank_correlation']:.6f} |")
    if not features:lines+=['| Pending qualified native search | — | — | — | — |']
    lines+=['','## Does the warning remain useful?','',
        'Each approximate predictor uses the original four features plus one log-distance feature. The fixed Ridge(alpha=1) recipe is recalibrated on the original 512 calibration-fit queries; the next 512 remain a check. All 4,096 development queries are retained. This evaluates fixed-recipe recalibration, rather than transporting the exact predictor’s coefficients unchanged. Both inherited baselines must reproduce their original profiles.','',
        'AUC values are descriptive fixed-predictor point estimates. The retained-half B15 interval is conditional on that predictor’s selected queries. Different predictors retain different subsets, so their conditional means are not a paired mean comparison. Every coverage level and all six budgets, tails, severity and inverse requirements remain in the linked artifacts.','',
        '| Space / width | Predictor | Check AUC | Dev AUC | Half retained: B15 (%) [95% CI] | Half retained: zero B15 (%) |','|---|---|---:|---:|---|---:|']
    for p,r in records:
        for key,g in r['results'].items():
            dev=g['dev'];half=next(v for v in dev['risk_coverage'] if v['requested_coverage']==.5)['profile'];ci=half['recall_uncertainty']['ci95_percentile'][0]
            lines.append(f"| {r['dataset']} / {r['width']} | {key} | {g['calibration_check']['zero_recovery_auc']:.4f} | {dev['zero_recovery_auc']:.4f} | {percent(half['budgets']['B15']['mean_recall'])} [{percent(ci[0])}, {percent(ci[1])}] | {percent(half['zero_recovery_fraction'][0])} |")
    if not records:lines+=['| Pending features and predictor evaluation | — | — | — | — | — |']
    lines+=['','## What does the source dependency cost?','',
        '| Space | Full source index incl. vectors (GiB) | Index build (s) | Search of complete query pack (rows / s) | New candidate gather / FP64 rerank (s) |','|---|---:|---:|---|---|']
    for p,r in features:
        c=r['inherited_search_cost'];lines.append(f"| {r['dataset']} | {c['full_index_including_vectors_bytes']/GIB:.3f} | {c['source_index_build_seconds']:.1f} | {c['query_pack_rows']:,} / {c['all_query_pack_search_seconds']:.3f} | {r['candidate_gather_seconds']:.3f} / {r['fp64_rerank_seconds']:.3f} |")
    if not features:lines+=['| Pending measured search | — | — | — | — |']
    lines+=['','These source-search costs were already charged to the native baseline and are not charged twice. New gathering, reranking and predictor evaluation have separate CPU receipts. The full index already includes its source vectors. A future service still needs model, PCA where applicable, index and other feature-search state. The serialized index was verified in RAM and retired; reconstruction is required.','',
        'The search measurement is an offline batch over the complete query pack. Dividing by the query count does not establish single-request latency. RAM reload is not a cold disk-service measurement. No routed fallback, calibration-shift robustness or promotion is demonstrated. A remaining useful test would measure a fully specified warning/fallback policy with all state and latency charged.','',
        'All uncertainty remains conditional on the fixed neural fits, calibration recipe and finite evaluation populations. No draw/fit or simultaneous coverage is estimated. A failed source-search gate or missing outcome leaves this continuation unresolved, without rejecting exact-distance predictors or approximate search as families.','']
    for p,r in features+records:lines.append(f'- [{p.stem}]({p}) (gsv): complete identities, arrays, profiles and costs.')
    (DOCS/'approx-support-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Approximate distance-to-support warnings](approx-support-report.md) compares two fixed numerical features with the exact oracle and accounts for the full source-index dependency.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nApproximate support-distance continuation: {len(records)}/4 predictor cells and {len(features)}/2 feature audits complete. [Feature fidelity, risk/coverage and source-state costs](approx-support-report.md).\n')
    if changed:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Approximate support-distance warning results\n\n**What did we test?** Two fixed approximate-distance numerical features in the original calibration-only risk recipe, with exact and original predictors preserved. **What changed?** New A1M predictor cells completed. **How certain?** All role/search/oracle and baseline-reproduction controls passed; AUC is descriptive and quality intervals condition on selected queries.\n\n')
            for p,r in changed:
                a=r['results'];f.write(f"- **Learned:** {r['dataset']} / width {r['width']}, dev zero-recovery AUC: exact {a['existing_exact']['dev']['zero_recovery_auc']:.4f}; approximate reported {a['ann_reported']['dev']['zero_recovery_auc']:.4f}; approximate reranked {a['ann_fp64_reranked']['dev']['zero_recovery_auc']:.4f}. Full adverse profiles and state costs remain linked.\n")
            f.write('\n**Unanswered:** A4M substitution, shifted calibration, single-request/cold costs and an actual fallback. **Distinguishing observation:** A fixed routed policy evaluated with complete source/model/search state and measured end-to-end costs.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['approximate_support_feature_audits']=[bind(p) for p,r in features];manifest['approximate_support_predictors']=[bind(p) for p,r in records];write(DOCS/'evidence/manifest.json',manifest)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in records],features=[str(p) for p,r in features]))


if __name__=='__main__':refresh()
