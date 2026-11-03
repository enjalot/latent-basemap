"""Describe when full-population candidate budgets exhaust a loaded tile union."""
from .common import *
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def array(binding):
    assert bind(binding['path'])==binding
    return np.load(binding['path'],mmap_mode='r')


def run():
    rows=[];bindings=[];counts={};cases={}
    for family in ['bulk-window-routing','boundary-diffusion-routing','local-neighbor-routing','budgeted-tile-routing','anchor-quadrant-routing','mixed-resolution-routing','priced-fine-routing','balanced-anchor-routing','anchor-pseudocount-routing','query-window-fusion','hierarchical-backoff-routing','optional-tree-routing','stacking-routing','reconstruction-routing','request-budget-routing','source-stopping-routing','density-query-composition','rate-distortion-windows','shadow-price-windows','worst-fold-windows','tail-risk-windows']:
        for p in sorted((ROOT/'window-scores'/family).glob('*/*/summary.json')):
            s=read(p);assert s['status']=='complete' and not s['global_map_or_canonical_score']
            bindings.append(bind(p));identity=s['identity'];key=(family,p.parent.parent.name)
            a={k:array(s['arrays'][k]) for k in ['requested_budget','actual_budget','eligible_reference_count','recall','coverage','conditional_recall']}
            requested,actual,eligible,recall,coverage,conditional=(a[k] for k in ['requested_budget','actual_budget','eligible_reference_count','recall','coverage','conditional_recall'])
            assert recall.shape==requested.shape==actual.shape==conditional.shape==(s['query_count'],6)
            assert eligible.shape==coverage.shape==(s['query_count'],)
            np.testing.assert_array_equal(actual,np.minimum(requested,eligible[:,None]))
            exhausted=requested>=eligible[:,None];ceiling=np.broadcast_to(coverage[:,None],recall.shape)
            assert np.min(ceiling-recall)>=-3e-14
            np.testing.assert_allclose(recall[exhausted],ceiling[exhausted],rtol=0,atol=3e-14)
            supported=coverage>0
            np.testing.assert_allclose(conditional[supported],recall[supported]/coverage[supported,None],rtol=0,atol=3e-14)
            assert not np.any(recall[~supported])
            cases[key]=cases.get(key,0)+1
            counts[family]=counts.get(family,0)+1
            for j,label in enumerate(LABELS):
                limited=~exhausted[:,j];masked=limited&supported
                rows.append(dict(family=family,case=key[1],arm=s['arm'],source_support_rows=identity['source_support_rows'],
                    reference_rows=s['reference_count'],budget=label,queries=s['query_count'],
                    mean_requested_candidates=float(requested[:,j].mean()),mean_returned_candidates=float(actual[:,j].mean()),
                    mean_loaded_references=float(eligible.mean()),all_loaded_returned_fraction=float(exhausted[:,j].mean()),
                    achieved_recall=float(recall[:,j].mean()),eligible_source_coverage=float(coverage.mean()),
                    coverage_minus_achieved_recall=float((coverage-recall[:,j]).mean()),
                    positive_coverage_query_fraction=float(supported.mean()),
                    mean_conditional_recall_if_positive_coverage=float(conditional[supported,j].mean()) if supported.any() else None,
                    candidate_limited_queries=int(limited.sum()),
                    candidate_limited_mean_recall=float(recall[limited,j].mean()) if limited.any() else None,
                    candidate_limited_mean_coverage=float(coverage[limited].mean()) if limited.any() else None,
                    candidate_limited_mean_conditional_recall=float(conditional[masked,j].mean()) if masked.any() else None,
                    all_loaded_identity_maximum_error=float(np.max(np.abs(recall[exhausted[:,j],j]-coverage[exhausted[:,j]]))) if exhausted[:,j].any() else None,
                    score=str(p)))
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else ['status']);writer.writeheader();writer.writerows(rows)
    table=ROOT/'delivery/whole-tile-budget-audit.csv';table.write_text(buf.getvalue())
    primary=[r for r in rows if r['budget']=='FFR 1%' and ((r['family']=='bulk-window-routing' and r['arm']=='bulk12') or
        (r['family']=='boundary-diffusion-routing' and r['arm']=='boundary025') or
        (r['family']=='local-neighbor-routing' and r['arm'] in ['local_boundary025','reciprocal_boundary025']) or
        (r['family']=='budgeted-tile-routing' and r['arm'] in ['budget_boundary025_u256','budget_boundary050_u256']) or
        (r['family']=='anchor-quadrant-routing' and r['arm'] in ['anchor_quadrant025','anchor_quadrant050']) or
        (r['family']=='mixed-resolution-routing' and r['arm'] in ['mixed025_u256','mixed050_u256']) or
        (r['family']=='priced-fine-routing' and r['arm'] in ['priced_fine050','priced_fine075']) or
        (r['family']=='balanced-anchor-routing' and r['arm'] in ['priced_fine100','balanced075_tau01','balanced075_tau1']) or
        (r['family']=='anchor-pseudocount-routing' and r['arm'] in ['posterior_tau1','posterior_tau2','posterior_tau4','posterior_tau8']) or
        (r['family']=='query-window-fusion' and r['arm'] in ['halving_fine075','rrf60_four_halving']) or
        (r['family']=='hierarchical-backoff-routing' and r['arm'] in ['singleton_flat','singleton_hierarchy','pseudocount_hierarchy_tau2']) or
        (r['family']=='optional-tree-routing' and r['arm'] in ['optional_mean_alpha2','optional_mean_alpha05','optional_threshold_alpha2']) or
        (r['family']=='stacking-routing' and r['arm'] in ['stacking_full_brier','stacking_outside_brier']) or
        (r['family']=='reconstruction-routing' and r['arm'] in ['convex_lle_ridge001','convex_lle_ridge010','distance_kernel']) or
        (r['family']=='request-budget-routing' and r['arm'] in ['request_cap2_sparse','request_cap2_dense','request_cap8_dense']) or
        (r['family']=='source-stopping-routing' and r['arm'] in ['fixed_cap5','fixed_cap6','optional_mass095','optional_mass098']) or
        (r['family']=='density-query-composition' and r['arm'] in ['halving_mass095','halving_mass098','halving_mass095_local025','halving_mass095_local050']) or
        (r['family']=='rate-distortion-windows' and r['arm'] in ['lambda004','lambda008','lambda012','lambda016']) or
        (r['family']=='shadow-price-windows' and r['arm'] in ['crossfit195','crossfit1975','crossfit200','batch195']) or
        (r['family']=='worst-fold-windows' and r['arm'] in ['worst195','worst190','worst185']) or
        (r['family']=='tail-risk-windows' and r['arm'] in ['tail2_195','tail2_1975']))]
    lines=['# What FFR measures in loaded windows','',f'Observed {now()}. This descriptive audit changes no score, gate, budget, routing choice or benchmark denominator.','',
        'Full-population FFR specifies a candidate count from all reference IDs. A restricted tile view can contain fewer eligible references. The exact scorer then returns every loaded point, and achieved recall equals the fraction of global source neighbors present in the selected tiles. In that regime, the score measures routing coverage; point ordering inside the loaded union no longer changes it.','',
        'For every observed query and budget, this audit verifies actual candidates = min(requested candidates, loaded eligible references), recall cannot exceed source-neighbor coverage, and recall equals coverage when every eligible reference is returned. Conditional recall divides by coverage only when coverage is positive; zero-coverage queries remain visible.','',
        '| Support / references | Router | Queries returning every loaded point at FFR1 | Mean candidates returned | Mean points loaded | FFR1 | Coverage | Coverage gap |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in primary:
        lines.append(f"| {r['source_support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | {100*r['all_loaded_returned_fraction']:.2f}% | {r['mean_returned_candidates']:,.1f} | {r['mean_loaded_references']:,.1f} | {100*r['achieved_recall']:.3f}% | {100*r['eligible_source_coverage']:.3f}% | {100*r['coverage_minus_achieved_recall']:.3f} pp |")
    lines+=['','The [full six-budget table](whole-tile-budget-audit.csv) retains every routing policy, the candidate-limited subset, conditional recall and zero-coverage prevalence. The [routing comparison](bulk-window-routing.md), [boundary-diffusion comparison](boundary-diffusion-routing.md), [query-local context comparison](local-neighbor-routing.md) and [strict-payload comparison](budgeted-tile-routing.md) retain paired effects, loading, inverse targets and failures.','',
        'The same whole-tile point count can hold different source-neighbor mass. Strong FFR1 gains can therefore be useful for deciding what to load without demonstrating a better embedding or better low-budget ranking. Reference density, geometry, corrected tissue and original owner assignment are unchanged in these routing experiments. The [query/window composition](query-window-fusion.md) also changes query placement and ranking while reusing a frozen eligible union. Its generic fusion keys are not map distances; the same coverage/clipping identities still apply. Effects on independently placed query B15 remain separately reported.','',
        'Loading, returned candidates and request counts are different costs. Existing training-anchor lookup and reference fitting are inherited. These are public-development exploratory comparisons, not measured end-to-end latency or protected-test results. Conditional recall is diagnostic; it cannot replace global-denominator recall because excluding hard neighbors can increase it.','']
    doc=ROOT/'delivery/whole-tile-budget-audit.md';doc.write_text('\n'.join(lines))
    out=ROOT/'reports/whole-tile-budget-audit-latest.json'
    write(out,dict(status='complete',source=bind(Path(__file__)),inputs=bindings,score_counts=counts,budget_records=len(rows),
        requested_vs_eligible_clipping_identity_verified=True,fully_returned_recall_equals_source_coverage_verified=True,
        zero_coverage_queries_retained=True,primary=primary,table=bind(table),document=bind(doc),observed_utc=now()))
    print('Whole-tile candidate/coverage audit',counts,len(rows),'budget records.',flush=True)


if __name__=='__main__':run()
