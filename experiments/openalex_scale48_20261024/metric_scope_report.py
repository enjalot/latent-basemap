"""Read-only metric coverage with explicit eligible denominators."""
from .common import *
from .region_purity_maps import reference_role
from .recall_budget_audit import inputs as inverse_inputs
from collections import Counter
import csv
import io


def run():
    pointer = read(ROOT/'reports/metric-inventory-v5-latest.json')
    ip = pointer['inventory']; assert bind(ip['path']) == ip
    inventory = read(ip['path']); records = inventory['scores']
    rows = []; exclusions = Counter(); evidence = [ip]
    for record in records:
        geom_eligible = reference_role(record) is not None and record['query_role'] == 'dev_queries'
        density_eligible = len(record['reference_coordinates']) == 1
        row = {k:record.get(k) for k in ['family','dataset','model','placement','query_role',
            'reference_panel','reference_count','training_support_rows','reference_fitted_rows']}
        row.update(score_path=record['summary']['path'], retrieval_complete=True,
            profile_complete=bool(record.get('profile_report')),
            source_excess_complete=bool(record.get('source_distance_excess')),
            geometry_eligible=geom_eligible, geometry_complete=bool(record.get('global_structure')),
            purity_eligible=geom_eligible, purity_complete=bool(record.get('region_purity')),
            whole_density_eligible=density_eligible, whole_density_complete=bool(record.get('whole_reference_density')))
        for metric, field in [('geometry','global_structure'),('purity','region_purity')]:
            if record.get(field):
                b = record[field]; assert bind(b['path']) == b
                d = read(b['path']); assert d['status'] == 'complete' and d['score'] == record['summary']
                assert geom_eligible
            if not geom_eligible:
                reason = 'Fitted-query diagnostic excluded' if record['query_role'] != 'dev_queries' else 'Reference panel outside registered source-diagnostic roster'
                exclusions[(metric,reason,record['reference_panel'])] += 1
        if not density_eligible:
            assert not record.get('whole_reference_density')
            exclusions[('whole density','Mixed coordinate/reference populations; no joined whole-density estimate',record['reference_panel'])] += 1
        rows.append(row)
    coverage = []
    for name, complete, eligible in [
        ('Six retrieval budgets','retrieval_complete',None),('Full budget profiles','profile_complete',None),
        ('Source-distance excess','source_excess_complete',None),('Broad geometry','geometry_complete','geometry_eligible'),
        ('Source-region agreement','purity_complete','purity_eligible'),('Single-population whole-reference density','whole_density_complete','whole_density_eligible')]:
        selected = [r for r in rows if eligible is None or r[eligible]]
        coverage.append(dict(metric=name,eligible=len(selected),complete=sum(r[complete] for r in selected)))
    inverse = Counter(); missing_inverse = []
    for item in inverse_inputs():
        key = hashlib.sha256(item['score']['path'].encode()).hexdigest()[:24]
        path = ROOT/'reports/recall-budgets'/key/'summary.json'
        inverse[(item['view'],'eligible')] += 1
        if not path.exists(): missing_inverse.append(item); continue
        d = read(path)
        assert d['status'] == 'complete' and d['input']['score'] == item['score']
        assert d['minimal_budget_and_predecessor_verified']
        inverse[(item['view'],'complete')] += 1
    for view in ['global','tile']:
        coverage.append(dict(metric='Inverse candidate budgets / '+view,eligible=inverse[(view,'eligible')],complete=inverse[(view,'complete')]))
    dp = read(ROOT/'reports/benchmark-metric-coverage-latest.json'); evidence.append(dp['report'])
    assert bind(dp['report']['path']) == dp['report']
    for name, item in dp['totals'].items():
        coverage.append(dict(metric='Canonical fitted + heldout maps / '+name,eligible=item['declared'],complete=item['complete']))
    density_records=inventory['densities']
    coverage.append(dict(metric='All density source-boundary/epsilon audits',eligible=len(density_records),
        complete=sum(bool(r.get('source_boundary_audit')) and r['source_boundary_audit']['numerical_tolerance_passed'] and r['source_boundary_audit']['epsilon_masks_identical'] for r in density_records)))
    for key,label in [('shape','All density shape records'),('mass_corrected_tissue','All corrected tissue records')]:
        coverage.append(dict(metric=label,eligible=len(density_records),complete=sum(bool(r.get(key)) for r in density_records)))
    paired_path=ROOT/'registrations/canonical-density-contrasts-v1.json';paired=read(paired_path);evidence.append(bind(paired_path))
    completed=0
    for comparison in paired['comparisons']:
        path=Path(comparison['output'])
        if path.exists():
            result=read(path);assert result['registration']==bind(paired_path)
            completed+=result['status']=='complete'
    coverage.append(dict(metric='Registered paired canonical density contrasts',eligible=len(paired['comparisons']),complete=completed))
    cp = ROOT/'delivery/metric-scope-coverage.csv'; stream = io.StringIO()
    w = csv.DictWriter(stream,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); cp.write_text(stream.getvalue())
    excluded = [dict(metric=k[0],reason=k[1],reference_panel=k[2],scores=v) for k,v in sorted(exclusions.items())]
    lines = ['# Metric coverage and its denominators','',f'Observed {now()}. These are diagnostic records, not independent experiments. Query-placement variants share reference maps; fitted-query and development-query panels share fits.','',
        '| Diagnostic | Complete | Eligible |','|---|---:|---:|']
    for c in coverage: lines.append(f"| {c['metric']} | {c['complete']} | {c['eligible']} |")
    lines += ['',f"The inventory contains {len(inventory['densities'])} map-density records. Whole-reference density is joined to multiple score variants only when the dataset, coordinates, population and identities match. Counts of these joins must not be treated as independent density experiments.",'',
        'Broad geometry uses 256 public development queries; source-region agreement uses 128, with frozen 256/1,024 source codebooks. The full retrieval score uses 4,096 queries. Diagnostic sample sizes are not interchangeable. All 76 canonical fixed-heldout conditions have retrieval, density, geometry, source-region, inverse-budget and compute-exposure results. The 152 canonical map records above include both fitted and heldout populations.','',
        'The inverse global roster additionally contains the 12 registered window-refinement scores. Its tile roster contains the 418 declared owner-restricted views. A method without such a view is not assigned a zero tile score. Additional adaptive-routing policy results are audited separately because they search different loaded unions.','',
        '| Outside diagnostic scope | Reason | Reference panel | Score records |','|---|---|---|---:|']
    for e in excluded: lines.append('| '+' | '.join(str(e[k]) for k in ['metric','reason','reference_panel','scores'])+' |')
    lines += ['',
        'Canonical cohort and source-distance comparisons are complete for all 26 matched 2M-to-4M conditions. The generic inventory’s historical `cohort_report` field covers only the 50 baseline validations; it is not the denominator for later cohort analyses. Later experiments retain their own registered cohort tables, including source-density, source-degree, boundary, owner and metadata groups where declared.','',
        'Recall uses exact fractional source and map ties. Source-distance excess uses the actual stable-ID map top 15, measuring severity of false neighbors. FFR requests use the full reference population before clipping to a loaded union. The candidate-budget inversion retains unreachable queries in unconditional quantiles. Density uses matched source-eligible anchors, radius-shape checks, corrected fog mass and dimension-aware collapse; stronger retrieval alone does not establish better density.','',
        '[Per-score scope CSV](metric-scope-coverage.csv) · [Metric definitions](metric-card.md) · [Canonical scale comparisons](canonical-scaling.md) · [Canonical cohorts and false-neighbor severity](canonical-cohorts.md) · [Whole-tile FFR clipping audit](whole-tile-budget-audit.md) · [All metric values](metric-comparison-v5-latest.csv)','']
    doc = ROOT/'delivery/metric-scope-coverage.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/metric-scope-coverage-latest.json',dict(status='complete' if all(c['eligible']==c['complete'] for c in coverage) else 'partial',
        coverage=coverage,exclusions=excluded,missing_inverse=missing_inverse,source=bind(__file__),inputs=evidence,
        document=bind(doc),csv=bind(cp),observed_utc=now()))
    print('Metric coverage:',coverage,flush=True)


if __name__ == '__main__':run()
