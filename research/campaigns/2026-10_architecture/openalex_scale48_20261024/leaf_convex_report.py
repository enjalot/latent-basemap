"""Close R22 after both prospective source gates fail."""
from .common import *
from . import leaf_convex as experiment
import csv


def run():
    rows = []; evidence = []; costs = []
    for n in [1000000, 4000000]:
        rp, _, out = experiment.paths(n); reg = read(rp); result = read(out)
        assert result['status'] == 'complete' and result['registration'] == bind(rp)
        assert result['master'] == bind(experiment.MASTER) and not result['source_gate_passed']
        assert not result['query_coordinates_read'] and not result['query_truth_read']
        receipts = []
        for i in range(len(reg['blocks'])):
            p = ROOT/'jobs'/f'r22-leaf-convex-{n//1000000}m-block{i:03d}'/'receipt.json'
            d = read(p); assert d['status'] == 'complete'; receipts.append((p, d))
        costs.append(dict(reference_count=n, scheduler_wall_work_seconds=sum(d['wall_seconds'] for _, d in receipts),
            charged_cpu_seconds=sum(d['charged_cpu_seconds'] for _, d in receipts),
            maximum_per_block_sampled_rss_gib=max(d['peak_sampled_rss_bytes'] for _, d in receipts)/1024**3,
            receipts=[bind(p) for p, _ in receipts]))
        for arm in result['arms']:
            unchanged = arm['selected_reference_counts'].get('u0-a0.0', 0)
            rows.append(dict(reference_count=n, source_support_rows=2000000, reference_panel=result['reference_population'],
                arm=arm['arm'], full_population_source_proxy_gain=arm['full_population_source_proxy_gain'],
                selected_reference_count=result['modified_reference_count']-unchanged,
                selected_fractions_and_doses=arm['selected_reference_counts'], source_gate_passed=False,
                source_report=str(out), query_evaluated=False))
        evidence.append(bind(out))
    closure = ROOT/'reports/round22-leaf-convex-closed-v1.json'
    immutable(closure, dict(status='complete', registration=bind(experiment.MASTER), evidence=evidence,
        records=rows, costs=costs, both_primary_source_gates_failed=True,
        no_query_map_or_query_quality_evaluation=True, actual_support_transfer_not_triggered=True,
        source=bind(Path(__file__)), completed_utc=now()))
    table = ROOT/'delivery/round22-leaf-convex-screen.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ['# Safeguarded partial steps retain too little improvement', '',
        'Both source scales fail the frozen 0.1 percentage-point admission threshold. Keeping the original leaf whenever a candidate is worse '
        'prevents an aggregate loss, but the accepted improvements are negligible. No query evaluation or actual-support transfer follows.', '',
        '| References | Policy | Full-population source proxy gain | References assigned a changed candidate |',
        '|---:|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['reference_count']:,} | {r['arm']} | {100*r['full_population_source_proxy_gain']:.7f} pp | {r['selected_reference_count']:,} |")
    lines += ['', 'The endpoint control chooses among the original layout and the independent 100/250-update endpoints within each fixed leaf. '
        'The primary also tries one-eighth, one-quarter and one-half of each displacement. Selection uses only original-root source15 recovery '
        'with denominator 15 and cutoff-tie weights. Exact ties retain the original layout, then prefer the smaller step and lower update budget.', '',
        'At 1M, every full endpoint is rejected. Only one-eighth steps are selected for 10,879 references. At 4M, the full-endpoint control changes '
        '331 references; the primary assigns a changed candidate to 2,021. These small accepted subsets still contribute too little to the full-population objective.', '',
        '| References | Summed scheduler work | Charged CPU time | Largest sampled block RSS |',
        '|---:|---:|---:|---:|']
    for c in costs:
        lines.append(f"| {c['reference_count']:,} | {c['scheduler_wall_work_seconds']:.2f} s | {c['charged_cpu_seconds']:.2f} s | "
                     f"{c['maximum_per_block_sampled_rss_gib']:.3f} GiB |")
    lines += ['', 'This screen reuses the frozen R21 candidates and adds no optimizer updates. A production implementation would still pay '
        'for those independent 100+250 updates plus selection. Summed overlapping block work is not elapsed campaign time.', '',
        'The unusual related idea is [convex limiting for numerical conservation laws](https://arxiv.org/abs/1807.02563): retain a known admissible '
        'state and limit a proposed correction. Here the convex property guarantees only box membership. Rank recall is discontinuous, so it is '
        'checked directly on a finite grid; no conservation, accuracy or PDE quality guarantee is claimed.', '',
        'Both scales were registered before selection. They use different reference populations—1M heldout and a 4M projection prefix—under '
        'the same 2M source support, and do not define a nested scaling law.', '',
        '[Full source results](round22-leaf-convex-screen.csv) · [Candidate generation](round21-leaf-refinement-screen.md) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/round22-leaf-convex-screen.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round22-leaf-convex-delivery-v1.json', dict(status='complete', closure=bind(closure),
        document=bind(doc), csv=bind(table), source=bind(Path(__file__)), completed_utc=now()))
    print(json.dumps(dict(closed=True, query_maps=0, costs=[{k: v for k, v in c.items() if k != 'receipts'} for c in costs])))


if __name__ == '__main__': run()
