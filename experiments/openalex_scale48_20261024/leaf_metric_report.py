"""Close R24 while retaining all identity choices, candidate losses and costs."""
from .common import *
from . import leaf_metric as experiment
from . import leaf_metric_evaluation as evaluation
import csv
import numpy as np


OUT = ROOT/'reports/round24-leaf-metric-closed-v1.json'


def run():
    rows = []; evidence = []; costs = []; candidate_rows = []; closures = []
    for n in [1000000, 4000000]:
        rp, _, out = experiment.paths(n); reg = read(rp); result = read(out)
        assert result['status'] == 'complete' and result['registration'] == bind(rp)
        assert result['master'] == bind(experiment.MASTER) and not result['source_gate_passed']
        assert not result['query_coordinates_read'] and not result['query_truth_read']
        baseline = np.load(reg['baseline_coordinates']['path'], mmap_mode='r')
        history = [h for record in result['records'] for h in record['history']]
        receipts = []
        for index in range(len(reg['blocks'])):
            p = ROOT/'jobs'/f'r24-leaf-metric-{n//1000000}m-block{index:03d}'/'receipt.json'
            d = read(p); assert d['status'] == 'complete'; receipts.append((p, d))
        costs.append(dict(reference_count=n,
            scheduler_wall_work_seconds=sum(d['wall_seconds'] for _, d in receipts),
            charged_cpu_seconds=sum(d['charged_cpu_seconds'] for _, d in receipts),
            maximum_per_block_sampled_rss_gib=max(d['peak_sampled_rss_bytes'] for _, d in receipts)/1024**3,
            receipts=[bind(p) for p, _ in receipts]))
        for arm in result['arms']:
            name = arm['arm']; gate = evaluation.case(n, name)['gate']; closed = read(gate)
            assert not closed['query_evaluated'] and not closed['query_gate_passed']
            assert closed['registration'] == bind(evaluation.REG); closures.append(bind(gate))
            value = np.load(arm['coordinates']['path'], mmap_mode='r')
            np.testing.assert_array_equal(value, baseline)
            changed = [h for h in history if h['proposed'][name]['candidate_id'] != 0]
            assert not changed and arm['full_population_source_proxy_gain'] == 0
            rows.append(dict(reference_count=n, source_support_rows=2000000,
                reference_panel=result['reference_population'], arm=name,
                affected_leaves=len(history), proposed_nonidentity_leaves=len(changed),
                full_population_source_proxy_gain=arm['full_population_source_proxy_gain'],
                final_coordinates_bitwise_baseline=True, source_gate_passed=False,
                query_evaluated=False, source_report=str(out)))
        for record in result['records']:
            for h in record['history']:
                for candidate in h['candidates']:
                    candidate_rows.append(dict(reference_count=n, parent=record['parent'], leaf=h['leaf'],
                        population=h['population'], candidate_id=candidate['id'], exponent=candidate['exponent'],
                        angle=candidate['angle'], uniform_fit_scale=candidate['scale'],
                        baseline_source_recall_sum=h['baseline_score_sum'],
                        candidate_source_recall_sum=candidate['source_recall_sum'],
                        mean_leaf_source_recall_change=(candidate['source_recall_sum']-h['baseline_score_sum'])/h['population']))
        evidence.append(bind(out))
    immutable(OUT, dict(status='complete', registration=bind(experiment.MASTER), evidence=evidence,
        query_admission_closures=closures, records=rows, costs=costs,
        both_primary_source_gates_failed=True, every_leaf_selected_identity_before_root_guard=True,
        no_new_query_map_or_query_quality_evaluation=True, actual_support_transfer_not_triggered=True,
        source=bind(Path(__file__)), completed_utc=now()))
    artifacts = []
    for name, values in [('round24-leaf-metric-screen.csv', rows), ('round24-leaf-metric-candidates.csv', candidate_rows)]:
        p = ROOT/'delivery'/name
        with p.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
        artifacts.append(bind(p))
    lines = ['# Bounded anisotropic leaf metrics retain the original layout', '',
        'Every tested leaf selects identity before the whole-root safeguard: 351 leaves at 1M references and 463 at 4M. Both axis and oriented controls therefore reproduce the baseline coordinates bitwise and gain zero source recall. Both registered source gates fail. No new query map is evaluated and no actual-support transfer follows.', '',
        '| References | Policy | Leaves tested | Nonidentity choices | Source-recall gain |',
        '| ---: | --- | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['reference_count']:,} | {r['arm']} | {r['affected_leaves']} | {r['proposed_nonidentity_leaves']} | 0 pp |")
    lines += ['',
        'The axis policy tries identity plus six stretches. The oriented policy also tries six stretches along axes rotated by 45 degrees. Each positive-definite transform acts about the fixed leaf center and shrinks uniformly only as needed to remain inside its existing rectangle. Candidate selection uses original-root source15 targets, with excluded targets retained as misses. Identity wins ties. The final root guard checks competition across child boundaries, but it has no changed candidate to accept here.', '',
        'This rejects the registered finite transform grid on the existing R7 b0010 layouts. It does not establish a global optimum or rule out smaller transforms, non-affine changes, different partitions or more output dimensions. All 10,582 leaf/candidate evaluations are retained in the candidate CSV.', '',
        '| References | Summed scheduler work | Charged CPU time | Largest sampled block RSS |',
        '| ---: | ---: | ---: | ---: |']
    assert len(candidate_rows) == 10582
    for c in costs:
        lines.append(f"| {c['reference_count']:,} | {c['scheduler_wall_work_seconds']:.2f} s | {c['charged_cpu_seconds']:.2f} s | {c['maximum_per_block_sampled_rss_gib']:.3f} GiB |")
    lines += ['',
        'Block durations are overlapping work sums, not campaign elapsed time. No gradient optimization is added. The 1M heldout and 4M projection populations share 2M source support; they are not a nested reference-count curve.', '',
        'The related idea is local orientation and stretching from [Loseille and Alauzet’s continuous mesh framework](https://epubs.siam.org/doi/10.1137/090754078). Here a finite metric grid is scored directly on source-neighbor ranks. No mesh connectivity, interpolation-error estimator, PDE solver or continuous optimality theorem is implemented.', '',
        '[All source outcomes](round24-leaf-metric-screen.csv) · [Every candidate](round24-leaf-metric-candidates.csv) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/round24-leaf-metric-screen.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round24-leaf-metric-delivery-v1.json', dict(status='complete', closure=bind(OUT),
        document=bind(doc), csv=artifacts, source=bind(Path(__file__)), completed_utc=now()))
    print('R24 closed with identity at every leaf;', len(candidate_rows), 'candidate evaluations retained', flush=True)


if __name__ == '__main__': run()
