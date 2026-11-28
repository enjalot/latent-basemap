"""R22: select safeguarded partial steps from the frozen R21 candidates."""
from .common import *
from . import leaf_convex_core as core
from . import leaf_refinement as previous
from . import leaf_refinement_core as leaf
from . import adaptive_reference_core as adaptive
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import time
import sys

QUAL = ROOT/'reports/leaf-convex-qualification-v1.json'
MASTER = ROOT/'registrations/round22-leaf-convex-v1.json'
ARMS = ['endpoint_guard', 'convex_guard']


def paths(count):
    count = int(count); assert count in [1000000, 4000000]; tag = f'{count//1000000}m'
    return (ROOT/'registrations'/f'round22-leaf-convex-{tag}-v1.json',
            ROOT/'data/leaf-convex'/f'reference{tag}-v1',
            ROOT/'reports'/f'round22-leaf-convex-{tag}-source-v1.json')


def validate():
    previous.validate(); q = read(QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    assert q['source_recall_core'] == bind(adaptive.__file__)
    if MASTER.exists():
        r = read(MASTER)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)
        assert r['prior_experiment'] == bind(previous.MASTER)


def stage():
    validate(); cases = []
    for count in [1000000, 4000000]:
        oldreg, _, oldout = previous.paths(count); prior = read(oldreg); result = read(oldout)
        assert result['status'] == 'complete' and result['registration'] == bind(oldreg)
        assert not any(a['source_gate_passed'] for a in result['arms'])
        rp, folder, out = paths(count)
        cases.append(dict(reference_count=count, source_support_rows=2000000, panel=prior['panel'],
            baseline_name=prior['baseline_name'], baseline_fit=prior['baseline_fit'],
            prior_registration=bind(oldreg), prior_source=bind(oldout), blocks=prior['blocks'],
            split_roots=prior['split_roots'], modified_reference_count=prior['modified_reference_count'],
            registration=str(rp), folder=str(folder), output=str(out)))
    immutable(MASTER, dict(status='registered', round=22, source=bind(Path(__file__)), qualification=bind(QUAL),
        prior_experiment=bind(previous.MASTER), cases=cases, arms=ARMS, primary='convex_guard',
        alphas=core.ALPHAS, candidate_updates=core.DOSES, workers=4,
        motivation='R21 full updates reduce the aggregate source proxy at both reference scales. Test whether a local baseline safeguard and smaller displacements retain useful changes without accepting that aggregate loss.',
        selection='Within each already selected split leaf, compare the unchanged map and the two saved R21 endpoint layouts. The endpoint control accepts only a strict source-recall-sum improvement. The primary also tests convex fractions1/8,1/4,1/2 toward each endpoint. Baseline wins ties, then smaller fraction, then fewer candidate updates. Every leaf has one choice shared by all its reference points; no point changes owner.',
        source_proxy='Unchanged original-root source15 targets, denominator15, fractional map-cutoff ties and excluded targets counted as misses. Sum leaf gains and divide by the full reference count; unsplit leaves stay bitwise unchanged.',
        source_gate=dict(minimum_full_population_proxy_gain=.001, primary='convex_guard',
            mandatory_control='If the primary passes, evaluate both the endpoint control and primary regardless of the endpoint control\'s own gain. Additional gain over the endpoint control is reported and is not a second selection threshold.'),
        query_policy='At1M, the convex source gate admits both policies. At4M, its convex source gate admits both policies; additionally every policy passing the1M query gate transfers even if the4M source gate fails, with its endpoint control retained. Report every admitted result.',
        query_baseline='The same R7 b0010 reference map with the same four-start inserter. Full line2 placement is a descriptive secondary. Also compare convex versus endpoint policy with all six paired budgets.',
        query_gate=read(previous.MASTER)['query_gate'],
        metrics=read(previous.MASTER)['metrics'],
        transfer='Every4M query-passing policy transfers to both actual2M/4M-support direct512 b0010 reference4M parents. Its candidate generation uses both independent100/250 refinements even if their full updates fail. Every admitted matched-support result is retained. No automatic8M work. Numerical query and transfer adapters require qualification before their outcomes are computed.',
        related_literature=dict(citation='Guermond, Popov and Tomas (2019), Invariant domain preserving discretization-independent schemes and convex limiting for hyperbolic systems',
            source='https://arxiv.org/abs/1807.02563',
            adaptation='Borrow a safe baseline plus bounded convex correction. A rectangle is convex, so blends of these in-leaf coordinates preserve tile membership. Rank recall is discontinuous and is not assumed quasiconcave: it is checked exactly on a finite grid, and no PDE conservation, accuracy or invariant-domain theorem is asserted for this quality score.'),
        cost='No new optimizer work in this screen. Production cost still includes the reused R21 candidate generation, totaling independent100+250 updates on modified leaves, plus this selection. Savings from cached candidates are not an end-to-end method speed claim.',
        resources=dict(blocks=sum(len(c['blocks']) for c in cases), seconds_per_block=600,
            threads=4, memory_gib=4, aggregate_additional_disk_gib=1., gpu_source_work=False,
            original_campaign_caps_and_fit_cutoff_unchanged=True),
        protected_roles_opened=False, registered_utc=now()))
    for c in cases:
        n = c['reference_count']; rp, folder, out = paths(n)
        immutable(rp, dict(c, status='registered', master=bind(MASTER), source=bind(Path(__file__)),
            qualification=bind(QUAL), registered_utc=now()))
        deps = []
        for i in range(len(c['blocks'])):
            identifier = f'r22-leaf-convex-{n//1000000}m-block{i:03d}'
            artifact = folder/f'block{i:03d}.json'; deps.append(artifact)
            job(identifier, [PYTHON, '-m', MODULE+'.leaf_convex', 'block', n, i], fit=True,
                seconds=600, threads=4, memory=4, disk=.03, outputs=[artifact],
                dependencies=[MASTER, rp, QUAL, c['prior_source']['path']], priority=54)
            validate_job(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
        job(f'r22-leaf-convex-{n//1000000}m-source-readout',
            [PYTHON, '-m', MODULE+'.leaf_convex', 'source_readout', n],
            seconds=300, threads=2, memory=4, disk=.15, outputs=[out], dependencies=deps, priority=35)
    print('R22 safeguarded partial steps registered jointly at1M/4M before candidate selection.', flush=True)


def worker(args):
    count, parent = map(int, args)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic(); rp, folder, _ = paths(count); reg = read(rp)
        assert bind(reg['prior_registration']['path']) == reg['prior_registration']
        prior = read(reg['prior_registration']['path'])
        oldfolder = Path(prior['folder'])/f'parent{parent:04d}'
        oldrecord = read(oldfolder/'complete.json'); assert oldrecord['registration'] == reg['prior_registration']
        assert bind(oldrecord['arrays']['path']) == oldrecord['arrays']
        graph = prior['graphs'][parent]; assert bind(graph['path']) == graph
        with np.load(graph['path']) as a:
            rows, neighbors = adaptive.reference_prefix(a['rows'], a['indices'], count)
        p = read(prior['baseline_partition']['path']); labels = np.load(p['owner']['path'], mmap_mode='r')[:count][rows]
        lower, upper = np.load(p['lower']['path']), np.load(p['upper']['path'])
        before = np.asarray(np.load(prior['baseline_coordinates']['path'], mmap_mode='r')[rows])
        with np.load(oldrecord['arrays']['path']) as a:
            np.testing.assert_array_equal(rows, a['rows'])
            proposals = {dose: a[f'coordinates_{dose}'].copy() for dose in core.DOSES}
            expected = {dose: a['source_recall_before' if dose == 0 else f'source_recall_{dose}'].copy()
                        for dose in [0, *core.DOSES]}
        coordinates = {arm: before.copy() for arm in ARMS}
        scores = {arm: np.empty(len(rows)) for arm in ARMS}; baseline = np.empty(len(rows)); choices = []
        seen = np.zeros(len(rows), bool)
        for label in np.unique(labels):
            selected, _, targets = leaf.leaf_inputs(neighbors, labels, label)
            assert not seen[selected].any(); seen[selected] = True
            result = core.select(before[selected], {d: v[selected] for d, v in proposals.items()},
                                 targets, lower[label], upper[label])
            np.testing.assert_array_equal(result['baseline_scores'], expected[0][selected])
            for dose in core.DOSES:
                endpoint = next(r for r in result['candidates'] if r['alpha'] == 1 and r['updates'] == dose)
                assert endpoint['score_sum'] == float(expected[dose][selected].sum())
            baseline[selected] = result['baseline_scores']
            for arm in ARMS:
                coordinates[arm][selected] = result['coordinates'][arm]
                scores[arm][selected] = result['scores'][arm]
            choices.append(dict(leaf=int(label), population=len(selected),
                baseline_score_sum=float(result['baseline_scores'].sum()), selections=result['selections'],
                candidates=result['candidates'], original_baseline_and_endpoints_replayed=True))
        assert seen.all()
        out = folder/f'parent{parent:04d}'; out.mkdir(parents=True)
        arrays = dict(rows=rows, source_recall_before=baseline)
        for arm in ARMS:
            arrays['coordinates_'+arm] = coordinates[arm]; arrays['source_recall_'+arm] = scores[arm]
        path = out/'arrays.npz'; np.savez(path, **arrays)
        record = dict(status='complete', registration=bind(rp), source=bind(Path(__file__)),
            parent=parent, population=len(rows), arrays=bind(path), choices=choices,
            baseline_source_recall_sum=float(baseline.sum()),
            source_recall_sums={arm: float(scores[arm].sum()) for arm in ARMS},
            prior_candidate_record=bind(oldfolder/'complete.json'), queries_read=False, evaluation_truth_read=False,
            worker_seconds=time.monotonic()-start, completed_utc=now())
        immutable(out/'complete.json', record)
        return record


def block(count, index):
    validate(); count, index = int(count), int(index); rp, folder, _ = paths(count); reg = read(rp)
    assert reg['master'] == bind(MASTER); start = time.monotonic(); roots = reg['blocks'][index]
    with mp.get_context('spawn').Pool(4) as pool:
        records = list(pool.imap_unordered(worker, [(count, parent) for parent in roots], chunksize=1))
    records.sort(key=lambda r: r['parent']); assert [r['parent'] for r in records] == roots
    immutable(folder/f'block{index:03d}.json', dict(status='complete', registration=bind(rp), records=records,
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R22 source block', count, index, round(time.monotonic()-start, 2), flush=True)


def source_readout(count):
    validate(); count = int(count); rp, folder, output = paths(count); reg = read(rp)
    prior = read(reg['prior_registration']['path']); records = []
    for index in range(len(reg['blocks'])):
        block = read(folder/f'block{index:03d}.json'); assert block['registration'] == bind(rp)
        records.extend(block['records'])
    assert [r['parent'] for r in records] == reg['split_roots']
    baseline = np.load(prior['baseline_coordinates']['path'], mmap_mode='r')
    coordinates = {arm: np.asarray(baseline).copy() for arm in ARMS}; seen = np.zeros(count, bool)
    before = 0.; totals = {arm: 0. for arm in ARMS}; counts = {arm: {} for arm in ARMS}
    for record in records:
        assert bind(record['arrays']['path']) == record['arrays']
        with np.load(record['arrays']['path']) as a:
            rows = a['rows']; assert not seen[rows].any(); seen[rows] = True
            assert float(a['source_recall_before'].sum()) == record['baseline_source_recall_sum']
            before += record['baseline_source_recall_sum']
            for arm in ARMS:
                assert float(a['source_recall_'+arm].sum()) == record['source_recall_sums'][arm]
                totals[arm] += record['source_recall_sums'][arm]
                coordinates[arm][rows] = a['coordinates_'+arm]
        for choice in record['choices']:
            for arm in ARMS:
                s = choice['selections'][arm]; key = f"u{s['updates']}-a{s['alpha']}"
                counts[arm][key] = counts[arm].get(key, 0)+choice['population']
    assert int(seen.sum()) == reg['modified_reference_count']
    p = read(prior['baseline_partition']['path']); owner = np.load(p['owner']['path'], mmap_mode='r')[:count]
    lo, hi = np.load(p['lower']['path']), np.load(p['upper']['path']); arms = []
    for arm in ARMS:
        value = coordinates[arm]; np.testing.assert_array_equal(value[~seen], baseline[~seen])
        assert np.isfinite(value).all() and np.all((value >= lo[owner]) & (value < hi[owner]))
        path = folder/(arm+'.npy'); np.save(path, value); gain = (totals[arm]-before)/count
        arms.append(dict(arm=arm, coordinates=bind(path), full_population_source_proxy_gain=gain,
            modified_reference_source_recall_before=before/int(seen.sum()),
            modified_reference_source_recall_after=totals[arm]/int(seen.sum()),
            own_source_threshold_passed=gain >= read(MASTER)['source_gate']['minimum_full_population_proxy_gain'],
            selected_reference_counts=counts[arm], unchanged_references_bitwise=True,
            fixed_membership_and_bounds=True))
    assert totals['convex_guard'] >= totals['endpoint_guard'] >= before
    admitted = next(a for a in arms if a['arm'] == 'convex_guard')['own_source_threshold_passed']
    immutable(output, dict(status='complete', registration=bind(rp), master=bind(MASTER),
        qualification=bind(QUAL), source=bind(Path(__file__)), records=records, arms=arms,
        source_gate_passed=admitted, both_policies_admitted_by_primary=admitted,
        convex_minus_endpoint_full_population_gain=(totals['convex_guard']-totals['endpoint_guard'])/count,
        reference_count=count, source_support_rows=2000000, reference_population=reg['panel'],
        modified_reference_count=int(seen.sum()), query_coordinates_read=False, query_truth_read=False,
        candidate_optimizer_work_reused=reg['prior_source'], additional_optimizer_updates=0,
        completed_utc=now()))
    print('R22 source readout', count, [(a['arm'], a['full_population_source_proxy_gain']) for a in arms], admitted, flush=True)


if __name__ == '__main__':
    {'stage': stage, 'block': block, 'source_readout': source_readout}[sys.argv[1]](*sys.argv[2:])
