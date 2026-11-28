"""R24: guarded anisotropic metric selection within frozen child tiles."""
from .common import *
from . import leaf_metric_core as core
from . import leaf_refinement as previous
from . import adaptive_reference_core as adaptive
from .qualify_leaf_metric import QUAL
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import sys
import time

MASTER = ROOT/'registrations/round24-leaf-metric-v1.json'


def paths(count):
    count = int(count); assert count in [1000000, 4000000]
    tag = f'{count//1000000}m'
    return (ROOT/'registrations'/f'round24-leaf-metric-{tag}-v1.json',
            ROOT/'data/leaf-metric'/f'reference{tag}-v1',
            ROOT/'reports'/f'round24-leaf-metric-{tag}-source-v1.json')


def validate():
    previous.validate(); q = read(QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    assert q['source_recall_core'] == bind(adaptive.__file__)
    if MASTER.exists():
        r = read(MASTER)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)


def stage():
    validate(); cases = []
    for count in [1000000, 4000000]:
        prior_reg, _, _ = previous.paths(count)
        prior = read(prior_reg)
        assert prior['master'] == bind(previous.MASTER)
        rp, folder, out = paths(count)
        case = previous.plan(count)
        case.update(prior_plan=bind(prior_reg), registration=str(rp), folder=str(folder), output=str(out))
        cases.append(case)
    immutable(MASTER, dict(status='registered', round=24, source=bind(Path(__file__)), core=bind(core.__file__),
        qualification=bind(QUAL), cases=cases, arms=core.ARMS, primary='oriented_metric', workers=4,
        producer_protocol_origin=bind(Path(__file__).with_name('leaf_orientation.py')),
        preceding_result=bind(ROOT/'reports/round23-leaf-orientation-closed-v1.json'),
        motivation='R23 reflections preserve within-leaf distances and recover very few cross-leaf neighbors. Test bounded changes to the local distance metric itself while retaining the frozen hierarchy and original geometry as a safeguard.',
        parent='Already selected R7 b0010 at each reference population, both based on2M source support and nested256-to512 roots. No repartitioning, gradient optimizer, tile swaps or query-informed parameter selection.',
        candidates=core.CANDIDATES,
        transform='Apply a symmetric positive-definite linear transform about the fixed leaf rectangle center: eigenvalues sqrt(r) and1/sqrt(r), ratio r=2**exponent. Axis control uses orientation0; the primary also uses45degrees. Uniformly shrink each candidate by at most1 to fit a98percent-centered rectangle, without clipping or translating individual points. Identity is an exact copy, with no recentering or shrinkage.',
        selection='Within each leaf maximize aggregate original-root-source15 recall among references in that leaf; excluded source targets remain misses. Identity wins ties. Candidate order uses increasing absolute exponent,negative before positive,andaxis before45degrees. Require gain greater than1e-12 times leaf population. Then score all selected leaves together against the full original root. If the root gain does not exceed1e-12 times root population, revert that entire root to baseline. Individual point recall need not be monotone; each selected leaf aggregate and final root aggregate are.',
        source_proxy='Full original-root source15 recall,including competition across child leaves,after the root safeguard. Sum gains across split roots anddivide by the full reference count; unsplit roots contribute zero. This is the same final conditional proxy asR23,not global query recall. The primary contains more local candidates,but its root-guarded aggregate is not assumed to beat the axis control.',
        source_gate=dict(primary='oriented_metric', minimum_full_population_proxy_gain=.001,
            controls='When the primary passes,evaluate both oriented and axis metrics regardless of the axis threshold.'),
        query_policy='At1M evaluate both metrics if the primary source gate passes. At4M evaluate both if its primary source gate passes; additionally every metric passing the1M query gate transfers even if the4M source gate fails. Report all admitted outcomes.',
        query_baseline='Same R7 b0010 reference map and same four-start querymultistart_ff4_s2 inserter; line2 is descriptive. Compare oriented versus axis metrics on all six budgets without selecting the better arm.',
        query_gate=read(previous.MASTER)['query_gate'], metrics=read(previous.MASTER)['metrics'],
        transfer='Every4M query-passing metric transfers to both actual2M- and4M-support direct512 b0010 reference4M parents. Retain all matched results. No8M extension. Query andtransfer adapters require qualification before numerical query outcomes are produced.',
        related_literature=dict(citation='Loseille andAlauzet (2011), Continuous Mesh Framework PartI: Well-Posed Continuous Interpolation Error',
            source='https://epubs.siam.org/doi/10.1137/090754078',
            adaptation='Borrow local metric orientation andanisotropic stretching from adaptive simulation meshes. Here a finite chart transform isselected by source retrieval; no mesh connectivity,interpolation-error estimator,finite-element solver orcontinuous optimality theorem isimplemented.'),
        metric_learning_connection=dict(citation='Goldberger etal. (2004), Neighbourhood Components Analysis',
            source='https://papers.nips.cc/paper_files/paper/2004/file/42fe880812925e520249e808937738d2-Paper.pdf',
            distinction='The quadratic metric identity Q=A.T@A motivates a finite search. This isnot the paper\'s stochastic supervised classification objective orgradient learner; source15 rank recovery ischecked directly.'),
        mathematical_scope='The linear map changes within-leaf neighbor distances anddensity. Positive definiteness andfixed bounds do not imply global query quality. Both controls receive all retrieval,FFR,density,shape,fog,source-distance andloading checks after source admission.',
        resources=dict(blocks=sum(len(c['blocks']) for c in cases), seconds_per_block=600,
            threads=4, memory_gib=4, aggregate_additional_disk_gib=.6, gpu_source_work=False,
            original_campaign_caps_and_fit_cutoff_unchanged=True),
        protected_roles_opened=False, registered_utc=now()))
    for c in cases:
        n = c['reference_count']; rp, folder, out = paths(n)
        immutable(rp, dict(c, status='registered', master=bind(MASTER), source=bind(Path(__file__)),
            qualification=bind(QUAL), registered_utc=now()))
        dependencies = []
        for i in range(len(c['blocks'])):
            identifier = f'r24-leaf-metric-{n//1000000}m-block{i:03d}'
            artifact = folder/f'block{i:03d}.json'; dependencies.append(artifact)
            job(identifier, [PYTHON, '-m', MODULE+'.leaf_metric', 'block', n, i], fit=True,
                seconds=600, threads=4, memory=4, disk=.02, outputs=[artifact],
                dependencies=[MASTER, rp, QUAL], priority=54)
            validate_job(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
        job(f'r24-leaf-metric-{n//1000000}m-source-readout',
            [PYTHON, '-m', MODULE+'.leaf_metric', 'source_readout', n],
            seconds=300, threads=2, memory=4, disk=.15, outputs=[out], dependencies=dependencies, priority=35)
    print('R24 bounded local metrics registered jointly at1M/4M before selection', flush=True)


def worker(args):
    count, parent = map(int, args)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic(); rp, folder, _ = paths(count); reg = read(rp)
        graph = reg['graphs'][parent]; assert bind(graph['path']) == graph
        with np.load(graph['path']) as a:
            rows, neighbors = adaptive.reference_prefix(a['rows'], a['indices'], count)
        partition = read(reg['baseline_partition']['path'])
        labels = np.load(partition['owner']['path'], mmap_mode='r')[:count][rows]
        lower, upper = np.load(partition['lower']['path']), np.load(partition['upper']['path'])
        before = np.asarray(np.load(reg['baseline_coordinates']['path'], mmap_mode='r')[rows])
        assert before.dtype == np.float64
        result = core.select(before, neighbors[:, 1:16], labels, lower, upper)
        out = folder/f'parent{parent:04d}'; out.mkdir(parents=True)
        arrays = dict(rows=rows, source_recall_before=result['baseline_scores'])
        states = {}
        for arm, value in result['arms'].items():
            arrays['coordinates_'+arm] = value['coordinates']; arrays['source_recall_'+arm] = value['scores']
            states[arm] = {str(k): dict(candidate_id=v, population=int(np.sum(labels == k))) for k, v in value['states'].items()}
        path = out/'arrays.npz'; np.savez(path, **arrays)
        record = dict(status='complete', registration=bind(rp), source=bind(Path(__file__)),
            parent=parent, population=len(rows), arrays=bind(path), states=states,
            baseline_source_recall_sum=float(result['baseline_scores'].sum()),
            source_recall_sums={arm: float(value['scores'].sum()) for arm, value in result['arms'].items()},
            history=result['history'], root_guards=result['root_guards'], candidate_rejections=result['candidate_rejections'],
            within_leaf_aggregate_source_recall_nondecreasing=True, queries_read=False, evaluation_truth_read=False,
            worker_seconds=time.monotonic()-start, completed_utc=now())
        immutable(out/'complete.json', record)
        return record


def block(count, index):
    validate(); count, index = int(count), int(index); rp, folder, _ = paths(count); reg = read(rp)
    assert reg['master'] == bind(MASTER); start = time.monotonic(); roots = reg['blocks'][index]
    for key in ['baseline_partition', 'baseline_coordinates']:
        assert bind(reg[key]['path']) == reg[key]
    partition = read(reg['baseline_partition']['path'])
    for key in ['owner', 'lower', 'upper']:
        assert bind(partition[key]['path']) == partition[key]
    with mp.get_context('spawn').Pool(4) as pool:
        records = list(pool.imap_unordered(worker, [(count, parent) for parent in roots], chunksize=1))
    records.sort(key=lambda r: r['parent']); assert [r['parent'] for r in records] == roots
    immutable(folder/f'block{index:03d}.json', dict(status='complete', registration=bind(rp), records=records,
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R24 source block', count, index, round(time.monotonic()-start, 2), flush=True)


def source_readout(count):
    validate(); count = int(count); rp, folder, output = paths(count); reg = read(rp); records = []
    for index in range(len(reg['blocks'])):
        block = read(folder/f'block{index:03d}.json'); assert block['registration'] == bind(rp)
        records.extend(block['records'])
    assert [r['parent'] for r in records] == reg['split_roots']
    baseline = np.load(reg['baseline_coordinates']['path'], mmap_mode='r')
    assert baseline.dtype == np.float64
    coordinates = {arm: np.asarray(baseline).copy() for arm in core.ARMS}; seen = np.zeros(count, bool)
    before = 0.; totals = {arm: 0. for arm in core.ARMS}; populations = {arm: {} for arm in core.ARMS}
    rejections = {}
    for record in records:
        assert bind(record['arrays']['path']) == record['arrays']
        with np.load(record['arrays']['path']) as a:
            rows = a['rows']; assert not seen[rows].any(); seen[rows] = True
            assert float(a['source_recall_before'].sum()) == record['baseline_source_recall_sum']
            before += record['baseline_source_recall_sum']
            for arm in core.ARMS:
                assert float(a['source_recall_'+arm].sum()) == record['source_recall_sums'][arm]
                totals[arm] += record['source_recall_sums'][arm]
                coordinates[arm][rows] = a['coordinates_'+arm]
                for state in record['states'][arm].values():
                    key = str(state['candidate_id'])
                    populations[arm][key] = populations[arm].get(key, 0)+state['population']
        for rejection in record['candidate_rejections']:
            key = rejection['reason']; rejections[key] = rejections.get(key, 0)+1
    assert int(seen.sum()) == reg['modified_reference_count']
    partition = read(reg['baseline_partition']['path']); owner = np.load(partition['owner']['path'], mmap_mode='r')[:count]
    lower, upper = np.load(partition['lower']['path']), np.load(partition['upper']['path']); arms = []
    for arm in core.ARMS:
        value = coordinates[arm]; np.testing.assert_array_equal(value[~seen], baseline[~seen])
        assert np.isfinite(value).all() and np.all((value >= lower[owner]) & (value < upper[owner]))
        path = folder/(arm+'.npy'); np.save(path, value); gain = (totals[arm]-before)/count
        arms.append(dict(arm=arm, coordinates=bind(path), full_population_source_proxy_gain=gain,
            modified_reference_source_recall_before=before/int(seen.sum()),
            modified_reference_source_recall_after=totals[arm]/int(seen.sum()),
            own_source_threshold_passed=gain >= read(MASTER)['source_gate']['minimum_full_population_proxy_gain'],
            metric_reference_counts=populations[arm], unchanged_roots_bitwise=True,
            within_leaf_aggregate_source_recall_nondecreasing=True, fixed_membership_and_bounds=True))
    assert all(totals[arm] >= before for arm in core.ARMS)
    admitted = arms[1]['own_source_threshold_passed']
    immutable(output, dict(status='complete', registration=bind(rp), master=bind(MASTER),
        qualification=bind(QUAL), source=bind(Path(__file__)), records=records, arms=arms,
        source_gate_passed=admitted, both_metrics_admitted_by_primary=admitted,
        oriented_minus_axis_full_population_gain=(totals['oriented_metric']-totals['axis_metric'])/count,
        candidate_rejections=rejections, reference_count=count, source_support_rows=2000000,
        reference_population=reg['panel'], modified_reference_count=int(seen.sum()),
        query_coordinates_read=False, query_truth_read=False, additional_optimizer_updates=0,
        completed_utc=now()))
    print('R24 source readout', count, [(a['arm'], a['full_population_source_proxy_gain']) for a in arms], admitted, flush=True)


if __name__ == '__main__':
    {'stage': stage, 'block': block, 'source_readout': source_readout}[sys.argv[1]](*sys.argv[2:])
