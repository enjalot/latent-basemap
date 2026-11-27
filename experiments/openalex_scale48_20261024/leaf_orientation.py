"""R23: reference-only discrete alignment across fixed child-tile interfaces."""
from .common import *
from . import leaf_orientation_core as core
from . import leaf_refinement as previous
from . import adaptive_reference_core as adaptive
from .qualify_leaf_orientation import QUAL
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import sys
import time

MASTER = ROOT/'registrations/round23-leaf-orientation-v1.json'


def paths(count):
    count = int(count); assert count in [1000000, 4000000]
    tag = f'{count//1000000}m'
    return (ROOT/'registrations'/f'round23-leaf-orientation-{tag}-v1.json',
            ROOT/'data/leaf-orientation'/f'reference{tag}-v1',
            ROOT/'reports'/f'round23-leaf-orientation-{tag}-source-v1.json')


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
    immutable(MASTER, dict(status='registered', round=23, source=bind(Path(__file__)), core=bind(core.__file__),
        qualification=bind(QUAL), cases=cases, arms=core.ARMS, primary='two_sweeps', workers=4,
        motivation='Post-split relaxation and convex safeguards failed their source gates. Test a change to the interfaces while preserving each child geometry and tile membership: its absolute axis reflections.',
        parent='Already selected R7 b0010 at each reference population, both based on2M source support and nested256-to512 roots. No repartitioning, optimizer updates, repacking, tile swaps or query-informed orientation selection.',
        candidates='Identity,x reflection,y reflection,and both reflections about each fixed leaf rectangle center, always generated from the original baseline to avoid cumulative roundoff. Reject out-of-bounds candidates and any candidate changing even one within-leaf original-root-source15 recall value under the qualified native fractional-tie scorer.',
        selection='Two sequential coordinate-ascent sweeps: ascending leaf IDs then descending leaf IDs. For each leaf evaluate every admissible absolute orientation with all other leaves fixed. The incumbent wins ties; otherwise lower orientation mask wins equal improvements. A change must improve the whole original-root source recall sum by more than1e-12 times the root population. Preserve both one-sweep and two-sweep snapshots.',
        source_proxy='Score the full original root against its original-root source15 targets, including other child leaves. This differs explicitly from R21/R22 leaf-restricted selection. Sum after-minus-before gains across split roots and divide by the full reference count; unsplit roots contribute zero. It remains a conditional source proxy, not global query recall.',
        source_gate=dict(primary='two_sweeps', minimum_full_population_proxy_gain=.001,
            controls='When the primary passes, evaluate both snapshots regardless of the one-sweep threshold.'),
        query_policy='At1M evaluate both snapshots if the primary source gate passes. At4M evaluate both if its primary source gate passes; additionally every snapshot passing the1M query gate transfers even if the4M source gate fails. Report all admitted outcomes.',
        query_baseline='Same R7 b0010 reference map and same four-start querymultistart_ff4_s2 inserter; line2 is descriptive. Compare two sweeps versus one sweep on all six budgets without selecting the better snapshot.',
        query_gate=read(previous.MASTER)['query_gate'], metrics=read(previous.MASTER)['metrics'],
        transfer='Every4M query-passing snapshot transfers to both actual2M- and4M-support direct512 b0010 reference4M parents. Retain all those matched results. No8M extension. Query and transfer adapters must be qualified before numerical query outcomes are produced.',
        related_literature=dict(citation='Besag (1986), On the Statistical Analysis of Dirty Pictures, section2.5',
            source='https://www2.stat.duke.edu/homeweb/scs/Courses/Stat376/Papers/GibbsFieldEst/BesagDirtyPicsJRSSB1986.pdf',
            adaptation='Borrow finite-label sequential conditional optimization and alternating traversal from iterated conditional modes. The score here is reference retrieval, not an MRF posterior; two bounded sweeps provide neither convergence nor global optimality. Synchronous updates are not used.'),
        mathematical_scope='Rectangular reflections preserve within-leaf distances algebraically. Floating-point boundary membership and source-recall invariance are checked explicitly. Cross-leaf and cross-root distances, density and global query quality may change and require measurement.',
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
            identifier = f'r23-leaf-orientation-{n//1000000}m-block{i:03d}'
            artifact = folder/f'block{i:03d}.json'; dependencies.append(artifact)
            job(identifier, [PYTHON, '-m', MODULE+'.leaf_orientation', 'block', n, i], fit=True,
                seconds=600, threads=4, memory=4, disk=.02, outputs=[artifact],
                dependencies=[MASTER, rp, QUAL], priority=54)
            validate_job(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
        job(f'r23-leaf-orientation-{n//1000000}m-source-readout',
            [PYTHON, '-m', MODULE+'.leaf_orientation', 'source_readout', n],
            seconds=300, threads=2, memory=4, disk=.15, outputs=[out], dependencies=dependencies, priority=35)
    print('R23 fixed-tile orientations registered jointly at1M/4M before selection', flush=True)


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
            states[arm] = {str(k): dict(orientation=v, population=int(np.sum(labels == k))) for k, v in value['states'].items()}
        path = out/'arrays.npz'; np.savez(path, **arrays)
        record = dict(status='complete', registration=bind(rp), source=bind(Path(__file__)),
            parent=parent, population=len(rows), arrays=bind(path), states=states,
            baseline_source_recall_sum=float(result['baseline_scores'].sum()),
            source_recall_sums={arm: float(value['scores'].sum()) for arm, value in result['arms'].items()},
            history=result['history'], candidate_rejections=result['candidate_rejections'],
            within_leaf_source_recall_preserved=True, queries_read=False, evaluation_truth_read=False,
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
    print('R23 source block', count, index, round(time.monotonic()-start, 2), flush=True)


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
                    key = str(state['orientation'])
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
            orientation_reference_counts=populations[arm], unchanged_roots_bitwise=True,
            within_leaf_source_recall_preserved=True, fixed_membership_and_bounds=True))
    assert totals['two_sweeps'] >= totals['one_sweep'] >= before
    admitted = arms[1]['own_source_threshold_passed']
    immutable(output, dict(status='complete', registration=bind(rp), master=bind(MASTER),
        qualification=bind(QUAL), source=bind(Path(__file__)), records=records, arms=arms,
        source_gate_passed=admitted, both_snapshots_admitted_by_primary=admitted,
        two_minus_one_full_population_gain=(totals['two_sweeps']-totals['one_sweep'])/count,
        candidate_rejections=rejections, reference_count=count, source_support_rows=2000000,
        reference_population=reg['panel'], modified_reference_count=int(seen.sum()),
        query_coordinates_read=False, query_truth_read=False, additional_optimizer_updates=0,
        completed_utc=now()))
    print('R23 source readout', count, [(a['arm'], a['full_population_source_proxy_gain']) for a in arms], admitted, flush=True)


if __name__ == '__main__':
    {'stage': stage, 'block': block, 'source_readout': source_readout}[sys.argv[1]](*sys.argv[2:])
