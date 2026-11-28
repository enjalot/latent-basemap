"""R21: bounded reference-only relaxation after a frozen hierarchy split."""
from .common import *
from . import leaf_refinement_core as core
from . import adaptive_reference_core as adaptive
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import sys
import time


QUAL = ROOT/'reports/leaf-refinement-qualification-v1.json'
PLAN_QUAL = ROOT/'reports/leaf-refinement-source-plan-qualification-v1.json'
MASTER = ROOT/'registrations/round21-leaf-refinement-v1.json'
TSNE_PYTHON = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
DOSES = [100, 250]


def paths(count):
    count = int(count)
    assert count in [1000000, 4000000]
    tag = f'{count//1000000}m'
    return (ROOT/'registrations'/f'round21-leaf-refinement-{tag}-v1.json',
            ROOT/'data/leaf-refinement'/f'reference{tag}-v1',
            ROOT/'reports'/f'round21-leaf-refinement-{tag}-source-v1.json')


def validate():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    for binding in q['numerical_sources']:
        assert bind(binding['path']) == binding
    if MASTER.exists():
        master = read(MASTER)
        assert master['source'] == bind(Path(__file__)) and master['qualification'] == bind(QUAL)
        assert master['plan_qualification'] == bind(PLAN_QUAL)
        assert read(PLAN_QUAL)['source'] == bind(Path(__file__))


def plan(count):
    suffix = '' if count == 1000000 else '-4m'
    old_registration = ROOT/'registrations'/f'round07-source-portfolio{suffix}-v1.json'
    old = read(old_registration)
    name = old['names']['b0010']
    fp = ROOT/'fits'/name/'fit.json'
    fit = read(fp)
    root = read(fit['parent']['path'])
    cold = read(root['parent']['path'])
    partition = read(fit['partition']['path'])
    root_partition = read(root['partition']['path'])
    assert fit['reference_count'] == root['reference_count'] == count
    assert fit['additional_optimizer_updates'] == 0
    assert fit['dimension'] == 2 and fit['query_rows_in_affinities'] == fit['query_rows_in_repulsion'] == 0
    assert root_partition['realized_leaves'] == 512
    for binding in [fit['parent'], root['parent'], fit['partition'], root['partition'],
                    fit['coordinates'], root['coordinates'], partition['parent_owner'],
                    partition['owner'], partition['lower'], partition['upper']]:
        assert bind(binding['path']) == binding
    ancestors = np.load(partition['parent_owner']['path'])
    roots = np.flatnonzero(np.bincount(ancestors, minlength=512) > 1)
    owners = np.load(partition['owner']['path'], mmap_mode='r')[:count]
    original_owners = np.load(root_partition['owner']['path'], mmap_mode='r')[:count]
    np.testing.assert_array_equal(ancestors[owners], original_owners)
    statistics = read(old['statistics']['metis']['path'])
    assert statistics['parent_fit'] == fit['parent']
    records = statistics['records']
    assert [r['parent'] for r in records] == list(range(512))
    assert [t['owner'] for t in cold['transforms']] == list(range(512))
    rp, folder, output = paths(count)
    return dict(reference_count=count, source_support_rows=2000000, panel=fit['panel'],
        baseline_name=name, baseline_fit=bind(fp), baseline_coordinates=fit['coordinates'],
        baseline_partition=fit['partition'], root_fit=fit['parent'], root_coordinates=root['coordinates'],
        root_partition=root['partition'], cold_fit=root['parent'], original_registration=bind(old_registration),
        source_statistics=old['statistics']['metis'], graphs=[r['source_graph'] for r in records],
        split_roots=roots.tolist(), split_leaf_count=int(np.isin(ancestors, roots).sum()),
        modified_reference_count=int(np.isin(original_owners, roots).sum()),
        blocks=[roots[i:i+8].tolist() for i in range(0, len(roots), 8)],
        registration=str(rp), folder=str(folder), output=str(output))


def qualify_plan():
    validate(); cases = [plan(n) for n in [1000000, 4000000]]; witnesses = []
    for case in cases:
        n = case['reference_count']; p = read(case['baseline_partition']['path'])
        rootp = read(case['root_partition']['path'])
        owner = np.load(p['owner']['path'], mmap_mode='r')[:n]
        root_owner = np.load(rootp['owner']['path'], mmap_mode='r')[:n]
        world = np.load(case['root_coordinates']['path'], mmap_mode='r')
        baseline = np.load(case['baseline_coordinates']['path'], mmap_mode='r')
        lo, hi = np.load(p['lower']['path']), np.load(p['upper']['path'])
        transforms = read(case['cold_fit']['path'])['transforms']
        seen = np.zeros(n, bool); child_count = 0
        for parent in case['split_roots']:
            binding = case['graphs'][parent]; assert bind(binding['path']) == binding
            with np.load(binding['path']) as a:
                rows, neighbors = adaptive.reference_prefix(a['rows'], a['indices'], n)
            assert (rows < n).all() and (root_owner[rows] == parent).all()
            assert not seen[rows].any(); seen[rows] = True
            labels = owner[rows]
            for leaf in np.unique(labels):
                take, near, targets = core.leaf_inputs(neighbors, labels, leaf)
                actual = core.refine(world[rows[take]], near, transforms[parent], len(rows),
                    lo[leaf], hi[leaf], 42+parent*17+int(leaf), 0)
                np.testing.assert_array_equal(actual, baseline[rows[take]])
                assert targets.shape == (len(take), 15)
                child_count += 1
        assert int(seen.sum()) == case['modified_reference_count']
        assert child_count == case['split_leaf_count']
        witnesses.append(dict(reference_count=n, roots=len(case['split_roots']), children=child_count,
            rows=int(seen.sum()), all_child_zero_update_exports_replayed_bitwise=True,
            all_child_source_prefixes_have_self_plus15=True, every_modified_reference_exactly_once=True))
    immutable(PLAN_QUAL, dict(status='passed', source=bind(Path(__file__)), core_qualification=bind(QUAL),
        cases=cases, witnesses=witnesses, research_map_optimization_run=False,
        source_quality_values_computed=False, query_coordinate_arrays_read=False,
        evaluation_truth_read=False, completed_utc=now()))
    print('R21 source plans qualified', witnesses, flush=True)


def stage():
    validate()
    cases = [plan(n) for n in [1000000, 4000000]]
    q = read(PLAN_QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__)) and q['cases'] == cases
    immutable(MASTER, dict(status='registered', round=21, source=bind(Path(__file__)),
        qualification=bind(QUAL), plan_qualification=bind(PLAN_QUAL), cases=cases,
        updates=DOSES, primary_updates=100, workers=4, seed=42,
        question='Does short relaxation after a selected split recover local neighbors that simple isotropic packing leaves behind?',
        parent_choice='The already selected R7 b0010 portfolio at each reference population; it had the largest passing R7 loading reduction. No new partition selection.',
        procedure='Only children of split original roots receive additional updates. Restore the unchanged parent occupancy coordinates to its original cold-layout units, center each child and multiply by sqrt(child/root population). Run independent 100- and250-update ordinary heavy-tail Barnes-Hut continuations, then isotropically pack inside the same fixed leaf. Unsplit leaves remain bitwise identical. The optimizer and initialization are the qualified original joint_bh_core functions.',
        graph='Stable child filtering of the original exact root prefix, self plus15 in-child source neighbors, binary symmetric normalized affinities. Original root source15 targets and denominator15 remain the source proxy, with excluded targets counted as misses.',
        controls='Zero-update packing must replay every selected child bitwise before its first update. Both positive doses start independently from the same parent coordinates, rather than chaining100 then150. Both doses are reported; neither is selected by relative rank.',
        source_gate=dict(minimum_full_population_proxy_gain=.001,
            definition='Sum of after-minus-before original-root-source15 recall across modified references divided by the full reference count. Unmodified references contribute zero. This is an exact conditional source proxy, not global evaluation recall.'),
        query_policy='At1M, evaluate every source-passing dose. At4M, evaluate every source-passing dose plus every dose passing the1M query gate even if its4M source proxy fails. The100-update dose is primary and250 is a fixed secondary; all outcomes remain visible.',
        query_baseline='R7 b0010 with the same four-start querymultistart_ff4_s2 inserter; reference geometry is the sole experimental change. Also report the unchanged line inserter descriptively. Existing source anchors can be reused because membership and source vectors are fixed.',
        query_gate=dict(minimum_mean_B15_gain=.001, minimum_B15_paired_lower=0.,
            minimum_B2000_paired_lower=-.002, minimum_FFR01_paired_lower=-.002,
            minimum_FFR1_paired_lower=-.002, minimum_tile_B15_paired_lower=-.002),
        metrics='All six retrieval budgets, paired identity-family intervals, zero recovery and cohorts, source-distance excess, tile coverage/loading, broad geometry, region agreement, reference density and radius shape, corrected fog/collapse and optimizer cost. Density is measured anew because references move. Original support and reference axes remain separate.',
        transfer='Every4M query-passing dose transfers to both actual2M- and4M-support direct512 b0010 reference4M maps as those matched parents complete, regardless of individual matched source or query outcomes. No8M extension. A separately qualified adapter must bind each parent and all unchanged numerical producers before running its queries or matched transfer.',
        interpretation='This tests post-split relaxation and its density initialization together. It is not an isolated initialization experiment, equal-compute comparison or reproduction of graph coarsening.',
        related_literature=dict(citation='Walshaw (2003), A Multilevel Algorithm for Force-Directed Graph-Drawing',
            source='https://jgaa.info/index.php/jgaa/article/view/paper70',
            adaptation='Borrow refinement after a hierarchy-level change: improve a warm layout inside each already selected child. Walshaw coarsens graphs and refines through levels; here tile membership is fixed and no coarsening algorithm or quality guarantee is claimed.'),
        resources=dict(initial_source_blocks=sum(len(c['blocks']) for c in cases), seconds_per_block=600,
            threads_per_block=4, memory_gib_per_block=4, aggregate_source_disk_gib=1.,
            gpu_source_work=False, campaign_caps_and_fit_cutoff_unchanged=True),
        protected_roles_opened=False, registered_utc=now()))
    for case in cases:
        n = case['reference_count']; rp, folder, output = paths(n)
        immutable(rp, dict(case, status='registered', master=bind(MASTER), source=bind(Path(__file__)),
            qualification=bind(QUAL), updates=DOSES, workers=4, seed=42, registered_utc=now()))
        outputs = []
        for index, roots in enumerate(case['blocks']):
            artifact = folder/f'block{index:03d}.json'; outputs.append(artifact)
            identifier = f'r21-leaf-refinement-{n//1000000}m-block{index:03d}'
            job(identifier, [TSNE_PYTHON, '-m', MODULE+'.leaf_refinement', 'block', n, index], fit=True,
                seconds=600, threads=4, memory=4, disk=.03, outputs=[artifact],
                dependencies=[MASTER, rp, QUAL], priority=54)
            validate_job(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
        job(f'r21-leaf-refinement-{n//1000000}m-source-readout',
            [PYTHON, '-m', MODULE+'.leaf_refinement', 'source_readout', n],
            seconds=300, threads=2, memory=4, disk=.15, outputs=[output],
            dependencies=outputs, priority=35)
    print('R21 registered at1M and4M; bounded source blocks', sum(len(c['blocks']) for c in cases), flush=True)


def worker(args):
    count, parent = map(int, args)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic(); rp, folder, _ = paths(count); reg = read(rp)
        contract = bind(rp); out = folder/f'parent{parent:04d}'; out.mkdir(parents=True, exist_ok=True)
        receipt = out/'complete.json'
        if receipt.exists():
            record = read(receipt)
            assert record['registration'] == contract and record['source'] == bind(Path(__file__))
            assert bind(record['arrays']['path']) == record['arrays']
            return record
        graph = reg['graphs'][parent]; assert bind(graph['path']) == graph
        with np.load(graph['path']) as data:
            rows, neighbors = adaptive.reference_prefix(data['rows'], data['indices'], count)
        p = read(reg['baseline_partition']['path']); rootp = read(reg['root_partition']['path'])
        original_owner = np.load(rootp['owner']['path'], mmap_mode='r')[:count]
        assert (original_owner[rows] == parent).all()
        labels = np.load(p['owner']['path'], mmap_mode='r')[:count][rows]
        ancestors = np.load(p['parent_owner']['path']); leaves = np.unique(labels)
        assert len(leaves) >= 2 and (ancestors[leaves] == parent).all()
        lo, hi = np.load(p['lower']['path']), np.load(p['upper']['path'])
        world = np.asarray(np.load(reg['root_coordinates']['path'], mmap_mode='r')[rows], np.float64)
        before_world = np.asarray(np.load(reg['baseline_coordinates']['path'], mmap_mode='r')[rows])
        transform = read(reg['cold_fit']['path'])['transforms'][parent]
        assert transform['owner'] == parent
        values = {dose: np.empty_like(before_world) for dose in DOSES}
        scores = {dose: np.empty(len(rows), np.float64) for dose in [0, *DOSES]}
        covered = np.zeros(len(rows), bool); leaves_meta = []
        optimizer_seconds = {dose: 0. for dose in DOSES}
        for leaf in leaves:
            selected, child_neighbors, targets = core.leaf_inputs(neighbors, labels, leaf)
            assert not covered[selected].any(); covered[selected] = True
            seed = reg['seed'] + parent*17 + int(leaf)
            baseline = core.refine(world[selected], child_neighbors, transform, len(rows), lo[leaf], hi[leaf], seed, 0)
            np.testing.assert_array_equal(baseline, before_world[selected])
            scores[0][selected] = adaptive.recall(baseline, targets)
            for dose in DOSES:
                began = time.monotonic()
                value = core.refine(world[selected], child_neighbors, transform, len(rows), lo[leaf], hi[leaf], seed, dose)
                optimizer_seconds[dose] += time.monotonic()-began
                values[dose][selected] = value
                scores[dose][selected] = adaptive.recall(value, targets)
            leaves_meta.append(dict(leaf=int(leaf), population=len(selected),
                root_source15_retained_fraction=float((targets >= 0).mean()),
                zero_update_packing_replayed_bitwise=True))
        assert covered.all()
        arrays = dict(rows=rows, source_recall_before=scores[0])
        for dose in DOSES:
            arrays[f'coordinates_{dose}'] = values[dose]
            arrays[f'source_recall_{dose}'] = scores[dose]
        path = out/'arrays.npz'; np.savez(path, **arrays)
        record = dict(status='complete', registration=contract, source=bind(Path(__file__)),
            qualification=bind(QUAL), parent=parent, population=len(rows), leaves=leaves_meta,
            arrays=bind(path), source_graph=graph,
            source_recall_sums={str(d): float(v.sum()) for d, v in scores.items()},
            optimizer_and_packing_seconds={str(d): v for d, v in optimizer_seconds.items()},
            fixed_membership_and_leaf_bounds=True, queries_read=False, evaluation_truth_read=False,
            worker_seconds=time.monotonic()-start, completed_utc=now())
        immutable(receipt, record)
        return record


def block(count, index):
    validate(); count, index = int(count), int(index); rp, folder, _ = paths(count)
    reg = read(rp); assert reg['master'] == bind(MASTER) and reg['source'] == bind(Path(__file__))
    for key in ['baseline_fit', 'root_fit', 'cold_fit', 'baseline_partition', 'root_partition',
                'baseline_coordinates', 'root_coordinates']:
        assert bind(reg[key]['path']) == reg[key]
    start = time.monotonic(); roots = reg['blocks'][index]
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        records = list(pool.imap_unordered(worker, [(count, p) for p in roots], chunksize=1))
    records.sort(key=lambda r: r['parent'])
    assert [r['parent'] for r in records] == roots
    immutable(folder/f'block{index:03d}.json', dict(status='complete', registration=bind(rp),
        block=index, records=records, source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R21 source block', count, index, len(records), round(time.monotonic()-start, 3), flush=True)


def source_readout(count):
    validate(); count = int(count); rp, folder, output = paths(count); reg = read(rp)
    records = []
    for index in range(len(reg['blocks'])):
        record = read(folder/f'block{index:03d}.json')
        assert record['status'] == 'complete' and record['registration'] == bind(rp)
        records.extend(record['records'])
    assert [r['parent'] for r in records] == reg['split_roots']
    assert sum(r['population'] for r in records) == reg['modified_reference_count']
    baseline = np.load(reg['baseline_coordinates']['path'], mmap_mode='r')
    seen = np.zeros(count, bool); totals = {dose: 0. for dose in [0, *DOSES]}
    materialized = {dose: np.asarray(baseline).copy() for dose in DOSES}
    for record in records:
        assert record['registration'] == bind(rp) and bind(record['arrays']['path']) == record['arrays']
        with np.load(record['arrays']['path']) as arrays:
            rows = arrays['rows']; assert not seen[rows].any(); seen[rows] = True
            for dose in [0, *DOSES]:
                values = arrays['source_recall_before' if dose == 0 else f'source_recall_{dose}']
                value = float(values.sum())
                assert value == record['source_recall_sums'][str(dose)]
                totals[dose] += value
                if dose:
                    materialized[dose][rows] = arrays[f'coordinates_{dose}']
    assert int(seen.sum()) == reg['modified_reference_count']
    p = read(reg['baseline_partition']['path'])
    owner = np.load(p['owner']['path'], mmap_mode='r')[:count]
    lo, hi = np.load(p['lower']['path']), np.load(p['upper']['path'])
    arms = []
    for dose in DOSES:
        value = materialized[dose]
        np.testing.assert_array_equal(value[~seen], baseline[~seen])
        assert np.isfinite(value).all() and np.all((value >= lo[owner]) & (value < hi[owner]))
        path = folder/f'references-u{dose}.npy'; np.save(path, value)
        gain = (totals[dose]-totals[0])/count
        arms.append(dict(updates=dose, coordinates=bind(path),
            modified_reference_source_recall_before=totals[0]/int(seen.sum()),
            modified_reference_source_recall_after=totals[dose]/int(seen.sum()),
            full_population_source_proxy_gain=gain,
            source_gate_passed=gain >= read(MASTER)['source_gate']['minimum_full_population_proxy_gain'],
            optimizer_and_packing_seconds=sum(r['optimizer_and_packing_seconds'][str(dose)] for r in records),
            unchanged_references_bitwise=True, fixed_leaf_membership_and_bounds=True))
    immutable(output, dict(status='complete', registration=bind(rp), master=bind(MASTER),
        qualification=bind(QUAL), source=bind(Path(__file__)), records=records, arms=arms,
        reference_count=count, source_support_rows=2000000, reference_population=reg['panel'],
        modified_reference_count=int(seen.sum()), query_coordinates_read=False, query_truth_read=False,
        conditional_proxy_not_global_recall=True, completed_utc=now()))
    print('R21 source readout', count, [(a['updates'], a['full_population_source_proxy_gain'], a['source_gate_passed']) for a in arms], flush=True)


if __name__ == '__main__':
    {'qualify_plan': qualify_plan, 'stage': stage, 'block': block,
     'source_readout': source_readout}[sys.argv[1]](*sys.argv[2:])
