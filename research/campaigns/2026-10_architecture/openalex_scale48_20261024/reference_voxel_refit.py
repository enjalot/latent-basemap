"""R25: independent reference charts in voxels, retaining a PCA-plane control."""
from .common import *
from . import reference_voxel_core as core
from . import support_reference_transfer as matched
from .stage_benchmarks import job
import copy
import multiprocessing as mp
import numpy as np
import sys
import time


MASTER = ROOT/'registrations/round25-reference-voxel-v1.json'
QUAL = ROOT/'reports/reference-voxel-qualification-v1.json'
EVAL_QUAL = ROOT/'reports/reference-voxel-evaluation-qualification-v1.json'
ARMS = ['voxel3d', 'pca2d']
METHODS = ['micro_source10', 'queryfermi_source10']
PRIMARY = 'queryfermi_source10'
TSNE_PY = matched.TSNE_PY


def paths(support, count):
    support, count = int(support), int(count); old = matched.paths(support, count)
    tag = old['tag']+'-voxel-reference'
    folder = ROOT/'data/reference-voxel-refit'/tag
    teacher = f'support{support}m-N3-metis512extruded-s42-cold1000-s42'
    return dict(support=support, count=count, tag=tag, folder=folder, teacher=teacher,
        baseline=old, role=old['role'], panel=old['panel'],
        names=dict(voxel3d=tag+'-cold1000-s42', pca2d=tag+'-cold1000-pca2d-s42'),
        partition=folder/'partition/partition.json', graph=folder/'graph/complete.json',
        admission=folder/'cold-registration.json', assembly=folder/'assembly.json',
        source_report=ROOT/'reports/reference-voxel-refit'/(tag+'-source.json'))


def validate():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    for key in ['reference_task_core', 'source_recall_core']:
        assert bind(q[key]['path']) == q[key]
    for b in q['bound_cores']: assert bind(b['path']) == b
    if MASTER.exists():
        r = read(MASTER)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)
        assert r['evaluation_qualification'] == bind(EVAL_QUAL)


def micro_inputs(c):
    output = []
    for role, count in [(c['role'], c['count']), ('dev_queries', 4096)]:
        for first in range(0, count, 1000000):
            length = min(count-first, 1000000)
            p = ROOT/'placements'/c['teacher']/'micro_source10'/f'{role}.{first:08d}-{length}.json'
            output.append(dict(role=role, first=first, count=length, path=p))
    return output


def prepare(support, count):
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    validate(); start = time.monotonic(); c = paths(support, count); old = c['baseline']
    baseline = read(old['partition']); oldgraph = read(old['graph'])
    assert oldgraph['status'] == 'complete' and oldgraph['partition'] == bind(old['partition'])
    for key in ['owner', 'ids', 'initial']:
        assert bind(baseline[key]['path']) == baseline[key]
    tf = ROOT/'fits'/c['teacher']/'fit.json'; teacher = read(tf)
    assert teacher['dimension'] == 3 and teacher['training_rows'] == c['support']*1000000
    assert teacher['fitted_rows'] == teacher['training_rows'] and not teacher['query_interactions']
    tp = read(teacher['partition']['path']); assert bind(teacher['partition']['path']) == teacher['partition']
    assert tp['dimension'] == 3 and tp['same_source_owners_as'] == baseline['original_partition']
    owner = np.load(baseline['owner']['path']); ids = np.load(baseline['ids']['path'])
    assert len(owner) == len(ids) == c['count']+4096
    pieces = []; bindings = []
    for role in [c['role'], 'dev_queries']:
        rows = []
        for item in [x for x in micro_inputs(c) if x['role'] == role]:
            record = read(item['path']); assert record['status'] == 'complete' and record['fit'] == bind(tf)
            assert record['bitwise_independent_requests'] and not record['query_interactions']
            assert record['role'] == role and record['first'] == item['first'] and record['rows'] == item['count']
            b = record['coordinates']; assert bind(b['path']) == b
            value = np.load(b['path'], mmap_mode='r'); assert value.shape == (item['count'], 3)
            rows.append(value); bindings.append(bind(item['path']))
        pieces.append(np.concatenate(rows))
    initial = np.concatenate(pieces); geometry = Rectangles(tp)
    routing = geometry.route(initial)[0]
    assert not routing[:, 0].any(); np.testing.assert_array_equal(routing[:, 1], owner)
    p = copy.deepcopy(baseline); c['partition'].parent.mkdir(parents=True)
    ip = c['partition'].parent/'initial.npy'; np.save(ip, initial)
    p.update(name=c['tag'], dimension=3, original_teacher=bind(tf), original_partition=teacher['partition'],
        original_2d_reference_partition=bind(old['partition']), geometry=tp['geometry'], lower=tp['lower'], upper=tp['upper'],
        initial=bind(ip), initial_coordinates=bindings, source=bind(Path(__file__)), registration=bind(MASTER),
        source_support_rows=c['support']*1000000, reference_count=c['count'],
        three_dimensional_owner_votes_replayed_bitwise=True, completed_utc=now())
    immutable(c['partition'], p)
    immutable(c['graph'], dict(oldgraph, partition=bind(c['partition']), reused_from=bind(old['graph']),
        reference_and_query_rows_unchanged=True, source_only_graph_unchanged=True,
        source=bind(Path(__file__)), completed_utc=now()))
    immutable(c['admission'], dict(status='registered', source=bind(Path(__file__)), registration=bind(MASTER),
        qualification=bind(QUAL), partition=bind(c['partition']), graph=bind(c['graph']),
        source_support_rows=c['support']*1000000, reference_count=c['count'], panel=c['panel'],
        names=c['names'], query_methods=METHODS, primary_query_method=PRIMARY,
        fitting_dimension=3, output_dimensions=dict(voxel3d=3, pca2d=2),
        reference_task_core=read(QUAL)['reference_task_core'],
        initial_query_coordinates_excluded_from_fit=True, elapsed_seconds=time.monotonic()-start,
        registered_utc=now()))
    print('R25 source graph and 3D initialization prepared', c['tag'], flush=True)


def cold_chunk(support, count, index):
    from .reference_core import task
    validate(); c = paths(support, count); index = int(index); assert 0 <= index < 64
    start = time.monotonic(); reg = read(c['admission']); p = read(c['partition']); g = read(c['graph'])
    assert reg['registration'] == bind(MASTER)
    assert reg['partition'] == bind(c['partition']) and reg['graph'] == bind(c['graph'])
    tasks = []
    for owner in range(index*8, (index+1)*8):
        b = g['files'][owner]
        assert bind(b['path']) == b and Path(b['path']).stem == f'leaf{owner:04d}'
        tasks.append((b['path'], p['initial']['path'], {}, c['count'], c['count'], 42+owner, 'cold1000'))
    with mp.get_context('spawn').Pool(4) as pool: results = list(pool.imap(task, tasks, chunksize=1))
    arrays = {key: np.concatenate([v[i] for v in results])
              for key, i in [('rows', 0), ('local', 1), ('queries', 2), ('anchors', 3)]}
    assert arrays['local'].shape == (len(arrays['rows']), 3)
    folder = c['folder']/'cold-chunks'; folder.mkdir(exist_ok=True)
    ap = folder/f'{index:03d}.npz'; np.savez(ap, **arrays)
    immutable(ap.with_suffix('.json'), dict(status='complete', index=index, owners=list(range(index*8, (index+1)*8)),
        registration=bind(c['admission']), arrays=bind(ap), worker_seconds=sum(v[4] for v in results),
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R25 reference voxel block', c['tag'], index, time.monotonic()-start, flush=True)


def assemble(support, count):
    from experiments.openalex_windows_20261024.train import pack
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    validate(); start = time.monotonic(); c = paths(support, count); n = c['count']; p3 = read(c['partition'])
    p2 = read(c['baseline']['partition']); owner = np.load(p3['owner']['path'])
    baseline_fp = ROOT/'fits'/c['baseline']['cold']/'fit.json'; baseline = read(baseline_fp)
    assert baseline['reference_count'] == n and baseline['partition'] == bind(c['baseline']['partition'])
    assert bind(baseline['registration']['path']) == baseline['registration']
    assert read(baseline['registration']['path'])['graph'] == bind(c['baseline']['graph'])
    local = np.empty((n, 3), np.float32); anchors = np.empty((4096, 15), np.int32)
    seen = np.zeros(n, bool); qseen = np.zeros(4096, bool); receipts = []; worker_seconds = 0.
    for index in range(64):
        rp = c['folder']/'cold-chunks'/f'{index:03d}.json'; record = read(rp)
        assert record['status'] == 'complete' and record['index'] == index and record['registration'] == bind(c['admission'])
        assert bind(record['arrays']['path']) == record['arrays']
        with np.load(record['arrays']['path']) as a:
            rows = a['rows']; queries = a['queries']-n
            assert np.all((rows >= 0) & (rows < n)) and np.all((queries >= 0) & (queries < 4096))
            assert len(np.unique(rows)) == len(rows) and len(np.unique(queries)) == len(queries)
            assert not seen[rows].any() and not qseen[queries].any()
            local[rows] = a['local']; anchors[queries] = a['anchors']; seen[rows] = True; qseen[queries] = True
        receipts.append(bind(rp)); worker_seconds += record['worker_seconds']
    assert seen.all() and qseen.all()
    np.testing.assert_array_equal(anchors, np.load(baseline['query_source15']['path']))
    assert np.all(owner[anchors] == owner[n:, None])
    plane = np.empty((n, 2), np.float32); components = []
    for cell in range(512):
        rows = np.flatnonzero(owner[:n] == cell); plane[rows], metadata = core.pca_plane(local[rows])
        components.append(dict(owner=cell, population=len(rows), **metadata))
    component_path = c['folder']/'pca-components.json'
    immutable(component_path, dict(status='complete', components=components, core=bind(core.__file__),
        source=bind(Path(__file__)), completed_utc=now()))
    af = c['folder']/'query-source15.npy'; np.save(af, anchors)
    fits = {}
    for arm, values, p in [('voxel3d', local, p3), ('pca2d', plane, p2)]:
        name = c['names'][arm]; dimension = values.shape[1]
        world, transforms = pack(values, p, owner[:n]); geometry = Rectangles(p)
        np.testing.assert_array_equal(geometry.route(world)[0][:, 1], owner[:n])
        centers = world[anchors[:, 0]]
        np.testing.assert_array_equal(geometry.route(centers)[0][:, 1], owner[n:])
        folder = ROOT/'fits'/name; folder.mkdir()
        wp = folder/'coordinates.f64.npy'; lp = folder/'local.f32.npy'; np.save(wp, world); np.save(lp, values)
        if arm == 'voxel3d':
            pf = c['partition']; gp = c['graph']
        else:
            target = ROOT/'partitions'/name; target.mkdir()
            ip = target/'initial.npy'; np.save(ip, np.vstack([world, centers]))
            partition = copy.deepcopy(p2)
            partition.update(name=name, initial=bind(ip), original_teacher=p3['original_teacher'],
                original_3d_reference_partition=bind(c['partition']), original_2d_reference_partition=bind(c['baseline']['partition']),
                source=bind(Path(__file__)), registration=bind(MASTER), pca_components=bind(component_path),
                dimension=2, fitting_dimension=3, completed_utc=now())
            pf = target/'partition.json'; immutable(pf, partition)
            gp = target/'source-graph.json'; g = read(c['graph'])
            immutable(gp, dict(g, partition=bind(pf), reused_from=bind(c['graph']), completed_utc=now()))
        audit = geometry.audit(np.load(p['initial']['path'], mmap_mode='r')[:n], world)
        assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
        fit = copy.deepcopy(baseline)
        fit.update(name=name, partition=bind(pf), coordinates=bind(wp), local=bind(lp),
            query_source15=bind(af), source_graph=bind(gp), dimension=dimension, fitting_dimension=3,
            source_support_rows=c['support']*1000000, reference_count=n, fitted_rows=n,
            baseline_2d_fit=bind(baseline_fp), original_3d_teacher=p3['original_teacher'],
            initialization=p3['initial'], transforms=transforms, containment=audit,
            query_interactions=False, query_rows_in_affinities=0, query_rows_in_repulsion=0,
            tsne_updates=1000, arm=arm, worker_seconds=worker_seconds,
            mode='Reference-only 3D cold fit under matched actual-support owners; independent queries.',
            engine='Original reference_core cold_layout; PCA plane only for the planar output.',
            shared_reference_fit_id=c['tag'],
            elapsed_seconds=time.monotonic()-start, elapsed_scope='shared assembly and PCA only; fitting is in common chunk receipts',
            chunk_receipts=receipts, pca_components=bind(component_path) if arm == 'pca2d' else None,
            registration=bind(c['admission']), qualification=bind(QUAL), master=bind(MASTER),
            source=bind(Path(__file__)), completed_utc=now())
        fp = folder/'fit.json'; immutable(fp, fit); fits[arm] = bind(fp)
    immutable(c['assembly'], dict(status='complete', registration=bind(c['admission']), fits=fits,
        source=bind(Path(__file__)), original_query_anchor_ids_replayed_bitwise=True,
        shared_reference_fit=True, completed_utc=now()))
    print('R25 voxel and planar reference maps assembled', c['tag'], flush=True)


def source_probe(support, count):
    from .adaptive_reference_core import reference_prefix, recall
    validate(); start = time.monotonic(); c = paths(support, count); n = c['count']
    assembly = read(c['assembly']); assert assembly['registration'] == bind(c['admission'])
    baseline_fp = ROOT/'fits'/c['baseline']['cold']/'fit.json'
    fps = dict(baseline=bind(baseline_fp), **assembly['fits']); worlds = {}
    for arm, binding in fps.items():
        assert bind(binding['path']) == binding; f = read(binding['path'])
        assert f['reference_count'] == n and not f['query_interactions']
        assert bind(f['coordinates']['path']) == f['coordinates']
        worlds[arm] = np.load(f['coordinates']['path'], mmap_mode='r')
    graph = read(c['graph']); records = []
    for cell, binding in enumerate(graph['files']):
        assert bind(binding['path']) == binding
        with np.load(binding['path']) as a: rows, neighbors = reference_prefix(a['rows'], a['indices'], n)
        scores = {arm: float(recall(np.asarray(world[rows]), neighbors[:, 1:16]).sum()) for arm, world in worlds.items()}
        records.append(dict(owner=cell, population=len(rows), source_recall_sums=scores))
    assert sum(r['population'] for r in records) == n
    sums = {arm: sum(r['source_recall_sums'][arm] for r in records) for arm in worlds}
    arms = [dict(arm=arm, mean_source_recall=sums[arm]/n,
        full_population_gain=(sums[arm]-sums['baseline'])/n,
        source_gate_passed=(sums[arm]-sums['baseline'])/n >= read(MASTER)['source_gate']) for arm in ARMS]
    immutable(c['source_report'], dict(status='complete', registration=bind(MASTER), admission=bind(c['admission']),
        reference_count=n, source_support_rows=c['support']*1000000, reference_panel=c['panel'],
        fits=fps, records=records, baseline_mean_source_recall=sums['baseline']/n, arms=arms,
        any_source_gate_passed=any(a['source_gate_passed'] for a in arms),
        query_coordinates_read=False, query_truth_read=False, source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R25 source proxy', c['tag'], arms, flush=True)


def stage_case(support, count):
    from .support_context import features
    validate(); c = paths(support, count)
    old = c['baseline']; registered = {str(out) for p in (ROOT/'queue').glob('*.json')
        if not (ROOT/'queue-cancelled'/p.name).exists()
        for out in read(read(p)['job']['path'])['expected_outputs']}
    dependencies = [old['partition'], old['graph'], ROOT/'fits'/old['cold']/'fit.json', MASTER, QUAL]
    for item in micro_inputs(c):
        p = item['path']; dependencies.append(p)
        if p.exists() or str(p) in registered: continue
        prep = ROOT/'data/microcharts'/c['teacher']/'complete.json'
        feature = features(c['support']*1000000, item['role'], item['first'], item['count'])
        assert feature.exists() or str(feature) in registered
        job(c['tag']+f"-initial-{item['role']}-{item['first']:08d}",
            [PYTHON, '-m', MODULE+'.support_voxel_microchart', c['teacher'], 'micro_source10',
             item['role'], item['first'], item['count']], seconds=600, threads=4, memory=14, disk=.04,
            outputs=[p], dependencies=[ROOT/'fits'/c['teacher']/'fit.json', prep, feature], priority=54)
    job(c['tag']+'-prepare', [PYTHON, '-m', MODULE+'.reference_voxel_refit', 'prepare', support, count],
        seconds=300, threads=2, memory=4, disk=.15, outputs=[c['admission']], dependencies=dependencies, priority=54)
    blocks = []
    for index in range(64):
        out = c['folder']/'cold-chunks'/f'{index:03d}.json'; blocks.append(out)
        job(c['tag']+f'-cold-{index:03d}', [TSNE_PY, '-m', MODULE+'.reference_voxel_refit', 'cold_chunk', support, count, index],
            fit=True, seconds=600 if c['count'] == 1000000 else 1200, threads=4, memory=3, disk=.01,
            outputs=[out], dependencies=[c['admission'], MASTER, QUAL], priority=54)
    job(c['tag']+'-assemble', [PYTHON, '-m', MODULE+'.reference_voxel_refit', 'assemble', support, count],
        seconds=300, threads=2, memory=4, disk=.3, outputs=[c['assembly']], dependencies=blocks, priority=35)
    job(c['tag']+'-source', [PYTHON, '-m', MODULE+'.reference_voxel_refit', 'source_probe', support, count],
        seconds=600, threads=1, memory=3, disk=.01, outputs=[c['source_report']], dependencies=[c['assembly']], priority=35)


def stage():
    validate()
    eq = read(EVAL_QUAL)
    assert eq['status'] == 'passed' and bind(Path(__file__)) in eq['numerical_sources']
    immutable(MASTER, dict(status='registered', round=25, source=bind(Path(__file__)), core=bind(core.__file__),
        qualification=bind(QUAL), evaluation_qualification=bind(EVAL_QUAL),
        preceding_result=bind(ROOT/'reports/round24-leaf-metric-closed-v1.json'),
        initial_case=dict(source_support_rows=2000000, reference_count=1000000, panel='heldout-1000000'),
        conditional_cases=[dict(source_support_rows=s*1000000, reference_count=n, panel=matched.paths(s, n)['panel'])
            for s, n in [(4, 1000000), (2, 4000000), (4, 4000000)]],
        arms=ARMS, query_methods=METHODS, primary_query_method=PRIMARY,
        fitting='Same source-only reference graph, seed 42+owner, 250 exaggerated+750 ordinary updates, dof 0.7, BH theta 0.5. Use the corrected N3 support teacher\'s independent source-residual placements as the 3D initializer. The matched native 2D cold fit remains a separate control; its N2 initializer differs.',
        planar_control='Project each fitted 3D reference chart onto its leading two principal components, fixing eigenvector signs by the largest absolute component. Cast to the same FP32 local-coordinate representation, then use unchanged isotropic packing into original 2D rectangles. The 3D output uses the matched extruded voxels. All queries stay excluded from fitting and PCA.',
        source_gate=.001, source_proxy='Original-owner source15 recall against all references in the same owner. Compare each output with the matched native2D cold reference map, weighted by reference population. This is not global query recall.',
        source_admission='If either 1M source arm gains at least 0.1 percentage point, evaluate both arms. Retain all source failures.',
        query_gates=dict(minimum_B15_mean_gain=.001, minimum_B15_paired_lower=0.,
            minimum_other_global_budget_paired_lower=-.002, minimum_tile_B15_paired_lower=-.002,
            identical_loading_and_source_coverage=True),
        query_policy='Both micro/source-residual and 64-step occupancy query insertion use the unchanged dimension-generic numerical functions. Recompute every map-dependent stencil and radius. Occupancy is primary. Test each arm against the native 2D map with the same query rule; retain all six budgets and both outputs.',
        transfer='If either original 1M query arm passes, evaluate both outputs at all three conditional cases, regardless of their new source proxy or individual initial-arm gate. This completes the 2M/4M-support by 1M-heldout/4M-projection grid. No 8M extension.',
        metrics='Six-budget global and tile source15 retrieval and FFR curves, source-distance excess, density with paired anchors and sensitivity, shape, corrected fog/collapse, broad geometry, source-region agreement, cohorts, candidate-budget distributions, and scoped cost. Metrics remain separate.',
        scaling='Compare actual support sizes only within the same reference population and query rule. Heldout 1M and projection 4M are different populations, not a nested reference-count scaling curve. Both dimensions and coarse initializers change in the full 3D pipeline; do not claim an isolated dimension effect.',
        unusual_idea=dict(title='A Fast Multi-Dimensional Algorithm for Drawing Large Graphs',
            authors='Gajer, Goodrich and Kobourov', source='https://www2.cs.arizona.edu/~kobourov/grip_paper.pdf',
            adaptation='Fit in a larger Euclidean space and retain a planar projection as a separate output. Here PCA defines the plane; the graph coarsening, force model and projection-selection algorithm from the paper are not implemented.'),
        resources=dict(workers_per_chunk=4, owners_per_chunk=8, chunks_per_case=64,
            memory_gib_per_fit_chunk=3, seconds_per_chunk_1m=600, seconds_per_chunk_4m=1200,
            all_campaign_caps_and_fit_cutoff_unchanged=True),
        no_protected_roles_opened=True, registered_utc=now()))
    stage_case(2, 1000000)
    print('R25 registered: source 2M/reference 1M first; both 3D and PCA outputs retained', flush=True)


if __name__ == '__main__':
    {'stage': stage, 'stage_case': stage_case, 'prepare': prepare, 'cold_chunk': cold_chunk,
     'assemble': assemble, 'source_probe': source_probe}[sys.argv[1]](*sys.argv[2:])
