"""Variable-size source communities under a degree-corrected Potts objective."""
from .common import *
from .atlas_partition import graph, metis, floorplan
from .graph_hierarchy import lower_tail
import numpy as np
import sys
import time


def libraries():
    import igraph, leidenalg
    result = {}
    for module in (igraph, leidenalg):
        directory = Path(module.__file__).resolve().parent
        for path in directory.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.so'):
                result[str(path)] = sha(path)
    return result


def communities(a, resolution, seed):
    import igraph as ig
    import leidenalg as la
    from scipy.sparse import triu
    half = triu(a, k=1, format='coo')
    g = ig.Graph(n=a.shape[0], edges=zip(half.row.tolist(), half.col.tolist()), directed=False)
    partition = la.find_partition(g, la.RBConfigurationVertexPartition, weights=half.data.tolist(),
        resolution_parameter=resolution, n_iterations=4, seed=seed)
    owner = np.asarray(partition.membership, np.int32)
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    group_degree = np.bincount(owner, weights=degree)
    source_rows = np.repeat(np.arange(len(owner)), np.diff(a.indptr))
    internal = float(np.sum(a.data*(owner[source_rows] == owner[a.indices])))
    expected = internal-resolution*np.sum(group_degree**2)/float(a.sum())
    quality = float(partition.quality())
    assert abs(quality-expected) <= 1e-8*max(1, abs(expected))
    return owner, dict(quality=quality, independently_recomputed_quality=expected,
        raw_groups=len(np.unique(owner)), raw_internal_weight=internal, undirected_weight=float(a.sum()/2))


def capacity_limits(a, y, initial, minimum=256, target=32768, maximum=65536):
    owner = initial.copy()
    next_label = int(owner.max())+1
    splits = []
    for cell in np.unique(initial):
        rows = np.flatnonzero(initial == cell)
        if len(rows) <= maximum:
            continue
        parts = int(np.ceil(len(rows)/target))
        local, cut = metis(a[rows][:, rows].tocsr(), parts, 42+31*int(cell))
        assert np.bincount(local).max() <= maximum
        owner[rows] = next_label+local
        splits.append(dict(original_group=int(cell), rows=len(rows), children=parts, internal_cut=cut))
        next_label += parts
    counts = np.bincount(owner, minlength=next_label)
    centers = np.zeros((next_label, y.shape[1]))
    for cell in np.flatnonzero(counts):
        centers[cell] = y[owner == cell].mean(axis=0)
    merges = []
    while np.any((counts > 0) & (counts < minimum)):
        small = np.flatnonzero((counts > 0) & (counts < minimum))
        cell = small[np.lexsort((small, counts[small]))[0]]
        rows = np.flatnonzero(owner == cell)
        sub = a[rows]
        strength = np.bincount(owner[sub.indices], weights=sub.data, minlength=next_label)
        available = np.flatnonzero((counts > 0) & (counts+counts[cell] <= maximum))
        available = available[available != cell]
        assert len(available), 'No legal minimum-size merge; revise capacity protocol explicitly.'
        distance = np.sum((centers[available]-centers[cell])**2, axis=1)
        target_cell = available[np.lexsort((available, distance, -strength[available]))[0]]
        before = int(counts[target_cell])
        centers[target_cell] = (centers[target_cell]*counts[target_cell]+centers[cell]*counts[cell])/(counts[target_cell]+counts[cell])
        owner[rows] = target_cell
        counts[target_cell] += counts[cell]
        counts[cell] = 0
        merges.append(dict(source=int(cell), destination=int(target_cell), rows=len(rows), target_rows_before=before,
            cross_edge_weight=float(strength[target_cell]), geometry_fallback=bool(strength[target_cell] == 0)))
    labels, owner = np.unique(owner, return_inverse=True)
    count = np.bincount(owner)
    assert count.min() >= minimum and count.max() <= maximum
    return owner.astype(np.int32), dict(splits=splits, merges=merges, minimum=minimum, maximum=maximum,
        caveat='Capacity postprocessing can merge disconnected groups; raw Leiden connectivity guarantees are not claimed for final owners.')


def qualify():
    rng = np.random.default_rng(7)
    knn = np.stack([np.array([j for j in range((i//16)*16, (i//16+1)*16) if j != i]) for i in range(64)])
    a = graph(knn)
    records = []
    for gamma in (.5, 1., 2.):
        owner, detail = communities(a, gamma, 42)
        assert len(np.unique(owner)) == 4
        assert all(len(np.unique(owner[i:i+16])) == 1 for i in range(0, 64, 16))
        records.append(dict(resolution=gamma, **detail))
    y = rng.normal(size=(64, 2))
    initial = np.r_[np.repeat(np.arange(3), 16), np.repeat([3, 4, 5, 6], 4)].astype(np.int32)
    owner, detail = capacity_limits(a, y, initial, minimum=8, target=16, maximum=32)
    assert np.bincount(owner).min() >= 8 and np.bincount(owner).max() <= 32
    before = (initial[knn] == initial[:, None]).sum()
    after = (owner[knn] == owner[:, None]).sum()
    assert after >= before
    lo, hi, geometry = floorplan(y, owner)
    area = np.prod(hi-lo, axis=1)
    np.testing.assert_allclose(area/area.sum(), np.bincount(owner)/64, rtol=1e-13, atol=1e-13)
    write(ROOT/'reports/round12-potts-qualification-v1.json', dict(status='passed', cliques=records,
        capacity_fixture=detail, minimum_size_merges_do_not_cut_edges=True, population_area_replay=True,
        libraries=libraries(), source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round12-v1.json'),
        completed_utc=now()))
    print('POTTS WINDOWS QUALIFIED', flush=True)


def run(resolution='1.0', seed='42'):
    start = time.monotonic()
    resolution, seed = float(resolution), int(seed)
    regp = ROOT/'registrations/round17-replication-v1.json'
    reg = read(regp)
    assert resolution in reg['resolutions'] and seed in reg['seeds']
    qualp = ROOT/'reports/round12-potts-qualification-v1.json'
    qual = read(qualp)
    assert qual['status'] == 'passed'
    for path, expected in qual['libraries'].items():
        assert sha(path) == expected
    data = ROOT/'data/legacy255k'
    parent = 'oa-2000000-N2-common-v3'
    y = np.asarray(np.load(data/f'{parent}.npy'), np.float64)
    knn = np.asarray(np.load(data/'knn50.i32.npy', mmap_mode='r')[:, :15])
    a = graph(knn)
    initial, quality = communities(a, resolution, seed)
    owner, capacity = capacity_limits(a, y, initial)
    lo, hi, geometry = floorplan(y, owner)
    count = np.bincount(owner)
    coverage = (owner[knn] == owner[:, None]).mean(axis=1)
    off = np.load(LEGACY/'validation/source-truth/offsets.u64.npy')
    ix = np.load(LEGACY/'validation/source-truth/reference_indices.u32.npy')
    mass = np.load(LEGACY/'validation/source-truth/mass.f64.npy')
    sourceq = np.repeat(np.arange(5000), np.diff(off).astype(int))
    qo = owner[250000:]
    refs = np.bincount(owner[:250000], minlength=len(count))
    qc = np.bincount(sourceq, weights=mass*(owner[ix] == qo[sourceq]), minlength=5000)/15
    name = parent+f'-potts{resolution:g}-s{seed}'
    out = ROOT/'partitions'/name
    out.mkdir()
    for filename, arr in [('owner.i32.npy', owner), ('lower.f64.npy', lo), ('upper.f64.npy', hi),
                           ('raw_owner.i32.npy', initial), ('source15_coverage.f64.npy', coverage), ('query_coverage.f64.npy', qc)]:
        np.save(out/filename, arr)
    p = dict(status='complete', name=name, parent=bind(data/f'{parent}.json'), method='potts',
        requested_leaves=None, realized_leaves=len(count), dimension=2,
        selection_roles='transductive source graph and corrected neural community-centroid layout; no retrieval outcomes',
        graph=bind(data/'graph.json'), owner=bind(out/'owner.i32.npy'), lower=bind(out/'lower.f64.npy'), upper=bind(out/'upper.f64.npy'),
        raw_owner=bind(out/'raw_owner.i32.npy'), resolution=resolution, seed=seed, quality=quality, capacity_postprocessing=capacity,
        occupancy_quantiles=np.quantile(count, [0, .05, .5, .95, 1]).tolist(),
        all_source15_coverage=dict(mean=float(coverage.mean()), quantiles=np.quantile(coverage, [0, .05, .5, .95, 1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qc.mean()), bottom10_mean=lower_tail(qc), quantiles=np.quantile(qc, [0, .05, .5, .95, 1]).tolist()),
        query_loaded_reference_count=dict(mean=float(refs[qo].mean()), quantiles=np.quantile(refs[qo], [0, .05, .5, .95, 1]).tolist()),
        geometry=geometry, frozen_owner_contract='New coarse atlas; assign variable-size source communities before local layout. Unseen routing is not yet qualified.',
        qualification=bind(qualp), registration=bind(regp), source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start, completed_utc=now())
    write(out/'partition.json', p)
    from .train import pack
    world, transforms = pack(y, p, owner)
    control = name+'-coarse-control'
    folder = ROOT/'fits'/control
    folder.mkdir()
    np.save(folder/'coordinates.f64.npy', world)
    write(folder/'fit.json', dict(status='complete', name=control, partition=bind(out/'partition.json'),
        coordinates=bind(folder/'coordinates.f64.npy'), engine='coarse_potts_control', transforms=transforms,
        optimization_steps=0, source=bind(Path(__file__)), registration=bind(regp), completed_utc=now()))
    print('POTTS WINDOWS', name, len(count), qc.mean(), refs[qo].mean(), count.max(), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'qualify':
        qualify()
    else:
        run(*sys.argv[1:])
