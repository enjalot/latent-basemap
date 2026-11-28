"""Refine an already fitted atlas, preserving every original coarse owner."""
from .common import *
from .atlas_partition import graph, metis, floorplan
from .refine import rank_residual
from .graph_hierarchy import lower_tail
import numpy as np
import heapq
import sys
import time


def algebraic_weights(a, seed):
    # Slightly relaxed random probes measure local coupling, as in AMG coarsening.
    rng = np.random.default_rng(seed)
    v = rng.uniform(-.5, .5, (a.shape[0], 8))
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    for _ in range(8):
        v = .5*v+.5*(a@v)/np.maximum(degree[:, None], 1)
    v -= v.mean(axis=0)
    v /= np.maximum(v.std(axis=0), 1e-12)
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    distance = np.sqrt(np.mean((v[rows]-v[a.indices])**2, axis=1))
    typical = float(np.median(distance)) if len(distance) else 1.
    strength = np.clip(np.rint(8*typical/np.maximum(distance, 1e-8)), 1, 64).astype(np.int32)
    weighted = a.copy()
    weighted.data = a.data*strength
    assert (weighted-weighted.T).nnz == 0
    return weighted, dict(probes=8, relaxation_sweeps=8, lazy_weight=.5,
        algebraic_distance_quantiles=np.quantile(distance, [0, .5, .95, 1]).tolist() if len(distance) else [],
        integer_strength_quantiles=np.quantile(strength, [0, .5, .95, 1]).tolist() if len(strength) else [])


def refine(y, knn, coarse, geometry, residual, policy, retention, budget=192, minimum=512):
    a = graph(knn)
    nodes = []
    pending, leaves, decisions = [], set(), []
    for index, old in enumerate(geometry['nodes']):
        node = dict(old, lo=np.array(old['lo']), hi=np.array(old['hi']), refinement_depth=0)
        if old['leaf_owner'] is not None:
            rows = np.flatnonzero(coarse == old['leaf_owner'])
            node.update(rows=rows, ancestor_owner=old['leaf_owner'])
            leaves.add(index)
            heapq.heappush(pending, (-float(residual[rows].sum()), index))
        nodes.append(node)
    while pending and len(leaves) < budget:
        priority, index = heapq.heappop(pending)
        node = nodes[index]
        rows = node['rows']
        if len(rows) < 2*minimum or node['refinement_depth'] >= 3:
            continue
        lookup = np.full(len(y), -1, np.int32)
        lookup[rows] = np.arange(len(rows))
        targets = lookup[knn[rows]]
        inside = targets >= 0
        sub = a[rows][:, rows].tocsr()
        if policy == 'algebraic':
            weighted, weight_detail = algebraic_weights(sub, 42+31*index)
        else:
            assert policy == 'uniform'
            weighted, weight_detail = sub, None
        eligible, proposals = [], []
        for offset in range(3):
            seed = 42+31*index+offset
            side, cut = metis(weighted, 2, seed)
            count = np.bincount(side, minlength=2)
            keep = inside & (side[np.maximum(targets, 0)] == side[:, None])
            coverage = keep.mean(axis=1)
            means = [float(coverage[side == s].mean()) for s in (0, 1)]
            retained = float(keep.sum()/max(inside.sum(), 1))
            accepted = count.min() >= minimum and min(means) >= .60 and retained >= retention
            detail = dict(seed=seed, weighted_cut=cut, raw_directed_cut=int(inside.sum()-keep.sum()),
                populations=count.tolist(), child_mean_global_coverage=means,
                retained_parent_edges=retained, accepted=bool(accepted))
            proposals.append(detail)
            if accepted:
                eligible.append(((detail['raw_directed_cut'], -min(means), seed), side, detail))
        if not eligible:
            decisions.append(dict(node=index, accepted=False, rows=len(rows), proposals=proposals,
                weighting=weight_detail))
            continue
        _, side, detail = min(eligible, key=lambda item: item[0])
        axis = int(np.argmax(node['hi']-node['lo']))
        left = side == 0
        if y[rows[left], axis].mean() > y[rows[~left], axis].mean():
            left = ~left
        threshold = float(node['lo'][axis]+left.mean()*(node['hi'][axis]-node['lo'][axis]))
        children = []
        for mask, is_left in ((left, True), (~left, False)):
            selected = rows[mask]
            lo, hi = node['lo'].copy(), node['hi'].copy()
            if is_left:
                hi[axis] = threshold
            else:
                lo[axis] = threshold
            child = len(nodes)
            children.append(child)
            nodes.append(dict(rows=selected, lo=lo, hi=hi, parent=index, depth=node['depth']+1,
                leaf_owner=None, ancestor_owner=node['ancestor_owner'], refinement_depth=node['refinement_depth']+1))
            leaves.add(child)
            heapq.heappush(pending, (-float(residual[selected].sum()), child))
        leaves.remove(index)
        node.update(axis=axis, threshold=threshold, children=children, leaf_owner=None)
        decisions.append(dict(node=index, rows=len(rows), accepted=True, priority=-priority,
            chosen=detail, weighting=weight_detail))
    owner = np.empty(len(y), np.int32)
    lo, hi, ancestor = [], [], []
    for label, index in enumerate(sorted(leaves)):
        node = nodes[index]
        owner[node['rows']] = label
        node['leaf_owner'] = label
        lo.append(node['lo']); hi.append(node['hi']); ancestor.append(node['ancestor_owner'])
    ancestor = np.asarray(ancestor, np.int32)
    np.testing.assert_array_equal(ancestor[owner], coarse)
    serial = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in node.items() if k != 'rows'} for node in nodes]
    return owner, np.array(lo), np.array(hi), ancestor, dict(nodes=serial, decisions=decisions,
        new_coarse_atlas=False, original_coarse_owners_preserved=True,
        cell_type='Graph-defined child rectangles strictly inside immutable fitted parent tiles',
        criterion='Each accepted child mean global-source15coverage>=.60, minimum512rows, max3newlevels; parent directed-edge retention gated separately',
        policy=policy, retained_parent_edges_threshold=retention)


def qualify():
    rng = np.random.default_rng(8)
    knn = np.stack([np.array([j for j in range((i//16)*16, (i//16+1)*16) if j != i]) for i in range(64)])
    a = graph(knn)
    probe = a.copy().tolil()
    probe[15, 16] = probe[16, 15] = 1
    probe = probe.tocsr()
    weighted, _ = algebraic_weights(probe, 42)
    assert weighted[0, 1]/probe[0, 1] > weighted[15, 16]/probe[15, 16]
    y = rng.normal(size=(64, 2))
    coarse = np.repeat([0, 1], 32).astype(np.int32)
    plo, phi, geometry = floorplan(y, coarse)
    records = []
    for policy in ('uniform', 'algebraic'):
        owner, lo, hi, ancestor, result = refine(y, knn, coarse, geometry, np.ones(64), policy, .95, 8, 8)
        assert len(lo) == 4 and (owner[knn] == owner[:, None]).all()
        assert np.all(lo >= plo[ancestor]) and np.all(hi <= phi[ancestor])
        for cell in (0, 1):
            children = ancestor == cell
            area = np.prod(hi[children]-lo[children], axis=1)
            np.testing.assert_allclose(area/np.prod(phi[cell]-plo[cell]), np.bincount(owner)[children]/32, atol=1e-13)
        for d in result['decisions']:
            if d['accepted']:
                assert d['chosen']['raw_directed_cut'] == 0
        records.append(dict(policy=policy, leaves=len(lo), all_neighbors_retained=True))
    write(ROOT/'reports/round14-nested-qualification-v1.json', dict(status='passed', cases=records,
        algebraic_weak_bridge_fixture=True, ancestor_membership_and_bounds_exact=True,
        population_area_replay=True, no_invalid_clique_splits=True, source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round14-v1.json'), completed_utc=now()))
    print('NESTED GRAPH WINDOWS QUALIFIED', flush=True)


def run(policy, retention):
    start = time.monotonic()
    retention = int(retention)
    regp = ROOT/'registrations/round14-v1.json'
    reg = read(regp)
    assert [policy, retention] in reg['geometry_cases']
    assert read(ROOT/'reports/round14-nested-qualification-v1.json')['status'] == 'passed'
    fp = ROOT/'fits'/reg['parent']/'fit.json'
    fit = read(fp)
    parent = read(fit['partition']['path'])
    y = np.load(fit['coordinates']['path'])
    coarse = np.load(parent['owner']['path'])
    knn = np.asarray(np.load(ROOT/'data/legacy255k/knn50.i32.npy', mmap_mode='r')[:, :15])
    residual = rank_residual(y, coarse, knn)
    owner, lo, hi, ancestor, geometry = refine(y, knn, coarse, parent['geometry'], residual, policy, retention/100)
    plo, phi = np.load(parent['lower']['path']), np.load(parent['upper']['path'])
    assert np.all(lo >= plo[ancestor]) and np.all(hi <= phi[ancestor])
    coverage = (owner[knn] == owner[:, None]).mean(axis=1)
    offsets = np.load(LEGACY/'validation/source-truth/offsets.u64.npy')
    ix = np.load(LEGACY/'validation/source-truth/reference_indices.u32.npy')
    mass = np.load(LEGACY/'validation/source-truth/mass.f64.npy')
    sourceq = np.repeat(np.arange(5000), np.diff(offsets).astype(int))
    qo = owner[250000:]
    qc = np.bincount(sourceq, weights=mass*(owner[ix] == qo[sourceq]), minlength=5000)/15
    counts = np.bincount(owner)
    refs = np.bincount(owner[:250000], minlength=len(counts))
    name = reg['parent']+f'-nested_{policy}-r{retention}-b192'
    out = ROOT/'partitions'/name
    out.mkdir()
    for key, value in [('owner.i32.npy', owner), ('lower.f64.npy', lo), ('upper.f64.npy', hi), ('ancestor.i32.npy', ancestor),
                       ('source15_coverage.f64.npy', coverage), ('query_coverage.f64.npy', qc), ('rank_residual.f64.npy', residual)]:
        np.save(out/key, value)
    write(out/'partition.json', dict(status='complete', name=name, parent=bind(fp), parent_partition=fit['partition'],
        method='nested_graph', requested_leaves=192, realized_leaves=len(counts), dimension=2,
        owner=bind(out/'owner.i32.npy'), lower=bind(out/'lower.f64.npy'), upper=bind(out/'upper.f64.npy'), ancestor=bind(out/'ancestor.i32.npy'),
        occupancy_quantiles=np.quantile(counts, [0, .05, .5, .95, 1]).tolist(), geometry=geometry,
        all_source15_coverage=dict(mean=float(coverage.mean()), quantiles=np.quantile(coverage, [0, .05, .5, .95, 1]).tolist()),
        query_reference_source15_coverage=dict(mean=float(qc.mean()), bottom10_mean=lower_tail(qc), quantiles=np.quantile(qc, [0, .05, .5, .95, 1]).tolist()),
        query_loaded_reference_count=dict(mean=float(refs[qo].mean()), quantiles=np.quantile(refs[qo], [0, .05, .5, .95, 1]).tolist()),
        selection_roles='Transductive fitted source graph and fitted-node rank residual; no evaluation retrieval outcomes used for splitting',
        frozen_owner_contract='Original64coarse owners and rectangles remain fixed. Logical child membership is assigned by source graph before child fitting; every subsequent coordinate must stay in that child and its ancestor.',
        source=bind(Path(__file__)), registration=bind(regp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('NESTED GRAPH', name, len(counts), qc.mean(), refs[qo].mean(), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'qualify':
        qualify()
    else:
        run(*sys.argv[1:])
