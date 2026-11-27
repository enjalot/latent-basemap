"""Nested refinement with fractional lower-tail protection of retained neighbors."""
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


def refine(y, knn, coarse, geometry, residual, policy, retention, budget=192, minimum=512, tail_floor=0.):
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
            relative = np.divide(keep.sum(axis=1), inside.sum(axis=1), out=np.ones(len(rows)), where=inside.sum(axis=1)>0)
            tails = [lower_tail(relative[side == s]) for s in (0, 1)]
            accepted = count.min() >= minimum and min(means) >= .60 and retained >= retention and min(tails) >= tail_floor
            detail = dict(seed=seed, weighted_cut=cut, raw_directed_cut=int(inside.sum()-keep.sum()),
                populations=count.tolist(), child_mean_global_coverage=means,
                retained_parent_edges=retained, child_bottom10_relative_retention=tails, accepted=bool(accepted))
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
        policy=policy, retained_parent_edges_threshold=retention, child_bottom10_relative_retention_floor=tail_floor,
        tail_measure="Fractional empirical lower10percent mean of retained/previously-inside neighbors, measured separately in each child; zero prior neighbors convention1. Equivalent to1-CVaR90of per-point relative loss. Each split has its own certificate.")

