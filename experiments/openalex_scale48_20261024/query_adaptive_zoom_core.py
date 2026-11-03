"""Query-conditioned node selection and exact restricted-view retrieval.

Every node and its positive similarity transform are fitted from references.
The query selects a node using its existing source anchors and containment.
"""
import numpy as np
from experiments.benchmark_20261019 import metrics


def transform(points, lower, upper):
    points = np.asarray(points, np.float64)
    lower, upper = np.asarray(lower, np.float64), np.asarray(upper, np.float64)
    midpoint = (points.min(0)+points.max(0))/2
    scale = float(np.min(.98*(upper-lower)/np.maximum(np.ptp(points, axis=0), 1e-8)))
    assert np.isfinite(scale) and scale > 0
    return scale, midpoint, (lower+upper)/2


def node_cache(points, nodes, rows, coordinates):
    result = []
    for i, node in enumerate(nodes):
        take = np.asarray(rows[i], np.int64)
        assert len(take) == node['population'] and len(np.unique(take)) == len(take)
        mask = np.zeros(len(points), bool); mask[take] = True
        lo, hi = np.asarray(node['lower']), np.asarray(node['upper'])
        assert np.all(hi > lo)
        if node['depth'] == 0:
            scale, midpoint, center = 1., np.zeros(points.shape[1]), np.zeros(points.shape[1])
            expected = np.asarray(points[take], np.float64)
        else:
            scale, midpoint, center = transform(points[take], lo, hi)
            expected = center+(points[take]-midpoint)*scale
        np.testing.assert_array_equal(expected, coordinates[i])
        assert np.isfinite(expected).all() and np.all((expected >= lo) & (expected < hi))
        result.append(dict(index=i, depth=node['depth'], population=len(take), mask=mask,
            rows=take, coordinates=np.asarray(coordinates[i], np.float64),
            lower=lo, upper=hi, scale=scale, midpoint=midpoint, center=center))
    assert result[0]['depth'] == 0 and result[0]['mask'].all()
    return result


def choose(query, anchors, cache, required_anchors, max_depth):
    query = np.asarray(query, np.float64); anchors = np.asarray(anchors, np.int64)
    assert anchors.shape == (15,) and len(np.unique(anchors)) == 15
    assert 1 <= required_anchors <= 15 and max_depth >= 0
    accepted = []
    for node in cache:
        if node['depth'] > max_depth or not node['mask'][anchors[0]]:
            continue
        retained = int(node['mask'][anchors].sum())
        if retained < required_anchors:
            continue
        value = (query.copy() if node['depth'] == 0 else
                 node['center']+(query-node['midpoint'])*node['scale'])
        if not np.all((value >= node['lower']) & (value < node['upper'])):
            continue
        accepted.append(((-node['depth'], node['population'], node['index']), node, value, retained))
    assert any(n['depth'] == 0 for _, n, _, _ in accepted), 'Root containment must provide a fallback'
    _, node, value, retained = min(accepted, key=lambda x:x[0])
    return node['index'], value, retained


def score_view(query, coordinates, positions, reference_ids, truth_positions, weights, query_id):
    """Exact FP64 ranks in one selected view, against a full-reference truth row."""
    positions = np.asarray(positions, np.int64)
    coordinates = np.asarray(coordinates, np.float64)
    reference_ids = np.asarray(reference_ids, np.int64)
    truth_positions = np.asarray(truth_positions, np.int64); weights = np.asarray(weights, np.float64)
    assert len(positions) == len(coordinates) and len(np.unique(positions)) == len(positions)
    assert truth_positions.shape == weights.shape and (weights > 0).all()
    assert abs(weights.sum()-15) < 1e-10
    valid = reference_ids[positions] != query_id
    positions, coordinates = positions[valid], coordinates[valid]
    assert len(positions) >= 15
    distance = metrics._map_distance(query, coordinates)
    order = np.argsort(positions, kind='stable'); sorted_positions = positions[order]
    lookup = np.searchsorted(sorted_positions, truth_positions)
    eligible = (lookup < len(positions)) & (sorted_positions[np.minimum(lookup, len(positions)-1)] == truth_positions)
    strict = np.full(len(weights), -1, np.int64); ties = np.zeros(len(weights), np.int64)
    if eligible.any():
        actual = order[lookup[eligible]]; td = distance[actual]
        strict[eligible] = np.count_nonzero(distance[:,None] < td[None,:], axis=0)
        ties[eligible] = np.count_nonzero(distance[:,None] == td[None,:], axis=0)
    n = len(reference_ids)-int(np.any(reference_ids == query_id))
    requested = np.array([*metrics.PRIMARY_BUDGETS, *[metrics._half_up(n*f) for f in metrics.SCALED_FRACTIONS]], np.int64)
    budgets = np.minimum(requested, len(positions)); coverage = float(weights[eligible].sum()/15)
    recall = np.zeros(len(budgets)); conditional = np.full(len(budgets), np.nan)
    if eligible.any():
        for j, budget in enumerate(budgets):
            credit = np.clip((budget-strict[eligible])/ties[eligible], 0., 1.)
            recall[j] = np.dot(weights[eligible], credit)/15
            if coverage > 0:
                conditional[j] = recall[j]/coverage
    assert (recall >= 0).all() and (recall <= coverage+1e-12).all()
    cutoff = np.partition(distance, 14)[14]; candidate = np.flatnonzero(distance <= cutoff)
    selected = candidate[np.lexsort((reference_ids[positions[candidate]], distance[candidate]))][:15]
    return dict(recall=recall, conditional_recall=conditional, coverage=coverage,
        requested_budget=requested, actual_budget=budgets, eligible_reference_count=len(positions),
        full_reference_count_after_self_exclusion=n, rank_strictly_closer=strict, rank_tie_count=ties,
        map_top15_reference_positions=positions[selected], map_top15_distance_squared=distance[selected])


def qualify():
    from .common import ROOT, REPO, Path, bind, write, now
    from .adaptive_reference_core import pack_cell
    from experiments.benchmark_20261019.truth import array_sha256
    rng = np.random.default_rng(713)
    points = np.array([[x,y] for x in range(8) for y in range(8)], np.float64)
    selections = [np.arange(64), np.flatnonzero(points[:,0] < 4), np.flatnonzero(points[:,0] >= 4)]
    nodes = [dict(depth=0, population=64, lower=[-1,-1], upper=[9,9]),
             dict(depth=1, population=32, lower=[-1,-1], upper=[4,9]),
             dict(depth=1, population=32, lower=[4,-1], upper=[9,9])]
    coordinates = [points, pack_cell(points[selections[1]], np.array([-1,-1]), np.array([4,9])),
                    pack_cell(points[selections[2]], np.array([4,-1]), np.array([9,9]))]
    cache = node_cache(points, nodes, selections, coordinates)
    anchors = np.arange(15)
    assert choose([1.5,3.5], anchors, cache, 15, 1)[0] == 1
    assert choose([1.5,3.5], anchors, cache, 15, 0)[0] == 0
    mixed = anchors.copy(); mixed[-1] = 63
    assert choose([1.5,3.5], mixed, cache, 15, 1)[0] == 0
    assert choose([1.5,3.5], mixed, cache, 14, 1)[0] == 1
    assert choose([8.9,8.9], anchors, cache, 15, 1)[0] == 0
    reversed_packet = mixed[::-1]
    assert choose([1.5,3.5], reversed_packet, cache, 14, 1)[0] == 0
    inputs = [([1.5,3.5], anchors), ([8.9,8.9], anchors), ([1.5,3.5], mixed)]
    forward = [choose(q,a,cache,14,1) for q,a in inputs]
    backward = [choose(q,a,cache,14,1) for q,a in inputs[::-1]][::-1]
    for a,b in zip(forward, backward):
        assert a[0] == b[0] and a[2] == b[2]; np.testing.assert_array_equal(a[1], b[1])
    # Each oracle call has a complete single query-specific map. Only its
    # selected node is eligible, while source truth keeps the full population.
    cases = []
    for collapsed, self_match in [(False,False), (True,False), (False,True)]:
        refs = rng.normal(size=(16000,2)); refs[3:9] = refs[2]
        if collapsed:
            refs[:] = 0
        query = rng.normal(size=2); ri = rng.permutation(16000).astype(np.int64)+100
        qi = int(ri[1]) if self_match else 999999
        pos = np.r_[np.arange(128),np.arange(500,800)]; selected = refs[pos]
        tpos = np.r_[np.arange(2,12),np.arange(1000,1006)]
        weights = np.r_[np.ones(10),np.full(6,5/6)]
        truth = dict(offsets=np.array([0,16],np.int64),ids=ri[tpos],weights=weights,
                     query_ids_sha256=array_sha256(np.array([qi],np.int64)),
                     reference_ids_set_sha256=array_sha256(np.sort(ri)))
        actual = score_view(query, selected, pos, ri, tpos, weights, qi)
        expected = metrics.score_exact(query[None],refs,np.array([qi],np.int64),ri,truth,
            eligible_offsets=np.array([0,len(pos)],np.int64),eligible_ids=ri[pos],
            budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
        for key in actual:
            target = expected[key] if key in ['rank_strictly_closer','rank_tie_count'] else expected[key][0]
            np.testing.assert_array_equal(actual[key], target)
        order = rng.permutation(len(pos))
        replay = score_view(query, selected[order], pos[order], ri, tpos, weights, qi)
        for key in actual:
            np.testing.assert_array_equal(actual[key], replay[key])
        cases.append(dict(collapsed=collapsed,self_exclusion=self_match,full_population=16000,
                          eligible_population=int(actual['eligible_reference_count'])))
    write(ROOT/'reports/query-adaptive-zoom-qualification-v1.json',dict(status='passed',
        exact_reference_affine_replay=True,nearest_anchor_and_retention_rules=True,
        strict_containment_and_root_fallback=True,depth_limit=True,independent_query_order_replay=True,
        canonical_exhaustive_masked_oracle_cases=cases,fractional_source_and_map_ties=True,
        full_population_FFR_and_view_clipping=True,reference_order_replay=True,
        metric_core=bind(REPO/'experiments/benchmark_20261019/metrics.py'),
        parent_node_core=bind(Path(__file__).with_name('adaptive_reference_core.py')),
        source=bind(Path(__file__)),completed_utc=now()))
    print('QUERY ADAPTIVE ZOOM CORE QUALIFIED', flush=True)


if __name__ == '__main__':
    qualify()
