"""Training-only coordinate routers with explicit cut ties and scalar witnesses."""
import numpy as np

ROUTERS = ['parent_partition', 'parent_centroid']


def build(points):
    points = np.asarray(points)
    nodes, cores, cut_ties = [], [], []

    def split(ids, depth):
        node_id = len(nodes)
        nodes.append({})
        if depth == 4:
            w = len(cores)
            cores.append(ids)
            nodes[node_id] = {'leaf': w}
            return node_id
        axis = int(np.argmax(np.var(points[ids], axis=0)))
        order = np.lexsort((ids, points[ids, axis]))
        ordered = ids[order]
        middle = len(ids)//2
        lo, hi = (float(points[ordered[i], axis]) for i in [middle-1, middle])
        threshold = lo+(hi-lo)/2
        cut_ties.append(lo == hi)
        left, right = split(ordered[:middle], depth+1), split(ordered[middle:], depth+1)
        nodes[node_id] = {'axis': axis, 'threshold': threshold, 'left': left, 'right': right,
                          'last_left': lo, 'first_right': hi, 'equal_cut_coordinates': lo == hi}
        return node_id

    assert len(points) % 16 == 0 and np.isfinite(points).all()
    assert split(np.arange(len(points), dtype=np.int32), 0) == 0
    owner = np.empty(len(points), np.int16)
    windows, centers = [], []
    for w, core in enumerate(cores):
        owner[core] = w
        center = points[core].mean(0, dtype=np.float64)
        centers.append(center)
        distance = np.sum((points.astype(np.float64)-center)**2, axis=1)
        distance[core] = np.inf
        halo = np.lexsort((np.arange(len(points)), distance))[:len(core)//2]
        windows.append({'core': core, 'ids': np.concatenate([core, halo]).astype(np.int32)})
    return {'nodes': nodes, 'centroids': np.asarray(centers).tolist(), 'cut_tie_nodes': int(sum(cut_ties)),
            'threshold_tie_rule': 'left', 'centroid_tie_rule': 'lowest_window_ID'}, owner, windows


def predict(model, coordinates):
    x = np.asarray(coordinates, np.float64)
    assert np.isfinite(x).all()
    tree = np.empty(len(x), np.uint8)

    def visit(n, ids):
        node = model['nodes'][n]
        if 'leaf' in node:
            tree[ids] = node['leaf']
        else:
            left = x[ids, node['axis']] <= node['threshold']
            visit(node['left'], ids[left])
            visit(node['right'], ids[~left])

    visit(0, np.arange(len(x)))
    centers = np.asarray(model['centroids'], np.float64)
    distances = np.sum((x[:, None]-centers[None])**2, axis=2)
    centroid = np.argmin(distances, axis=1).astype(np.uint8)
    return {'parent_partition': tree, 'parent_centroid': centroid}


def scalar_audit(model, coordinates, routes, count=64):
    x = np.asarray(coordinates, np.float64)
    chosen = np.unique(np.linspace(0, len(x)-1, min(count, len(x))).astype(int))
    centers = model['centroids']
    for q in chosen:
        node = model['nodes'][0]
        while 'leaf' not in node:
            child = node['left'] if float(x[q, node['axis']]) <= node['threshold'] else node['right']
            node = model['nodes'][child]
        assert int(routes['parent_partition'][q]) == node['leaf']
        distances = [sum((float(a)-float(b))**2 for a, b in zip(x[q], center)) for center in centers]
        expected = min(range(16), key=lambda w: (distances[w], w))
        assert int(routes['parent_centroid'][q]) == expected
    return {'witness_rows': chosen.tolist(), 'scalar_tree_walk_and_centroid_distance_exact_routes': True}


def fixture():
    from layout import partition
    records = []
    for d in [2, 3]:
        for distribution in ['random', 'grid', 'all_tied']:
            rng = np.random.default_rng(202610182200+d)
            x = (rng.normal(size=(256, d)) if distribution == 'random' else
                 rng.integers(-2, 3, size=(256, d)) if distribution == 'grid' else np.zeros((256, d))).astype(np.float32)
            model, owner, windows = build(x)
            oldowner, oldwindows = partition(x)
            np.testing.assert_array_equal(owner, oldowner)
            for p, old in zip(windows, oldwindows):
                for key in ['core', 'ids']:
                    np.testing.assert_array_equal(p[key], old[key])
            # Probe every stored split threshold, immediately either side, plus training points.
            probes = [x.astype(np.float64)]
            for node in model['nodes']:
                if 'leaf' in node:
                    continue
                rows = np.zeros((3, d))
                cut = node['threshold']
                rows[:, node['axis']] = [np.nextafter(cut, -np.inf), cut, np.nextafter(cut, np.inf)]
                probes.append(rows)
            probes = np.concatenate(probes)
            routes = predict(model, probes)
            oracle = scalar_audit(model, probes, routes, count=len(probes))
            disagreement = int(np.sum(routes['parent_partition'][:len(x)] != owner))
            if distribution == 'random':
                assert disagreement == 0
            if distribution == 'all_tied':
                assert np.all(routes['parent_partition'][:len(x)] == 0)
                assert np.all(routes['parent_centroid'][:len(x)] == 0)
            records.append({'dimension': d, 'distribution': distribution, 'training_owner_disagreements': disagreement,
                            'cut_tie_nodes': model['cut_tie_nodes'], 'scalar_probes': len(oracle['witness_rows'])})
    return {'status': 'passed', 'fixtures': records, 'fixture_window_reconstruction_matches_existing_partition': True}
