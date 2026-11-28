"""Sparse source-distance and mutual-reachability tree-cut proposals.

This uses the existing within-owner source15 union, not the complete graph or
HDBSCAN cluster-stability extraction. All ties resolve by stable source IDs.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from .pagerank_windows_core import source_adjacency
from .adaptive_reference_core import pack_cell, recall
from experiments.openalex_windows_20261024.joint_adaptive_core import diagnostics


def prefix_distances(rows, indices, distances, n):
    """Exactly the original reference-prefix filter, retaining paired gaps."""
    from .adaptive_reference_core import reference_prefix
    keep = rows < n; selected = np.flatnonzero(keep)
    mapping = np.full(len(rows), -1, np.int32); mapping[selected] = np.arange(len(selected))
    near = indices[selected]; allowed = keep[near]; width = int(allowed.sum(axis=1).min())
    assert width >= 16
    order = np.argsort(~allowed, axis=1, kind='stable')[:, :width]
    result = mapping[np.take_along_axis(near, order, axis=1)]
    gap = np.take_along_axis(distances[selected], order, axis=1)
    er, ei = reference_prefix(rows, indices, n)
    np.testing.assert_array_equal(er, rows[selected]); np.testing.assert_array_equal(ei, result)
    return er, result, gap


def restrict_distances(indices, distances, labels, side):
    from .adaptive_reference_core import restrict_prefix
    take = np.flatnonzero(labels == side)
    allowed = labels[indices[take]] == side
    width = int(allowed.sum(axis=1).min()); assert width >= 16
    order = np.argsort(~allowed, axis=1, kind='stable')[:, :width]
    et, result = restrict_prefix(indices, labels, side); np.testing.assert_array_equal(et, take)
    return take, result, np.take_along_axis(distances[take], order, axis=1)


def forest(neighbors, cosine_gaps, ids, mode):
    """Kruskal-equivalent MST via positive ordinal weights, retaining zeros."""
    n = len(neighbors); ids = np.asarray(ids, np.int64)
    assert mode in ['euclidean', 'mutual_reachability']
    assert len(np.unique(ids)) == n and cosine_gaps.shape == neighbors.shape
    np.testing.assert_array_equal(neighbors[:, 0], np.arange(n))
    assert np.isfinite(cosine_gaps).all() and cosine_gaps[:, 1:].min() >= -1e-5
    distance = np.sqrt(2*np.maximum(np.asarray(cosine_gaps[:, 1:16], np.float64), 0))
    assert distance.shape == (n, 15)
    core = distance.max(axis=1)
    row = np.repeat(np.arange(n), 15); col = neighbors[:, 1:16].ravel()
    assert not (row == col).any()
    weight = distance.ravel()
    if mode == 'mutual_reachability': weight = np.maximum(weight, np.maximum(core[row], core[col]))
    left, right = np.minimum(row, col), np.maximum(row, col)
    key = left.astype(np.int64)*n+right
    sort = np.argsort(key, kind='stable'); key, weight = key[sort], weight[sort]
    unique, start = np.unique(key, return_index=True)
    # Opposite directed FP32 gaps can differ slightly: retain the larger one.
    weight = np.maximum.reduceat(weight, start); left, right = unique//n, unique % n
    idlo, idhi = np.minimum(ids[left], ids[right]), np.maximum(ids[left], ids[right])
    order = np.lexsort((idhi, idlo, weight)); left, right, weight = left[order], right[order], weight[order]
    ordinal = np.arange(1, len(order)+1, dtype=np.float64)
    matrix = csr_matrix((ordinal, (left, right)), shape=(n, n))
    tree = minimum_spanning_tree(matrix).tocoo(); chosen = tree.data.astype(np.int64)-1
    assert np.array_equal(tree.data, chosen+1) and len(np.unique(chosen)) == len(chosen)
    edge = np.column_stack((left[chosen], right[chosen])).astype(np.int32)
    edge_weight = weight[chosen]
    graph = csr_matrix((np.ones(len(edge)), (edge[:, 0], edge[:, 1])), shape=(n, n))
    graph = graph.maximum(graph.T); components, labels = connected_components(graph, directed=False)
    assert len(edge) == n-components
    return dict(edges=edge, weights=edge_weight, component_labels=labels, components=int(components),
        candidate_edges=len(order), core_distance=core, original_edge_weight_sum=float(edge_weight.sum()))


def candidates(neighbors, gaps, ids, rule, mode):
    n = len(ids); tree = forest(neighbors, gaps, ids, mode)
    adjacency = [[] for _ in range(n)]
    for i, ((a, b), weight) in enumerate(zip(tree['edges'], tree['weights'])):
        adjacency[a].append((int(b), i)); adjacency[b].append((int(a), i))
    for row in adjacency: row.sort(key=lambda pair: int(ids[pair[0]]))
    parent = np.full(n, -2, np.int32); edge_parent = np.full(n, -1, np.int32)
    start = np.zeros(n, np.int32); end = np.zeros(n, np.int32); preorder = []
    for root in np.argsort(ids, kind='stable'):
        if parent[root] != -2: continue
        parent[root] = -1; stack = [(int(root), False)]
        while stack:
            node, closing = stack.pop()
            if closing: end[node] = len(preorder); continue
            start[node] = len(preorder); preorder.append(node); stack.append((node, True))
            for child, e in reversed(adjacency[node]):
                if child == parent[node]: continue
                assert parent[child] == -2
                parent[child] = node; edge_parent[child] = e; stack.append((child, False))
    preorder = np.asarray(preorder, np.int32); assert len(preorder) == n
    proposal = []
    if tree['components'] > 1:
        groups = [np.flatnonzero(tree['component_labels'] == k) for k in range(tree['components'])]
        groups.sort(key=lambda rows: (-len(rows), int(ids[rows].min())))
        labels = np.empty(n, np.int32); sizes = [0, 0]
        for rows in groups:
            side = int(sizes[1] < sizes[0]); labels[rows] = side; sizes[side] += len(rows)
        if min(sizes) >= rule['minimum']:
            proposal.append(dict(labels=labels, origin='balanced_disconnected_components',
                linkage=None, edge_ids=None))
    eligible = []
    for node in np.flatnonzero(parent >= 0):
        size = int(end[node]-start[node])
        if min(size, n-size) < rule['minimum']: continue
        e = edge_parent[node]; a, b = tree['edges'][e]
        eligible.append((-float(tree['weights'][e]), -size*(n-size), min(int(ids[a]),int(ids[b])),
                         max(int(ids[a]),int(ids[b])), int(node)))
    eligible.sort()
    for negweight, _, lo, hi, node in eligible[:rule['tree_cut_candidates']]:
        labels = np.ones(n, np.int32); labels[preorder[start[node]:end[node]]] = 0
        proposal.append(dict(labels=labels, origin='forest_edge_subtree', linkage=-negweight, edge_ids=[lo,hi]))
    graph = source_adjacency(neighbors); degree = np.asarray(graph.sum(axis=1)).ravel()
    for p in proposal:
        labels = p['labels']; sizes = np.bincount(labels, minlength=2)
        row = np.flatnonzero(labels == 0); col = np.flatnonzero(labels == 1)
        cut = float(graph[row][:, col].sum()); volume = min(float(degree[row].sum()),float(degree[col].sum()))
        p.update(cut=cut, conductance=cut/volume, benefit=int(sizes[0]*sizes[1]), count=int(sizes[0]))
    proposal.sort(key=lambda p:(p['conductance'], -p['benefit'], p['origin'], p['edge_ids'] or [-1,-1]))
    metadata = {k:v for k,v in tree.items() if k not in ['edges','weights','component_labels','core_distance']}
    metadata['core_distance_quantiles'] = np.quantile(tree['core_distance'], [0,.1,.5,.9,1]).tolist()
    return proposal, metadata


def choose_split(neighbors, gaps, ids, rule, mode):
    proposal, tree = candidates(neighbors, gaps, ids, rule, mode); tried = []
    for p in proposal:
        accepted, coverage = diagnostics(neighbors,p['labels'],minimum=rule['minimum'],retention=rule['retention'],tail=rule['tail'])
        entry = {k:v for k,v in p.items() if k != 'labels'}
        entry.update(accepted=accepted, coverage=coverage); tried.append(entry)
        if accepted: return p['labels'], dict(accepted=True,selected=entry,attempted=tried,tree=tree,candidate_count=len(proposal))
    return None, dict(accepted=False,attempted=tried,tree=tree,candidate_count=len(proposal))


def proposals(world, indices, distances, ids, lo, hi, rule, mode):
    n = len(world); source = indices[:, 1:16]; nodes = []
    def descend(rows, neighbors, gaps, lower, upper, depth):
        ix = len(nodes); value = world[rows].copy() if depth == 0 else pack_cell(world[rows],lower,upper)
        mapping = np.full(n,-1,np.int32); mapping[rows] = np.arange(len(rows)); positive = mapping[source[rows]]
        score = recall(value,positive)
        node = dict(rows=rows,coordinates=value,source_recall=score,lower=lower,upper=upper,
            depth=depth,population=len(rows),score_sum=float(score.sum()),children=None,
            source15_retained_fraction=float((positive>=0).mean()),prefix_width=neighbors.shape[1])
        nodes.append(node)
        if depth >= rule['max_depth'] or len(rows) < 2*rule['minimum']: return ix
        labels, result = choose_split(neighbors,gaps,ids[rows],rule,mode)
        node.update(split_accepted=labels is not None, mst_split=result)
        if labels is None: return ix
        node.update(cut=result['selected']['cut'],split_diagnostics=result['selected']['coverage'])
        axis = int(np.argmax(upper-lower))
        if world[rows[labels==0],axis].mean() > world[rows[labels==1],axis].mean(): labels = 1-labels
        threshold = float(lower[axis]+(labels==0).mean()*(upper[axis]-lower[axis])); children = []
        for side in range(2):
            take, child_neighbors, child_gaps = restrict_distances(neighbors,gaps,labels,side)
            cl, ch = lower.copy(), upper.copy()
            if side == 0: ch[axis] = threshold
            else: cl[axis] = threshold
            children.append(descend(rows[take],child_neighbors,child_gaps,cl,ch,depth+1))
        node.update(children=children,axis=axis,threshold=threshold)
        return ix
    descend(np.arange(n,dtype=np.int32),indices,distances,np.asarray(lo,np.float64),np.asarray(hi,np.float64),0)
    def cuts(i):
        result = [[i]]; children = nodes[i]['children']
        if children: result += [a+b for a in cuts(children[0]) for b in cuts(children[1])]
        return result
    options = []
    for leaves in cuts(0):
        score = sum(nodes[j]['score_sum'] for j in leaves); loss = max(0.,nodes[0]['score_sum']-score)
        benefit = n*n-sum(nodes[j]['population']**2 for j in leaves)
        options.append(dict(leaves=leaves,loss_sum=loss,score_sum=score,loading_benefit_sum=benefit,
            source15_retained_fraction=sum(nodes[j]['source15_retained_fraction']*nodes[j]['population'] for j in leaves)/n))
    assert options[0]['loss_sum'] == options[0]['loading_benefit_sum'] == 0
    return nodes, options
