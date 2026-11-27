"""Owner-restricted training recall and a tree-pruning decision made after fitting."""
from numba import njit
import numpy as np
import copy


@njit(cache=True)
def point_scores(source, indptr, indices, weights):
    result = np.zeros(len(source), np.float64)
    for row in range(len(source)):
        for target in source[row]:
            if target < 0:
                continue
            lo, hi = indptr[row], indptr[row+1]
            while lo < hi:
                mid = (lo+hi)//2
                if indices[mid] < target:
                    lo = mid+1
                else:
                    hi = mid
            if lo < indptr[row+1] and indices[lo] == target:
                result[row] += weights[lo]/15
    return result


def prune_tree(coarse_nodes, fine_nodes, ancestor, keep):
    roots = {i: int(node['leaf_owner']) for i, node in enumerate(coarse_nodes) if node['leaf_owner'] is not None}
    mapping = np.full(len(ancestor), -1, np.int32)
    nodes, lower, upper, new_ancestor = [], [], [], []
    def visit(old, parent, depth):
        node = copy.deepcopy(fine_nodes[old])
        here = len(nodes)
        node.update(parent=parent, depth=depth)
        nodes.append(node)
        original_parent = roots.get(old)
        stop = original_parent is not None and not keep[original_parent]
        if stop or node['leaf_owner'] is not None:
            label = len(lower)
            if stop:
                source = coarse_nodes[old]
                node['lo'], node['hi'] = source['lo'], source['hi']
                targets = np.flatnonzero(ancestor == original_parent)
                pa = original_parent
            else:
                targets = np.array([node['leaf_owner']])
                pa = int(ancestor[targets[0]])
            assert (mapping[targets] == -1).all()
            mapping[targets] = label
            node['leaf_owner'] = label
            for key in ('children', 'axis', 'threshold'):
                node.pop(key, None)
            lower.append(node['lo'])
            upper.append(node['hi'])
            new_ancestor.append(pa)
        else:
            children = node['children'].copy()
            node['children'] = [visit(child, here, depth+1) for child in children]
        return here
    visit(0, -1, 0)
    assert (mapping >= 0).all()
    return mapping, np.asarray(lower), np.asarray(upper), np.asarray(new_ancestor, np.int32), nodes
