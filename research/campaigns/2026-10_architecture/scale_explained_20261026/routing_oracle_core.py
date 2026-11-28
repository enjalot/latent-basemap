"""Exact coverage optimum on a fixed binary tree with two resource caps.

Each frontier state is (requests, payload, source mass, disjoint cover).
For each exact request count, remove states dominated in payload and mass.
All positive-mass subtrees and the mandatory-owner path remain eligible.
"""
import numpy as np


def frontier(states, payload_cap, request_cap):
    best = {}
    for requests, payload, mass, cover in states:
        if requests > request_cap or payload > payload_cap:
            continue
        key = (requests, payload)
        if key not in best or mass > best[key][0]:
            best[key] = (mass, cover)
    kept = []
    last_requests, maximum = None, -1.
    for (requests, payload), (mass, cover) in sorted(best.items()):
        if requests != last_requests:
            maximum = -1.; last_requests = requests
        if mass > maximum:
            kept.append((requests, payload, mass, cover)); maximum = mass
    return kept


def solve(tree, leaf_mass, mandatory_node, payload_cap, request_cap):
    mass = np.zeros(len(tree['nodes']), np.float64)
    mass[tree['leaf_nodes']] = leaf_mass
    for node in tree['order'][::-1]:
        parent = tree['parent'][node]
        if parent >= 0:
            mass[parent] += mass[node]
    mandatory_node = int(mandatory_node)
    assert tree['counts'][mandatory_node] <= payload_cap and request_cap >= 1
    assert np.isfinite(mass).all() and (mass >= 0).all()
    peak = 0

    def visit(node):
        nonlocal peak
        needed = tree['tin'][node] <= tree['tin'][mandatory_node] < tree['tout'][node]
        if not needed and mass[node] == 0:
            return [(0, 0, 0., ())]
        whole = (1, int(tree['counts'][node]), float(mass[node]), (int(node),))
        if node == mandatory_node:
            return [whole]
        children = tree['nodes'][node].get('children', [])
        options = [whole]
        if not children:
            options.append((0, 0, 0., ()))
        else:
            assert len(children) == 2
            left, right = map(visit, children)
            options.extend((a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3])
                           for a in left for b in right
                           if a[0]+b[0] <= request_cap and a[1]+b[1] <= payload_cap)
        result = frontier(options, payload_cap, request_cap)
        peak = max(peak, len(result))
        return result

    states = visit(tree['root'])
    assert states
    # Fixed deterministic ties: mass, then smaller payload, fewer requests,
    # lexicographic cover. Truth is used only in this explicitly labelled oracle.
    winner = min(states, key=lambda x:(-x[2], x[1], x[0], x[3]))
    return dict(requests=winner[0], payload=winner[1], mass=winner[2],
                cover=np.asarray(winner[3], np.int32), maximum_frontier_states=peak)
