"""Original R3 accepted tapes, graph exposure and per-node head diagnostics."""
from pathlib import Path
import gc
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_p1r3_profiles_v1 import distribution, number


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def tape(fit, initial_chain, start, end):
    raw = Path(checked(fit['accepted_tape'])).read_bytes()
    if len(raw) != 32 * (end - start):
        raise ValueError('Accepted tape length differs from complete committed interval')
    chain = initial_chain
    for offset in range(0, len(raw), 32):
        chain = hashlib.sha256(bytes.fromhex(chain) + raw[offset:offset + 32]).hexdigest()
    if chain != fit['event_chain']:
        raise ValueError('Accepted event digest chain differs from completed fit')
    return dict(binding=fit['accepted_tape'], interval_start=start, interval_end=end,
                accepted_packs=end - start, initial_chain=initial_chain, final_chain=chain,
                scope='Complete stored accepted-pack digest sequence; no stochastic event replay or new draw.')


def endpoint_counts(counts, families):
    counts = np.asarray(counts)
    if counts.shape != families.shape or counts.dtype.kind not in 'iu':
        raise ValueError('Complete nonnegative original row counters required')
    seen = counts > 0
    return dict(total_occurrences=int(counts.sum(dtype=np.uint64)), rows_seen=int(seen.sum()),
        families_seen=int(len(np.unique(families[seen]))), counts=distribution(counts))


def graph_counts(counts, weight, ordinals):
    counts = np.asarray(counts)
    legal = np.zeros(len(weight), bool)
    legal[ordinals] = True
    if counts.shape != weight.shape or np.any(counts[~legal] != 0):
        raise ValueError('Accepted positive event outside retained original graph')
    totals, visited = [], []
    for first in range(0, len(weight), 262144):
        w = weight[first:first + 262144].astype(np.float64)
        keep = legal[first:first + len(w)]
        seen = counts[first:first + len(w)] > 0
        totals.append(math.fsum(w[keep].tolist()))
        visited.append(math.fsum(w[seen].tolist()))
    total, mass = math.fsum(totals), math.fsum(visited)
    return dict(original_graph_rows=len(weight), retained_positive_rows=len(ordinals),
        distinct_directed_edges_seen=int((counts > 0).sum()), repeated_positive_events=int(counts.sum(dtype=np.uint64)),
        total_retained_original_weight=total, visited_retained_original_weight=mass,
        visited_weight_fraction=mass / total, filtered_rows_never_sampled=int((~legal).sum()),
        arithmetic='FP64 fsum within ascending262144-row chunks, then fsum of partials.',
        interpretation='Visited original directed graph weight, not a convergence claim or number of independent examples.')


def common(spec, graph, families, weights, ordinals, torch):
    results = {}
    previous = None
    for label, endpoint in (('warm', 20480), ('half', 20480), ('final', 40960)):
        fit = read(checked(spec[label + '_fit_result']))['result']
        state = torch.load(checked(fit['checkpoint']), map_location='cpu', weights_only=False)
        if not fit['complete_fit'] or state['updates'] != endpoint or state['scientific'] != spec['scientific']:
            raise ValueError('Original complete warm/route checkpoint required')
        counts = state['exposure']
        start = 20480 if label == 'final' else 0
        initial = previous['event_chain'] if label == 'final' else '0' * 64
        accepted = tape(fit, initial, start, endpoint)
        if state['chain'] != accepted['final_chain'] or state['new_tape_start'] != start:
            raise ValueError('Checkpoint and complete accepted event tape disagree')
        positive = endpoint * 1024
        if int(np.sum(counts['edge_counts'], dtype=np.uint64)) != positive:
            raise ValueError('Accepted positive event count differs')
        if int(np.sum(counts['positive_endpoints'], dtype=np.uint64)) != 2 * positive:
            raise ValueError('Accepted positive endpoints differ')
        if int(np.sum(counts['negative_endpoints'], dtype=np.uint64)) != 16 * positive - counts['empty_negative_atoms']:
            raise ValueError('Empty-negative atoms or partner counters differ')
        for key in ('uniformA', 'uniformB'):
            if int(np.sum(counts[key], dtype=np.uint64)) != (0 if label == 'warm' else positive):
                raise ValueError('Original uniform routing draws differ')
        counters = {key: endpoint_counts(counts[key], families) for key in
                    ('positive_endpoints', 'negative_endpoints', 'uniformA', 'uniformB')}
        union = np.zeros(len(families), bool)
        for key in counters:
            union |= counts[key] > 0
        results[label] = dict(checkpoint=fit['checkpoint'], successful_updates=endpoint, accepted_tape=accepted,
            graph=graph_counts(counts['edge_counts'], weights, ordinals), counters=counters,
            union_rows_seen=int(union.sum()), union_families_seen=int(len(np.unique(families[union]))),
            empty_negative_atoms=int(counts['empty_negative_atoms']), negative_attempts=int(counts['negative_attempts']),
            negative_fallbacks=int(counts['negative_fallbacks']),
            arm_count=1 if label == 'warm' else 2,
            pairing='One common ordered accepted pack used by both routing arms; checkpoint/replay source is bound. No independent-arm resampling.',
            counting='Half is a checkpoint within final routing exposure, not additional events. Warm exposure is separate. Negative endpoint counter counts sampled partners; it is not an exact distinct-negative-pair inventory.')
        if label == 'half':
            previous = fit
        del state, counts
        gc.collect()
    return dict(stages=results, training_population_rows=len(families), training_population_families=len(np.unique(families)),
        source_preparation=dict(PCA_rows=1000000, probe_fits=7, rows_per_probe_fit=1000000,
            basis='Original executed source/probe code schedule: PCA two source passes, each probe weighted mean/covariance passes and residual evaluation. These are repeated visits within the same1M support; cache I/O is not new independent training information.',
            PCA=spec['pca_result'], graph=spec['graph_result']),
        known_information_union=graph['exposure_union'],
        scope='Original common warm and complete paired routing tapes/counters. Full source-family/edge exposure is descriptive and cannot prove convergence or displayed utility.')


def empty_joint_mass(paths, graph, families, node_mass):
    """Prove nonempty complements by bounds, enumerate only ambiguous rows."""
    allowed = array(graph['arrays']['allowed_counts'], 'r')
    off = array(graph['arrays']['exclusion_offsets'], 'r')
    target = array(graph['arrays']['exclusion_targets'], 'r')
    family_order = np.argsort(families, kind='stable')
    sorted_families = families[family_order]
    counts = np.bincount(paths.ravel(), minlength=31)
    counts[0] = len(paths)
    records = {}
    masses = []
    for node in range(1, 31):
        depth = int(math.log2(node + 1)) - 1
        members = np.flatnonzero(paths[:, depth] == node)
        lower = len(members) - (len(paths) - allowed[members].astype(np.int64))
        ambiguous = members[lower <= 0]
        empty = 0
        for row in ambiguous:
            a = np.searchsorted(sorted_families, families[row], side='left')
            b = np.searchsorted(sorted_families, families[row], side='right')
            same_family = family_order[a:b]
            family_inside = int(np.sum(paths[same_family, depth] == node))
            neighbors = target[off[row]:off[row + 1]]
            excluded_neighbors = int(np.sum((paths[neighbors, depth] == node) & (families[neighbors] != families[row])))
            legal = len(members) - family_inside - excluded_neighbors
            if legal < 0:
                raise AssertionError('Negative exact local complement size')
            empty += int(legal == 0)
        start, end = 2 ** (depth + 1) - 1, 2 ** (depth + 2) - 1
        depth_mass = math.fsum(node_mass[start:end])
        mass = .25 * node_mass[node] / depth_mass * empty / len(members)
        masses.append(mass)
        records[str(node)] = dict(members=len(members), conservative_legal_count_lower_bound_min=int(lower.min()),
            rows_requiring_exact_enumeration=len(ambiguous), empty_complement_anchors=empty,
            original_negative_joint_empty_mass=mass)
    for value in (allowed, off, target):
        value._mmap.close()
    return dict(nodes=records, total_original_negative_joint_empty_mass=math.fsum(masses),
        method='Use node size minus complete full-support forbidden count as a lower bound. Only nonpositive-bound rows need exact CSR-positive and full-family intersection. Original depth/node/uniform-anchor measure retained, with no renormalization of nonempty mass.')


def head(spec, graph, families, weights, ordinals, torch):
    fit = read(checked(spec['fit_result']))['result']
    if not fit.get('complete_fit'):
        return dict(status='undefined_original_head_prerequisite', reason=fit, scientific_rejection=False)
    paths = array(fit['path'], 'r')
    left, right = [array(graph['graph_arrays'][k], 'r') for k in ('left', 'right')]
    aa, bb = left[ordinals], right[ordinals]
    w = weights[ordinals].astype(np.float64)
    empty = empty_joint_mass(paths, graph, families, fit['node_mass'])
    records = {}
    try:
        for endpoint in (40960, 81920):
            binding = fit['checkpoints'][str(endpoint)]
            state = torch.load(checked(binding), map_location='cpu', weights_only=False)
            if state['updates'] != endpoint or state['scientific'] != spec['scientific'] or state['arm'] != spec['arm']:
                raise ValueError('Original saved head identity differs')
            counts = state['exposure']
            if int(np.sum(counts['edge_counts'], dtype=np.uint64)) != endpoint * 1024:
                raise ValueError('Original head positive count differs')
            if int(np.sum(counts['positive_events_by_node'], dtype=np.uint64)) != endpoint * 1024 or int(np.sum(counts['negative_events_by_node'], dtype=np.uint64)) != endpoint * 5120:
                raise ValueError('Original per-node positive/negative atom totals differ')
            if int(np.sum(counts['positive_endpoints'], dtype=np.uint64)) != endpoint * 2048:
                raise ValueError('Original head positive endpoint totals differ')
            empties = int(np.sum(counts['empty_negative_by_node'], dtype=np.uint64))
            if int(np.sum(counts['negative_endpoints'], dtype=np.uint64)) != endpoint * 10240 - empties:
                raise ValueError('Original empty atoms/negative endpoint totals differ')
            nodes = {}
            for depth in range(4):
                anode, bnode = paths[aa, depth], paths[bb, depth]
                within = anode == bnode
                seen = counts['edge_seen_by_depth'][depth, ordinals]
                if np.any(seen & ~within):
                    raise AssertionError('Seen head positive edge outside original named node')
                eligible = np.zeros(len(families), bool)
                eligible[aa[within & (w > 0)]] = True
                observed = counts['positive_anchors_by_depth'][depth] > 0
                if np.any(observed & ~eligible):
                    raise AssertionError('Observed positive anchor is not eligible')
                for node in range(2 ** (depth + 1) - 1, 2 ** (depth + 2) - 1):
                    members = paths[:, depth] == node
                    selected = within & (anode == node)
                    visited = seen & (anode == node)
                    denominator = float(fit['node_mass'][node])
                    measured = math.fsum(w[selected].tolist())
                    if not math.isclose(measured, denominator, rel_tol=1e-10, abs_tol=1e-8):
                        raise ValueError('Original in-node edge-weight denominator differs')
                    imp, square = float(counts['importance_sum'][node]), float(counts['importance_squared_sum'][node])
                    u, v = int(counts['gradient_U_updates'][node - 1]), int(counts['gradient_V_updates'][node - 1])
                    if max(u, v) > endpoint:
                        raise ValueError('Gradient-bearing count exceeds accepted updates')
                    nodes[str(node)] = dict(depth=depth + 1, training_members=int(members.sum()),
                        positive_eligible_anchors=int(np.sum(members & eligible)),
                        positive_anchors_seen=int(np.sum(members & observed)),
                        positive_anchor_families_seen=int(len(np.unique(families[members & observed]))),
                        original_eligible_directed_edges=int(selected.sum()), distinct_directed_edges_seen=int(visited.sum()),
                        original_weight_mass=denominator, visited_weight_mass=math.fsum(w[visited].tolist()),
                        positive_occurrences=int(counts['positive_events_by_node'][node]),
                        negative_occurrences=int(counts['negative_events_by_node'][node]),
                        empty_negative_occurrences=int(counts['empty_negative_by_node'][node]),
                        importance_sum=imp, importance_squared_sum=square, importance_ESS=imp * imp / square if square > 0 else None,
                        importance_min=number(counts['importance_min'][node]), importance_max=number(counts['importance_max'][node]),
                        gradient_bearing_U_updates=u, gradient_bearing_V_updates=v,
                        either_U_or_V_bearing_update_bounds=[max(u, v), min(endpoint, u + v)],
                        gradient_scope='Actual per-component accepted-update counters. Their union is bounded because per-update U/V co-occurrence was not retained; shared stem/readout cannot be assigned per-node from these counters.')
            records[str(endpoint)] = dict(checkpoint=binding, successful_updates=endpoint, event_chain=state['chain'],
                graph=graph_counts(counts['edge_counts'], weights, ordinals), nodes=nodes,
                endpoints={k: endpoint_counts(counts[k], families) for k in ('positive_endpoints', 'negative_endpoints')},
                negative_attempts=int(counts['negative_attempts']), negative_fallbacks=int(counts['negative_fallbacks']),
                empty_negative_occurrences=empties,
                checkpoint_scope='Half is included in the final cumulative counters; do not sum both checkpoints.')
            del state, counts
            gc.collect()
        accepted = tape(fit, '0' * 64, 0, 81920)
        if records['81920']['event_chain'] != accepted['final_chain']:
            raise ValueError('Final head checkpoint and accepted event tape disagree')
    finally:
        for value in (paths, left, right):
            value._mmap.close()
    return dict(arm=spec['arm'], checkpoints=records, original_empty_negative_joint_mass=empty,
        accepted_tape=accepted, fit=spec['fit_result'],
        pairing='Original head recipes/counts/seeds match, but changed windows give different accepted head events; no claim of identical head tapes.',
        scope='Original full and half accepted head exposures, original directed graph/node measures, importance and empty-atom diagnostics. These observed counts do not establish convergence or whole-family utility.')


def main(path):
    import torch
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = ordinals = None
    try:
        resolve_producers(spec)
        graph = read(checked(spec['graph_result']))['result']
        families = array(graph['roles']['families'])
        weights = array(graph['graph_arrays']['weight'], 'r')
        ordinals = array(graph['arrays']['positive_ordinals'], 'r')
        result = globals()[spec['mode']](spec, graph, families, weights, ordinals, torch)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise
    finally:
        for value in (weights, ordinals):
            if value is not None:
                value._mmap.close()


if __name__ == '__main__':
    main(sys.argv[1])
